"""
Dental QA Service Layer
Bridges LiveKit call telemetries, runs the 2-Stage Multi-Call evaluation pipeline,
formats backward-compatible payloads for frontend UIs, and persists structured audits in PostgreSQL.
"""

from __future__ import annotations
import json
import uuid
import logging
from datetime import datetime, UTC
from typing import Optional, Tuple, Dict, Any, List

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.modules.dental_qa.core.orchestrator import evaluate_dental_call
from app.modules.dental_qa.schemas import (
    CallMetadata,
    DentalQAReportCard,
)
from app.modules.dental_qa.models import DentalCallEvaluation, DentalCallTokenMetrics
from app.services.token_pricing import (
    aggregate_agent_usage,
    compute_live_copilot_usage,
)

logger = logging.getLogger("translation-agent-backend.modules.dental_qa.service")


class DentalQAService:
    """
    High-level facade service for the Dental QA Evaluation Engine.
    Handles transcript normalization, orchestrator execution, frontend payload mapping,
    and PostgreSQL persistence.
    """

    @staticmethod
    def parse_chat_history_items(chat_history_str: Optional[str]) -> List[Dict[str, Any]]:
        """
        Parses LiveKit or Live Call chat history into a standardized list of message dicts:
        [{"role": "user"|"assistant", "speaker": "Front Desk Trainee"|"Patient", "text": str, "interrupted": bool}].
        Supports:
        1. LiveKit ChatContext schema (type="message", role="user"|"assistant", content=[...])
        2. Live Call STT / Copilot schema (role="user"|"assistant" or speaker="...", text="...")
        3. Plain list of pre-formatted message dicts
        """
        if not chat_history_str:
            return []

        trimmed = chat_history_str.strip()
        if not (trimmed.startswith("{") or trimmed.startswith("[")):
            return []

        try:
            data = json.loads(trimmed)
            items: List[Dict[str, Any]] = []
            if isinstance(data, dict):
                items = data.get("items", [])
            elif isinstance(data, list):
                items = data

            parsed_items: List[Dict[str, Any]] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                if "type" in item and item.get("type") not in ("message", "text", "transcript"):
                    continue

                role = (item.get("role") or "").lower()
                if role == "system":
                    continue

                content_val = item.get("content")
                text = ""
                if isinstance(content_val, list) and content_val:
                    text = " ".join([str(c) for c in content_val if isinstance(c, str)])
                elif isinstance(content_val, str) and content_val.strip():
                    text = content_val.strip()

                if not text:
                    for fallback_key in ["text", "message", "transcript"]:
                        val = item.get(fallback_key)
                        if isinstance(val, str) and val.strip():
                            text = val.strip()
                            break

                text = text.strip()
                if not text:
                    continue

                # Speaker and role normalization: Trainee vs Patient
                speaker_val = (item.get("speaker") or "").strip().lower()
                if speaker_val:
                    if any(k in speaker_val for k in ["trainee", "front desk", "rep", "agent", "user"]):
                        speaker = "Front Desk Trainee"
                        normalized_role = "user"
                    elif any(k in speaker_val for k in ["customer", "patient", "caller", "simulator"]):
                        speaker = "Patient"
                        normalized_role = "assistant"
                    else:
                        speaker = "Front Desk Trainee" if role in ["user", "trainee", "human", "agent"] else "Patient"
                        normalized_role = "user" if speaker == "Front Desk Trainee" else "assistant"
                elif role in ["user", "trainee", "human", "agent"]:
                    speaker = "Front Desk Trainee"
                    normalized_role = "user"
                else:
                    speaker = "Patient"
                    normalized_role = "assistant"

                parsed_items.append({
                    "role": normalized_role,
                    "speaker": speaker,
                    "text": text,
                    "interrupted": item.get("interrupted", False),
                })

            return parsed_items

        except Exception as e:
            logger.warning(f"Error parsing chat history JSON for dental transcript: {e}")
            return []

    @classmethod
    def format_transcript(cls, chat_history_str: Optional[str]) -> str:
        """
        Parses LiveKit chat history (JSON or list) into a clean, speaker-attributed dialogue transcript.
        Maps speakers into:
        - 'Front Desk Trainee' (trainee / student / agent / user depending on livekit role tagging)
        - 'Patient' (caller / customer / simulator)
        """
        if not chat_history_str:
            return "No transcript available."

        # If it's already plain text (e.g. from benchmark or unit test), return as-is
        trimmed = chat_history_str.strip()
        if not (trimmed.startswith("{") or trimmed.startswith("[")):
            return trimmed

        parsed_items = cls.parse_chat_history_items(chat_history_str)
        if not parsed_items:
            return "No dialogue recorded in transcript."

        lines = [f"{item['speaker']}: {item['text']}" for item in parsed_items]
        return "\n".join(lines)

    @staticmethod
    def is_transcript_empty(transcript: Optional[str]) -> bool:
        """Determines if a formatted transcript has no actual conversation dialogue."""
        if not transcript:
            return True
        t = transcript.strip().lower()
        if not t:
            return True
        return t in {
            "no transcript available.",
            "no transcript available",
            "no dialogue recorded in transcript.",
            "no dialogue recorded in transcript",
            "[]",
            "{}",
        }

    def create_empty_report_payload(
        self,
        scenario: str = "dental_scheduling",
        job_id: Optional[str] = None,
        patient_name: Optional[str] = None,
        trainee_name: Optional[str] = None,
        call_duration_seconds: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Creates a protected zero-valued report card payload when a call contains
        no audio or conversation transcript, preventing unnecessary LLM calls.
        """
        no_data_reason = "No call data recorded. Evaluation cannot be performed because no conversation occurred."
        safe_job_id = job_id or f"job_{uuid.uuid4().hex[:8]}"

        return {
            "scenario_practiced": "No call data recorded. Call was disconnected or no conversation occurred, so evaluation cannot be done.",
            "overall_score": 0,

            # 8 Core Criteria (All 0s)
            "rapport": {"score": 0, "reason": no_data_reason},
            "discovery": {"score": 0, "reason": no_data_reason},
            "sop_adherence": {"score": 0, "reason": no_data_reason},
            "communication": {"score": 0, "reason": no_data_reason},
            "objection_handling": {"score": 0, "reason": no_data_reason},
            "recommendation_quality": {"score": 0, "reason": no_data_reason},
            "compliance": {"score": 0, "reason": no_data_reason},
            "closing": {"score": 0, "reason": no_data_reason},

            # Clinic Protocol Adherence
            "clinic_protocol_adherence": {"score": 0, "reason": no_data_reason},

            # Qualitative Lists
            "positives": [],
            "improvement_areas": [
                "Ensure microphone and audio stream are active so dialogue can be recorded.",
                "Speak clearly into the microphone to initiate the conversation with the patient.",
            ],
            "missed_opportunities": [],
            "compliance_issues": [],
            "coaching_recommendations": [
                "Verify microphone permissions and perform an audio test call before starting simulation."
            ],
            "compliance_review_security": {
                "pci_dss_prepayment": "Not evaluated: No call data recorded.",
                "hipaa_privacy": "Not evaluated: No call data recorded.",
                "security_credentials": "Not evaluated: No call data recorded.",
            },

            # Readiness Tier & Narrative
            "readiness_assessment": "Not Ready",
            "readiness_reasoning": "No call data available. The session contained no dialogue or audio transcript, so performance could not be evaluated.",

            # Empty Audit Tables
            "sop_audit_table": [],
            "clinic_audit_table": [],
            "voice_rating": None,
            "clamping_applied": False,
            "sop_adherence_summary": {
                "overall_sop_verdict": "Non-Compliant",
                "sop_violations_count": 0,
                "clinic_violations_count": 0,
            },

            # Metadata & Token Accounting (Zero tokens & $0.00 cost)
            "call_metadata": {
                "job_id": safe_job_id,
                "clinic_name": "Citrus Smiles Dental",
                "lead_provider": "Dr. Mahima Gupta",
                "trainee_name": trainee_name or "Front Desk Trainee",
                "patient_name": patient_name or "Dental Patient",
                "call_duration_seconds": call_duration_seconds or 0,
            },
            "token_usage": {
                "model_name": None,
                "prompt_tokens": 0,
                "cached_tokens": 0,
                "candidates_tokens": 0,
                "thoughts_tokens": 0,
                "total_tokens": 0,
                "total_cost_usd": 0.0,
                "stages": {},
            },
        }

    async def evaluate_transcript_payload(
        self,
        chat_history_str: Optional[str],
        scenario: Optional[str] = "dental_scheduling",
        job_id: Optional[str] = None,
        patient_name: Optional[str] = None,
        trainee_name: Optional[str] = None,
        extra_metadata: Optional[dict] = None,
        call_duration_seconds: Optional[int] = None,
    ) -> Tuple[Optional[Dict[str, Any]], int]:
        """
        Executes the 2-Stage Multi-Call evaluation pipeline and returns
        (frontend_report_card_dict, overall_score).
        Guards against empty transcripts by returning a zero-valued card immediately.
        """
        transcript = self.format_transcript(chat_history_str)
        if self.is_transcript_empty(transcript):
            logger.warning(
                f"No conversation dialogue in transcript for job {job_id}; "
                "skipping LLM evaluation calls and returning zeroed evaluation report."
            )
            empty_payload = self.create_empty_report_payload(
                scenario=scenario or "dental_scheduling",
                job_id=job_id,
                patient_name=patient_name,
                trainee_name=trainee_name,
                call_duration_seconds=call_duration_seconds,
            )
            return empty_payload, 0

        metadata = CallMetadata(
            job_id=job_id or f"job_{uuid.uuid4().hex[:8]}",
            patient_name=patient_name or "Dental Patient",
            trainee_name=trainee_name or "Front Desk Trainee",
            clinic_name="Citrus Smiles Dental",
            lead_provider="Dr. Mahima Gupta",
            call_duration_seconds=call_duration_seconds,
        )

        try:
            report_card: DentalQAReportCard = await evaluate_dental_call(
                transcript=transcript,
                metadata=metadata,
                extra_metadata=extra_metadata,
            )

            # Build harmonized frontend payload
            frontend_payload = self.to_frontend_payload(report_card, scenario=scenario or "dental_scheduling")
            return frontend_payload, report_card.scores.overall_score

        except Exception as e:
            logger.exception(f"Unhandled exception during dental QA evaluation for job {job_id}: {e}")
            return None, 0

    def to_frontend_payload(
        self, report_card: DentalQAReportCard, scenario: str = "dental_scheduling"
    ) -> Dict[str, Any]:
        """
        Maps DentalQAReportCard into the exact contract expected by AutoCoach/Frontend
        while exposing all new 2-Stage Multi-Call audit tables and clinic metrics.
        """
        scores = report_card.scores
        details = report_card.detailed_analysis

        # Collect compliance violations across both tables
        compliance_issues: List[str] = []
        for c in details.clinic_protocol_audits:
            if (c.verdict or "").strip().lower() == "violated":
                compliance_issues.append(f"Clinic Rule Breach [{c.rule_id}]: {c.violation_details}")
        for s in details.dental_sop_verbiage_audits:
            if (s.verdict or "").strip().lower() == "violated":
                compliance_issues.append(f"SOP Violation [{s.sop_id}]: {s.violation_details}")

        # Synthesize overall SOP adherence verdict
        has_critical_fail = scores.clamping_applied or any(
            (c.verdict or "").strip().lower() == "violated" for c in details.clinic_protocol_audits
        ) or any(
            (s.verdict or "").strip().lower() == "violated" for s in details.dental_sop_verbiage_audits
        )
        if scores.overall_score >= 80 and not has_critical_fail:
            overall_verdict = "Fully Compliant"
        elif scores.overall_score >= 50:
            overall_verdict = "Partially Compliant"
        else:
            overall_verdict = "Non-Compliant"

        sop_adherence_summary: Dict[str, Any] = {
            "overall_sop_verdict": overall_verdict,
            "sop_violations_count": sum(1 for s in details.dental_sop_verbiage_audits if (s.verdict or "").strip().lower() == "violated"),
            "clinic_violations_count": sum(1 for c in details.clinic_protocol_audits if (c.verdict or "").strip().lower() == "violated"),
        }

        exp = getattr(details, "dimension_explanations", None) or {}

        # Frontend ReportCard structure matching DentalReportCard in reportService.ts
        payload: Dict[str, Any] = {
            "scenario_practiced": details.call_summary or f"Citrus Smiles Dental Simulation ({scenario})",
            "overall_score": scores.overall_score,

            # 8 Core Criteria (1-10) with dynamic LLM explanations & evidence
            "rapport": {
                "score": scores.rapport_professionalism,
                "reason": exp.get("rapport") or "Warm greeting, empathy, identifying self & practice, patient comfort.",
            },
            "discovery": {
                "score": scores.discovery_needs_analysis,
                "reason": exp.get("discovery") or "Diagnostic inquiry into dental pain, symptoms, affected teeth, and history.",
            },
            "sop_adherence": {
                "score": scores.dental_sop_adherence,
                "reason": exp.get("sop_adherence") or f"Audit of 41 standard dental front-desk objection verbiages. Verdict: {overall_verdict}.",
            },
            "communication": {
                "score": scores.communication_skills,
                "reason": exp.get("communication") or "Clarity, active listening, conversational pacing, jargon-free explanations.",
            },
            "objection_handling": {
                "score": scores.objection_handling,
                "reason": exp.get("objection_handling") or "Managing pricing, doctor availability, and appointment friction with empathy.",
            },
            "recommendation_quality": {
                "score": scores.recommendation_quality,
                "reason": exp.get("recommendation_quality") or "Appropriate clinical scheduling, exam/scan recommendations, emergency prioritization.",
            },
            "compliance": {
                "score": scores.compliance_ethical_conduct,
                "reason": exp.get("compliance") or "HIPAA compliance, no medical diagnoses over phone, PCI-DSS prepayment adherence.",
            },
            "closing": {
                "score": scores.closing_effectiveness,
                "reason": exp.get("closing") or "Confirming appointment time, doctor, landmarks, cancellation policy, warm closing.",
            },

            # New Metric: Clinic Protocol Adherence (Citrus Smiles specific)
            "clinic_protocol_adherence": {
                "score": scores.clinic_protocol_adherence,
                "reason": exp.get("clinic_protocol_adherence") or "Strict compliance with Citrus Smiles operating days, lead provider, and payment policies.",
            },

            # Qualitative Lists
            "positives": details.strengths,
            "improvement_areas": details.improvement_opportunities,
            "missed_opportunities": details.missed_opportunities,
            "compliance_issues": compliance_issues,
            "coaching_recommendations": details.coaching_recommendations,
            "compliance_review_security": details.compliance_review_security.model_dump(),

            # Readiness Tier & Narrative
            "readiness_assessment": scores.readiness_assessment,
            "readiness_reasoning": details.assessment_reasoning_justification,

            # Audit Tables
            "sop_audit_table": [item.model_dump() for item in details.dental_sop_verbiage_audits],
            "clinic_audit_table": [item.model_dump() for item in details.clinic_protocol_audits],
            "clamping_applied": scores.clamping_applied,
            "sop_adherence_summary": sop_adherence_summary,

            # Call metadata
            "call_metadata": report_card.call_metadata.model_dump(),
            "token_usage": report_card.token_usage,
        }

        # Stage 1C: Voice Rating Parameters (IRA SOP)
        if report_card.voice_rating:
            payload["voice_rating"] = report_card.voice_rating.model_dump()

        # Stage 4: Appointment Action Verification (only for cancel/reschedule)
        if report_card.action_verification:
            payload["appointment_action_verification"] = report_card.action_verification.model_dump()

        return payload

    async def persist_dental_evaluation(
        self,
        session: AsyncSession,
        job_id: str,
        report_card_payload: Dict[str, Any],
        token_usage: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Upserts the granular evaluation into the dedicated `dental_evaluations` table.
        """
        try:
            tokens = token_usage or report_card_payload.get("token_usage") or {}
            now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")

            scores_dict = report_card_payload
            safe_job_id = job_id or f"job_{uuid.uuid4().hex[:8]}"
            eval_id = f"deval_{safe_job_id}"

            stmt = pg_insert(DentalCallEvaluation).values(
                id=eval_id,
                job_id=safe_job_id,
                overall_score=scores_dict.get("overall_score", 0),
                clamping_applied=scores_dict.get("clamping_applied", False),
                readiness_assessment=scores_dict.get("readiness_assessment", "Developing"),

                rapport_score=scores_dict.get("rapport", {}).get("score", 5),
                discovery_score=scores_dict.get("discovery", {}).get("score", 5),
                dental_sop_score=scores_dict.get("sop_adherence", {}).get("score", 5),
                clinic_protocol_score=scores_dict.get("clinic_protocol_adherence", {}).get("score", 5),
                communication_score=scores_dict.get("communication", {}).get("score", 5),
                objection_handling_score=scores_dict.get("objection_handling", {}).get("score", 5),
                recommendation_quality_score=scores_dict.get("recommendation_quality", {}).get("score", 5),
                compliance_score=scores_dict.get("compliance", {}).get("score", 5),
                closing_score=scores_dict.get("closing", {}).get("score", 5),

                call_summary=scores_dict.get("scenario_practiced"),
                sop_audit_table=json.dumps(scores_dict.get("sop_audit_table", [])),
                clinic_audit_table=json.dumps(scores_dict.get("clinic_audit_table", [])),
                voice_rating_audit=json.dumps(scores_dict.get("voice_rating")) if scores_dict.get("voice_rating") else None,
                strengths=json.dumps(scores_dict.get("positives", [])),
                improvement_opportunities=json.dumps(scores_dict.get("improvement_areas", [])),
                missed_opportunities=json.dumps(scores_dict.get("missed_opportunities", [])),
                coaching_recommendations=json.dumps(scores_dict.get("coaching_recommendations", [])),
                compliance_review_security=json.dumps(scores_dict.get("compliance_review_security", {})),
                assessment_reasoning_justification=scores_dict.get("readiness_reasoning"),

                qa_model_name=tokens.get("model_name"),
                total_prompt_tokens=tokens.get("prompt_tokens", 0),
                total_cached_tokens=tokens.get("cached_tokens", 0),
                total_candidates_tokens=tokens.get("candidates_tokens", 0),
                total_thoughts_tokens=tokens.get("thoughts_tokens", 0),
                total_tokens=tokens.get("total_tokens", 0),
                estimated_cost_usd=tokens.get("total_cost_usd", 0.0),
                qa_stage_breakdown=json.dumps(tokens.get("stages", {})) if tokens.get("stages") is not None else None,
                created_at=now_iso,
                updated_at=now_iso,
            )

            # On conflict with same id, update record
            stmt = stmt.on_conflict_do_update(
                index_elements=["id"],
                set_={
                    "overall_score": stmt.excluded.overall_score,
                    "clamping_applied": stmt.excluded.clamping_applied,
                    "readiness_assessment": stmt.excluded.readiness_assessment,
                    "rapport_score": stmt.excluded.rapport_score,
                    "discovery_score": stmt.excluded.discovery_score,
                    "dental_sop_score": stmt.excluded.dental_sop_score,
                    "clinic_protocol_score": stmt.excluded.clinic_protocol_score,
                    "communication_score": stmt.excluded.communication_score,
                    "objection_handling_score": stmt.excluded.objection_handling_score,
                    "recommendation_quality_score": stmt.excluded.recommendation_quality_score,
                    "compliance_score": stmt.excluded.compliance_score,
                    "closing_score": stmt.excluded.closing_score,
                    "call_summary": stmt.excluded.call_summary,
                    "sop_audit_table": stmt.excluded.sop_audit_table,
                    "clinic_audit_table": stmt.excluded.clinic_audit_table,
                    "voice_rating_audit": stmt.excluded.voice_rating_audit,
                    "strengths": stmt.excluded.strengths,
                    "improvement_opportunities": stmt.excluded.improvement_opportunities,
                    "missed_opportunities": stmt.excluded.missed_opportunities,
                    "coaching_recommendations": stmt.excluded.coaching_recommendations,
                    "compliance_review_security": stmt.excluded.compliance_review_security,
                    "assessment_reasoning_justification": stmt.excluded.assessment_reasoning_justification,
                    "qa_model_name": stmt.excluded.qa_model_name,
                    "total_prompt_tokens": stmt.excluded.total_prompt_tokens,
                    "total_cached_tokens": stmt.excluded.total_cached_tokens,
                    "total_candidates_tokens": stmt.excluded.total_candidates_tokens,
                    "total_thoughts_tokens": stmt.excluded.total_thoughts_tokens,
                    "total_tokens": stmt.excluded.total_tokens,
                    "estimated_cost_usd": stmt.excluded.estimated_cost_usd,
                    "qa_stage_breakdown": stmt.excluded.qa_stage_breakdown,
                    "updated_at": stmt.excluded.updated_at,
                }
            )

            if hasattr(session, "begin_nested"):
                async with session.begin_nested():
                    await session.execute(stmt)
            else:
                await session.execute(stmt)
            logger.info(f"Persisted structured dental evaluation for job {job_id} into dental_evaluations table.")

        except Exception as e:
            logger.exception(f"Failed to persist structured dental evaluation for job {job_id}: {e}")

    async def upsert_live_token_metrics(
        self,
        session: AsyncSession,
        job_id: str,
        token_metrics: Optional[Dict[str, Any]],
        model_selection: Optional[Dict[str, Any]] = None,
        call_type: str = "live-call",
        clinic_id: Optional[str] = None,
        as_of_iso: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Computes and upserts SOS Live Copilot token metrics & costs into `dental_call_token_metrics`."""
        computed = compute_live_copilot_usage(
            token_metrics=token_metrics,
            model_selection=model_selection,
            as_of_iso=as_of_iso,
        )
        hints = computed["hints"]
        comp = computed["compliance"]
        stt = computed["stt"]
        now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")

        existing_res = await session.execute(
            select(DentalCallTokenMetrics).where(DentalCallTokenMetrics.job_id == job_id)
        )
        existing = existing_res.scalar_one_or_none()
        sim_tok = int(getattr(existing, "sim_agent_total_tokens", 0) or 0) if existing else 0
        sim_cost = float(getattr(existing, "sim_agent_cost_usd", 0.0) or 0.0) if existing else 0.0
        qa_tok = int(getattr(existing, "qa_total_tokens", 0) or 0) if existing else 0
        qa_cost = float(getattr(existing, "qa_cost_usd", 0.0) or 0.0) if existing else 0.0

        live_tok = int(computed["total_tokens"])
        live_cost = float(computed["total_cost_usd"])
        decision_alerts = computed.get("decision_alerts")
        raw_bundle = {
            "token_metrics": token_metrics or {},
            "model_selection": model_selection or {},
            "computed_by_model": hints.get("by_model", {}),
            "computed_stt": stt,
        }
        if decision_alerts is not None:
            raw_bundle["computed_decision_alerts"] = decision_alerts

        values = {
            "job_id": job_id,
            "call_type": call_type,
            "clinic_id": clinic_id,
            "live_primary_model": computed["primary_model"],
            "live_compliance_model": computed["compliance_model"],
            "live_stt_model": computed["stt_model"],
            "live_hints_requested": hints["requests"],
            "live_hints_emitted": hints["emitted"],
            "live_hints_failed": hints["failed"],
            "live_fallback_events_count": computed["fallback_events_count"],
            "live_hint_input_tokens": hints["input_tokens"],
            "live_hint_cached_tokens": hints["cached_tokens"],
            "live_hint_cache_write_tokens": hints["cache_write_tokens"],
            "live_hint_output_tokens": hints["output_tokens"],
            "live_hint_reasoning_tokens": hints["reasoning_tokens"],
            "live_hint_total_tokens": hints["total_tokens"],
            "live_hint_cost_usd": hints["cost_usd"],
            "live_compliance_audits": comp["audits_performed"],
            "live_compliance_input_tokens": comp["input_tokens"],
            "live_compliance_cached_tokens": comp["cached_tokens"],
            "live_compliance_output_tokens": comp["output_tokens"],
            "live_compliance_reasoning_tokens": comp["reasoning_tokens"],
            "live_compliance_total_tokens": comp["total_tokens"],
            "live_compliance_cost_usd": comp["cost_usd"],
            "live_stt_sessions": stt["sessions_opened"],
            "live_stt_audio_seconds": stt["audio_seconds_streamed"],
            "live_stt_input_tokens": stt["input_tokens"],
            "live_stt_output_tokens": stt["output_tokens"],
            "live_stt_thoughts_tokens": stt["thoughts_tokens"],
            "live_stt_total_tokens": stt["total_tokens"],
            "live_stt_cost_usd": stt["cost_usd"],
            "live_stt_fallback_applied": stt["fallback_applied"],
            "live_total_tokens": live_tok,
            "live_cost_usd": live_cost,
            "raw_live_token_metrics": json.dumps(raw_bundle),
            "total_tokens": live_tok + sim_tok + qa_tok,
            "total_cost_usd": round(live_cost + sim_cost + qa_cost, 6),
            "created_at": getattr(existing, "created_at", None) or now_iso if existing else now_iso,
            "updated_at": now_iso,
        }

        stmt = pg_insert(DentalCallTokenMetrics).values(**values)
        update_cols = {k: getattr(stmt.excluded, k) for k in values.keys() if k not in ("job_id", "created_at")}
        stmt = stmt.on_conflict_do_update(index_elements=["job_id"], set_=update_cols)
        await session.execute(stmt)
        return computed

    async def upsert_sim_token_metrics(
        self,
        session: AsyncSession,
        job_id: str,
        model_usage: Optional[List[Dict[str, Any]]],
        fallback_model: Optional[str] = "gemini-3.8-live",
        call_type: str = "simulation",
    ) -> Dict[str, Any]:
        """Aggregates and upserts AutoCoach STS simulator usage metrics into `dental_call_token_metrics`."""
        agg = aggregate_agent_usage(model_usage, fallback_model=fallback_model)
        now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")

        existing_res = await session.execute(
            select(DentalCallTokenMetrics).where(DentalCallTokenMetrics.job_id == job_id)
        )
        existing = existing_res.scalar_one_or_none()
        live_tok = int(getattr(existing, "live_total_tokens", 0) or 0) if existing else 0
        live_cost = float(getattr(existing, "live_cost_usd", 0.0) or 0.0) if existing else 0.0
        qa_tok = int(getattr(existing, "qa_total_tokens", 0) or 0) if existing else 0
        qa_cost = float(getattr(existing, "qa_cost_usd", 0.0) or 0.0) if existing else 0.0

        sim_tok = int(agg["total_tokens"])
        sim_cost = float(agg["cost_usd"])

        values = {
            "job_id": job_id,
            "call_type": call_type,
            "sim_agent_model_name": agg["model_name"] if model_usage else None,
            "sim_agent_input_tokens": agg["input_tokens"],
            "sim_agent_input_cached_tokens": agg["input_cached_tokens"],
            "sim_agent_input_text_tokens": agg["input_text_tokens"],
            "sim_agent_input_audio_tokens": agg["input_audio_tokens"],
            "sim_agent_output_tokens": agg["output_tokens"],
            "sim_agent_output_text_tokens": agg["output_text_tokens"],
            "sim_agent_output_audio_tokens": agg["output_audio_tokens"],
            "sim_agent_reasoning_tokens": agg["reasoning_tokens"],
            "sim_agent_total_tokens": sim_tok,
            "sim_agent_cost_usd": sim_cost,
            "raw_sim_model_usage": json.dumps(model_usage) if model_usage is not None else None,
            "total_tokens": live_tok + sim_tok + qa_tok,
            "total_cost_usd": round(live_cost + sim_cost + qa_cost, 6),
            "created_at": getattr(existing, "created_at", None) or now_iso if existing else now_iso,
            "updated_at": now_iso,
        }

        stmt = pg_insert(DentalCallTokenMetrics).values(**values)
        update_cols = {k: getattr(stmt.excluded, k) for k in values.keys() if k not in ("job_id", "created_at")}
        stmt = stmt.on_conflict_do_update(index_elements=["job_id"], set_=update_cols)
        await session.execute(stmt)
        return agg

    async def upsert_qa_token_metrics(
        self,
        session: AsyncSession,
        job_id: str,
        token_usage: Optional[Dict[str, Any]],
        call_type: Optional[str] = None,
    ) -> None:
        """Updates Dental QA evaluation token usage & combined totals in `dental_call_token_metrics`."""
        tokens = token_usage or {}
        now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")

        existing_res = await session.execute(
            select(DentalCallTokenMetrics).where(DentalCallTokenMetrics.job_id == job_id)
        )
        existing = existing_res.scalar_one_or_none()
        live_tok = int(getattr(existing, "live_total_tokens", 0) or 0) if existing else 0
        live_cost = float(getattr(existing, "live_cost_usd", 0.0) or 0.0) if existing else 0.0
        sim_tok = int(getattr(existing, "sim_agent_total_tokens", 0) or 0) if existing else 0
        sim_cost = float(getattr(existing, "sim_agent_cost_usd", 0.0) or 0.0) if existing else 0.0

        qa_prompt = int(tokens.get("prompt_tokens", 0) or 0)
        qa_cached = int(tokens.get("cached_tokens", 0) or 0)
        qa_cand = int(tokens.get("candidates_tokens", 0) or 0)
        qa_thoughts = int(tokens.get("thoughts_tokens", 0) or 0)
        qa_total = int(tokens.get("total_tokens", 0) or (qa_prompt + qa_cand + qa_thoughts))
        qa_cost = float(tokens.get("total_cost_usd", 0.0) or 0.0)
        stages = tokens.get("stages")

        values = {
            "job_id": job_id,
            "call_type": (getattr(existing, "call_type", None) if existing else None) or call_type,
            "qa_model_name": tokens.get("model_name"),
            "qa_prompt_tokens": qa_prompt,
            "qa_cached_tokens": qa_cached,
            "qa_candidates_tokens": qa_cand,
            "qa_thoughts_tokens": qa_thoughts,
            "qa_total_tokens": qa_total,
            "qa_cost_usd": round(qa_cost, 6),
            "raw_qa_stage_usage": json.dumps(stages) if stages is not None else None,
            "total_tokens": live_tok + sim_tok + qa_total,
            "total_cost_usd": round(live_cost + sim_cost + qa_cost, 6),
            "created_at": getattr(existing, "created_at", None) or now_iso if existing else now_iso,
            "updated_at": now_iso,
        }

        stmt = pg_insert(DentalCallTokenMetrics).values(**values)
        update_cols = {k: getattr(stmt.excluded, k) for k in values.keys() if k not in ("job_id", "created_at")}
        stmt = stmt.on_conflict_do_update(index_elements=["job_id"], set_=update_cols)
        await session.execute(stmt)

    async def reset_qa_metrics(self, session: AsyncSession, job_id: str) -> None:
        """Resets QA token usage & removes stale `dental_evaluations` on retry while preserving live/sim metrics."""
        now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        await session.execute(
            delete(DentalCallEvaluation).where(DentalCallEvaluation.job_id == job_id)
        )
        res = await session.execute(
            select(DentalCallTokenMetrics).where(DentalCallTokenMetrics.job_id == job_id)
        )
        row = res.scalar_one_or_none()
        if row:
            live_tok = int(row.live_total_tokens or 0)
            live_cost = float(row.live_cost_usd or 0.0)
            sim_tok = int(row.sim_agent_total_tokens or 0)
            sim_cost = float(row.sim_agent_cost_usd or 0.0)
            row.qa_model_name = None
            row.qa_prompt_tokens = 0
            row.qa_cached_tokens = 0
            row.qa_candidates_tokens = 0
            row.qa_thoughts_tokens = 0
            row.qa_total_tokens = 0
            row.qa_cost_usd = 0.0
            row.raw_qa_stage_usage = None
            row.total_tokens = live_tok + sim_tok
            row.total_cost_usd = round(live_cost + sim_cost, 6)
            row.updated_at = now_iso

    async def get_token_metrics_map(
        self, session: AsyncSession, job_ids: Optional[List[str]] = None
    ) -> Dict[str, Dict[str, Any]]:
        """Fetches `dental_call_token_metrics` rows as dicts keyed by `job_id`."""
        stmt = select(DentalCallTokenMetrics)
        if job_ids is not None:
            if not job_ids:
                return {}
            stmt = stmt.where(DentalCallTokenMetrics.job_id.in_(job_ids))
        res = await session.execute(stmt)
        rows = res.scalars().all()
        return {row.job_id: self._token_row_to_dict(row) for row in rows}

    async def get_token_metrics_by_job_id(
        self, session: AsyncSession, job_id: str
    ) -> Optional[Dict[str, Any]]:
        res = await session.execute(
            select(DentalCallTokenMetrics).where(DentalCallTokenMetrics.job_id == job_id)
        )
        row = res.scalar_one_or_none()
        return self._token_row_to_dict(row) if row else None

    @staticmethod
    def _token_row_to_dict(row: DentalCallTokenMetrics) -> Dict[str, Any]:
        return {
            "job_id": row.job_id,
            "call_type": row.call_type,
            "clinic_id": row.clinic_id,
            "live_primary_model": row.live_primary_model,
            "live_compliance_model": row.live_compliance_model,
            "live_stt_model": row.live_stt_model,
            "live_hints_requested": row.live_hints_requested or 0,
            "live_hints_emitted": row.live_hints_emitted or 0,
            "live_hints_failed": row.live_hints_failed or 0,
            "live_fallback_events_count": row.live_fallback_events_count or 0,
            "live_hint_input_tokens": row.live_hint_input_tokens or 0,
            "live_hint_cached_tokens": row.live_hint_cached_tokens or 0,
            "live_hint_cache_write_tokens": row.live_hint_cache_write_tokens or 0,
            "live_hint_output_tokens": row.live_hint_output_tokens or 0,
            "live_hint_reasoning_tokens": row.live_hint_reasoning_tokens or 0,
            "live_hint_total_tokens": row.live_hint_total_tokens or 0,
            "live_hint_cost_usd": float(row.live_hint_cost_usd or 0.0),
            "live_compliance_audits": row.live_compliance_audits or 0,
            "live_compliance_input_tokens": row.live_compliance_input_tokens or 0,
            "live_compliance_cached_tokens": row.live_compliance_cached_tokens or 0,
            "live_compliance_output_tokens": row.live_compliance_output_tokens or 0,
            "live_compliance_reasoning_tokens": row.live_compliance_reasoning_tokens or 0,
            "live_compliance_total_tokens": row.live_compliance_total_tokens or 0,
            "live_compliance_cost_usd": float(row.live_compliance_cost_usd or 0.0),
            "live_stt_sessions": row.live_stt_sessions or 0,
            "live_stt_audio_seconds": float(row.live_stt_audio_seconds or 0.0),
            "live_stt_input_tokens": row.live_stt_input_tokens or 0,
            "live_stt_output_tokens": row.live_stt_output_tokens or 0,
            "live_stt_thoughts_tokens": row.live_stt_thoughts_tokens or 0,
            "live_stt_total_tokens": row.live_stt_total_tokens or 0,
            "live_stt_cost_usd": float(row.live_stt_cost_usd or 0.0),
            "live_stt_fallback_applied": bool(row.live_stt_fallback_applied),
            "live_total_tokens": row.live_total_tokens or 0,
            "live_cost_usd": float(row.live_cost_usd or 0.0),
            "raw_live_token_metrics": row.raw_live_token_metrics,
            "sim_agent_model_name": row.sim_agent_model_name,
            "sim_agent_input_tokens": row.sim_agent_input_tokens or 0,
            "sim_agent_input_cached_tokens": row.sim_agent_input_cached_tokens or 0,
            "sim_agent_input_text_tokens": row.sim_agent_input_text_tokens or 0,
            "sim_agent_input_audio_tokens": row.sim_agent_input_audio_tokens or 0,
            "sim_agent_output_tokens": row.sim_agent_output_tokens or 0,
            "sim_agent_output_text_tokens": row.sim_agent_output_text_tokens or 0,
            "sim_agent_output_audio_tokens": row.sim_agent_output_audio_tokens or 0,
            "sim_agent_reasoning_tokens": row.sim_agent_reasoning_tokens or 0,
            "sim_agent_total_tokens": row.sim_agent_total_tokens or 0,
            "sim_agent_cost_usd": float(row.sim_agent_cost_usd or 0.0),
            "raw_sim_model_usage": row.raw_sim_model_usage,
            "qa_model_name": row.qa_model_name,
            "qa_prompt_tokens": row.qa_prompt_tokens or 0,
            "qa_cached_tokens": row.qa_cached_tokens or 0,
            "qa_candidates_tokens": row.qa_candidates_tokens or 0,
            "qa_thoughts_tokens": row.qa_thoughts_tokens or 0,
            "qa_total_tokens": row.qa_total_tokens or 0,
            "qa_cost_usd": float(row.qa_cost_usd or 0.0),
            "raw_qa_stage_usage": row.raw_qa_stage_usage,
            "total_tokens": row.total_tokens or 0,
            "total_cost_usd": float(row.total_cost_usd or 0.0),
            "created_at": row.created_at,
            "updated_at": row.updated_at,
        }


# Singleton instance accessor
_dental_qa_service: Optional[DentalQAService] = None

def get_dental_qa_service() -> DentalQAService:
    global _dental_qa_service
    if _dental_qa_service is None:
        _dental_qa_service = DentalQAService()
    return _dental_qa_service

