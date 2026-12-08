import inspect
import json
import logging
from abc import ABC, abstractmethod
from typing import List, Optional, Any, Dict
from app.schemas.report import (
    DentalLiveUsageSummary,
    DentalQAUsageSummary,
    DentalSimAgentUsageSummary,
    LiveDecisionAlertsBreakdown,
    ReportCreate,
    ReportDetail,
    ReportListResponse,
    ReportSummary,
)
from app.repositories.report_repository import IReportRepository
from app.services.evaluation_service import IEvaluationService

logger = logging.getLogger("translation-agent-backend.services.report_service")


def _pick_defined(*values: Any, default: Any = None) -> Any:
    """Returns the first value that is not None (preserving explicit 0/0.0)."""
    for v in values:
        if v is not None:
            return v
    return default


def _safe_nonneg_int(val: Any) -> int:
    if val is None or val == "":
        return 0
    try:
        return max(0, int(val))
    except (TypeError, ValueError):
        try:
            return max(0, int(float(val)))
        except (TypeError, ValueError):
            return 0


def _safe_nonneg_float(val: Any) -> float:
    if val is None or val == "":
        return 0.0
    try:
        return max(0.0, float(val))
    except (TypeError, ValueError):
        return 0.0


class IReportService(ABC):
    """
    Interface for report business operations (Interface Segregation).
    """
    @abstractmethod
    async def receive_report(self, payload: ReportCreate) -> dict:
        """Receives and stores a report, returns acknowledgement."""
        pass

    @abstractmethod
    async def list_reports(self) -> ReportListResponse:
        """Lists legacy (non-AutoCoach) reports with aggregate statistics."""
        pass

    @abstractmethod
    async def get_report(self, job_id: str) -> Optional[ReportDetail]:
        """Returns full legacy report detail by job_id."""
        pass

    @abstractmethod
    async def get_report_status(self, job_id: str) -> Optional[dict]:
        """Returns the evaluation status of a legacy report."""
        pass

    @abstractmethod
    async def retry_evaluation(self, job_id: str) -> dict:
        """Re-runs Gemini evaluation on a stored legacy report's chat history."""
        pass

    @abstractmethod
    async def list_autocoach_reports(self) -> ReportListResponse:
        """Lists only AutoCoach dental reports with aggregate statistics."""
        pass

    @abstractmethod
    async def get_autocoach_report(self, job_id: str) -> Optional[ReportDetail]:
        """Returns full AutoCoach dental report detail by job_id."""
        pass

    @abstractmethod
    async def get_autocoach_report_status(self, job_id: str) -> Optional[dict]:
        """Returns the evaluation status of an AutoCoach dental report."""
        pass

    @abstractmethod
    async def retry_autocoach_evaluation(self, job_id: str) -> dict:
        """Re-runs Gemini evaluation on a stored AutoCoach dental report's chat history."""
        pass

    @abstractmethod
    async def get_ongoing_reports(self) -> list[dict]:
        """Retrieves all reports with status = 'ongoing'."""
        pass

    async def record_live_token_metrics(
        self,
        job_id: str,
        token_metrics: Optional[dict],
        model_selection: Optional[dict] = None,
        call_type: str = "live-call",
        clinic_id: Optional[str] = None,
        as_of_iso: Optional[str] = None,
    ) -> None:
        """Persists SOS Live Copilot token metrics immediately upon report ingestion."""
        return None

    async def record_sim_token_metrics(
        self,
        job_id: str,
        model_usage: Optional[list],
        fallback_model: Optional[str] = "gemini-3.8-live",
        call_type: str = "simulation",
    ) -> None:
        """Persists AutoCoach STS simulator token metrics immediately upon report ingestion."""
        return None


class ReportService(IReportService):
    """
    Report business logic implementation (Dependency Inversion).
    Manages report storage, listing, and Gemini-based evaluation.
    """
    def __init__(
        self,
        repository: IReportRepository,
        evaluation_service: IEvaluationService,
    ):
        self.repository = repository
        self.evaluation_service = evaluation_service

    async def _call_repo(self, method_name: str, *args: Any, default: Any = None, **kwargs: Any) -> Any:
        fn = getattr(self.repository, method_name, None)
        if fn is None:
            return default
        res = fn(*args, **kwargs)
        if inspect.isawaitable(res):
            return await res
        return default

    async def receive_report(self, payload: ReportCreate) -> dict:
        logger.info(f"Receiving report for job: {payload.job_id}")

        chat_history_str = None
        if payload.chat_history:
            chat_history_str = json.dumps(payload.chat_history)

        report_data = {
            "job_id": payload.job_id,
            "room_id": payload.room_id,
            "room": payload.room,
            "started_at": payload.started_at,
            "ended_at": payload.ended_at,
            "duration_seconds": payload.duration_seconds,
            "summary": None,
            "overall_score": 0,
            "chat_history": chat_history_str,
            "status": "ongoing",
            "customer_name": payload.customer_name or "N/A",
            "agent_type": payload.agent_type or "STS Agent",
            "sales_rep": payload.sales_rep or "N/A",
            "scenario": payload.scenario or "sbi",
        }

        await self.repository.save(report_data)
        return {
            "status": "success",
            "message": f"Report for job {payload.job_id} received. Evaluation will run in background.",
        }

    async def record_live_token_metrics(
        self,
        job_id: str,
        token_metrics: Optional[dict],
        model_selection: Optional[dict] = None,
        call_type: str = "live-call",
        clinic_id: Optional[str] = None,
        as_of_iso: Optional[str] = None,
    ) -> None:
        await self._call_repo(
            "save_live_token_metrics",
            job_id=job_id,
            token_metrics=token_metrics,
            model_selection=model_selection,
            call_type=call_type,
            clinic_id=clinic_id,
            as_of_iso=as_of_iso,
        )

    async def record_sim_token_metrics(
        self,
        job_id: str,
        model_usage: Optional[list],
        fallback_model: Optional[str] = "gemini-3.8-live",
        call_type: str = "simulation",
    ) -> None:
        await self._call_repo(
            "save_sim_token_metrics",
            job_id=job_id,
            model_usage=model_usage,
            fallback_model=fallback_model,
            call_type=call_type,
        )

    async def evaluate_and_update(
        self,
        job_id: str,
        chat_history_str: Optional[str],
        scenario: Optional[str] = "sbi",
        extra_metadata: Optional[dict] = None,
    ) -> None:
        """
        Background task: evaluate the chat history and update the report record.
        This method is designed to be called from FastAPI BackgroundTasks.
        """
        try:
            report_row = await self._call_repo("get_by_job_id", job_id, default=None)
            row_dict = report_row if isinstance(report_row, dict) else {}

            patient_name = row_dict.get("customer_name")
            trainee_name = row_dict.get("sales_rep")
            duration_seconds = row_dict.get("duration_seconds")
            ended_at = row_dict.get("ended_at")

            effective_extra: Optional[dict] = dict(extra_metadata) if isinstance(extra_metadata, dict) else None
            if ended_at and (effective_extra is None or not effective_extra.get("ended_at")):
                effective_extra = dict(effective_extra or {})
                effective_extra["ended_at"] = ended_at

            eval_kwargs: Dict[str, Any] = {}
            if effective_extra is not None:
                eval_kwargs["extra_metadata"] = effective_extra
            if row_dict:
                eval_kwargs["job_id"] = job_id
                if patient_name:
                    eval_kwargs["patient_name"] = patient_name
                if trainee_name:
                    eval_kwargs["trainee_name"] = trainee_name
                if duration_seconds is not None:
                    eval_kwargs["call_duration_seconds"] = duration_seconds

            report_card, overall_score = await self.evaluation_service.evaluate_chat_history(
                chat_history_str,
                scenario=scenario,
                **eval_kwargs,
            )
            if report_card:
                summary_json = json.dumps(report_card)
                await self.repository.update_summary(job_id, summary_json, overall_score, "completed")

                is_dental_report = "sop_audit_table" in report_card or (
                    scenario and (scenario.startswith("dental") or "autocoach" in scenario.lower())
                )
                if is_dental_report:
                    try:
                        await self.repository.save_dental_evaluation(job_id, report_card)
                    except Exception as de_err:
                        logger.error(f"Error persisting to dental_evaluations for job {job_id}: {de_err}")
                    try:
                        call_type = (effective_extra or {}).get("call_type")
                        if not call_type:
                            agent_type = (row_dict.get("agent_type") or "").strip()
                            call_type = "live-call" if agent_type == "SOS Live Copilot" else "simulation"
                        await self._call_repo(
                            "save_qa_token_metrics",
                            job_id,
                            report_card.get("token_usage"),
                            call_type=call_type,
                        )
                    except Exception as tm_err:
                        logger.error(f"Error persisting QA token metrics for job {job_id}: {tm_err}")

                logger.info(f"Evaluation completed for job {job_id}: score={overall_score}")
            else:
                await self.repository.update_summary(job_id, None, 0, "failed")
                logger.warning(f"Evaluation failed for job {job_id}")
        except Exception as e:
            logger.exception(f"Error in background evaluation for job {job_id}: {e}")
            await self.repository.update_summary(job_id, None, 0, "failed")

    @staticmethod
    def _is_autocoach_row(r: dict) -> bool:
        """Determines whether a report row belongs to the AutoCoach dental workflow."""
        agent_type = (r.get("agent_type") or "").strip()
        scenario = (r.get("scenario") or "").strip()
        room = (r.get("room") or "").strip()
        return (
            agent_type in ("AutoCoach STS", "SOS Live Copilot")
            or scenario.startswith("dental_")
            or room.startswith("DENTAL-")
            or room.startswith("sos-call-")
        )

    @staticmethod
    def _parse_json_field(val: Any) -> Any:
        if isinstance(val, str):
            try:
                return json.loads(val)
            except Exception:
                return None
        return val

    def _build_list_response(
        self,
        rows: List[dict],
        token_map: Optional[Dict[str, dict]] = None,
        include_token_stats: bool = False,
    ) -> ReportListResponse:
        reports = []
        completed_reports = []
        token_lookup = token_map or {}

        readiness_counts = {
            "Production Ready": 0,
            "Ready With Supervision": 0,
            "Developing": 0,
            "Needs Significant Coaching": 0,
            "Not Ready": 0,
        }

        total_live_tokens = 0
        total_sim_tokens = 0
        total_qa_tokens = 0
        total_live_cost = 0.0
        total_sim_cost = 0.0
        total_qa_cost = 0.0

        for r in rows:
            readiness = self._extract_readiness(r.get("summary")) if r.get("status") == "completed" else "Developing"
            t_row = token_lookup.get(r["job_id"])

            live_tok = 0
            sim_tok = 0
            qa_tok = 0
            live_cost = 0.0
            sim_cost = 0.0
            qa_cost = 0.0

            if t_row:
                live_tok = int(t_row.get("live_total_tokens") or 0)
                sim_tok = int(t_row.get("sim_agent_total_tokens") or 0)
                qa_tok = int(t_row.get("qa_total_tokens") or 0)
                live_cost = float(t_row.get("live_cost_usd") or 0.0)
                sim_cost = float(t_row.get("sim_agent_cost_usd") or 0.0)
                qa_cost = float(t_row.get("qa_cost_usd") or 0.0)

            row_total_tokens = live_tok + sim_tok + qa_tok
            row_total_cost = round(live_cost + sim_cost + qa_cost, 6)

            total_live_tokens += live_tok
            total_sim_tokens += sim_tok
            total_qa_tokens += qa_tok
            total_live_cost += live_cost
            total_sim_cost += sim_cost
            total_qa_cost += qa_cost

            reports.append(
                ReportSummary(
                    job_id=r["job_id"],
                    room=r.get("room"),
                    started_at=r.get("started_at"),
                    ended_at=r.get("ended_at"),
                    duration_seconds=r.get("duration_seconds"),
                    overall_score=r.get("overall_score"),
                    status=r.get("status"),
                    customer_name=r.get("customer_name"),
                    agent_type=r.get("agent_type"),
                    scenario=r.get("scenario"),
                    readiness_assessment=readiness,
                    live_total_tokens=live_tok,
                    sim_agent_total_tokens=sim_tok,
                    qa_total_tokens=qa_tok,
                    total_tokens=row_total_tokens,
                    live_cost_usd=round(live_cost, 6),
                    sim_agent_cost_usd=round(sim_cost, 6),
                    qa_cost_usd=round(qa_cost, 6),
                    total_cost_usd=row_total_cost,
                )
            )

            if r.get("status") == "completed":
                completed_reports.append(r)
                readiness = self._extract_readiness(r.get("summary"))
                if readiness in readiness_counts:
                    readiness_counts[readiness] += 1

        total_calls = len(completed_reports)
        avg_score = 0
        if total_calls > 0:
            avg_score = int(sum(r.get("overall_score", 0) for r in completed_reports) / total_calls)

        stats: Dict[str, Any] = {
            "total_calls": total_calls,
            "avg_score": avg_score,
            "readiness": readiness_counts,
        }
        if include_token_stats:
            stats.update({
                "total_live_tokens": total_live_tokens,
                "total_sim_agent_tokens": total_sim_tokens,
                "total_qa_tokens": total_qa_tokens,
                "total_tokens": total_live_tokens + total_sim_tokens + total_qa_tokens,
                "total_live_cost_usd": round(total_live_cost, 6),
                "total_sim_agent_cost_usd": round(total_sim_cost, 6),
                "total_qa_cost_usd": round(total_qa_cost, 6),
                "total_cost_usd": round(total_live_cost + total_sim_cost + total_qa_cost, 6),
            })

        return ReportListResponse(
            reports=reports,
            stats=stats,
        )

    @staticmethod
    def _parse_chat_history(chat_history_raw: Any) -> list[dict]:
        """
        Parses raw chat history (JSON string, dict, or list) into a standardized list of
        chat messages for frontend display: [{"role": "user"|"assistant", "text": str, "interrupted": bool}].
        Supports:
        1. LiveKit ChatContext schema (type="message", role="user"|"assistant", content=[...])
        2. Live Call STT / Copilot schema (role="user"|"assistant" or speaker="...", text="...")
        3. Plain list of pre-formatted message dicts
        """
        if not chat_history_raw:
            return []

        data = chat_history_raw
        if isinstance(data, str):
            try:
                data = json.loads(data)
            except Exception:
                return []

        items = []
        if isinstance(data, dict):
            items = data.get("items", [])
        elif isinstance(data, list):
            items = data
        else:
            return []

        chat_history = []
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

            speaker_val = (item.get("speaker") or "").strip().lower()
            if speaker_val:
                if any(k in speaker_val for k in ["trainee", "front desk", "rep", "agent", "user"]):
                    normalized_role = "user"
                elif any(k in speaker_val for k in ["customer", "patient", "caller", "simulator"]):
                    normalized_role = "assistant"
                else:
                    normalized_role = "user" if role in ["user", "trainee", "human", "agent"] else "assistant"
            elif role:
                if role in ["user", "trainee", "human", "agent"]:
                    normalized_role = "user"
                elif role in ["assistant", "model", "bot", "customer", "patient"]:
                    normalized_role = "assistant"
                else:
                    normalized_role = role
            else:
                normalized_role = "user"

            chat_history.append({
                "role": normalized_role,
                "text": text,
                "interrupted": item.get("interrupted", False),
            })

        return chat_history

    def _build_usage_summaries(
        self,
        token_row: Optional[dict],
    ) -> tuple[
        Optional[DentalLiveUsageSummary],
        Optional[DentalSimAgentUsageSummary],
        Optional[DentalQAUsageSummary],
        float,
    ]:
        live_usage: Optional[DentalLiveUsageSummary] = None
        sim_usage: Optional[DentalSimAgentUsageSummary] = None
        qa_usage: Optional[DentalQAUsageSummary] = None
        total_cost = 0.0

        if token_row:
            has_live = (
                token_row.get("call_type") == "live-call"
                or bool(token_row.get("raw_live_token_metrics"))
                or int(token_row.get("live_total_tokens") or 0) > 0
                or float(token_row.get("live_cost_usd") or 0.0) > 0.0
            )
            if has_live:
                raw_live = self._parse_json_field(token_row.get("raw_live_token_metrics"))
                raw_live_dict = raw_live if isinstance(raw_live, dict) else {}
                raw_tm = raw_live_dict.get("token_metrics") if isinstance(raw_live_dict.get("token_metrics"), dict) else {}
                da_src = (
                    raw_live_dict.get("computed_decision_alerts")
                    or raw_live_dict.get("decision_alerts")
                    or raw_tm.get("decision_alerts")
                )
                decision_alerts_model: Optional[LiveDecisionAlertsBreakdown] = None
                if isinstance(da_src, dict) and da_src:
                    da_cost = round(
                        _safe_nonneg_float(
                            _pick_defined(
                                da_src.get("estimated_cost_usd"),
                                da_src.get("cost_usd"),
                                token_row.get("live_compliance_cost_usd"),
                                default=0.0,
                            )
                        ),
                        6,
                    )
                    da_in = _safe_nonneg_int(_pick_defined(da_src.get("input_tokens"), token_row.get("live_compliance_input_tokens"), default=0))
                    da_out = _safe_nonneg_int(_pick_defined(da_src.get("output_tokens"), token_row.get("live_compliance_output_tokens"), default=0))
                    da_tot = _safe_nonneg_int(_pick_defined(da_src.get("total_tokens"), token_row.get("live_compliance_total_tokens"), default=da_in + da_out))
                    da_modalities = (
                        {str(k): _safe_nonneg_int(v) for k, v in da_src.get("input_tokens_by_modality", {}).items()}
                        if isinstance(da_src.get("input_tokens_by_modality"), dict)
                        else {}
                    )
                    decision_alerts_model = LiveDecisionAlertsBreakdown(
                        model=_pick_defined(da_src.get("model"), token_row.get("live_compliance_model"), default="gemini-decision-1"),
                        requests_sent=_safe_nonneg_int(_pick_defined(da_src.get("requests_sent"), token_row.get("live_compliance_audits"), default=0)),
                        requests_succeeded=_safe_nonneg_int(_pick_defined(da_src.get("requests_succeeded"), token_row.get("live_compliance_audits"), default=0)),
                        requests_failed=_safe_nonneg_int(da_src.get("requests_failed")),
                        questions_evaluated=_safe_nonneg_int(da_src.get("questions_evaluated")),
                        input_tokens=da_in,
                        cached_tokens=_safe_nonneg_int(_pick_defined(da_src.get("cached_tokens"), token_row.get("live_compliance_cached_tokens"), default=0)),
                        input_tokens_by_modality=da_modalities,
                        output_tokens=da_out,
                        total_tokens=da_tot,
                        estimated_cost_usd=da_cost,
                        cost_usd=da_cost,
                        avg_lat=_safe_nonneg_int(da_src.get("avg_lat")),
                        peak_lat=_safe_nonneg_int(da_src.get("peak_lat")),
                        min_lat=_safe_nonneg_int(da_src.get("min_lat")),
                    )

                has_da = decision_alerts_model is not None
                live_usage = DentalLiveUsageSummary(
                    primary_model=token_row.get("live_primary_model"),
                    decision_alert_model=decision_alerts_model.model if has_da else None,
                    compliance_model=None if has_da else token_row.get("live_compliance_model"),
                    stt_model=token_row.get("live_stt_model"),
                    hints_requested=token_row.get("live_hints_requested", 0),
                    hints_emitted=token_row.get("live_hints_emitted", 0),
                    hints_failed=token_row.get("live_hints_failed", 0),
                    fallback_events_count=token_row.get("live_fallback_events_count", 0),
                    hint_input_tokens=token_row.get("live_hint_input_tokens", 0),
                    hint_cached_tokens=token_row.get("live_hint_cached_tokens", 0),
                    hint_cache_write_tokens=token_row.get("live_hint_cache_write_tokens", 0),
                    hint_output_tokens=token_row.get("live_hint_output_tokens", 0),
                    hint_reasoning_tokens=token_row.get("live_hint_reasoning_tokens", 0),
                    hint_total_tokens=token_row.get("live_hint_total_tokens", 0),
                    hint_cost_usd=round(float(token_row.get("live_hint_cost_usd") or 0.0), 6),
                    decision_alerts=decision_alerts_model,
                    decision_alert_requests_sent=decision_alerts_model.requests_sent if has_da else None,
                    decision_alert_requests_succeeded=decision_alerts_model.requests_succeeded if has_da else None,
                    decision_alert_requests_failed=decision_alerts_model.requests_failed if has_da else None,
                    decision_alert_questions_evaluated=decision_alerts_model.questions_evaluated if has_da else None,
                    decision_alert_input_tokens=decision_alerts_model.input_tokens if has_da else None,
                    decision_alert_output_tokens=decision_alerts_model.output_tokens if has_da else None,
                    decision_alert_total_tokens=decision_alerts_model.total_tokens if has_da else None,
                    decision_alert_cost_usd=decision_alerts_model.cost_usd if has_da else None,
                    decision_alert_avg_lat=decision_alerts_model.avg_lat if has_da else None,
                    compliance_audits=0 if has_da else token_row.get("live_compliance_audits", 0),
                    compliance_input_tokens=0 if has_da else token_row.get("live_compliance_input_tokens", 0),
                    compliance_cached_tokens=0 if has_da else token_row.get("live_compliance_cached_tokens", 0),
                    compliance_output_tokens=0 if has_da else token_row.get("live_compliance_output_tokens", 0),
                    compliance_reasoning_tokens=0 if has_da else token_row.get("live_compliance_reasoning_tokens", 0),
                    compliance_total_tokens=0 if has_da else token_row.get("live_compliance_total_tokens", 0),
                    compliance_cost_usd=0.0 if has_da else round(float(token_row.get("live_compliance_cost_usd") or 0.0), 6),
                    stt_sessions=token_row.get("live_stt_sessions", 0),
                    stt_audio_seconds=round(float(token_row.get("live_stt_audio_seconds") or 0.0), 2),
                    stt_input_tokens=token_row.get("live_stt_input_tokens", 0),
                    stt_output_tokens=token_row.get("live_stt_output_tokens", 0),
                    stt_thoughts_tokens=token_row.get("live_stt_thoughts_tokens", 0),
                    stt_total_tokens=token_row.get("live_stt_total_tokens", 0),
                    stt_cost_usd=round(float(token_row.get("live_stt_cost_usd") or 0.0), 6),
                    stt_fallback_applied=bool(token_row.get("live_stt_fallback_applied")),
                    total_tokens=token_row.get("live_total_tokens", 0),
                    cost_usd=round(float(token_row.get("live_cost_usd") or 0.0), 6),
                    raw=raw_live if isinstance(raw_live, dict) else None,
                )

            has_sim = (
                bool(token_row.get("raw_sim_model_usage"))
                or int(token_row.get("sim_agent_total_tokens") or 0) > 0
                or float(token_row.get("sim_agent_cost_usd") or 0.0) > 0.0
            )
            if has_sim:
                raw_sim = self._parse_json_field(token_row.get("raw_sim_model_usage"))
                sim_usage = DentalSimAgentUsageSummary(
                    model_name=token_row.get("sim_agent_model_name"),
                    input_tokens=token_row.get("sim_agent_input_tokens", 0),
                    input_cached_tokens=token_row.get("sim_agent_input_cached_tokens", 0),
                    input_text_tokens=token_row.get("sim_agent_input_text_tokens", 0),
                    input_audio_tokens=token_row.get("sim_agent_input_audio_tokens", 0),
                    output_tokens=token_row.get("sim_agent_output_tokens", 0),
                    output_text_tokens=token_row.get("sim_agent_output_text_tokens", 0),
                    output_audio_tokens=token_row.get("sim_agent_output_audio_tokens", 0),
                    reasoning_tokens=token_row.get("sim_agent_reasoning_tokens", 0),
                    total_tokens=token_row.get("sim_agent_total_tokens", 0),
                    cost_usd=round(float(token_row.get("sim_agent_cost_usd") or 0.0), 6),
                    raw=raw_sim if isinstance(raw_sim, list) else None,
                )

            has_qa = (
                bool(token_row.get("qa_model_name"))
                or bool(token_row.get("raw_qa_stage_usage"))
                or int(token_row.get("qa_total_tokens") or 0) > 0
            )
            if has_qa:
                raw_stages = self._parse_json_field(token_row.get("raw_qa_stage_usage"))
                qa_usage = DentalQAUsageSummary(
                    model_name=token_row.get("qa_model_name"),
                    prompt_tokens=token_row.get("qa_prompt_tokens", 0),
                    cached_tokens=token_row.get("qa_cached_tokens", 0),
                    candidates_tokens=token_row.get("qa_candidates_tokens", 0),
                    thoughts_tokens=token_row.get("qa_thoughts_tokens", 0),
                    total_tokens=token_row.get("qa_total_tokens", 0),
                    cost_usd=round(float(token_row.get("qa_cost_usd") or 0.0), 6),
                    stages=raw_stages if isinstance(raw_stages, dict) else None,
                )

            total_cost = round(float(token_row.get("total_cost_usd") or 0.0), 6)

        return live_usage, sim_usage, qa_usage, total_cost

    def _row_to_report_detail(
        self,
        row: dict,
        token_row: Optional[dict] = None,
    ) -> ReportDetail:
        summary = row.get("summary")
        if summary and isinstance(summary, str):
            try:
                summary = json.loads(summary)
            except Exception:
                pass

        chat_history = self._parse_chat_history(row.get("chat_history"))
        live_usage, sim_usage, qa_usage, total_cost = self._build_usage_summaries(
            token_row=token_row,
        )

        return ReportDetail(
            job_id=row["job_id"],
            room_id=row.get("room_id"),
            room=row.get("room"),
            started_at=row.get("started_at"),
            ended_at=row.get("ended_at"),
            duration_seconds=row.get("duration_seconds"),
            summary=summary,
            overall_score=row.get("overall_score"),
            chat_history=chat_history,
            status=row.get("status"),
            customer_name=row.get("customer_name"),
            agent_type=row.get("agent_type"),
            sales_rep=row.get("sales_rep"),
            scenario=row.get("scenario"),
            created_at=row.get("created_at"),
            live_usage=live_usage,
            sim_agent_usage=sim_usage,
            qa_usage=qa_usage,
            total_cost_usd=total_cost,
        )

    async def list_reports(self) -> ReportListResponse:
        logger.info("Listing legacy reports (excluding AutoCoach)")
        rows = await self.repository.get_legacy_reports()
        return self._build_list_response(rows)

    async def list_autocoach_reports(self) -> ReportListResponse:
        logger.info("Listing AutoCoach dental reports")
        rows = await self.repository.get_autocoach_reports()
        job_ids = [r["job_id"] for r in rows]
        token_map = await self._call_repo("get_dental_token_metrics_map", job_ids, default={})
        if not isinstance(token_map, dict):
            token_map = {}
        return self._build_list_response(rows, token_map=token_map, include_token_stats=True)

    async def get_report(self, job_id: str) -> Optional[ReportDetail]:
        logger.info(f"Getting legacy report detail: {job_id}")
        row = await self.repository.get_by_job_id(job_id)
        if not row or self._is_autocoach_row(row):
            return None
        return self._row_to_report_detail(row)

    async def get_autocoach_report(self, job_id: str) -> Optional[ReportDetail]:
        logger.info(f"Getting AutoCoach dental report detail: {job_id}")
        row = await self.repository.get_by_job_id(job_id)
        if not row or not self._is_autocoach_row(row):
            return None
        token_row = await self._call_repo("get_dental_token_metrics", job_id, default=None)
        if not isinstance(token_row, dict):
            token_row = None
        return self._row_to_report_detail(row, token_row=token_row)

    async def get_report_status(self, job_id: str) -> Optional[dict]:
        row = await self.repository.get_by_job_id(job_id)
        if not row or self._is_autocoach_row(row):
            return None
        return {"status": row.get("status", "completed")}

    async def get_autocoach_report_status(self, job_id: str) -> Optional[dict]:
        row = await self.repository.get_by_job_id(job_id)
        if not row or not self._is_autocoach_row(row):
            return None
        return {"status": row.get("status", "completed")}

    async def retry_evaluation(self, job_id: str) -> dict:
        logger.info(f"Retrying legacy evaluation for job: {job_id}")
        row = await self.repository.get_by_job_id(job_id)
        if not row or self._is_autocoach_row(row):
            return {"status": "error", "message": "Report not found"}

        await self.repository.update_summary(job_id, None, 0, "ongoing")
        return {
            "status": "success",
            "message": f"Retry evaluation started for job {job_id}.",
            "chat_history": row.get("chat_history"),
            "scenario": row.get("scenario", "sbi"),
        }

    async def retry_autocoach_evaluation(self, job_id: str) -> dict:
        logger.info(f"Retrying AutoCoach evaluation for job: {job_id}")
        row = await self.repository.get_by_job_id(job_id)
        if not row or not self._is_autocoach_row(row):
            return {"status": "error", "message": "AutoCoach report not found"}

        await self.repository.update_summary(job_id, None, 0, "ongoing")
        await self._call_repo("reset_dental_qa_metrics", job_id)
        return {
            "status": "success",
            "message": f"Retry evaluation started for AutoCoach job {job_id}.",
            "chat_history": row.get("chat_history"),
            "scenario": row.get("scenario", "dental_scheduling"),
        }

    async def get_ongoing_reports(self) -> list[dict]:
        logger.info("Getting all ongoing reports from repository")
        return await self.repository.get_ongoing_reports()

    @staticmethod
    def _extract_readiness(summary_str: Optional[str]) -> str:
        """Extracts the readiness_assessment from a JSON summary string."""
        if not summary_str:
            return "Developing"
        try:
            if isinstance(summary_str, str):
                parsed = json.loads(summary_str)
            else:
                parsed = summary_str
            return parsed.get("readiness_assessment", "Developing")
        except Exception:
            return "Developing"
