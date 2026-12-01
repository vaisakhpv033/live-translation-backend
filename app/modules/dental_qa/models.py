"""
SQLAlchemy Models for Dental Call QA Evaluations and Token/Cost Accounting.
Stores granular 2-stage multi-call audit tables, 9 dimension scores,
clamping verdicts, and full live/simulation/QA token cost tracking metrics.
"""

from sqlalchemy import Column, String, Integer, Text, Boolean, Float
from app.core.database import Base


class DentalCallEvaluation(Base):
    """
    Dedicated relational model for AutoCoach Dental Simulation & Live Call QA Evaluations.
    Provides structured indexing for clinical compliance audits, SOP adherence,
    and trainee readiness metrics.
    """
    __tablename__ = "dental_evaluations"

    id = Column(String, primary_key=True, index=True)
    job_id = Column(String, index=True, nullable=False)
    overall_score = Column(Integer, nullable=False, default=0)
    clamping_applied = Column(Boolean, default=False)
    readiness_assessment = Column(String(50), nullable=True)

    # 9 Dimension Scores (1-10)
    rapport_score = Column(Integer, nullable=True)
    discovery_score = Column(Integer, nullable=True)
    dental_sop_score = Column(Integer, nullable=True)
    clinic_protocol_score = Column(Integer, nullable=True)
    communication_score = Column(Integer, nullable=True)
    objection_handling_score = Column(Integer, nullable=True)
    recommendation_quality_score = Column(Integer, nullable=True)
    compliance_score = Column(Integer, nullable=True)
    closing_score = Column(Integer, nullable=True)

    # Granular Audit Tables & Qualitative Records (Serialized JSON)
    call_summary = Column(Text, nullable=True)
    sop_audit_table = Column(Text, nullable=True)
    clinic_audit_table = Column(Text, nullable=True)
    voice_rating_audit = Column(Text, nullable=True)
    strengths = Column(Text, nullable=True)
    improvement_opportunities = Column(Text, nullable=True)
    missed_opportunities = Column(Text, nullable=True)
    coaching_recommendations = Column(Text, nullable=True)
    compliance_review_security = Column(Text, nullable=True)
    assessment_reasoning_justification = Column(Text, nullable=True)

    # Gemini QA Token Accounting & Cost Tracking
    qa_model_name = Column(String, nullable=True)
    total_prompt_tokens = Column(Integer, nullable=True, default=0)
    total_cached_tokens = Column(Integer, nullable=True, default=0)
    total_candidates_tokens = Column(Integer, nullable=True, default=0)
    total_thoughts_tokens = Column(Integer, nullable=True, default=0)
    total_tokens = Column(Integer, nullable=True, default=0)
    estimated_cost_usd = Column(Float, nullable=True, default=0.0)
    qa_stage_breakdown = Column(Text, nullable=True)

    created_at = Column(String, nullable=True)
    updated_at = Column(String, nullable=True)

    def __repr__(self) -> str:
        return (
            f"<DentalCallEvaluation(job_id={self.job_id}, "
            f"overall_score={self.overall_score}, "
            f"readiness={self.readiness_assessment}, "
            f"clamped={self.clamping_applied})>"
        )


class DentalCallTokenMetrics(Base):
    """
    Dedicated token usage and USD cost accounting table for Dental QA calls
    (both SOS Live Copilot calls and AutoCoach STS simulation calls).
    Keyed 1:1 by `job_id` so live/simulation call telemetry is persisted immediately
    on webhook receipt and preserved independently across background QA retries.
    """
    __tablename__ = "dental_call_token_metrics"

    job_id = Column(String, primary_key=True, index=True)
    call_type = Column(String, nullable=True, index=True)  # "live-call" | "simulation"
    clinic_id = Column(String, nullable=True)

    # Live Copilot — Hints & Fallbacks (SOS-Live_Agent)
    live_primary_model = Column(String, nullable=True)
    live_compliance_model = Column(String, nullable=True)
    live_stt_model = Column(String, nullable=True)
    live_hints_requested = Column(Integer, nullable=True, default=0)
    live_hints_emitted = Column(Integer, nullable=True, default=0)
    live_hints_failed = Column(Integer, nullable=True, default=0)
    live_fallback_events_count = Column(Integer, nullable=True, default=0)
    live_hint_input_tokens = Column(Integer, nullable=True, default=0)
    live_hint_cached_tokens = Column(Integer, nullable=True, default=0)
    live_hint_cache_write_tokens = Column(Integer, nullable=True, default=0)
    live_hint_output_tokens = Column(Integer, nullable=True, default=0)
    live_hint_reasoning_tokens = Column(Integer, nullable=True, default=0)
    live_hint_total_tokens = Column(Integer, nullable=True, default=0)
    live_hint_cost_usd = Column(Float, nullable=True, default=0.0)

    # Live Copilot — Compliance Auditor
    live_compliance_audits = Column(Integer, nullable=True, default=0)
    live_compliance_input_tokens = Column(Integer, nullable=True, default=0)
    live_compliance_cached_tokens = Column(Integer, nullable=True, default=0)
    live_compliance_output_tokens = Column(Integer, nullable=True, default=0)
    live_compliance_reasoning_tokens = Column(Integer, nullable=True, default=0)
    live_compliance_total_tokens = Column(Integer, nullable=True, default=0)
    live_compliance_cost_usd = Column(Float, nullable=True, default=0.0)

    # Live Copilot — Speech-to-Text (gemini-3.5-transcribe-live)
    live_stt_sessions = Column(Integer, nullable=True, default=0)
    live_stt_audio_seconds = Column(Float, nullable=True, default=0.0)
    live_stt_input_tokens = Column(Integer, nullable=True, default=0)
    live_stt_output_tokens = Column(Integer, nullable=True, default=0)
    live_stt_thoughts_tokens = Column(Integer, nullable=True, default=0)
    live_stt_total_tokens = Column(Integer, nullable=True, default=0)
    live_stt_cost_usd = Column(Float, nullable=True, default=0.0)
    live_stt_fallback_applied = Column(Boolean, nullable=True, default=False)

    # Live Copilot Rollups & Raw Payload
    live_total_tokens = Column(Integer, nullable=True, default=0)
    live_cost_usd = Column(Float, nullable=True, default=0.0)
    raw_live_token_metrics = Column(Text, nullable=True)

    # Simulation Agent — STS Voice Usage (AutoCoach gemini-3.8-live)
    sim_agent_model_name = Column(String, nullable=True)
    sim_agent_input_tokens = Column(Integer, nullable=True, default=0)
    sim_agent_input_cached_tokens = Column(Integer, nullable=True, default=0)
    sim_agent_input_text_tokens = Column(Integer, nullable=True, default=0)
    sim_agent_input_audio_tokens = Column(Integer, nullable=True, default=0)
    sim_agent_output_tokens = Column(Integer, nullable=True, default=0)
    sim_agent_output_text_tokens = Column(Integer, nullable=True, default=0)
    sim_agent_output_audio_tokens = Column(Integer, nullable=True, default=0)
    sim_agent_reasoning_tokens = Column(Integer, nullable=True, default=0)
    sim_agent_total_tokens = Column(Integer, nullable=True, default=0)
    sim_agent_cost_usd = Column(Float, nullable=True, default=0.0)
    raw_sim_model_usage = Column(Text, nullable=True)

    # Post-Call Dental QA Engine Evaluation Usage
    qa_model_name = Column(String, nullable=True)
    qa_prompt_tokens = Column(Integer, nullable=True, default=0)
    qa_cached_tokens = Column(Integer, nullable=True, default=0)
    qa_candidates_tokens = Column(Integer, nullable=True, default=0)
    qa_thoughts_tokens = Column(Integer, nullable=True, default=0)
    qa_total_tokens = Column(Integer, nullable=True, default=0)
    qa_cost_usd = Column(Float, nullable=True, default=0.0)
    raw_qa_stage_usage = Column(Text, nullable=True)

    # Combined Call Totals
    total_tokens = Column(Integer, nullable=True, default=0)
    total_cost_usd = Column(Float, nullable=True, default=0.0)

    created_at = Column(String, nullable=True)
    updated_at = Column(String, nullable=True)

    def __repr__(self) -> str:
        return (
            f"<DentalCallTokenMetrics(job_id={self.job_id}, call_type={self.call_type}, "
            f"total_tokens={self.total_tokens}, total_cost_usd={self.total_cost_usd})>"
        )
