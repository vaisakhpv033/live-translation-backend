from pydantic import BaseModel, Field
from typing import Optional, Any, Dict, List


class LiveDecisionAlertsBreakdown(BaseModel):
    """Normalized SOS Live Copilot Decision API (`gemini-decision-1`) usage breakdown."""

    model: Optional[str] = None
    requests_sent: int = 0
    requests_succeeded: int = 0
    requests_failed: int = 0
    questions_evaluated: int = 0
    input_tokens: int = 0
    cached_tokens: int = 0
    input_tokens_by_modality: Dict[str, int] = Field(default_factory=dict)
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    cost_usd: float = 0.0
    avg_lat: int = 0
    peak_lat: int = 0
    min_lat: int = 0


class DentalLiveUsageSummary(BaseModel):
    """Normalized SOS Live Copilot token usage and cost breakdown."""

    primary_model: Optional[str] = None
    decision_alert_model: Optional[str] = None
    compliance_model: Optional[str] = None
    stt_model: Optional[str] = None
    hints_requested: int = 0
    hints_emitted: int = 0
    hints_failed: int = 0
    fallback_events_count: int = 0
    hint_input_tokens: int = 0
    hint_cached_tokens: int = 0
    hint_cache_write_tokens: int = 0
    hint_output_tokens: int = 0
    hint_reasoning_tokens: int = 0
    hint_total_tokens: int = 0
    hint_cost_usd: float = 0.0
    decision_alerts: Optional[LiveDecisionAlertsBreakdown] = None
    decision_alert_requests_sent: Optional[int] = None
    decision_alert_requests_succeeded: Optional[int] = None
    decision_alert_requests_failed: Optional[int] = None
    decision_alert_questions_evaluated: Optional[int] = None
    decision_alert_input_tokens: Optional[int] = None
    decision_alert_output_tokens: Optional[int] = None
    decision_alert_total_tokens: Optional[int] = None
    decision_alert_cost_usd: Optional[float] = None
    decision_alert_avg_lat: Optional[int] = None
    compliance_audits: int = 0
    compliance_input_tokens: int = 0
    compliance_cached_tokens: int = 0
    compliance_output_tokens: int = 0
    compliance_reasoning_tokens: int = 0
    compliance_total_tokens: int = 0
    compliance_cost_usd: float = 0.0
    stt_sessions: int = 0
    stt_audio_seconds: float = 0.0
    stt_input_tokens: int = 0
    stt_output_tokens: int = 0
    stt_thoughts_tokens: int = 0
    stt_total_tokens: int = 0
    stt_cost_usd: float = 0.0
    stt_fallback_applied: bool = False
    total_tokens: int = 0
    cost_usd: float = 0.0
    raw: Optional[Dict[str, Any]] = None


class DentalSimAgentUsageSummary(BaseModel):
    """Normalized AutoCoach STS simulator token usage and cost summary."""

    model_name: Optional[str] = None
    input_tokens: int = 0
    input_cached_tokens: int = 0
    input_text_tokens: int = 0
    input_audio_tokens: int = 0
    output_tokens: int = 0
    output_text_tokens: int = 0
    output_audio_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    raw: Optional[List[Dict[str, Any]]] = None


class DentalQAUsageSummary(BaseModel):
    """Normalized Dental QA Engine post-call evaluation token usage and cost summary."""

    model_name: Optional[str] = None
    prompt_tokens: int = 0
    cached_tokens: int = 0
    candidates_tokens: int = 0
    thoughts_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    stages: Optional[Dict[str, Any]] = None


class ReportCreate(BaseModel):
    """
    Payload received from the STS agent on session end.
    Mirrors the report-server's ReportPayload schema.
    """
    job_id: str = Field(..., description="Unique job identifier from LiveKit")
    room_id: str = Field(..., description="LiveKit room SID")
    room: str = Field(..., description="Human-readable room name")
    started_at: Optional[str] = Field(None, description="ISO timestamp of call start")
    ended_at: str = Field(..., description="ISO timestamp of call end")
    duration_seconds: Optional[int] = Field(None, description="Optional explicit call duration in seconds")
    summary: Optional[Any] = Field(None, description="Optional pre-computed summary (dict or string)")
    chat_history: Optional[dict] = Field(None, description="LiveKit chat history object")
    customer_name: Optional[str] = Field(None, description="Customer name")
    agent_type: Optional[str] = Field(None, description="Agent type identifier")
    sales_rep: Optional[str] = Field(None, description="Sales representative name")
    scenario: Optional[str] = Field(None, description="Evaluation scenario (e.g. sbi, wtw, motor-claim, two-brothers)")


class ReportSummary(BaseModel):
    """
    Lightweight report item for listings.
    """
    job_id: str
    room: Optional[str] = None
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    duration_seconds: Optional[int] = None
    overall_score: Optional[int] = None
    status: Optional[str] = None
    customer_name: Optional[str] = None
    agent_type: Optional[str] = None
    scenario: Optional[str] = None
    readiness_assessment: Optional[str] = None
    live_total_tokens: int = 0
    sim_agent_total_tokens: int = 0
    qa_total_tokens: int = 0
    total_tokens: int = 0
    live_cost_usd: float = 0.0
    sim_agent_cost_usd: float = 0.0
    qa_cost_usd: float = 0.0
    total_cost_usd: float = 0.0


class ReportDetail(BaseModel):
    """
    Full report detail including chat history and evaluation summary.
    """
    job_id: str
    room_id: Optional[str] = None
    room: Optional[str] = None
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    duration_seconds: Optional[int] = None
    summary: Optional[Any] = None
    overall_score: Optional[int] = None
    chat_history: Optional[Any] = None
    status: Optional[str] = None
    customer_name: Optional[str] = None
    agent_type: Optional[str] = None
    sales_rep: Optional[str] = None
    scenario: Optional[str] = None
    created_at: Optional[str] = None
    live_usage: Optional[DentalLiveUsageSummary] = None
    sim_agent_usage: Optional[DentalSimAgentUsageSummary] = None
    qa_usage: Optional[DentalQAUsageSummary] = None
    total_cost_usd: float = 0.0


class ReportListResponse(BaseModel):
    """
    Response containing a list of reports with aggregate statistics.
    """
    reports: list[ReportSummary]
    stats: dict = Field(default_factory=dict, description="Aggregate statistics across reports")
