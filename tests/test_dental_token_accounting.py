"""Unit and integration tests for Dental QA & SOS Live Call token tracking, costing, and persistence."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.modules.dental_qa.core.orchestrator import evaluate_dental_call
from app.modules.dental_qa.core.stage1c_voice_rating_auditor import audit_voice_rating_parameters
from app.modules.dental_qa.schemas import (
    BehavioralEvaluationResponse,
    ClinicProtocolAuditResponse,
    ComplianceSecurityReview,
    DentalSOPAuditResponse,
    DimensionScore,
)
from app.modules.dental_qa.schemas.voice_rating import (
    Stage1CBlockERawResponse,
    Stage1CBlocksABCDRawResponse,
    VoiceRatingParameterItem,
    VoiceVerdict,
)
from app.modules.dental_qa.service import DentalQAService
from app.repositories.report_repository import IReportRepository
from app.services.report_service import ReportService
from app.services.token_pricing import (
    compute_live_copilot_usage,
    compute_qa_cost_usd,
    compute_qa_stages_usage,
)

client = TestClient(app)


# ──────────────────────────────────────────────────────────────
#  1. Provider-Accurate Pricing & 2027 Dynamic Cutover Tests
# ──────────────────────────────────────────────────────────────


def test_live_copilot_pricing_gemini_claude_compliance_stt():
    token_metrics = {
        "by_model": {
            "gemini-3.5-flash-lite": {
                "provider": "gemini",
                "hints_requested": 10,
                "hints_emitted": 10,
                "hints_failed": 0,
                "input_tokens": 100_000,   # includes 20,000 cached
                "cached_tokens": 20_000,
                "output_tokens": 2_000,    # includes reasoning
                "reasoning_tokens": 0,
                "total_tokens": 102_000,
            },
            "claude-haiku-5-5": {
                "provider": "claude",
                "hints_requested": 4,
                "hints_emitted": 4,
                "hints_failed": 0,
                "input_tokens": 1_000,                  # excludes cache_write & cache_read
                "cache_creation_input_tokens": 8_000,
                "cache_read_input_tokens": 20_000,
                "output_tokens": 1_000,                 # includes thinking_tokens
                "thinking_tokens": 200,
                "total_tokens": 30_000,
            },
            "gemini-4-hydrogen": {
                "provider": "gemini",
                "hints_requested": 1,
                "hints_emitted": 0,
                "hints_failed": 1,
                "input_tokens": 0,
                "cached_tokens": 0,
                "output_tokens": 0,
                "reasoning_tokens": 0,
                "total_tokens": 0,
            },
        },
        "compliance_auditor": {
            "audits_performed": 5,
            "input_tokens": 50_000,   # includes 10,000 cached
            "cached_tokens": 10_000,
            "output_tokens": 2_000,   # includes 500 reasoning
            "reasoning_tokens": 500,
            "total_tokens": 52_000,
        },
        "stt": {
            "model": "gemini-3.5-transcribe-live",
            "sessions_opened": 2,
            "usage_events_received": 18,
            "audio_seconds_streamed": 400.0,
            "input_tokens": 10_000,
            "output_tokens": 500,
            "thoughts_tokens": 100,
            "total_tokens": 10_600,
        },
        "fallback_events_count": 1,
    }
    model_selection = {
        "primary_model": "gemini-3.5-flash-lite",
        "compliance_model": None,  # must default to gemini-3.8-flash
    }

    res = compute_live_copilot_usage(
        token_metrics=token_metrics,
        model_selection=model_selection,
        as_of_iso="2026-12-01T10:00:00Z",
    )

    # gemini-3.5-flash-lite: 80K * 0.30/1M (=0.024) + 20K * 0.03/1M (=0.0006) + 2K * 2.50/1M (=0.005) = 0.0296
    # claude-haiku-5-5 (<=100K avg): 1K*0.10/1M (0.0001) + 8K*0.125/1M (0.001) + 20K*0.01/1M (0.0002) + 1K*0.50/1M (0.0005) = 0.0018
    # gemini-4-hydrogen failed request: 0.0
    assert res["hints"]["by_model"]["gemini-3.5-flash-lite"]["cost_usd"] == pytest.approx(0.0296, abs=1e-6)
    assert res["hints"]["by_model"]["claude-haiku-5-5"]["cost_usd"] == pytest.approx(0.0018, abs=1e-6)
    assert res["hints"]["by_model"]["gemini-4-hydrogen"]["cost_usd"] == 0.0
    assert res["hints"]["cost_usd"] == pytest.approx(0.0314, abs=1e-6)
    assert res["hints"]["requests"] == 15
    assert res["hints"]["emitted"] == 14
    assert res["hints"]["failed"] == 1
    assert res["hints"]["total_tokens"] == 132_000

    # compliance (gemini-3.8-flash pre-2027): 40K*0.75/1M (0.03) + 10K*0.075/1M (0.00075) + 2K*3.75/1M (0.0075) = 0.03825
    assert res["compliance_model"] == "gemini-3.8-flash"
    assert res["compliance"]["cost_usd"] == pytest.approx(0.03825, abs=1e-6)

    # stt: 10K*3.50/1M (0.035) + (500+100)*21.00/1M (0.0126) = 0.0476
    assert res["stt"]["fallback_applied"] is False
    assert res["stt"]["cost_usd"] == pytest.approx(0.0476, abs=1e-6)

    assert res["total_tokens"] == 132_000 + 52_000 + 10_600
    assert res["total_cost_usd"] == pytest.approx(0.0314 + 0.03825 + 0.0476, abs=1e-6)


def test_claude_aggregation_does_not_misclassify_multi_turn_under_100k_tier():
    # Sum across 10 turns is 200K (>100K total), but avg per request is 20K (<=100K standard tier)
    res = compute_live_copilot_usage(
        token_metrics={
            "by_model": {
                "claude-haiku-5-5": {
                    "provider": "claude",
                    "hints_requested": 10,
                    "hints_emitted": 10,
                    "hints_failed": 0,
                    "input_tokens": 100_000,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 100_000,
                    "output_tokens": 2_000,
                    "thinking_tokens": 0,
                    "total_tokens": 202_000,
                }
            }
        }
    )
    # Standard tier: 100K*0.10/1M (0.01) + 100K*0.01/1M (0.001) + 2K*0.50/1M (0.001) = 0.012
    assert res["hints"]["cost_usd"] == pytest.approx(0.012, abs=1e-6)


def test_stt_disconnect_fallback_calculation():
    res = compute_live_copilot_usage(
        token_metrics={
            "stt": {
                "model": "gemini-3.5-transcribe-live",
                "sessions_opened": 1,
                "usage_events_received": 0,
                "audio_seconds_streamed": 120.0,
                "input_tokens": 0,
                "output_tokens": 0,
                "thoughts_tokens": 0,
                "total_tokens": 0,
            }
        }
    )
    # 120s * 25 = 3,000 est tokens * $3.50/1M = $0.0105
    assert res["stt"]["fallback_applied"] is True
    assert res["stt"]["estimated_input_tokens"] == 3000
    assert res["stt"]["cost_usd"] == pytest.approx(0.0105, abs=1e-6)


def test_gemini_38_flash_dynamic_2027_rate_cutover():
    pre_2027 = compute_qa_cost_usd(
        model_name="gemini-3.8-flash",
        prompt_tokens=1_000_000,
        cached_tokens=200_000,
        candidates_tokens=100_000,
        thoughts_tokens=100_000,
        as_of_iso="2026-12-31T23:59:59Z",
    )
    # 800K * 0.75 + 200K * 0.075 + 200K * 3.75 = 0.6 + 0.015 + 0.75 = 1.365
    assert pre_2027 == pytest.approx(1.365, abs=1e-6)

    post_2027 = compute_qa_cost_usd(
        model_name="gemini-3.8-flash",
        prompt_tokens=1_000_000,
        cached_tokens=200_000,
        candidates_tokens=100_000,
        thoughts_tokens=100_000,
        as_of_iso="2027-01-01T00:00:00Z",
    )
    # 800K * 1.50 + 200K * 0.15 + 200K * 7.50 = 1.2 + 0.03 + 1.50 = 2.73
    assert post_2027 == pytest.approx(2.73, abs=1e-6)


def test_compute_qa_stages_usage_aggregation():
    res = compute_qa_stages_usage(
        stage_usages={
            "stage1a_sop": {"promptTokenCount": 1000, "cachedContentTokenCount": 400, "candidatesTokenCount": 200, "thoughtsTokenCount": 50},
            "stage1b_clinic": {"promptTokenCount": 1000, "cachedContentTokenCount": 0, "candidatesTokenCount": 150, "thoughtsTokenCount": 50},
            "stage1c_voice_abcd": {"promptTokenCount": 500, "cachedContentTokenCount": 100, "candidatesTokenCount": 100, "thoughtsTokenCount": 0},
            "stage1c_voice_e": {"promptTokenCount": 500, "cachedContentTokenCount": 100, "candidatesTokenCount": 100, "thoughtsTokenCount": 0},
            "stage2_behavioral": {"promptTokenCount": 2000, "cachedContentTokenCount": 400, "candidatesTokenCount": 300, "thoughtsTokenCount": 100},
        },
        default_model="gemini-4-hydrogen",
    )
    assert res["model_name"] == "gemini-4-hydrogen"
    assert res["prompt_tokens"] == 5000
    assert res["cached_tokens"] == 1000
    assert res["candidates_tokens"] == 850
    assert res["thoughts_tokens"] == 200
    assert res["total_tokens"] == 6050
    assert len(res["stages"]) == 5
    # 4000 uncached * 1.50/1M (0.006) + 1000 cached * 0.075/1M (0.000075) + 1050 out * 7.50/1M (0.007875) = 0.01395
    assert res["total_cost_usd"] == pytest.approx(0.01395, abs=1e-6)


# ──────────────────────────────────────────────────────────────
#  2. Stage 1C Cached Tokens & Orchestrator 6-Call Accounting
# ──────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_stage1c_preserves_cached_tokens_and_subcalls(monkeypatch):
    from app.modules.dental_qa.config import settings

    monkeypatch.setattr(settings, "STAGE1C_MODE", "legacy")

    item_a = VoiceRatingParameterItem(code="A1", parameter_question="Greeting", verdict=VoiceVerdict.FOLLOWED, reasoning="OK")
    item_e = VoiceRatingParameterItem(code="E1", parameter_question="Empathy", verdict=VoiceVerdict.FOLLOWED, reasoning="OK")
    raw_abcd = Stage1CBlocksABCDRawResponse(
        session_a_parameters=[item_a],
        session_b_parameters=[],
        session_c_parameters=[],
        session_d_parameters=[],
    )
    raw_e = Stage1CBlockERawResponse(session_e_parameters=[item_e])

    usage_abcd = {
        "promptTokenCount": 400,
        "cachedContentTokenCount": 150,
        "candidatesTokenCount": 80,
        "thoughtsTokenCount": 20,
        "totalTokenCount": 500,
    }
    usage_e = {
        "promptTokenCount": 600,
        "cachedContentTokenCount": 250,
        "candidatesTokenCount": 120,
        "thoughtsTokenCount": 30,
        "totalTokenCount": 750,
    }

    with patch(
        "app.modules.dental_qa.core.stage1c_voice_rating_auditor._execute_gemini_call",
        side_effect=[(raw_abcd, usage_abcd), (raw_e, usage_e)],
    ):
        _, combined = await audit_voice_rating_parameters("Front Desk Trainee: Hi\nPatient: Hello")

    assert combined["cachedContentTokenCount"] == 400
    assert combined["promptTokenCount"] == 1000
    assert combined["subcalls"]["stage1c_voice_abcd"]["cachedContentTokenCount"] == 150
    assert combined["subcalls"]["stage1c_voice_e"]["cachedContentTokenCount"] == 250


def test_gemini_decision_1_pricing_and_mixed_stage_aggregation():
    """Verifies gemini-decision-1 bills at $0.10/1M input and $0.00 output inside mixed-model QA stage breakdown."""
    decision_cost = compute_qa_cost_usd(
        model_name="gemini-decision-1",
        prompt_tokens=10_000,
        cached_tokens=0,
        candidates_tokens=0,
        thoughts_tokens=0,
    )
    assert decision_cost == pytest.approx(0.001, abs=1e-6)

    res = compute_qa_stages_usage(
        stage_usages={
            "stage1a_sop": {
                "model": "gemini-4-hydrogen",
                "promptTokenCount": 8000,
                "cachedContentTokenCount": 4000,
                "candidatesTokenCount": 500,
                "thoughtsTokenCount": 1000,
            },
            "stage1c_voice_decisions": {
                "model": "gemini-decision-1",
                "promptTokenCount": 3000,
                "cachedContentTokenCount": 0,
                "candidatesTokenCount": 0,
                "thoughtsTokenCount": 0,
            },
        },
        default_model="gemini-4-hydrogen",
    )
    assert res["stages"]["stage1c_voice_decisions"]["model_name"] == "gemini-decision-1"
    assert res["stages"]["stage1c_voice_decisions"]["cost_usd"] == pytest.approx(0.0003, abs=1e-6)
    # stage1a: 4000*1.50/1M (0.006) + 4000*0.075/1M (0.0003) + 1500*7.50/1M (0.01125) = 0.01755
    assert res["stages"]["stage1a_sop"]["cost_usd"] == pytest.approx(0.01755, abs=1e-6)
    assert res["total_cost_usd"] == pytest.approx(0.01785, abs=1e-6)


@pytest.mark.asyncio
async def test_orchestrator_aggregates_stage1c_cached_tokens_and_stage_breakdown():
    sop_res = DentalSOPAuditResponse(dental_sop_adherence_score=8, dental_sop_adherence_reason="OK", sop_audit_table=[])
    clinic_res = ClinicProtocolAuditResponse(clinic_protocol_adherence_score=9, clinic_protocol_adherence_reason="OK", clinic_audit_table=[])
    behav_res = BehavioralEvaluationResponse(
        rapport_professionalism=DimensionScore(score=8, reason="OK"),
        discovery_needs_analysis=DimensionScore(score=8, reason="OK"),
        communication_skills=DimensionScore(score=8, reason="OK"),
        objection_handling=DimensionScore(score=8, reason="OK"),
        recommendation_quality=DimensionScore(score=8, reason="OK"),
        compliance_ethical_conduct=DimensionScore(score=9, reason="OK"),
        closing_effectiveness=DimensionScore(score=8, reason="OK"),
        call_summary="Summary",
        strengths=[],
        improvement_opportunities=[],
        missed_opportunities=[],
        compliance_review_security=ComplianceSecurityReview(
            pci_dss_prepayment="OK", hipaa_privacy="OK", security_credentials="OK"
        ),
        coaching_recommendations=[],
        assessment_reasoning_justification="OK",
    )

    from app.modules.dental_qa.core.stage1c_voice_rating_auditor import _create_fallback_response
    voice_res, _ = _create_fallback_response(False, "ok")
    voice_usage = {
        "promptTokenCount": 1000,
        "cachedContentTokenCount": 400,
        "candidatesTokenCount": 200,
        "thoughtsTokenCount": 40,
        "subcalls": {
            "stage1c_voice_abcd": {"promptTokenCount": 400, "cachedContentTokenCount": 150, "candidatesTokenCount": 80, "thoughtsTokenCount": 10},
            "stage1c_voice_e": {"promptTokenCount": 600, "cachedContentTokenCount": 250, "candidatesTokenCount": 120, "thoughtsTokenCount": 30},
        },
    }
    u_other = {"promptTokenCount": 500, "cachedContentTokenCount": 100, "candidatesTokenCount": 100, "thoughtsTokenCount": 20}

    with (
        patch("app.modules.dental_qa.core.orchestrator.audit_dental_sops", new=AsyncMock(return_value=(sop_res, u_other))),
        patch("app.modules.dental_qa.core.orchestrator.audit_clinic_protocols", new=AsyncMock(return_value=(clinic_res, u_other))),
        patch("app.modules.dental_qa.core.orchestrator.audit_voice_rating_parameters", new=AsyncMock(return_value=(voice_res, voice_usage))),
        patch("app.modules.dental_qa.core.orchestrator.evaluate_behavioral_dimensions", new=AsyncMock(return_value=(behav_res, u_other))),
    ):
        card = await evaluate_dental_call(
            transcript="Front Desk Trainee: Hello\nPatient: Hi",
            model_name="gemini-4-hydrogen",
        )

    assert card.token_usage["prompt_tokens"] == 2500
    assert card.token_usage["cached_tokens"] == 700
    assert card.token_usage["candidates_tokens"] == 500
    assert card.token_usage["thoughts_tokens"] == 100
    assert set(card.token_usage["stages"].keys()) == {
        "stage1a_sop",
        "stage1b_clinic",
        "stage1c_voice_abcd",
        "stage1c_voice_e",
        "stage2_behavioral",
    }


# ──────────────────────────────────────────────────────────────
#  3. Ingestion, Detail Exposure & Retry Preservation Tests
# ──────────────────────────────────────────────────────────────


def test_live_reports_endpoint_merges_extra_metadata_and_persists_live_tokens_even_without_chat():
    from app.api.dependencies import get_report_service

    mock_report_service = MagicMock()
    mock_report_service.receive_report = AsyncMock(return_value={"status": "success", "message": "ok"})
    mock_report_service.record_live_token_metrics = AsyncMock(return_value=None)
    app.dependency_overrides[get_report_service] = lambda: mock_report_service

    try:
        # Case A: Pre-existing extra_metadata inside chat_history AND empty chat_history=None
        with patch("app.api.v1.endpoints.autocoach.run_background_evaluation", new=AsyncMock()) as mock_bg:
            resp = client.post(
                "/api/v1/autocoach/live-reports",
                json={
                    "job_id": "job_live_merge_1",
                    "room_name": "sos-call-1",
                    "ended_at": "2026-12-01T10:05:00Z",
                    "duration_seconds": 185.7,
                    "clinic_id": "citrus_smiles",
                    "chat_history": {
                        "items": [{"role": "user", "text": "Hello"}],
                        "extra_metadata": {"existing_flag": True},
                    },
                    "token_metrics": {
                        "by_model": {
                            "gemini-3.5-flash-lite": {
                                "provider": "gemini",
                                "hints_requested": 1,
                                "hints_emitted": 1,
                                "hints_failed": 0,
                                "input_tokens": 1000,
                                "cached_tokens": 0,
                                "output_tokens": 50,
                                "reasoning_tokens": 0,
                                "total_tokens": 1050,
                            }
                        }
                    },
                    "extra_metadata": {"model_selection": {"primary_model": "gemini-3.5-flash-lite"}},
                },
            )
            assert resp.status_code == 201
            report_arg = mock_report_service.receive_report.call_args.args[0]
            assert report_arg.duration_seconds == 186
            assert report_arg.chat_history["extra_metadata"]["existing_flag"] is True
            assert "token_metrics" in report_arg.chat_history["extra_metadata"]
            mock_report_service.record_live_token_metrics.assert_called_once()
            assert mock_bg.called

        mock_report_service.receive_report.reset_mock()
        mock_report_service.record_live_token_metrics.reset_mock()

        # Case B: chat_history=None still calls record_live_token_metrics
        with patch("app.api.v1.endpoints.autocoach.run_background_evaluation", new=AsyncMock()):
            resp2 = client.post(
                "/api/v1/autocoach/live-reports",
                json={
                    "job_id": "job_live_empty_chat",
                    "room_name": "sos-call-2",
                    "ended_at": "2026-12-01T10:10:00Z",
                    "chat_history": None,
                    "token_metrics": {"stt": {"audio_seconds_streamed": 60.0, "usage_events_received": 0}},
                },
            )
            assert resp2.status_code == 201
            mock_report_service.record_live_token_metrics.assert_called_once()
    finally:
        app.dependency_overrides.clear()


def test_autocoach_reports_endpoint_forwards_sim_model_usage():
    from app.api.dependencies import get_report_service

    mock_report_service = MagicMock()
    mock_report_service.receive_report = AsyncMock(return_value={"status": "success"})
    mock_report_service.record_sim_token_metrics = AsyncMock(return_value=None)
    app.dependency_overrides[get_report_service] = lambda: mock_report_service

    try:
        with patch("app.api.v1.endpoints.autocoach.run_background_evaluation", new=AsyncMock()):
            resp = client.post(
                "/api/v1/autocoach/reports",
                json={
                    "job_id": "job_sim_usage_1",
                    "room_name": "DENTAL-Scheduling-Test-123",
                    "ended_at": "2026-12-01T10:05:00Z",
                    "duration_seconds": 120.2,
                    "model_name": "gemini-3.8-live",
                    "model_usage": [
                        {
                            "model": "gemini-3.8-live",
                            "input_tokens": 1000,
                            "input_audio_tokens": 800,
                            "output_tokens": 300,
                            "output_audio_tokens": 200,
                        }
                    ],
                },
            )
            assert resp.status_code == 201
            report_arg = mock_report_service.receive_report.call_args.args[0]
            assert report_arg.duration_seconds == 120
            mock_report_service.record_sim_token_metrics.assert_called_once()
    finally:
        app.dependency_overrides.clear()


@pytest.mark.asyncio
async def test_report_service_exposes_token_usage_and_preserves_live_on_retry():
    stored_row = {
        "job_id": "job_live_101",
        "room_id": "RM_101",
        "room": "sos-call-101",
        "started_at": "2026-12-01T10:00:00Z",
        "ended_at": "2026-12-01T10:03:00Z",
        "duration_seconds": 180,
        "overall_score": 88,
        "status": "completed",
        "customer_name": "Jane Patient",
        "agent_type": "SOS Live Copilot",
        "sales_rep": "Alex Rep",
        "scenario": "dental_live_call",
        "summary": json.dumps({"readiness_assessment": "Ready With Supervision"}),
        "chat_history": None,
        "created_at": "2026-12-01T10:03:01Z",
    }
    token_row = {
        "job_id": "job_live_101",
        "call_type": "live-call",
        "live_primary_model": "gemini-3.5-flash-lite",
        "live_compliance_model": "gemini-3.8-flash",
        "live_stt_model": "gemini-3.5-transcribe-live",
        "live_hints_requested": 5,
        "live_hints_emitted": 5,
        "live_hints_failed": 0,
        "live_hint_total_tokens": 10_000,
        "live_hint_cost_usd": 0.005,
        "live_compliance_total_tokens": 2_000,
        "live_compliance_cost_usd": 0.002,
        "live_stt_total_tokens": 1_000,
        "live_stt_cost_usd": 0.004,
        "live_total_tokens": 13_000,
        "live_cost_usd": 0.011,
        "qa_model_name": "gemini-4-hydrogen",
        "qa_prompt_tokens": 3_000,
        "qa_cached_tokens": 500,
        "qa_candidates_tokens": 600,
        "qa_thoughts_tokens": 100,
        "qa_total_tokens": 3_700,
        "qa_cost_usd": 0.009,
        "raw_qa_stage_usage": json.dumps({"stage1a_sop": {"prompt_tokens": 1000}}),
        "total_tokens": 16_700,
        "total_cost_usd": 0.02,
    }

    mock_repo = MagicMock(spec=IReportRepository)
    mock_repo.get_autocoach_reports = AsyncMock(return_value=[stored_row])
    mock_repo.get_by_job_id = AsyncMock(return_value=stored_row)
    mock_repo.get_dental_token_metrics_map = AsyncMock(return_value={"job_live_101": token_row})
    mock_repo.get_dental_token_metrics = AsyncMock(return_value=token_row)
    mock_repo.update_summary = AsyncMock()
    mock_repo.reset_dental_qa_metrics = AsyncMock()

    service = ReportService(repository=mock_repo, evaluation_service=MagicMock())

    listed = await service.list_autocoach_reports()
    assert listed.reports[0].live_total_tokens == 13_000
    assert listed.reports[0].qa_total_tokens == 3_700
    assert listed.reports[0].total_cost_usd == pytest.approx(0.02, abs=1e-6)
    assert listed.stats["total_live_tokens"] == 13_000
    assert listed.stats["total_qa_tokens"] == 3_700
    assert listed.stats["total_cost_usd"] == pytest.approx(0.02, abs=1e-6)

    detail = await service.get_autocoach_report("job_live_101")
    assert detail is not None
    assert detail.live_usage is not None
    assert detail.live_usage.total_tokens == 13_000
    assert detail.live_usage.cost_usd == pytest.approx(0.011, abs=1e-6)
    assert detail.qa_usage is not None
    assert detail.qa_usage.model_name == "gemini-4-hydrogen"
    assert detail.qa_usage.cached_tokens == 500
    assert detail.total_cost_usd == pytest.approx(0.02, abs=1e-6)

    retry_res = await service.retry_autocoach_evaluation("job_live_101")
    assert retry_res["status"] == "success"
    mock_repo.reset_dental_qa_metrics.assert_called_once_with("job_live_101")


@pytest.mark.asyncio
async def test_dental_qa_service_reset_qa_metrics_preserves_live_tokens():
    service = DentalQAService()
    existing_metric_row = MagicMock()
    existing_metric_row.live_total_tokens = 12_000
    existing_metric_row.live_cost_usd = 0.015
    existing_metric_row.sim_agent_total_tokens = 0
    existing_metric_row.sim_agent_cost_usd = 0.0
    existing_metric_row.qa_model_name = "gemini-4-hydrogen"
    existing_metric_row.qa_total_tokens = 4_000
    existing_metric_row.qa_cost_usd = 0.01

    mock_select_result = MagicMock()
    mock_select_result.scalar_one_or_none.return_value = existing_metric_row

    mock_session = MagicMock()
    mock_session.execute = AsyncMock(side_effect=[MagicMock(), mock_select_result])

    await service.reset_qa_metrics(mock_session, "job_retry_keep_live")

    assert existing_metric_row.qa_model_name is None
    assert existing_metric_row.qa_total_tokens == 0
    assert existing_metric_row.qa_cost_usd == 0.0
    assert existing_metric_row.total_tokens == 12_000
    assert existing_metric_row.total_cost_usd == pytest.approx(0.015, abs=1e-6)


def test_model_aliases_resolve_cleanly():
    res = compute_live_copilot_usage(
        token_metrics={
            "by_model": {
                "anthropic/claude-haiku-5.5": {
                    "provider": "claude",
                    "hints_requested": 1,
                    "hints_emitted": 1,
                    "input_tokens": 1_000,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0,
                    "output_tokens": 100,
                }
            },
            "compliance_auditor": {
                "audits_performed": 1,
                "input_tokens": 1_000,
                "cached_tokens": 0,
                "output_tokens": 100,
            },
        },
        model_selection={"compliance_model": "models/gemini-38-flash"},
        as_of_iso="2026-12-01T10:00:00Z",
    )
    assert "claude-haiku-5-5" in res["hints"]["by_model"]
    assert res["compliance_model"] == "gemini-3.8-flash"
    assert res["hints"]["cost_usd"] == pytest.approx(0.00015, abs=1e-6)
    assert res["compliance"]["cost_usd"] == pytest.approx(0.001125, abs=1e-6)


@pytest.mark.asyncio
async def test_old_report_without_token_table_row_does_not_fallback_to_summary():
    old_row = {
        "job_id": "job_old_legacy_dental",
        "room": "DENTAL-Scheduling-Old-123",
        "started_at": "2026-11-01T10:00:00Z",
        "ended_at": "2026-11-01T10:05:00Z",
        "duration_seconds": 300,
        "overall_score": 82,
        "status": "completed",
        "customer_name": "Old Patient",
        "agent_type": "AutoCoach STS",
        "sales_rep": "Rep",
        "scenario": "dental_scheduling",
        "summary": json.dumps({
            "readiness_assessment": "Ready With Supervision",
            "token_usage": {
                "prompt_tokens": 14143,
                "cached_tokens": 0,
                "candidates_tokens": 2962,
                "thoughts_tokens": 17359,
                "total_tokens": 34464,
                "total_cost_usd": 0.0868,
            },
        }),
        "chat_history": None,
    }

    mock_repo = MagicMock(spec=IReportRepository)
    mock_repo.get_autocoach_reports = AsyncMock(return_value=[old_row])
    mock_repo.get_by_job_id = AsyncMock(return_value=old_row)
    mock_repo.get_dental_token_metrics_map = AsyncMock(return_value={})
    mock_repo.get_dental_token_metrics = AsyncMock(return_value=None)

    service = ReportService(repository=mock_repo, evaluation_service=MagicMock())

    listed = await service.list_autocoach_reports()
    assert listed.reports[0].qa_total_tokens == 0
    assert listed.reports[0].total_cost_usd == 0.0
    assert listed.stats["total_qa_tokens"] == 0
    assert listed.stats["total_cost_usd"] == 0.0

    detail = await service.get_autocoach_report("job_old_legacy_dental")
    assert detail is not None
    assert detail.live_usage is None
    assert detail.sim_agent_usage is None
    assert detail.qa_usage is None
    assert detail.total_cost_usd == 0.0
