import json
import logging
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, status, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.schemas.autocoach import (
    AutoCoachSessionCreate,
    AutoCoachSessionResponse,
    AutoCoachTokenRequest,
    AutoCoachReportPayload,
    LiveCallReportPayload,
)
from app.schemas.report import ReportCreate, ReportDetail, ReportListResponse
from app.schemas.room import RoomResponse
from app.schemas.token import TokenResponse
from app.services.autocoach_service import IAutoCoachService
from app.services.report_service import IReportService
from app.services.background_evaluation import (
    run_background_evaluation,
    extract_extra_metadata,
)
from app.api.dependencies import get_autocoach_service, get_report_service

logger = logging.getLogger("translation-agent-backend.api.v1.endpoints.autocoach")
router = APIRouter()


class VoiceCoachingTTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1200, description="Text to synthesize as speech")
    job_id: Optional[str] = Field(None, description="Optional report job id for tracing")
    code: Optional[str] = Field(None, description="Optional voice parameter code for tracing")


@router.post(
    "/voice-coaching/tts",
    summary="Synthesize Voice Coaching Speech (Streaming PCM)",
)
async def synthesize_voice_coaching_tts(payload: VoiceCoachingTTSRequest):
    """Streams natural speech audio for a personalized voice-coaching expected response."""
    try:
        from app.modules.dental_qa.core.gemini_tts import stream_speech_pcm

        audio_iter, meta = await stream_speech_pcm(payload.text)
        return StreamingResponse(
            audio_iter,
            media_type=meta.get("mime_type") or "audio/L16;rate=24000;channels=1",
            headers={
                "Cache-Control": "private, max-age=3600",
                "X-Voice-Coaching-Code": (payload.code or "")[:16],
                "X-Audio-Sample-Rate": str(meta.get("sample_rate", 24000)),
                "X-Audio-Bits-Per-Sample": str(meta.get("bits_per_sample", 16)),
                "X-Audio-Channels": str(meta.get("channels", 1)),
            },
        )
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
    except Exception as e:
        logger.exception(f"Voice coaching TTS failed (job_id={payload.job_id}, code={payload.code}): {e}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to synthesize voice coaching audio.",
        )


@router.post(
    "/start-session",
    response_model=AutoCoachSessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Start AutoCoach Dental Training Session with Agent Handshake",
)
async def start_session(
    payload: AutoCoachSessionCreate,
    service: IAutoCoachService = Depends(get_autocoach_service),
):
    """
    Initiates an AutoCoach dental training simulation.
    
    Workflow:
    1. Generates and creates a LiveKit room with dental training metadata.
    2. Dispatches the 'autocoach-customer-sts' agent worker to the room.
    3. Executes an asynchronous handshake, waiting until the agent worker is
       confirmed connected to the room.
    4. Only AFTER agent presence is verified, generates and returns the trainee JWT token.
    
    If the agent worker fails to join within the timeout, a 504 Gateway Timeout is returned,
    preventing the frontend trainee from entering an empty room.
    """
    try:
        return await service.create_and_dispatch_session(payload)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Unhandled error starting AutoCoach session: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to start AutoCoach session: {str(e)}",
        )


@router.get(
    "/rooms",
    response_model=List[RoomResponse],
    summary="List Active Dental Training Rooms",
)
async def list_rooms(
    service: IAutoCoachService = Depends(get_autocoach_service),
):
    """
    Lists all active AutoCoach simulation rooms and their current participant counts.
    """
    try:
        return await service.list_sessions()
    except Exception as e:
        logger.exception(f"Error listing AutoCoach rooms: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to list rooms: {str(e)}",
        )


@router.get(
    "/rooms/{room_name}",
    response_model=RoomResponse,
    summary="Get AutoCoach Room Details",
)
async def get_room(
    room_name: str,
    service: IAutoCoachService = Depends(get_autocoach_service),
):
    """
    Retrieves full details and active participant status for an AutoCoach room.
    """
    room = await service.get_session(room_name)
    if not room:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"AutoCoach room '{room_name}' not found",
        )
    return room


@router.delete(
    "/rooms/{room_name}",
    status_code=status.HTTP_200_OK,
    summary="Close AutoCoach Room",
)
async def delete_room(
    room_name: str,
    service: IAutoCoachService = Depends(get_autocoach_service),
):
    """
    Closes and tears down an AutoCoach simulation room.
    """
    success = await service.delete_session(room_name)
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to close room '{room_name}'",
        )
    return {"status": "success", "message": f"Room '{room_name}' closed successfully"}


@router.post(
    "/rooms/{room_name}/token",
    response_model=TokenResponse,
    summary="Generate Participant Token for AutoCoach Room",
)
async def generate_token(
    room_name: str,
    token_req: AutoCoachTokenRequest,
    service: IAutoCoachService = Depends(get_autocoach_service),
):
    """
    Generates a join token for an observer, supervisor, or reconnecting trainee.
    """
    try:
        return service.generate_token(room_name, token_req)
    except Exception as e:
        logger.exception(f"Error generating token for room '{room_name}': {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate token: {str(e)}",
        )


@router.post(
    "/reports",
    status_code=status.HTTP_201_CREATED,
    summary="Receive AutoCoach Session Report and Trigger Background Evaluation",
)
async def receive_autocoach_report(
    payload: AutoCoachReportPayload,
    background_tasks: BackgroundTasks,
    report_service: IReportService = Depends(get_report_service),
):
    """
    Receives call conclusion telemetry and chat transcript from the AutoCoach agent worker.
    Stores the session record in PostgreSQL and dispatches the background Gemini evaluation
    using the Dental Front Desk SOP rubric.
    """
    try:
        # Extract simulation details
        sim_data = payload.simulation or {}
        trainee_data = payload.trainee or {}

        scenario = (
            sim_data.get("scenario")
            or payload.scenario
            or "dental_scheduling"
        )
        patient_name = (
            sim_data.get("persona_name")
            or payload.customer_name
            or "Dental Patient"
        )
        sales_rep = (
            trainee_data.get("trainee_name")
            or trainee_data.get("trainee_id")
            or "Front Desk Trainee"
        )

        room_id = payload.room_id or payload.room_name or payload.job_id
        room_name = payload.room_name or payload.room_id or "AutoCoach-Dental"

        # Adapt chat history to dict structure if sent as a list or JSON string
        raw_chat = payload.chat_history
        if isinstance(raw_chat, str):
            try:
                raw_chat = json.loads(raw_chat)
            except Exception:
                pass
        if isinstance(raw_chat, list):
            chat_history_dict = {"items": raw_chat}
        elif isinstance(raw_chat, dict):
            chat_history_dict = dict(raw_chat)
        else:
            chat_history_dict = None

        extra_metadata = extract_extra_metadata(chat_history_dict, payload.extra_metadata)
        if extra_metadata and isinstance(chat_history_dict, dict) and not chat_history_dict.get("extra_metadata"):
            chat_history_dict["extra_metadata"] = extra_metadata

        duration_sec = (
            max(0, int(round(payload.duration_seconds)))
            if payload.duration_seconds is not None
            else None
        )

        adapted_report = ReportCreate(
            job_id=payload.job_id,
            room_id=room_id,
            room=room_name,
            started_at=payload.started_at,
            ended_at=payload.ended_at,
            duration_seconds=duration_sec,
            customer_name=patient_name,
            agent_type="AutoCoach STS",
            sales_rep=sales_rep,
            scenario=scenario,
            chat_history=chat_history_dict,
        )

        result = await report_service.receive_report(adapted_report)

        if payload.model_usage is not None:
            fallback_model = payload.model_name or sim_data.get("model_name") or "gemini-3.8-live"
            await report_service.record_sim_token_metrics(
                job_id=payload.job_id,
                model_usage=payload.model_usage,
                fallback_model=fallback_model,
                call_type="simulation",
            )

        # Trigger background evaluation with Dental Front Desk SOP Rubric
        chat_history_str = json.dumps(chat_history_dict) if chat_history_dict else None
        background_tasks.add_task(
            run_background_evaluation,
            payload.job_id,
            chat_history_str,
            scenario,
            extra_metadata=extra_metadata,
        )

        logger.info(
            f"AutoCoach report for job {payload.job_id} (scenario={scenario}) received. "
            "Background SOP evaluation scheduled."
        )
        return result

    except Exception as e:
        logger.exception(f"Failed to receive AutoCoach report for job {payload.job_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process AutoCoach report: {str(e)}",
        )


@router.post(
    "/live-reports",
    status_code=status.HTTP_201_CREATED,
    summary="Receive SOS Dental Live Copilot Consultation Report and Trigger Background Evaluation",
)
async def receive_live_call_report(
    payload: LiveCallReportPayload,
    background_tasks: BackgroundTasks,
    report_service: IReportService = Depends(get_report_service),
):
    """
    Receives call conclusion telemetry and un-truncated chat transcript from the SOS Live Copilot worker.
    Stores the live consultation record in PostgreSQL and dispatches the background Gemini 3-stage evaluation
    using the Citrus Smiles Dental SOP rubric and clinic rules.
    """
    try:
        trainee_data = payload.trainee or {}
        customer_data = payload.customer or {}

        scenario = payload.scenario or "dental_live_call"
        patient_name = (
            customer_data.get("patient_name")
            or customer_data.get("name")
            or payload.customer_name
            or "Dental Patient"
        )
        sales_rep = (
            trainee_data.get("trainee_name")
            or trainee_data.get("name")
            or "Front Desk Trainee"
        )

        room_id = payload.room_id or payload.room_name or payload.job_id
        room_name = payload.room_name or payload.room_id or "sos-call-dental"

        # Adapt chat history to dict structure if sent as a list or JSON string
        raw_chat = payload.chat_history
        if isinstance(raw_chat, str):
            try:
                raw_chat = json.loads(raw_chat)
            except Exception:
                pass
        if isinstance(raw_chat, list):
            chat_history_dict = {"items": raw_chat}
        elif isinstance(raw_chat, dict):
            chat_history_dict = dict(raw_chat)
        else:
            chat_history_dict = None

        # Build extra_metadata enriched with live-call telemetry
        extra_meta = dict(payload.extra_metadata or {})
        extra_meta["call_type"] = payload.call_type or "live-call"
        if payload.ended_at:
            extra_meta.setdefault("ended_at", payload.ended_at)
        if payload.token_metrics:
            extra_meta["token_metrics"] = payload.token_metrics
        if payload.alert_ledger:
            extra_meta["alert_ledger"] = payload.alert_ledger
        if payload.caller_context:
            extra_meta["caller_context"] = payload.caller_context
        if payload.talk_time:
            extra_meta["talk_time"] = payload.talk_time
        if payload.clinic_id:
            extra_meta["clinic_id"] = payload.clinic_id

        if chat_history_dict is not None:
            existing_extra = chat_history_dict.get("extra_metadata")
            if isinstance(existing_extra, dict):
                chat_history_dict["extra_metadata"] = {**existing_extra, **extra_meta}
            else:
                chat_history_dict["extra_metadata"] = extra_meta

        duration_sec = (
            max(0, int(round(payload.duration_seconds)))
            if payload.duration_seconds is not None
            else None
        )

        adapted_report = ReportCreate(
            job_id=payload.job_id,
            room_id=room_id,
            room=room_name,
            started_at=payload.started_at,
            ended_at=payload.ended_at,
            duration_seconds=duration_sec,
            customer_name=patient_name,
            agent_type=payload.agent_type or "SOS Live Copilot",
            sales_rep=sales_rep,
            scenario=scenario,
            chat_history=chat_history_dict,
        )

        result = await report_service.receive_report(adapted_report)

        if payload.token_metrics is not None or (payload.call_type or "live-call") == "live-call":
            await report_service.record_live_token_metrics(
                job_id=payload.job_id,
                token_metrics=payload.token_metrics,
                model_selection=extra_meta.get("model_selection"),
                call_type=payload.call_type or "live-call",
                clinic_id=payload.clinic_id,
                as_of_iso=payload.ended_at,
            )

        # Trigger background evaluation with 3-Stage Dental Front Desk SOP & Clinic Rubric
        chat_history_str = json.dumps(chat_history_dict) if chat_history_dict else None
        background_tasks.add_task(
            run_background_evaluation,
            payload.job_id,
            chat_history_str,
            scenario,
            extra_metadata=extra_meta,
        )

        logger.info(
            f"SOS Live Copilot report for job {payload.job_id} (room={room_name}) received. "
            "Background 3-stage evaluation scheduled."
        )
        return result

    except Exception as e:
        logger.exception(f"Failed to receive SOS Live Copilot report for job {payload.job_id}: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to process SOS Live Copilot report: {str(e)}",
        )


@router.get(
    "/reports",
    response_model=ReportListResponse,
    summary="List AutoCoach Dental Training Reports",
)
async def list_autocoach_reports(
    report_service: IReportService = Depends(get_report_service),
):
    """
    Lists all AutoCoach dental simulation reports with aggregate statistics.
    Only returns dental simulation reports (agent_type='AutoCoach STS' or dental_* scenarios).
    """
    try:
        return await report_service.list_autocoach_reports()
    except Exception as e:
        logger.exception(f"Error listing AutoCoach reports: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to list AutoCoach reports: {str(e)}",
        )


@router.get(
    "/reports/{job_id}",
    response_model=ReportDetail,
    summary="Get AutoCoach Dental Report Detail",
)
async def get_autocoach_report(
    job_id: str,
    report_service: IReportService = Depends(get_report_service),
):
    """
    Retrieves full evaluation details for an AutoCoach dental training session.
    """
    report = await report_service.get_autocoach_report(job_id)
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"AutoCoach report for job '{job_id}' not found",
        )
    return report


@router.get(
    "/reports/{job_id}/status",
    summary="Get AutoCoach Dental Report Evaluation Status",
)
async def get_autocoach_report_status(
    job_id: str,
    response: Response,
    report_service: IReportService = Depends(get_report_service),
):
    """
    Returns the evaluation status of an AutoCoach dental report (ongoing, completed, failed).
    """
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"

    result = await report_service.get_autocoach_report_status(job_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"AutoCoach report for job '{job_id}' not found",
        )
    return result


@router.post(
    "/reports/{job_id}/retry",
    summary="Retry AutoCoach Dental Report Evaluation",
)
async def retry_autocoach_report_evaluation(
    job_id: str,
    background_tasks: BackgroundTasks,
    report_service: IReportService = Depends(get_report_service),
):
    """
    Retries Gemini background evaluation for an AutoCoach report using the Dental Front Desk SOP rubric.
    """
    result = await report_service.retry_autocoach_evaluation(job_id)
    if result.get("status") == "error":
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=result.get("message", "AutoCoach report not found"),
        )

    # Schedule background re-evaluation with dental rubric
    scenario = result.get("scenario") or "dental_scheduling"
    chat_history_raw = result.get("chat_history")
    extra_metadata = extract_extra_metadata(chat_history_raw)
    background_tasks.add_task(
        run_background_evaluation,
        job_id,
        chat_history_raw,
        scenario,
        extra_metadata=extra_metadata,
    )

    return {"status": "success", "message": f"Retry evaluation started for AutoCoach job {job_id}."}
