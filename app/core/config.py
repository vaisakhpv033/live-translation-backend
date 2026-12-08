from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """
    Application configurations validated using Pydantic Settings.
    """
    PROJECT_NAME: str = "Translation Agent Backend"
    API_V1_STR: str = "/api/v1"
    PORT: int = 8000

    # LiveKit credentials (Translation Agent)
    LIVEKIT_URL: str = Field(description="The WebSocket/HTTP URL for LiveKit server")
    LIVEKIT_API_KEY: str = Field(description="LiveKit API Key")
    LIVEKIT_API_SECRET: str = Field(description="LiveKit API Secret")

    # STS Agent LiveKit credentials (separate LiveKit project)
    STS_LIVEKIT_URL: str = Field(description="LiveKit URL for the STS agent project")
    STS_LIVEKIT_API_KEY: str = Field(description="LiveKit API Key for STS project")
    STS_LIVEKIT_API_SECRET: str = Field(description="LiveKit API Secret for STS project")

    # PostgreSQL Database
    DATABASE_URL: str = Field(
        default="postgresql+asyncpg://backend_user:backend_pass@localhost:5432/translation_backend",
        description="Async PostgreSQL connection string"
    )

    # Gemini API (for report evaluation)
    GEMINI_API_KEY: str = Field(description="Gemini API key for chat transcript evaluation")
    GEMINI_EVALUATION_MODEL: str = Field(default="gemini-4-hydrogen", description="Gemini model for QA evaluation")
    GEMINI_EVALUATION_THINKING_LEVEL: str = Field(default="low", description="Thinking level for QA evaluation (low, medium, high, xhigh)")

    # Gemini TTS (voice coaching playback)
    GEMINI_TTS_MODEL: str = Field(default="gemini-3.8-flash-lite-tts", description="Gemini model used for text-to-speech")
    GEMINI_TTS_VOICE: str = Field(default="Fola", description="Prebuilt Gemini TTS voice name")

    # USV Doctor AutoCoach Post-Call Reporting Webhook
    AUTOCOACH_REPORT_WEBHOOK_URL: str = Field(
        default="https://translation.vaisakhpv.space/api/v1/usv-doctor/reports",
        description="Webhook URL injected into ira-voice-agent reporting config",
    )
    AUTOCOACH_REPORT_ALLOW_LOCAL: bool = Field(
        default=False,
        description="Allow localhost/private IPs in agent reporting SSRF checks",
    )
    AUTOCOACH_REPORT_WEBHOOK_SECRET: str = Field(
        default="",
        description="Optional shared secret for authenticating post-call reporting webhooks",
    )

    # Twilio SIP Telephony
    TWILIO_PHONE_NUMBER: str = Field(default="", description="Twilio phone number in E.164 format (e.g. +16183427090)")
    TWILIO_SIP_DOMAIN: str = Field(default="", description="Twilio SIP Termination URI (e.g. xxx.pstn.twilio.com)")
    TWILIO_SIP_USERNAME: str = Field(default="", description="SIP trunk authentication username")
    TWILIO_SIP_PASSWORD: str = Field(default="", description="SIP trunk authentication password")

    # Open Dental Gateway Configuration
    OPENDENTAL_BASE_URL: str = Field(
        default="https://api.opendental.com/api/v1",
        description="Base URL for Open Dental API"
    )
    OPENDENTAL_DEVELOPER_KEY: str = Field(
        default="",
        description="Open Dental Developer Key"
    )
    OPENDENTAL_CUSTOMER_KEY: str = Field(
        default="",
        description="Open Dental Customer Key"
    )
    PATIENT_CACHE_MAXSIZE: int = Field(
        default=2000,
        description="Max items in patient LRU cache"
    )
    PATIENT_CACHE_TTL: int = Field(
        default=3600,
        description="Patient cache TTL in seconds (1 hour)"
    )

    # API Protection Key for Patients Endpoints
    PATIENT_API_KEY: str = Field(
        default="autocoach-dental-secret-key",
        description="API Key required in X-API-Key header to access patient endpoints"
    )

    # Demo Frontend Single User Auth
    DEMO_AUTH_USERNAME: str = Field(
        default="admin",
        description="Username for demo frontend login"
    )
    DEMO_AUTH_PASSWORD: str = Field(
        default="SpotOnAdmin2026!",
        description="Password for demo frontend login"
    )
    DEMO_JWT_SECRET: str = Field(
        default="sos-autocoach-jwt-secret-key-2026-demo",
        description="JWT secret key for demo frontend session"
    )
    DEMO_JWT_EXPIRE_HOURS: int = Field(
        default=24,
        description="JWT expiration hours"
    )

    # Pronunciation Assessment Engine
    ENABLE_PRONUNCIATION_ENGINE: bool = Field(
        default=True,
        description="Toggle to enable/disable the pronunciation engine module"
    )
    PRONUNCIATION_BACKEND: str = Field(
        default="local",
        description="Pronunciation engine mode: 'local' (in-process ML) or 'remote' (HTTP microservice)"
    )
    PRONUNCIATION_SERVICE_URL: str = Field(
        default="",
        description="URL of remote pronunciation service when PRONUNCIATION_BACKEND='remote'"
    )
    PRONUNCIATION_DEVICE: str = Field(
        default="cpu",
        description="Device for local ML inference: 'cpu' or 'cuda'"
    )
    PRONUNCIATION_MAX_THREADS: int = Field(
        default=2,
        description="Max CPU threads allocated to PyTorch for pronunciation inference"
    )

    # CORS Settings
    ALLOWED_ORIGINS: str = "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173"

    @property
    def cors_origins(self) -> list[str]:
        """
        Parses the comma-separated ALLOWED_ORIGINS string into a list of origins.
        """
        return [o.strip() for o in self.ALLOWED_ORIGINS.split(",") if o.strip()]

    # Resolve schema-validated URL for LiveKit REST APIs
    @property
    def livekit_api_url(self) -> str:
        """
        Converts the WebSocket schema (wss:// or ws://) to HTTP/HTTPS as needed
        by the LiveKitAPI REST/Twirp client.
        """
        url = self.LIVEKIT_URL
        if url.startswith("wss://"):
            return url.replace("wss://", "https://")
        elif url.startswith("ws://"):
            return url.replace("ws://", "http://")
        return url

    @property
    def sts_livekit_api_url(self) -> str:
        """
        Converts the STS LiveKit WebSocket schema to HTTP/HTTPS for REST API usage.
        """
        url = self.STS_LIVEKIT_URL
        if url.startswith("wss://"):
            return url.replace("wss://", "https://")
        elif url.startswith("ws://"):
            return url.replace("ws://", "http://")
        return url

    @property
    def opendental_headers(self) -> dict[str, str]:
        """
        Headers required for Open Dental API requests.
        """
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if self.OPENDENTAL_DEVELOPER_KEY and self.OPENDENTAL_CUSTOMER_KEY:
            headers["Authorization"] = f"ODFHIR {self.OPENDENTAL_DEVELOPER_KEY}/{self.OPENDENTAL_CUSTOMER_KEY}"
        return headers

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

@lru_cache
def get_settings() -> Settings:
    """
    Returns a cached instance of the Settings object.
    """
    return Settings()
