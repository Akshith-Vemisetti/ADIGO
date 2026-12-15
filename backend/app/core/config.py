"""Centralized environment-driven application settings."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
ROOT_DIR = BACKEND_DIR.parent

_DEV_DEFAULTS: dict[str, str] = {
    "MONGODB_URL": "mongodb://localhost:27017",
    "MONGODB_DATABASE": "adigo",
    "QDRANT_URL": "http://localhost:6333",
    "REDIS_URL": "redis://localhost:6379/0",
}

_DEV_JWT_SECRET = "dev-only-insecure-secret-change-in-production-32bytes"
_UNSAFE_SECRET_MARKERS = (
    "dev-only",
    "replace-with",
    "changeme",
    "secret-key",
    "your-secret",
    "example",
)


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and .env files."""

    model_config = SettingsConfigDict(
        env_file=(str(ROOT_DIR / ".env"), str(BACKEND_DIR / ".env")),
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    APP_NAME: str = Field(default="ADIGO", min_length=1)
    APP_ENV: Literal["development", "staging", "production", "test"] = "development"
    DEBUG: bool | None = None
    API_V1_PREFIX: str = "/api/v1"
    BACKEND_HOST: str = "0.0.0.0"
    BACKEND_PORT: int = Field(default=8000, ge=1, le=65535)

    FRONTEND_URL: str = "http://localhost:5173"
    CORS_ORIGINS: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    LOG_FORMAT: Literal["console", "json"] | None = None

    MONGODB_URL: str | None = None
    MONGODB_DATABASE: str | None = None
    QDRANT_URL: str | None = None
    QDRANT_API_KEY: SecretStr | None = None
    REDIS_URL: str | None = None

    HEALTH_CHECK_TIMEOUT_SECONDS: float = Field(default=3.0, gt=0.1, le=30.0)

    # Authentication & JWT (Phase 2)
    JWT_SECRET_KEY: SecretStr | None = None
    JWT_ALGORITHM: Literal["HS256", "HS384", "HS512"] = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(default=15, ge=1, le=1440)
    REFRESH_TOKEN_EXPIRE_DAYS: int = Field(default=7, ge=1, le=90)
    REFRESH_COOKIE_NAME: str = Field(default="adigo_refresh_token", min_length=1)
    COOKIE_SECURE: bool | None = None
    COOKIE_SAMESITE: Literal["lax", "strict", "none"] = "lax"
    COOKIE_DOMAIN: str | None = None

    # Storage, Embeddings & Ingestion (Phase 3)
    STORAGE_LOCAL_ROOT: str = "./uploads"
    MAX_UPLOAD_FILE_SIZE_MB: int = Field(default=25, ge=1, le=200)
    MAX_UPLOAD_FILES_PER_REQUEST: int = Field(default=10, ge=1, le=50)
    MAX_DOCX_UNCOMPRESSED_SIZE_MB: int = Field(default=100, ge=5, le=500)

    EMBEDDING_PROVIDER: Literal["fastembed"] = "fastembed"
    DENSE_EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    DENSE_EMBEDDING_DIMENSIONS: int = Field(default=384, ge=1)
    SPARSE_EMBEDDING_MODEL: str = "Qdrant/bm25"
    FASTEMBED_CACHE_PATH: str | None = None
    QDRANT_COLLECTION_NAME: str = "adigo_chunks"

    CHUNK_SIZE_TOKENS: int = Field(default=400, ge=50, le=512)
    CHUNK_OVERLAP_TOKENS: int = Field(default=60, ge=0, le=256)
    MIN_CHUNK_TOKENS: int = Field(default=20, ge=1, le=200)
    MODEL_MAX_TOKENS: int = Field(default=512, ge=64, le=8192)

    INGESTION_MAX_ATTEMPTS: int = Field(default=3, ge=1, le=10)
    INGESTION_JOB_TIMEOUT_SECONDS: int = Field(default=300, ge=30, le=3600)

    # Cloud LLM Providers, Basic Dense Retrieval & Chat History (Phase 4)
    DEFAULT_LLM_PROVIDER: Literal["groq", "gemini"] = "groq"
    GROQ_MODEL: str = "openai/gpt-oss-120b"
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"
    GROQ_API_KEY: SecretStr | None = None
    GEMINI_API_KEY: SecretStr | None = None
    LLM_TEMPERATURE: float = Field(default=0.1, ge=0.0, le=2.0)
    LLM_MAX_OUTPUT_TOKENS: int = Field(default=1200, ge=64, le=8192)
    LLM_TIMEOUT_SECONDS: float = Field(default=60.0, gt=1.0, le=300.0)

    RETRIEVAL_TOP_K: int = Field(default=8, ge=1, le=50)
    FINAL_CONTEXT_CHUNKS: int = Field(default=6, ge=1, le=20)
    MAX_CONTEXT_TOKENS: int = Field(default=4500, ge=256, le=32000)
    MIN_RETRIEVAL_SCORE: float = Field(default=0.25, ge=0.0, le=1.0)

    CORRECTIVE_RAG_ENABLED: bool = True
    MAX_CORRECTIVE_ATTEMPTS: int = Field(default=1, ge=0, le=1)
    EVIDENCE_GRADING_ENABLED: bool = True
    ANSWER_VERIFICATION_ENABLED: bool = True
    MAX_ANSWER_REVISIONS: int = Field(default=1, ge=0, le=1)
    MEMORY_SUMMARIZATION_ENABLED: bool = True
    MEMORY_SUMMARY_TRIGGER_TOKENS: int = Field(default=3000, ge=128, le=12000)
    MEMORY_RECENT_MESSAGES: int = Field(default=6, ge=1, le=20)
    MEMORY_SUMMARY_MAX_TOKENS: int = Field(default=700, ge=64, le=1200)
    LANGGRAPH_RECURSION_LIMIT: int = Field(default=20, ge=16, le=32)
    CHAT_HISTORY_MAX_MESSAGES: int = Field(default=8, ge=0, le=50)
    CHAT_HISTORY_MAX_TOKENS: int = Field(default=2000, ge=128, le=16000)

    # Adaptive Advanced Retrieval & Local Cross-Encoder Reranking (Phase 5)
    QUERY_PLANNING_ENABLED: bool = True
    MAX_SEARCH_QUERIES: int = Field(default=4, ge=1, le=10)
    MAX_SUB_QUESTIONS: int = Field(default=4, ge=1, le=10)
    QUERY_PLANNER_MAX_TOKENS: int = Field(default=800, ge=64, le=2000)

    DENSE_TOP_K: int = Field(default=20, ge=1, le=100)
    SPARSE_TOP_K: int = Field(default=20, ge=1, le=100)
    RRF_K: int = Field(default=60, ge=1, le=200)
    FUSION_TOP_K: int = Field(default=30, ge=1, le=100)

    RERANKER_ENABLED: bool = False
    RERANKER_PROVIDER: Literal["fastembed"] = "fastembed"
    RERANKER_MODEL: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    RERANKER_CANDIDATES: int = Field(default=15, ge=1, le=50)
    RERANKER_BATCH_SIZE: int = Field(default=8, ge=1, le=64)
    RERANKER_ALLOW_DEGRADED_FALLBACK: bool = True
    MIN_FINAL_RERANK_SCORE: float | None = None

    FINAL_MMR_ENABLED: bool = True
    FINAL_MMR_LAMBDA: float = Field(default=0.70, ge=0.0, le=1.0)

    # Adaptive Provider-Call Policy (Phase 7)
    LLM_CALL_POLICY: Literal["adaptive", "always"] = "adaptive"
    QUERY_PLANNER_POLICY: Literal["adaptive", "always", "disabled"] = "adaptive"
    EVIDENCE_GRADER_POLICY: Literal["adaptive", "always", "disabled"] = "adaptive"
    ANSWER_VERIFIER_POLICY: Literal["adaptive", "always", "disabled"] = "adaptive"

    # Redis Retrieval Cache (Phase 7)
    RETRIEVAL_CACHE_ENABLED: bool = True
    RETRIEVAL_CACHE_TTL_SECONDS: int = Field(default=300, ge=10, le=86400)
    RETRIEVAL_CACHE_VERSION: str = "phase7-v1"

    # Public Quota, Rate Limiting & Feature Flags (Phase 7)
    PUBLIC_REGISTRATION_ENABLED: bool = True
    DEMO_MODE_ENABLED: bool = False
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_FAIL_OPEN_NON_AUTH: bool = True
    RATE_LIMIT_AUTH_IP_PER_MINUTE: int = Field(default=20, ge=1, le=1000)
    RATE_LIMIT_API_IP_PER_MINUTE: int = Field(default=120, ge=1, le=10000)
    RATE_LIMIT_CHAT_USER_PER_MINUTE: int = Field(default=15, ge=1, le=500)
    RATE_LIMIT_CHAT_USER_PER_DAY: int = Field(default=200, ge=1, le=10000)
    RATE_LIMIT_UPLOAD_USER_PER_HOUR: int = Field(default=30, ge=1, le=1000)
    RATE_LIMIT_UPLOAD_BYTES_USER_PER_DAY: int = Field(
        default=100 * 1024 * 1024, ge=1024, le=10 * 1024 * 1024 * 1024
    )
    GROQ_DAILY_CALL_BUDGET: int = Field(default=5000, ge=0, le=1000000)
    GEMINI_DAILY_CALL_BUDGET: int = Field(default=1500, ge=0, le=1000000)
    DUPLICATE_SUBMIT_LOCK_SECONDS: int = Field(default=5, ge=1, le=60)

    # Provider Resilience (Phase 7)
    LLM_RETRY_MAX_ATTEMPTS: int = Field(default=2, ge=1, le=5)
    LLM_RETRY_BASE_DELAY_SECONDS: float = Field(default=0.4, ge=0.05, le=10.0)
    LLM_RETRY_MAX_DELAY_SECONDS: float = Field(default=4.0, ge=0.1, le=30.0)
    LLM_CIRCUIT_BREAKER_THRESHOLD: int = Field(default=5, ge=1, le=50)
    LLM_CIRCUIT_BREAKER_COOLDOWN_SECONDS: int = Field(default=30, ge=1, le=600)

    # Observability & Security Hardening (Phase 7)
    METRICS_ENABLED: bool = True
    METRICS_PATH: str = "/metrics"
    METRICS_BEARER_TOKEN: SecretStr | None = None
    TRUSTED_HOSTS: list[str] = Field(
        default_factory=lambda: ["localhost", "127.0.0.1", "testserver", "backend"]
    )
    PROXY_HEADERS_ENABLED: bool = False

    # Optional Opt-In RAG Quality Evaluation (Phase 7, disabled by default)
    RUN_LLM_QUALITY_EVAL: bool = False

    @field_validator("API_V1_PREFIX")
    @classmethod
    def validate_api_prefix(cls, value: str) -> str:
        """Ensure API prefix starts with '/' and has no trailing slash."""
        cleaned = value.strip()
        if not cleaned.startswith("/"):
            cleaned = f"/{cleaned}"
        return cleaned.rstrip("/") or "/api/v1"

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: Any) -> list[str]:
        """Parse CORS origins safely from a list, JSON array string, or CSV string."""
        if isinstance(value, list):
            origins = [str(item).strip().rstrip("/") for item in value if str(item).strip()]
        elif isinstance(value, str):
            raw = value.strip()
            if not raw:
                origins = []
            elif raw.startswith("["):
                try:
                    parsed = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError("CORS_ORIGINS JSON string is invalid.") from exc
                if not isinstance(parsed, list):
                    raise ValueError("CORS_ORIGINS JSON must be a list of origin strings.")
                origins = [str(item).strip().rstrip("/") for item in parsed if str(item).strip()]
            else:
                origins = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
        else:
            raise ValueError("CORS_ORIGINS must be a list of strings or JSON array.")

        if "*" in origins:
            raise ValueError("Wildcard '*' in CORS_ORIGINS is incompatible with credentials.")
        return origins

    @field_validator(
        "QDRANT_API_KEY",
        "JWT_SECRET_KEY",
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "METRICS_BEARER_TOKEN",
        mode="before",
    )
    @classmethod
    def normalize_optional_secret(cls, value: Any) -> Any:
        """Treat empty string secrets as None."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("TRUSTED_HOSTS", mode="before")
    @classmethod
    def parse_trusted_hosts(cls, value: Any) -> list[str]:
        """Parse trusted hosts safely from list, JSON array string, or CSV string."""
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return []
            if raw.startswith("["):
                parsed = json.loads(raw)
                if not isinstance(parsed, list):
                    raise ValueError("TRUSTED_HOSTS JSON must be a list of host strings.")
                return [str(item).strip() for item in parsed if str(item).strip()]
            return [item.strip() for item in raw.split(",") if item.strip()]
        raise ValueError("TRUSTED_HOSTS must be a list of strings, JSON array, or CSV.")

    @field_validator("COOKIE_DOMAIN", "FASTEMBED_CACHE_PATH", mode="before")
    @classmethod
    def normalize_optional_str(cls, value: Any) -> Any:
        """Treat empty string optional text fields as None."""
        if isinstance(value, str) and not value.strip():
            return None
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def apply_environment_defaults_and_validate(self) -> "Settings":
        """Apply safe development defaults and enforce required settings in non-dev envs."""
        if self.DEBUG is None:
            self.DEBUG = self.APP_ENV in {"development", "test"}

        if self.LOG_FORMAT is None:
            self.LOG_FORMAT = "console" if self.APP_ENV in {"development", "test"} else "json"

        if self.COOKIE_SECURE is None:
            self.COOKIE_SECURE = self.APP_ENV in {"staging", "production"}

        missing_fields: list[str] = []
        for field_name, dev_default in _DEV_DEFAULTS.items():
            current = getattr(self, field_name)
            if current is None or (isinstance(current, str) and not current.strip()):
                if self.APP_ENV in {"development", "test"}:
                    setattr(self, field_name, dev_default)
                else:
                    missing_fields.append(field_name)

        if self.JWT_SECRET_KEY is None:
            if self.APP_ENV in {"development", "test"}:
                self.JWT_SECRET_KEY = SecretStr(_DEV_JWT_SECRET)
            else:
                missing_fields.append("JWT_SECRET_KEY")

        if missing_fields:
            joined = ", ".join(missing_fields)
            raise ValueError(
                f"Missing required configuration for APP_ENV='{self.APP_ENV}': {joined}"
            )

        assert self.MONGODB_URL is not None
        assert self.QDRANT_URL is not None
        assert self.REDIS_URL is not None
        assert self.JWT_SECRET_KEY is not None

        if not self.MONGODB_URL.startswith(("mongodb://", "mongodb+srv://")):
            raise ValueError("MONGODB_URL must start with 'mongodb://' or 'mongodb+srv://'.")
        if not self.QDRANT_URL.startswith(("http://", "https://")):
            raise ValueError("QDRANT_URL must start with 'http://' or 'https://'.")
        if not self.REDIS_URL.startswith(("redis://", "rediss://")):
            raise ValueError("REDIS_URL must start with 'redis://' or 'rediss://'.")

        secret_value = self.JWT_SECRET_KEY.get_secret_value()
        if len(secret_value) < 32:
            raise ValueError("JWT_SECRET_KEY must be at least 32 characters long.")

        if self.APP_ENV in {"staging", "production"}:
            lowered_secret = secret_value.lower()
            if any(marker in lowered_secret for marker in _UNSAFE_SECRET_MARKERS):
                raise ValueError(
                    "JWT_SECRET_KEY uses an unsafe placeholder value for non-dev environments."
                )
            if self.APP_ENV == "production" and not self.COOKIE_SECURE:
                raise ValueError("COOKIE_SECURE must be true in production.")

        if self.COOKIE_SAMESITE == "none" and not self.COOKIE_SECURE:
            raise ValueError("COOKIE_SAMESITE='none' requires COOKIE_SECURE=true.")

        if self.CHUNK_OVERLAP_TOKENS >= self.CHUNK_SIZE_TOKENS:
            raise ValueError("CHUNK_OVERLAP_TOKENS must be smaller than CHUNK_SIZE_TOKENS.")
        if self.CHUNK_SIZE_TOKENS > self.MODEL_MAX_TOKENS:
            raise ValueError("CHUNK_SIZE_TOKENS cannot exceed MODEL_MAX_TOKENS.")
        if self.FINAL_CONTEXT_CHUNKS > self.RETRIEVAL_TOP_K:
            raise ValueError("FINAL_CONTEXT_CHUNKS cannot exceed RETRIEVAL_TOP_K.")
        if self.FINAL_CONTEXT_CHUNKS > self.RERANKER_CANDIDATES:
            raise ValueError("FINAL_CONTEXT_CHUNKS cannot exceed RERANKER_CANDIDATES.")
        if self.RERANKER_CANDIDATES > self.FUSION_TOP_K:
            raise ValueError("RERANKER_CANDIDATES cannot exceed FUSION_TOP_K.")

        return self

    @property
    def service_display_name(self) -> str:
        """Public service identifier returned in health responses."""
        return f"{self.APP_NAME} API"

    @property
    def is_development(self) -> bool:
        """Return True when running in local development mode."""
        return self.APP_ENV == "development"

    @property
    def refresh_cookie_path(self) -> str:
        """Scope refresh cookie exclusively to auth endpoints."""
        return f"{self.API_V1_PREFIX}/auth"

    @property
    def trusted_origins(self) -> set[str]:
        """Origins permitted for cookie-authenticated endpoints."""
        origins = {origin.rstrip("/") for origin in self.CORS_ORIGINS}
        if self.FRONTEND_URL.strip():
            origins.add(self.FRONTEND_URL.strip().rstrip("/"))
        return origins

    @property
    def max_upload_file_size_bytes(self) -> int:
        """Maximum allowed upload size per file in bytes."""
        return self.MAX_UPLOAD_FILE_SIZE_MB * 1024 * 1024

    @property
    def max_docx_uncompressed_bytes(self) -> int:
        """Maximum allowed decompressed DOCX archive payload size."""
        return self.MAX_DOCX_UNCOMPRESSED_SIZE_MB * 1024 * 1024

    @property
    def has_any_llm_provider(self) -> bool:
        """Return True when at least one approved cloud LLM provider key is set."""
        return self.is_provider_configured("groq") or self.is_provider_configured("gemini")

    def is_provider_configured(self, provider: str) -> bool:
        """Return True if the specified approved provider has a non-empty API key."""
        if provider == "groq":
            return self.GROQ_API_KEY is not None and bool(
                self.GROQ_API_KEY.get_secret_value().strip()
            )
        if provider == "gemini":
            return self.GEMINI_API_KEY is not None and bool(
                self.GEMINI_API_KEY.get_secret_value().strip()
            )
        return False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()
