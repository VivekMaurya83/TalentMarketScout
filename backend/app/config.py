"""Application configuration loaded securely from backend/.env."""

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Resolve backend/.env reliably regardless of the caller's working directory.
BACKEND_DIR = Path(__file__).resolve().parent.parent
ENV_FILE_PATH = BACKEND_DIR / ".env"


class Settings(BaseSettings):
    """Validated environment settings for Talent Market Scout.

    Secret fields use Pydantic's SecretStr so credentials are masked in
    logs, stack traces, and string representations.
    """

    # Gemini credentials & reliability configuration
    google_api_key: Optional[SecretStr] = None
    google_api_keys: Optional[SecretStr] = None
    google_key_project_groups: Optional[str] = None
    gemini_model: Optional[str] = None
    gemini_fallback_model: Optional[str] = None
    llm_enable_failover: bool = True
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    llm_retry_base_delay: float = Field(default=2.0, ge=0.0, le=60.0)
    llm_retry_max_delay: float = Field(default=15.0, ge=0.0, le=120.0)
    llm_request_timeout_seconds: float = Field(default=30.0, ge=5.0, le=120.0)
    llm_transient_cooldown_seconds: float = Field(default=30.0, ge=0.0, le=600.0)
    llm_daily_quota_cooldown_seconds: float = Field(default=3600.0, ge=60.0, le=86400.0)
    llm_run_max_calls: int = Field(default=30, ge=1, le=200)

    # Adzuna credentials & base URL
    adzuna_app_id: Optional[SecretStr] = None
    adzuna_app_key: Optional[SecretStr] = None
    adzuna_base_url: str = "https://api.adzuna.com/v1/api/jobs"
    max_clarification_rounds: int = Field(default=2, ge=1, le=5)

    # Phase 3 search & retrieval resource budgets
    search_initial_days: int = Field(default=30, ge=1, le=365)
    search_max_days: int = Field(default=60, ge=1, le=365)
    search_target_postings: int = Field(default=250, ge=1, le=5000)
    search_min_postings: int = Field(default=50, ge=1, le=5000)
    search_max_unique_postings: int = Field(default=400, ge=1, le=5000)
    # Verified Adzuna standard API maximum per page is 50.
    search_results_per_page: int = Field(default=50, ge=1, le=50)
    search_max_title_variants: int = Field(default=4, ge=1, le=10)
    search_max_broadening_attempts: int = Field(default=2, ge=0, le=5)
    search_max_http_attempts: int = Field(default=30, ge=1, le=200)
    search_max_tool_rounds: int = Field(default=3, ge=1, le=10)
    adzuna_timeout_seconds: float = Field(default=20.0, gt=0.0, le=120.0)
    adzuna_max_retries: int = Field(default=2, ge=0, le=5)

    # Phase 4 batch analysis & confidence thresholds
    analysis_batch_size: int = Field(default=30, ge=1, le=100)
    analysis_max_llm_calls: int = Field(default=20, ge=1, le=100)
    analysis_max_description_chars: int = Field(default=3000, ge=200, le=20000)
    analysis_max_batch_input_chars: int = Field(default=60000, ge=1000, le=500000)
    confidence_high_min_support: int = Field(default=50, ge=1)
    confidence_medium_min_support: int = Field(default=20, ge=1)
    confidence_high_min_coverage: float = Field(default=0.70, gt=0.0, le=1.0)
    confidence_medium_min_coverage: float = Field(default=0.30, gt=0.0, le=1.0)

    # Phase 5 FastAPI & in-memory RunManager settings
    app_env: str = "development"
    app_version: str = "0.5.0"
    frontend_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    max_concurrent_runs: int = Field(default=1, ge=1, le=8)
    max_retained_runs: int = Field(default=20, ge=1, le=200)
    max_request_chars: int = Field(default=2000, ge=20, le=10000)
    max_clarification_chars: int = Field(default=2000, ge=1, le=10000)

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    @field_validator("gemini_model", "gemini_fallback_model", "adzuna_base_url", mode="before")
    @classmethod
    def _strip_empty_strings(cls, value: Optional[str]) -> Optional[str]:
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned or None
        return value

    @field_validator(
        "google_api_key",
        "google_api_keys",
        "adzuna_app_id",
        "adzuna_app_key",
        mode="before",
    )
    @classmethod
    def _strip_empty_secrets(cls, value: Optional[str | SecretStr]) -> Optional[str | SecretStr]:
        if isinstance(value, SecretStr):
            return value if value.get_secret_value().strip() else None
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned or None
        return value

    @field_validator("adzuna_base_url")
    @classmethod
    def _normalize_base_url(cls, value: Optional[str]) -> str:
        if not value:
            return "https://api.adzuna.com/v1/api/jobs"
        return value.rstrip("/")

    @model_validator(mode="after")
    def _validate_relationships(self) -> "Settings":
        if self.llm_retry_base_delay > self.llm_retry_max_delay:
            raise ValueError(
                f"LLM_RETRY_BASE_DELAY ({self.llm_retry_base_delay}) must be <= LLM_RETRY_MAX_DELAY ({self.llm_retry_max_delay})."
            )
        if self.search_initial_days > self.search_max_days:
            raise ValueError(
                f"SEARCH_INITIAL_DAYS ({self.search_initial_days}) must be <= SEARCH_MAX_DAYS ({self.search_max_days})."
            )
        if not (
            self.search_min_postings
            <= self.search_target_postings
            <= self.search_max_unique_postings
        ):
            raise ValueError(
                "Search posting thresholds must satisfy: "
                "SEARCH_MIN_POSTINGS <= SEARCH_TARGET_POSTINGS <= SEARCH_MAX_UNIQUE_POSTINGS "
                f"(got {self.search_min_postings}, {self.search_target_postings}, {self.search_max_unique_postings})."
            )
        if self.analysis_max_description_chars > self.analysis_max_batch_input_chars:
            raise ValueError(
                f"ANALYSIS_MAX_DESCRIPTION_CHARS ({self.analysis_max_description_chars}) must be <= "
                f"ANALYSIS_MAX_BATCH_INPUT_CHARS ({self.analysis_max_batch_input_chars})."
            )
        if self.confidence_medium_min_support >= self.confidence_high_min_support:
            raise ValueError(
                f"CONFIDENCE_MEDIUM_MIN_SUPPORT ({self.confidence_medium_min_support}) must be < "
                f"CONFIDENCE_HIGH_MIN_SUPPORT ({self.confidence_high_min_support})."
            )
        if self.confidence_medium_min_coverage >= self.confidence_high_min_coverage:
            raise ValueError(
                f"CONFIDENCE_MEDIUM_MIN_COVERAGE ({self.confidence_medium_min_coverage}) must be < "
                f"CONFIDENCE_HIGH_MIN_COVERAGE ({self.confidence_high_min_coverage})."
            )
        return self

    def get_frontend_origins(self) -> list[str]:
        """Return explicit, trimmed CORS origins (never wildcard '*')."""
        origins: list[str] = []
        seen: set[str] = set()
        for raw in self.frontend_origins.split(","):
            cleaned = raw.strip().rstrip("/")
            if cleaned and cleaned != "*" and cleaned not in seen:
                seen.add(cleaned)
                origins.append(cleaned)
        return origins

    def get_google_api_keys(self) -> list[SecretStr]:
        """Return ordered, deduplicated individual Gemini SecretStr credentials.

        Prefers GOOGLE_API_KEYS (comma-separated) when it yields at least one
        non-empty credential; otherwise falls back to GOOGLE_API_KEY so values
        like ',', ' , ', or '' never mask a valid legacy GOOGLE_API_KEY.
        """
        multi_entries: list[str] = []
        if self.google_api_keys and self.google_api_keys.get_secret_value():
            multi_entries = [
                entry.strip()
                for entry in self.google_api_keys.get_secret_value().split(",")
                if entry.strip()
            ]

        if multi_entries:
            raw_entries = multi_entries
        elif self.google_api_key and self.google_api_key.get_secret_value().strip():
            raw_entries = [self.google_api_key.get_secret_value().strip()]
        else:
            raw_entries = []

        deduped: list[SecretStr] = []
        seen: set[str] = set()
        for cleaned in raw_entries:
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                deduped.append(SecretStr(cleaned))
        return deduped

    def get_google_key_project_groups(self) -> dict[str, str]:
        """Parse optional explicit project/quota scope mapping per credential label.

        Example: 'primary:proj_a,backup_1:proj_a,backup_2:proj_b' or '0:proj_a,1:proj_a'.
        Returns a mapping keyed by safe label ('primary', 'backup_1', ...).
        """
        if not self.google_key_project_groups:
            return {}
        mapping: dict[str, str] = {}
        for chunk in self.google_key_project_groups.split(","):
            part = chunk.strip()
            if ":" not in part:
                continue
            raw_key, raw_group = part.split(":", 1)
            key_token = raw_key.strip().lower()
            group_token = raw_group.strip()
            if not key_token or not group_token:
                continue
            if key_token.isdigit():
                idx = int(key_token)
                label = "primary" if idx == 0 else f"backup_{idx}"
            else:
                label = key_token
            mapping[label] = group_token
        return mapping

    def has_gemini_credentials(self) -> bool:
        """Return True when at least one valid Gemini API key is configured."""
        return len(self.get_google_api_keys()) > 0

    def has_adzuna_credentials(self) -> bool:
        """Return True when both ADZUNA_APP_ID and ADZUNA_APP_KEY are configured."""
        return bool(
            self.adzuna_app_id
            and self.adzuna_app_id.get_secret_value()
            and self.adzuna_app_key
            and self.adzuna_app_key.get_secret_value()
        )

    def missing_gemini_fields(self) -> list[str]:
        """List missing environment variable names required for Gemini."""
        return [] if self.has_gemini_credentials() else ["GOOGLE_API_KEYS or GOOGLE_API_KEY"]

    def missing_adzuna_fields(self) -> list[str]:
        """List missing environment variable names required for Adzuna."""
        missing: list[str] = []
        if not (self.adzuna_app_id and self.adzuna_app_id.get_secret_value()):
            missing.append("ADZUNA_APP_ID")
        if not (self.adzuna_app_key and self.adzuna_app_key.get_secret_value()):
            missing.append("ADZUNA_APP_KEY")
        return missing

    def require_gemini_api_key(self) -> str:
        """Return the primary Gemini API key or raise a clear configuration error."""
        keys = self.get_google_api_keys()
        if not keys:
            raise ValueError(
                f"Missing Gemini credentials in {ENV_FILE_PATH}: "
                "set GOOGLE_API_KEYS or GOOGLE_API_KEY."
            )
        return keys[0].get_secret_value()

    def require_adzuna_credentials(self) -> tuple[str, str]:
        """Return (app_id, app_key) or raise a clear configuration error."""
        missing = self.missing_adzuna_fields()
        if missing:
            raise ValueError(
                f"Missing Adzuna credentials in {ENV_FILE_PATH}: {', '.join(missing)} not set."
            )
        assert self.adzuna_app_id is not None and self.adzuna_app_key is not None
        return (
            self.adzuna_app_id.get_secret_value(),
            self.adzuna_app_key.get_secret_value(),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance loaded from backend/.env."""
    return Settings()
