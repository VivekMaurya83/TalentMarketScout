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

    google_api_key: Optional[SecretStr] = None
    gemini_model: Optional[str] = None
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

    model_config = SettingsConfigDict(
        env_file=str(ENV_FILE_PATH),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    @field_validator("gemini_model", "adzuna_base_url", mode="before")
    @classmethod
    def _strip_empty_strings(cls, value: Optional[str]) -> Optional[str]:
        if isinstance(value, str):
            cleaned = value.strip()
            return cleaned or None
        return value

    @field_validator("google_api_key", "adzuna_app_id", "adzuna_app_key", mode="before")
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
    def _validate_search_relationships(self) -> "Settings":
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
        return self

    def has_gemini_credentials(self) -> bool:
        """Return True when GOOGLE_API_KEY is configured."""
        return bool(self.google_api_key and self.google_api_key.get_secret_value())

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
        return [] if self.has_gemini_credentials() else ["GOOGLE_API_KEY"]

    def missing_adzuna_fields(self) -> list[str]:
        """List missing environment variable names required for Adzuna."""
        missing: list[str] = []
        if not (self.adzuna_app_id and self.adzuna_app_id.get_secret_value()):
            missing.append("ADZUNA_APP_ID")
        if not (self.adzuna_app_key and self.adzuna_app_key.get_secret_value()):
            missing.append("ADZUNA_APP_KEY")
        return missing

    def require_gemini_api_key(self) -> str:
        """Return the Gemini API key or raise a clear configuration error."""
        if not self.has_gemini_credentials():
            raise ValueError(
                f"Missing Gemini credentials in {ENV_FILE_PATH}: GOOGLE_API_KEY is not set."
            )
        assert self.google_api_key is not None
        return self.google_api_key.get_secret_value()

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
