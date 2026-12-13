"""Pydantic domain schemas for hiring intake and human-in-the-loop clarification."""

from enum import Enum
from typing import Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator


class WorkMode(str, Enum):
    """Supported work arrangement values."""

    ONSITE = "onsite"
    HYBRID = "hybrid"
    REMOTE = "remote"


def _clean_optional_text(value: Optional[str]) -> Optional[str]:
    """Normalize blank strings to None and trim whitespace."""
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned or None


class HiringRequirements(BaseModel):
    """Structured hiring requirements extracted from a user's request."""

    role: Optional[str] = Field(
        default=None,
        description="Target job title or role (e.g., 'Data Analyst', 'Software Engineer').",
    )
    location: Optional[str] = Field(
        default=None,
        description="Target geographical scope (city, state, or country).",
    )
    country_code: Optional[str] = Field(
        default=None,
        description="Two-letter lowercase ISO country code (e.g., 'in', 'us').",
    )
    seniority: Optional[str] = Field(
        default=None,
        description="Explicitly stated seniority level (e.g., 'Senior', 'Junior'), if any.",
    )
    work_mode: Optional[WorkMode] = Field(
        default=None,
        description="Explicitly stated work mode ('onsite', 'hybrid', or 'remote'), if any.",
    )
    currency: Optional[str] = Field(
        default=None,
        description="Three-letter uppercase ISO currency code (e.g., 'INR', 'USD').",
    )
    broad_scope_confirmed: bool = Field(
        default=False,
        description="True when the user explicitly confirmed a broad role or statewide/countrywide scope.",
    )

    @field_validator("role", "location", "seniority", mode="before")
    @classmethod
    def _normalize_text_fields(cls, value: Optional[str]) -> Optional[str]:
        return _clean_optional_text(value)

    @field_validator("country_code", mode="before")
    @classmethod
    def _validate_country_code(cls, value: Optional[str]) -> Optional[str]:
        cleaned = _clean_optional_text(value)
        if cleaned is None:
            return None
        if len(cleaned) != 2 or not cleaned.isalpha():
            raise ValueError(
                f"Invalid country_code '{value}'. Expected a two-letter ISO country code (e.g., 'in', 'us')."
            )
        return cleaned.lower()

    @field_validator("currency", mode="before")
    @classmethod
    def _validate_currency(cls, value: Optional[str]) -> Optional[str]:
        cleaned = _clean_optional_text(value)
        if cleaned is None:
            return None
        if len(cleaned) != 3 or not cleaned.isalpha():
            raise ValueError(
                f"Invalid currency '{value}'. Expected a three-letter ISO currency code (e.g., 'INR', 'USD')."
            )
        return cleaned.upper()

    @field_validator("work_mode", mode="before")
    @classmethod
    def _normalize_work_mode(cls, value: Optional[Union[str, WorkMode]]) -> Optional[WorkMode]:
        if value is None or isinstance(value, WorkMode):
            return value
        if not isinstance(value, str):
            raise ValueError(f"Invalid work_mode '{value}'.")
        cleaned = value.strip().lower().replace("_", "-")
        if not cleaned or cleaned in ("unspecified", "unknown", "any", "none", "n/a"):
            return None
        aliases = {
            "on-site": WorkMode.ONSITE,
            "on site": WorkMode.ONSITE,
            "onsite": WorkMode.ONSITE,
            "in-office": WorkMode.ONSITE,
            "hybrid": WorkMode.HYBRID,
            "remote": WorkMode.REMOTE,
        }
        if cleaned in aliases:
            return aliases[cleaned]
        raise ValueError(
            f"Invalid work_mode '{value}'. Allowed values: onsite, hybrid, remote."
        )


class IntakeResult(BaseModel):
    """Structured output returned by the LLM intake extraction step."""

    requirements: HiringRequirements
    needs_clarification: bool = Field(
        description="True when essential role or geographical scope is missing or materially ambiguous."
    )
    ambiguity_level: Literal["none", "non_critical", "material"] = Field(
        default="none",
        description="Distinguishes material ambiguity (e.g. generic 'Engineer' or missing location) from non-critical ambiguity.",
    )
    broad_scope_confirmed: bool = Field(
        default=False,
        description="True if the user explicitly accepted a broad role or wide geographical scope.",
    )
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="Up to 3 targeted clarification questions when needs_clarification is True.",
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="Explicitly recorded inferred values such as country or currency.",
    )

    @field_validator("questions", mode="before")
    @classmethod
    def _clean_questions(cls, value: Optional[list[str]]) -> list[str]:
        if value is None:
            return []
        cleaned = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        if len(cleaned) > 3:
            raise ValueError("At most 3 clarification questions are allowed per round.")
        return cleaned

    @field_validator("assumptions", mode="before")
    @classmethod
    def _clean_assumptions(cls, value: Optional[list[str]]) -> list[str]:
        if value is None:
            return []
        return [item.strip() for item in value if isinstance(item, str) and item.strip()]


class ClarificationRecord(BaseModel):
    """Preserves one round of clarification questions alongside the user's answers."""

    round_number: int = Field(default=1, ge=1)
    questions: list[str]
    answers: Union[str, list[str], dict[str, str]]

    @field_validator("questions", mode="before")
    @classmethod
    def _validate_questions(cls, value: list[str]) -> list[str]:
        cleaned = [item.strip() for item in value if isinstance(item, str) and item.strip()]
        if not cleaned:
            raise ValueError("ClarificationRecord.questions must contain at least one question.")
        return cleaned

    @model_validator(mode="after")
    def _validate_answers(self) -> "ClarificationRecord":
        if isinstance(self.answers, str):
            cleaned = self.answers.strip()
            if not cleaned:
                raise ValueError("Clarification answer text cannot be empty.")
            self.answers = cleaned
        elif isinstance(self.answers, list):
            cleaned_list = [item.strip() for item in self.answers if isinstance(item, str) and item.strip()]
            if not cleaned_list:
                raise ValueError("Clarification answer list cannot be empty.")
            if len(self.questions) > 1 and len(cleaned_list) not in (1, len(self.questions)):
                raise ValueError(
                    "When providing a list of answers for multiple questions, provide one answer per question."
                )
            self.answers = cleaned_list
        elif isinstance(self.answers, dict):
            cleaned_dict = {
                str(k).strip(): str(v).strip()
                for k, v in self.answers.items()
                if str(k).strip() and str(v).strip()
            }
            if not cleaned_dict:
                raise ValueError("Clarification answer mapping cannot be empty.")
            self.answers = cleaned_dict
        return self

    def format_for_prompt(self) -> str:
        """Render questions and answers clearly while preserving their relationship."""
        lines = [f"Round {self.round_number}:"]
        if isinstance(self.answers, dict):
            for idx, question in enumerate(self.questions, start=1):
                answer = self.answers.get(question, "(not explicitly answered)")
                lines.append(f"  Q{idx}: {question}")
                lines.append(f"  A{idx}: {answer}")
        elif isinstance(self.answers, list) and len(self.answers) == len(self.questions):
            for idx, (question, answer) in enumerate(zip(self.questions, self.answers), start=1):
                lines.append(f"  Q{idx}: {question}")
                lines.append(f"  A{idx}: {answer}")
        else:
            for idx, question in enumerate(self.questions, start=1):
                lines.append(f"  Q{idx}: {question}")
            answer_text = (
                "; ".join(self.answers) if isinstance(self.answers, list) else self.answers
            )
            lines.append(f"  User Response: {answer_text}")
        return "\n".join(lines)
