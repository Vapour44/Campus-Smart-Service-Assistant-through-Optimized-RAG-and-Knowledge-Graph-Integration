from datetime import date
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, StrictBool, StringConstraints, field_validator


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    language: Literal["en", "ms", "auto"] = "auto"
    configuration: Literal["A"] = "A"


class Source(BaseModel):
    id: str
    title: str
    url: str | None = None
    pdf_page: int
    printed_page: str | None = None
    location: str
    academic_session: str | None = None


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
    configuration: Literal["A"] = "A"
    request_id: UUID


class SourceDocument(BaseModel):
    """Operator-reviewed manifest entry for an approved public PDF."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    source_id: Annotated[str, StringConstraints(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9_-]+$")]
    file: str = Field(min_length=1)
    title: str = Field(min_length=1)
    source_url: HttpUrl
    publisher: str = Field(min_length=1)
    language: Literal["en", "ms", "mixed"]
    version: str = Field(min_length=1)
    academic_session: str | None = None
    licence: str = Field(min_length=1)
    rights_verified: StrictBool
    llm_allowed: StrictBool
    rights_reviewed_on: date
    collected_at: date
    converted_from_html: StrictBool = False
    printed_pages: dict[Annotated[int, Field(gt=0)], str] = Field(default_factory=dict)

    @field_validator("rights_verified")
    @classmethod
    def check_rights(cls, value: bool) -> bool:
        if not value:
            raise ValueError("Source rights must be verified before indexing")
        return value


class CorpusManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    corpus_id: Literal["ukm_public"]
    sources: list[SourceDocument] = Field(min_length=1)
