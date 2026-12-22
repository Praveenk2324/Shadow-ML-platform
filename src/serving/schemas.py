from __future__ import annotations

from pydantic import BaseModel

from pydantic import Field


class FeedbackItem(BaseModel):
    request_id: str
    actual_label: int = Field(ge=0, le=1)


class FeedbackBatchRequest(BaseModel):
    records: list[FeedbackItem]


class FeedbackBatchResponse(BaseModel):
    updated_rows: int

class PredictionRequest(BaseModel):
    I1: float | None = 0.0
    I2: float | None = 0.0
    I3: float | None = 0.0
    I4: float | None = 0.0
    I5: float | None = 0.0
    I6: float | None = 0.0
    I7: float | None = 0.0
    I8: float | None = 0.0
    I9: float | None = 0.0
    I10: float | None = 0.0
    I11: float | None = 0.0
    I12: float | None = 0.0
    I13: float | None = 0.0
    C1: str | None = "MISSING"
    C2: str | None = "MISSING"
    C3: str | None = "MISSING"
    C4: str | None = "MISSING"
    C5: str | None = "MISSING"
    C6: str | None = "MISSING"
    C7: str | None = "MISSING"
    C8: str | None = "MISSING"
    C9: str | None = "MISSING"
    C10: str | None = "MISSING"
    C11: str | None = "MISSING"
    C12: str | None = "MISSING"
    C13: str | None = "MISSING"
    C14: str | None = "MISSING"
    C15: str | None = "MISSING"
    C16: str | None = "MISSING"
    C17: str | None = "MISSING"
    C18: str | None = "MISSING"
    C19: str | None = "MISSING"
    C20: str | None = "MISSING"
    C21: str | None = "MISSING"
    C22: str | None = "MISSING"
    C23: str | None = "MISSING"
    C24: str | None = "MISSING"
    C25: str | None = "MISSING"
    C26: str | None = "MISSING"


class PredictionResponse(BaseModel):
    request_id: str
    click_probability: float
    predicted_click: int
    model_version: str
    latency_ms: float