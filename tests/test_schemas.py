import pytest
from pydantic import ValidationError

from src.serving.schemas import PredictionRequest, PredictionResponse


def test_prediction_request_defaults() -> None:
    req = PredictionRequest()
    data = req.model_dump()

    for i in range(1, 14):
        assert data[f"I{i}"] == 0.0
    for i in range(1, 27):
        assert data[f"C{i}"] == "MISSING"


def test_prediction_request_accepts_none_values() -> None:
    req = PredictionRequest(I1=None, I5=12.5, C1=None, C3="abc123")

    assert req.I1 is None
    assert req.I5 == 12.5
    assert req.C1 is None
    assert req.C3 == "abc123"


def test_prediction_request_rejects_invalid_numeric_type() -> None:
    with pytest.raises(ValidationError):
        PredictionRequest(I1="not_a_float")  # type: ignore[arg-type]


def test_prediction_response_fields() -> None:
    resp = PredictionResponse(
        request_id="req-123",
        click_probability=0.42,
        predicted_click=0,
        model_version="1",
        latency_ms=12.345,
    )

    assert resp.request_id == "req-123"
    assert resp.click_probability == 0.42
    assert resp.predicted_click == 0
    assert resp.model_version == "1"
    assert resp.latency_ms == 12.345
