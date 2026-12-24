from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.ui.data_service import (
    REPORTS_DIR,
    action_runner,
    cache,
    check_postgres_status,
    compute_drift_simulation,
    get_arena_preset_row,
    get_mlflow_snapshot,
    get_overview_payload,
    get_system_config_payload,
    list_evidently_reports,
    shadow_engine,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="Shadow ML Observatory UI", version="1.0.0")

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class PredictBody(BaseModel):
    features: dict[str, Any]
    label: int | None = None
    source: str = "manual"


class DriftSimBody(BaseModel):
    mode: str = "natural"
    intensity: float = 0.0
    window_size: int = 1000
    ref_sample_size: int = 10000


class ActionBody(BaseModel):
    action_id: str


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    html_file = STATIC_DIR / "index.html"
    if not html_file.exists():
        raise HTTPException(status_code=404, detail="UI static assets not found.")
    return HTMLResponse(html_file.read_text(encoding="utf-8"))


@app.get("/api/overview")
def api_overview() -> dict[str, Any]:
    return get_overview_payload()


@app.get("/api/mlflow")
def api_mlflow() -> dict[str, Any]:
    return get_mlflow_snapshot()


@app.get("/api/data/timeline")
def api_data_timeline(bins_per_split: int = Query(default=24, ge=8, le=80)) -> dict[str, Any]:
    try:
        return cache.get_ctr_timeline(bins_per_split=bins_per_split)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/data/features")
def api_data_features() -> dict[str, Any]:
    try:
        return cache.get_feature_overview()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/data/feature/{name}")
def api_data_feature_detail(
    name: str,
    bins: int = Query(default=24, ge=8, le=48),
    top_k: int = Query(default=12, ge=5, le=30),
) -> dict[str, Any]:
    try:
        return cache.get_feature_detail(name, bins=bins, top_k=top_k)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/data/sample")
def api_data_sample(
    split: str = Query(default="live_stream"),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=20, ge=5, le=100),
    label: int | None = Query(default=None),
) -> dict[str, Any]:
    try:
        return cache.sample_rows(split=split, offset=offset, limit=limit, label_filter=label)
    except (KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/drift/live")
def api_drift_live() -> dict[str, Any]:
    pg = check_postgres_status(fetch_rows=True)
    return {"postgres": pg, "reports": list_evidently_reports()}


@app.post("/api/drift/simulate")
def api_drift_simulate(body: DriftSimBody) -> dict[str, Any]:
    try:
        return compute_drift_simulation(
            mode=body.mode,
            intensity=body.intensity,
            window_size=max(100, min(body.window_size, 10000)),
            ref_sample_size=max(500, min(body.ref_sample_size, 30000)),
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/reports")
def api_list_reports() -> list[dict[str, Any]]:
    return list_evidently_reports()


@app.get("/api/reports/{filename}")
def api_serve_report(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    if safe_name != filename or not safe_name.endswith(".html"):
        raise HTTPException(status_code=400, detail="Invalid report filename.")
    path = REPORTS_DIR / safe_name
    if not path.exists():
        raise HTTPException(status_code=404, detail="Report not found.")
    return FileResponse(str(path), media_type="text/html")


@app.get("/api/arena/preset")
def api_arena_preset(preset: str = Query(default="random")) -> dict[str, Any]:
    if preset not in ("random", "positive", "negative", "drift"):
        raise HTTPException(status_code=400, detail="Invalid preset.")
    return get_arena_preset_row(preset=preset)


@app.get("/api/arena/history")
def api_arena_history() -> dict[str, Any]:
    return {
        "engine_loaded": shadow_engine._loaded,
        "champion_version": shadow_engine.champion_version,
        "challenger_version": shadow_engine.challenger_version,
        "load_error": shadow_engine._load_error,
        "history": list(shadow_engine.history),
    }


@app.post("/api/arena/predict")
def api_arena_predict(body: PredictBody) -> dict[str, Any]:
    try:
        return shadow_engine.predict(body.features, label=body.label, source=body.source)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


@app.post("/api/arena/burst")
def api_arena_burst(
    count: int = Query(default=10, ge=1, le=25),
    preset: str = Query(default="random"),
) -> dict[str, Any]:
    results = []
    for _ in range(count):
        sample = get_arena_preset_row(preset=preset)
        results.append(shadow_engine.predict(sample["features"], label=sample["label"], source=f"burst:{preset}"))
    return {"count": len(results), "results": results}


@app.get("/api/system")
def api_system() -> dict[str, Any]:
    return get_system_config_payload()


@app.post("/api/actions/run")
def api_actions_run(body: ActionBody) -> dict[str, Any]:
    try:
        return action_runner.start(body.action_id)
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/actions/jobs")
def api_actions_jobs() -> list[dict[str, Any]]:
    return action_runner.list_jobs()


@app.get("/api/actions/jobs/{job_id}")
def api_actions_job_detail(job_id: str) -> dict[str, Any]:
    job = action_runner.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.ui.app:app", host="127.0.0.1", port=8501, reload=False)
