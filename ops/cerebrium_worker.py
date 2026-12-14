"""Cerebrium HTTP entry point. Storage credentials live in worker secrets."""

from typing import Any

from fastapi import FastAPI

from ops.lightning_worker import _store
from ops.lightning_worker import run_segment as process_segment

app = FastAPI()


def run_segment(job_id: str, segment_id: int, artifact_prefix: str, config: dict[str, Any]) -> dict:
    if (
        config.get("work_scale") != "2.0x"
        or config.get("chunk", {}).get("work_scale", "2.0x") != "2.0x"
    ):
        raise ValueError("La L40S solo admite segmentos 2.0x")
    process_segment(_store(), job_id, segment_id, artifact_prefix, config)
    return {"job_id": job_id, "segment_id": segment_id, "status": "completed"}


@app.post("/run_segment")
def endpoint(payload: dict[str, Any]) -> dict:
    return run_segment(**payload)
