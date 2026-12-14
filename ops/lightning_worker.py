"""Run one Stage 2 segment in a prepared Lightning image with ComfyUI and weights."""

import argparse
import ast
import hashlib
import json
import os
import signal
import sys
import tempfile
from datetime import datetime
from fractions import Fraction
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.vsr_cloud.artifact_store import ArtifactStore, S3ArtifactStore

PREEMPTED = 75


@cache
def load_engine() -> ModuleType:
    """Load only the local engine definitions before the Modal deployment boundary."""
    path = Path(__file__).resolve().parents[1] / "core/vsr_cloud/modal_app.py"
    tree = ast.parse(path.read_bytes(), filename=str(path))
    definitions = []
    for node in tree.body:
        if isinstance(node, ast.Import) and any(alias.name == "modal" for alias in node.names):
            continue
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "app" for t in node.targets
        ):
            break
        definitions.append(node)
    else:
        raise RuntimeError("No se encontró el límite del motor de inferencia")
    tree.body = definitions
    if any(
        isinstance(n, ast.Name)
        and n.id == "modal"
        or isinstance(n, ast.ImportFrom)
        and n.module == "modal"
        for n in ast.walk(tree)
    ):
        raise RuntimeError("El motor requiere Modal")
    engine = ModuleType("core.vsr_cloud._lightning_engine")
    engine.__file__ = str(path)
    sys.modules[engine.__name__] = engine
    try:
        exec(compile(tree, str(path), "exec"), engine.__dict__)
    except BaseException:
        sys.modules.pop(engine.__name__, None)
        raise
    return engine


def _store() -> S3ArtifactStore:
    trial = os.getenv("S3_TRIAL_STARTED_AT")
    return S3ArtifactStore(
        endpoint_url=os.environ["S3_ENDPOINT_URL"],
        region_name=os.environ["S3_REGION"],
        bucket=os.environ["S3_BUCKET"],
        trial_started_at=datetime.fromisoformat(trial) if trial else None,
        addressing_style=os.getenv("S3_ADDRESSING_STYLE", "path"),
    )


def run_segment(
    store: ArtifactStore, job_id: str, segment_id: int, prefix: str, config: dict[str, Any]
) -> None:
    stem = f"seg_{segment_id:04d}"
    base = f"{prefix.rstrip('/')}/{stem}"
    marker = base + ".done.json"
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    with tempfile.TemporaryDirectory(prefix="crs-") as directory:
        root = Path(directory)
        done = root / f"{stem}.done.json"
        if store.exists(marker):
            store.download_file(marker, done)
            previous = json.loads(done.read_text(encoding="utf-8"))
            if (
                previous.get("job_id") != job_id
                or previous.get("segment_id") != segment_id
                or previous.get("config_sha256") != fingerprint
            ):
                raise ValueError("El marcador pertenece a otro trabajo o configuración")
            if store.exists(base + ".mp4") and (
                not config.get("enable_rife") or store.exists(base + "_vfi_decisions.json")
            ):
                return
            raise OSError("Marcador existente con artefactos incompletos")
        source, output = root / f"{stem}.mkv", root / f"{stem}.mp4"
        store.download_file(base + ".mkv", source)
        engine = load_engine()
        lock = engine.load_versions_lock()
        session = engine.ComfySeedVR2Session(
            lock=lock, comfy_dir=Path(engine.COMFYUI_DIR), vae_accel_mode="eager"
        )
        session.boot()
        chunk = config.get("chunk", config)
        start = int(chunk.get("useful_start", config.get("frame_index_offset", 0)))
        end = chunk.get("useful_end")
        useful = int(end) - start if end is not None else config.get("expected_useful_frames")
        rife = config.get("enable_rife", False)
        decisions = root / f"{stem}_vfi_decisions.json" if rife else None
        scale = config.get("work_scale", chunk.get("work_scale"))
        width, height = engine.enforce_vsr_target_resolution(
            config.get("width", 1800),
            config.get("height", 1200),
            src_w=config.get("source_width"),
            src_h=config.get("source_height"),
            scale_tier=scale,
        )
        fps = (
            Fraction(config["fps"])
            if "fps" in config
            else Fraction(config.get("fps_num", 30000), config.get("fps_den", 1001))
        )
        # The engine applies resolve_effective_trim_bounds after decoding the real frame count.
        telemetry = engine.run_seedvr2_video_inference(
            session,
            video_path=source,
            output_stage2_path=output,
            target_w=width,
            target_h=height,
            fps=fps,
            lock=lock,
            vae_accel_mode="eager",
            trim_left=chunk.get("trim_left", 0),
            trim_right=chunk.get("trim_right", 0),
            prepend_repeat=chunk.get("prepend_repeat", 0),
            expected_useful_frames=useful,
            frame_index_offset=start,
            work_scale_override=scale,
            cinema_finish_preset=config.get("cinema_finish_preset", "Archival Puro (Bypass 100%)"),
            cinema_finish_profile_name=config.get("cinema_finish_profile_name"),
            cinema_finish_overrides=config.get("cinema_finish_overrides"),
            vsr_routing_mode=config.get("vsr_routing_mode", engine.DEFAULT_VSR_ROUTING_MODE),
            sar=config.get("sar", "1:1"),
            dar=config.get("dar"),
            enable_rife=rife,
            nvcodec_probe=session.nvcodec_probe,
            vfi_decisions_path=decisions,
            use_rife_right_overlap=bool(end is not None and chunk.get("read_end", end) > end),
        )
        if not output.stat().st_size:
            raise OSError("Segmento vacío")
        source.unlink()
        store.upload_file(output, base + ".mp4")
        if decisions:
            store.upload_file(decisions, base + "_vfi_decisions.json")
            telemetry["vfi_decisions_relpath"] = base + "_vfi_decisions.json"
        done.write_text(
            json.dumps(
                {
                    **telemetry,
                    "job_id": job_id,
                    "segment_id": segment_id,
                    "segment_index": segment_id,
                    "bytes": output.stat().st_size,
                    "config_sha256": fingerprint,
                }
            ),
            encoding="utf-8",
        )
        store.upload_file(done, marker)


def _terminate(signum: int, frame: Any) -> None:
    raise SystemExit(PREEMPTED)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--segment-id", type=int, required=True)
    parser.add_argument("--artifact-prefix", required=True)
    parser.add_argument("--config-json", required=True)
    args = parser.parse_args(argv)
    previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        run_segment(
            _store(),
            args.job_id,
            args.segment_id,
            args.artifact_prefix,
            json.loads(args.config_json),
        )
        return 0
    except Exception as exc:
        print(f"Error de segmento Lightning ({type(exc).__name__})", file=sys.stderr)
        return 1
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    sys.exit(main())
