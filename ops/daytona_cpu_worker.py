"""CPU worker. Credentials arrive only through the sandbox environment."""

import argparse
import json
import os
import subprocess
import tempfile
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any

from core.audio_master.pipeline import run_audio_mastering_pipeline
from core.audio_master.remuxer import remux_dual_deliverables
from core.audio_master.sync_verifier import verify_av_sync
from core.process_utils import hidden_subprocess_kwargs
from core.qa_lab.runner import QALabRunner
from core.vsr_cloud import modal_app as media
from core.vsr_cloud.artifact_store import ArtifactStore, LocalArtifactStore, S3ArtifactStore


def _run(command: list[str], output: Path, frames: int) -> None:
    subprocess.run(command, capture_output=True, check=True, **hidden_subprocess_kwargs())
    if media.count_video_packets(output) != frames:
        raise ValueError("Cantidad de paquetes incorrecta")


def _stage1(job: dict, store: ArtifactStore, root: Path, source: Path, volume: Any) -> None:
    prefix = job["job_id"]
    fps = Fraction(job["fps_num"], job["fps_den"])
    meta = media.probe_video_stream_metadata(source)
    chunks = media.plan_stage1_chunks(job["total_frames"])
    routing = media.normalize_vsr_routing_mode(job.get("vsr_routing_mode", "adaptive_2x_2_5x"))
    plan = media.classify_video_routing(
        source,
        routing_mode=routing,
        chunk_useful_ranges=[(c.segment_index, c.useful_start, c.useful_end) for c in chunks],
    )
    width, height = media.resolve_vsr_target_resolution(meta["width"], meta["height"])
    manifest = dict(
        job_id=prefix,
        input_relpath=job["source_key"],
        fps=media.format_rational_fps(fps),
        source_width=meta["width"],
        source_height=meta["height"],
        target_width=width,
        target_height=height,
        sar=meta["sar"],
        dar=meta["dar"],
        total_frames=job["total_frames"],
        vsr_routing_mode=routing,
        routing_plan=plan.to_dict(),
        chunk_count=len(chunks),
        chunks=[],
    )

    def publish(path: Path, key: str) -> None:
        store.upload_file(path, key)
        if volume is not None:
            with volume.batch_upload(force=True) as batch:
                batch.put_file(str(path), key)

    for chunk in chunks:
        index = chunk.segment_index
        path = root / f"seg_{index:04d}.mkv"
        _run(
            media.build_stage1_segment_mkv_cmd(str(source), str(path), chunk, fps=fps),
            path,
            chunk.total_model_frames,
        )
        publish(path, f"{prefix}/segments/{path.name}")
        path.unlink()
        manifest["chunks"].append(
            dict(
                **asdict(chunk),
                mkv_filename=path.name,
                useful_count=chunk.useful_count,
                total_model_frames=chunk.total_model_frames,
                work_scale=plan.per_chunk_scale.get(index, "2.5x"),
            )
        )
    path = root / "stage1_manifest.json"
    media.atomic_write_bytes(path, json.dumps(manifest).encode())
    publish(path, f"{prefix}/{path.name}")


def _stage3(job: dict, store: ArtifactStore, root: Path, source: Path, volume: Any) -> None:
    prefix = job["job_id"]
    manifest = root / "stage1_manifest.json"
    store.download_file(f"{prefix}/{manifest.name}", manifest)
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    if meta["job_id"] != prefix or meta["chunk_count"] != job["segment_count"]:
        raise ValueError("Manifiesto Stage 1 incompatible")
    files = []
    decisions = []
    counts = Counter()
    rife = job.get("enable_rife", False)
    frames = meta["total_frames"] * (2 if rife else 1)
    for index in range(job["segment_count"]):
        name = f"seg_{index:04d}"
        key = f"{prefix}/segments/{name}"
        path = root / (name + ".mp4")
        suffixes = [".mp4", "_vfi_decisions.json"] if rife else [".mp4"]
        if index in job.get("modal_indices", []):
            for suffix in [*suffixes, ".done.json"]:
                part = root / (name + suffix)
                with part.open("wb") as out:
                    for block in volume.read_file(key + suffix):
                        out.write(block)
                if suffix == ".done.json":
                    marker = json.loads(part.read_text(encoding="utf-8"))
                    if marker["job_id"] != prefix or marker["segment_index"] != index:
                        raise ValueError("Marcador Modal incompatible")
                store.upload_file(part, key + suffix)
        else:
            for suffix in suffixes:
                store.download_file(key + suffix, root / (name + suffix))
        files.append(f"file '{path.name}'\n")
        if rife:
            info = json.loads((root / (name + "_vfi_decisions.json")).read_text(encoding="utf-8"))
            counts.update(info.get("counts", {}))
            decisions.extend(info["decisions"])
    vfi = None
    if rife:
        vfi = root / "vfi_decisions.json"
        media.atomic_write_bytes(
            vfi,
            json.dumps(
                dict(
                    schema_version="2.0",
                    fps=str(Fraction(meta["fps"]) * 2),
                    source_frames=meta["total_frames"],
                    output_frames=frames,
                    counts=counts,
                    decisions=decisions,
                    model_version="rife_v4.25",
                    backend="rife_v4.25",
                )
            ).encode(),
        )
    listing = root / "concat.txt"
    listing.write_text("".join(files), encoding="utf-8")
    video = root / "video.mp4"
    _run(
        media.build_stage3_concat_copy_cmd(str(listing), str(video), dar=meta["dar"]), video, frames
    )
    for segment in root.glob("seg_*.mp4"):
        segment.unlink()
    master = run_audio_mastering_pipeline(source, root, profile=job.get("audio_profile", "purista"))
    outputs = remux_dual_deliverables(
        video, Path(master.archival_wav_24bit_path), Path(master.lossy_wav_path), root
    )
    targets = [Path(outputs.mkv_flac_path), Path(outputs.mp4_aac_path)]
    sync = {}
    for target in targets:
        result = verify_av_sync(source, target)
        if not result.passed or media.count_video_packets(target) != frames:
            raise ValueError("Sincronía o paquetes fuera de tolerancia")
        sync[target.suffix[1:]] = result.to_qa_dict()
    report = root / "qa_report.json"
    qa = QALabRunner().run(
        targets[1],
        song_id=job.get("song_id"),
        batch_id=job.get("batch_id"),
        premaster_path=source,
        expected_width=meta["target_width"],
        expected_height=meta["target_height"],
        expected_sar=meta["sar"],
        expected_dar=meta["dar"] or None,
        expected_frames=frames,
        report_path=report,
        telemetry={"audio_sync": sync},
        vfi_decisions_path=vfi,
    )
    if qa.verdict != "PASS" or qa.exit_code != 0:
        raise ValueError("El máster no superó QA")
    for target in targets:
        store.upload_file(target, f"{prefix}/final/master{target.suffix}")
    store.upload_file(report, f"{prefix}/final/qa_report.json")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["stage1", "stage3-audio-qa"], required=True)
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--local-store", type=Path)
    args = parser.parse_args(argv)
    job = json.loads(args.job.read_text(encoding="utf-8"))
    store: ArtifactStore
    if args.local_store:
        store = LocalArtifactStore(args.local_store)
    else:
        trial = os.getenv("S3_TRIAL_STARTED_AT")
        store = S3ArtifactStore(
            endpoint_url=os.environ["S3_ENDPOINT_URL"],
            region_name=os.environ["S3_REGION"],
            bucket=os.environ["S3_BUCKET"],
            addressing_style=os.getenv("S3_ADDRESSING_STYLE", "path"),
            trial_started_at=datetime.fromisoformat(trial) if trial else None,
            access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
            secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        )
    volume = None
    if job.get("mirror_modal") or job.get("modal_indices"):
        volume = media.modal.Volume.from_name(media.WORK_VOL_NAME, version=2)
    with tempfile.TemporaryDirectory(prefix="studio-") as scratch:
        root = Path(scratch)
        source = root / "source.media"
        store.download_file(job["source_key"], source)
        worker = _stage1 if args.mode == "stage1" else _stage3
        worker(job, store, root, source, volume)


if __name__ == "__main__":
    main()
