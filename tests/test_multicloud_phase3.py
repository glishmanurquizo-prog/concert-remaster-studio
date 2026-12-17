"""Offline regression tests for CPU offload and prerecorded transcription."""

import asyncio
import json
import logging
import subprocess
import sys
import wave
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from apps.api.config import StudioSettings
from apps.api.db.connection import StudioDatabase
from apps.api.logging_utils import SecretRedactingFilter
from apps.api.main import BatchCreateRequest, create_app
from core.audio_master import subtitles_deepgram as subtitles
from core.vsr_cloud.artifact_store import LocalArtifactStore
from core.vsr_cloud.kill_switch import universal_kill_switch
from core.vsr_cloud.providers.daytona_cpu import LABELS, DaytonaCPUProvider
from core.vsr_cloud.rate_card import daytona_cost_usd, deepgram_cost_usd
from ops import daytona_cpu_worker as worker

BODY = {"asset_ids": ["asset"], "max_usd_cap": 100, "max_daily_usd": 100}


@pytest.fixture
def db(tmp_path):
    base = StudioDatabase(tmp_path / "studio.db")
    for key in ("daytona", "deepgram"):
        base.upsert_cloud_provider(key, enabled=True, hard_cap_usd=1)
    return base


def spent(db, key):
    return next(r["credits_used_usd"] for r in db.list_cloud_providers() if r["provider_id"] == key)


@pytest.fixture
def daytona(db, monkeypatch):
    monkeypatch.setenv("STUDIO_DAYTONA_IMAGE", "local-mock")
    monkeypatch.setitem(
        sys.modules, "daytona.v0", NS(CreateSandboxFromImageParams=NS, Resources=NS, Image=Mock())
    )
    sdk = Mock()
    sdk.list.return_value = []
    box = sdk.create.return_value
    box.id = "temp"
    box.labels = LABELS
    box.process.exec.return_value.exit_code = 0
    return DaytonaCPUProvider(db, "opaque", client=sdk), sdk, box


@pytest.mark.parametrize("fail", [False, True])
def test_daytona_delete(daytona, db, fail):
    provider, sdk, box = daytona
    if fail:
        box.process.exec.side_effect = RuntimeError("opaque")
        with pytest.raises(RuntimeError, match="Falló Daytona") as exc:
            provider.run_stage1_remote({}, {})
        assert "opaque" not in str(exc.value)
    else:
        result = provider.run_stage3_audio_qa_remote({}, {})
        assert result["deleted"] and result["estimated_usd"] == pytest.approx(spent(db, "daytona"))
    params = sdk.create.call_args.args[0]
    assert params.auto_stop_interval == 15
    assert vars(params.resources) == dict(cpu=8, memory=16, disk=10)
    box.delete.assert_called_once_with(wait=True)
    box.stop.assert_not_called()
    assert spent(db, "daytona") > 0


def test_daytona_cap_expiry_and_reservations(db, daytona):
    provider, sdk, _ = daytona
    assert daytona_cost_usd(3600, disk_gib=0) == 0.6624
    assert daytona_cost_usd(3600) == 0.66348
    db.upsert_cloud_provider("daytona", hard_cap_usd=0.7)
    with pytest.raises(ValueError, match="hard_cap"):
        provider.run_stage1_remote({}, {}, seconds=3600)
    token = db.reserve_provider("daytona", 0.6)
    with pytest.raises(ValueError, match="hard_cap"):
        provider.run_stage1_remote({}, {})
    db.settle_provider(token, 0)
    db.upsert_cloud_provider("daytona", expires_at="2020-01-01T00:00:00Z")
    with pytest.raises(ValueError, match="vencidos"):
        provider.run_stage1_remote({}, {})
    sdk.create.assert_not_called()


@pytest.mark.parametrize("reason", ["missing", "failure", "stopped"])
def test_unverified_shutdown(daytona, reason):
    provider, sdk, box = daytona
    sdk.list.return_value = [box]
    if reason == "missing":
        provider._key = ""
    if reason == "failure":
        box.delete.side_effect = RuntimeError("opaque")
    report = universal_kill_switch(
        providers=[provider],
        cmd_runner=lambda *_: (0, "[]", ""),
        sleep_fn=lambda _: None,
        max_poll_attempts=1,
        poll_interval_s=0,
    )
    assert not report.verified_zero
    assert "opaque" not in str(report)
    if reason != "missing":
        box.delete.assert_called_once_with(wait=True)


@pytest.fixture
def audio(tmp_path):
    output = tmp_path / "canción.wav"
    with wave.open(str(output), "wb") as wav:
        wav.setparams((2, 2, 48000, 0, "NONE", ""))
        wav.writeframes(bytes(4 * 48000 * 3))
    return output


@pytest.fixture
def speech(monkeypatch):
    client = Mock()
    call = client.listen.v1.media.transcribe_file

    def transcribe(**kwargs):
        stream = kwargs["request"]
        assert stream.read(4) == b"RIFF"
        return NS(
            results=NS(
                utterances=[
                    NS(start=1.1, end=2.5, transcript="Good evening!"),
                    NS(
                        start=0.025,
                        end=1.25,
                        transcript="¡Buenas noches!",
                        words=[
                            NS(start=0.025, end=0.5, word="buenas", punctuated_word="¡Buenas"),
                            NS(start=0.5, end=1.25, word="noches", punctuated_word="noches!"),
                        ],
                    ),
                ]
            )
        )

    call.side_effect = transcribe
    monkeypatch.setattr(subtitles, "_client", lambda key: client)
    return call


@pytest.mark.parametrize("lang,rate", [("es", 0.0043), ("multi", 0.0052)])
def test_transcribe(audio, db, speech, lang, rate):
    result = subtitles.generate_subtitles(audio, db=db, api_key="opaque", language=lang)
    opts = speech.call_args.kwargs
    assert opts["model"] == "nova-3" and opts["language"] == lang
    assert opts["smart_format"] and opts["punctuate"] and opts["utterances"]
    assert not Path(opts["request"].name).exists()
    assert result["segment_count"] == 2 and result["duration_sec"] == 3
    assert spent(db, "deepgram") == deepgram_cost_usd(3, lang) == pytest.approx(rate / 20)
    srt = Path(result["srt_path"]).read_text(encoding="utf-8")
    assert "00:00:00,025 --> 00:00:01,250\n¡Buenas noches!" in srt
    assert "00:00:01,250 --> 00:00:02,500" in srt
    vtt = Path(result["vtt_path"]).read_text(encoding="utf-8")
    assert vtt.startswith("WEBVTT\n\n") and "00:00:01.250 --> 00:00:02.500" in vtt


def test_deepgram_cap_and_error_cleanup(audio, db, speech):
    db.upsert_cloud_provider("deepgram", hard_cap_usd=0.0001)
    with pytest.raises(ValueError, match="hard_cap"):
        subtitles.generate_subtitles(audio, db=db, api_key="opaque")
    speech.assert_not_called()
    db.upsert_cloud_provider("deepgram", hard_cap_usd=1)
    speech.side_effect = RuntimeError("opaque")
    with pytest.raises(RuntimeError, match="transcripción") as exc:
        subtitles.generate_subtitles(audio, db=db, api_key="opaque")
    assert "opaque" not in str(exc.value)
    assert not Path(speech.call_args.kwargs["request"].name).exists()
    assert spent(db, "deepgram") == 0


def test_missing_sdk(audio, db, monkeypatch):
    monkeypatch.setitem(sys.modules, "deepgram", None)
    with pytest.raises(RuntimeError, match="deepgram-sdk"):
        subtitles.generate_subtitles(audio, db=db, api_key="opaque")
    with db.read_conn() as conn:
        assert not conn.execute("SELECT * FROM provider_reservations").fetchall()


@pytest.fixture
def studio(tmp_path):
    settings = StudioSettings(app_data_dir=tmp_path, session_token="test-phase-three-token")
    app = create_app(
        settings, orchestrator_kwargs={"auto_watch": False, "cmd_runner": lambda *_: (0, "[]", "")}
    )
    db = app.state.db
    with db.write_tx() as conn:
        conn.execute("""INSERT INTO media_assets (
            id,file_path,filename,duration_s,width,height,fps_num,fps_den,sar,dar,pix_fmt,codec_name,
            audio_codec,audio_channels,total_frames,segment_count_600f,ai_traffic_light,ai_notes,ffprobe_json,scanned_at)
            VALUES ('asset','test.mkv','test.mkv',20,720,480,30000,1001,'8:9','4:3','yuv420p10le',
            'ffv1','flac',2,600,1,'VERDE','OK','{}','2026-12-09T00:00:00Z')""")
    return TestClient(app, headers={"X-Studio-Session": settings.session_token}), db


def test_defaults_and_estimate(studio):
    client, db = studio
    assert BatchCreateRequest.model_fields["cpu_offload_mode"].default == "local"
    assert BatchCreateRequest.model_fields["routing_mode"].default == "modal_only"
    body = BODY | {"cpu_offload_mode": "daytona"}
    assert not client.post("/api/batches/estimate", json=body).json()["allowed"]
    db.upsert_cloud_provider("daytona", enabled=True, hard_cap_usd=10)
    estimate = client.post("/api/batches/estimate", json=body).json()
    assert estimate["provider_breakdown"]["daytona"]["estimated_usd"] == daytona_cost_usd(1800)
    assert client.post("/api/batches", json=body).status_code == 201
    with db.read_conn() as conn:
        assert conn.execute("SELECT cpu_offload_mode FROM batches").fetchone()[0] == "daytona"


def test_subtitles_api_and_redaction(studio, audio, speech):
    client, db = studio
    assert client.post("/api/batches", json=BODY).status_code == 201
    with db.write_tx() as conn:
        song = conn.execute("SELECT id FROM songs").fetchone()[0]
        conn.execute("UPDATE songs SET output_mkv_path=?", (str(audio),))
    url = f"/api/songs/{song}/subtitles"
    for method in ("GET", "POST"):
        assert client.request(method, url, headers={"X-Studio-Session": "bad"}).status_code == 403
    assert client.get(url).json()["status"] == "missing"
    secrets = {"DAYTONA_API_KEY": "opaque-daytona-key", "DEEPGRAM_API_KEY": "opaque-deepgram-key"}
    assert client.put("/api/vault/credentials", json=secrets).status_code == 200
    assert client.post(url, json={}).status_code == 409
    speech.assert_not_called()
    db.upsert_cloud_provider("deepgram", enabled=True, hard_cap_usd=1)
    response = client.post(url, json={"formats": ["vtt"], "language": "multi"})
    assert response.status_code == 200, response.text
    assert response.json() == client.get(url).json()
    assert response.json()["srt_path"] is None and response.json()["status"] == "ready"
    record = logging.makeLogRecord({"msg": " ".join(secrets.values())})
    SecretRedactingFilter().filter(record)
    assert "opaque" not in record.msg + response.text


def test_creation_timeout_recovers_only_owned_sandbox(daytona, db, monkeypatch):
    monkeypatch.setattr("core.vsr_cloud.providers.daytona_cpu.time", NS(perf_counter=Mock(side_effect=[10, 25])))
    provider, sdk, box = daytona
    other = Mock(labels={**LABELS, "reservation": "different"})

    def allocate(params, **kwargs):
        box.labels = params.labels
        sdk.list.side_effect = [[other, box], [other]]
        raise TimeoutError

    sdk.create.side_effect = allocate
    with pytest.raises(RuntimeError, match="Falló Daytona"):
        provider.run_stage1_remote({}, {})
    box.delete.assert_called_once_with(wait=True)
    other.delete.assert_not_called()
    assert db.get_spent_today_usd() == daytona_cost_usd(15)


def test_daytona_http_shutdown_missing_key(studio):
    client, db = studio
    db.upsert_cloud_provider("daytona", enabled=True, hard_cap_usd=10)
    response = client.post("/api/cloud/kill-switch")
    assert not response.json()["verified_zero"]


@pytest.mark.parametrize("verdict", ["PASS", "FAIL"])
def test_remote_stage3_only_fetches_certified_outputs(studio, monkeypatch, verdict):
    client, db = studio
    db.upsert_cloud_provider("daytona", enabled=True, hard_cap_usd=10)
    assert (
        client.post("/api/batches", json=BODY | {"cpu_offload_mode": "daytona"}).status_code == 201
    )
    with db.read_conn() as conn:
        batch, song = conn.execute("SELECT batch_id,id FROM songs").fetchone()
    orch = client.app.state.orchestrator
    provider = Mock()
    provider.run_stage3_audio_qa_remote.return_value = {"elapsed_s": 3}
    monkeypatch.setattr(orch, "_daytona_resources", lambda: (provider, {}))
    monkeypatch.setattr(orch.vault, "get_modal_subprocess_env", lambda: {})
    keys = []

    def download(key, path):
        keys.append(key)
        if key.endswith(".json"):
            path.write_text(
                json.dumps(
                    dict(
                        verdict=verdict,
                        song_id=song,
                        exit_code=int(verdict == "FAIL"),
                        audio_sync={},
                    )
                )
            )
        else:
            path.write_bytes(b"master")

    monkeypatch.setattr(
        "apps.api.services.modal_orchestrator.artifact_store", lambda _: NS(download_file=download)
    )
    if verdict == "PASS":
        result = asyncio.run(orch._finalize_production_song(batch, song))
        assert (
            Path(result["output_mkv_path"]).is_file() and Path(result["output_mp4_path"]).is_file()
        )
        assert len(keys) == 3
    else:
        with pytest.raises(ValueError, match="QA"):
            asyncio.run(orch._finalize_production_song(batch, song))
        assert len(keys) == 1
    assert all(key.startswith(f"{batch}/final/") for key in keys)
    assert provider.run_stage3_audio_qa_remote.call_args.args[0]["modal_indices"] == [0]


def test_worker_both_modes(tmp_path, monkeypatch):
    root = tmp_path / "bucket"
    store = LocalArtifactStore(root)
    source = tmp_path / "source.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=30000/1001",
            "-frames:v",
            "17",
            "-threads",
            "1",
            "-c:v",
            "libx265",
            "-x265-params",
            "pools=1:frame-threads=1",
            "-pix_fmt",
            "yuv420p10le",
            str(source),
        ],
        check=True,
        capture_output=True,
    )
    store.upload_file(source, "job/source.media")
    job = tmp_path / "job.json"
    job.write_text(
        json.dumps(
            dict(
                job_id="job",
                source_key="job/source.media",
                fps_num=30000,
                fps_den=1001,
                total_frames=17,
                segment_count=1,
                vsr_routing_mode="adaptive_2x_2_5x",
            )
        )
    )
    args = ["--local-store", str(root), "--job", str(job), "--mode"]
    worker.main([*args, "stage1"])
    manifest = json.loads((root / "job/stage1_manifest.json").read_text())
    chunk = manifest["chunks"][0]
    assert chunk["work_scale"] in ("2.0x", "2.5x")
    assert (
        worker.media.count_video_packets(root / "job/segments/seg_0000.mkv")
        == chunk["total_model_frames"]
    )
    store.upload_file(source, "job/segments/seg_0000.mp4")
    monkeypatch.setattr(
        worker,
        "run_audio_mastering_pipeline",
        lambda *a, **kw: NS(archival_wav_24bit_path="a.wav", lossy_wav_path="b.wav"),
    )

    def remux(video, *a):
        mkv = video.with_suffix(".mkv")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(video), "-c", "copy", str(mkv)], check=True
        )
        return NS(mkv_flac_path=mkv, mp4_aac_path=video)

    monkeypatch.setattr(worker, "remux_dual_deliverables", remux)
    monkeypatch.setattr(
        worker, "verify_av_sync", lambda *a: NS(passed=True, to_qa_dict=lambda: {"passed": True})
    )

    def audit(self, video, report_path, **kwargs):
        report_path.write_text('{"verdict":"PASS"}')
        return NS(verdict="PASS", exit_code=0)

    monkeypatch.setattr(worker.QALabRunner, "run", audit)
    worker.main([*args, "stage3-audio-qa"])
    assert store.exists("job/final/qa_report.json")
    assert worker.media.count_video_packets(root / "job/final/master.mkv") == 17
    assert worker.media.count_video_packets(root / "job/final/master.mp4") == 17
