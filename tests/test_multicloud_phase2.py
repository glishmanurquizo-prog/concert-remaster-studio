import json
import logging
import sys
import threading
import time
import tomllib
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient

from apps.api.config import StudioSettings
from apps.api.logging_utils import SecretRedactingFilter
from apps.api.main import create_app
from apps.api.services.multicloud_dispatcher import MultiCloudDispatcher, fingerprint
from core.vsr_cloud.artifact_store import LocalArtifactStore
from core.vsr_cloud.inference_loader import load_engine
from core.vsr_cloud.kill_switch import redact_modal_cli_output, redact_secrets
from core.vsr_cloud.provider_router import ShutdownError, universal_kill_switch
from core.vsr_cloud.providers import CerebriumProvider, LightningProvider
from core.vsr_cloud.providers.base import (
    ProviderCapabilities,
    SegmentDispatchHandle,
    SegmentDispatchRequest,
    SegmentStatusResult,
)
from ops import cerebrium_worker, lightning_worker

ENDPOINT = "https://api.cerebrium.ai/v4/p-test/crs-vsr/run_segment"
BODY = {"asset_ids": ["asset"], "max_usd_cap": 100, "max_daily_usd": 100}


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("CEREBRIUM_ENDPOINT", ENDPOINT)
    settings = StudioSettings(app_data_dir=tmp_path, session_token="session-phase-two-test")
    app = create_app(
        settings,
        orchestrator_kwargs={"auto_watch": False, "cmd_runner": lambda *args: (0, "[]", "")},
    )
    db = app.state.db
    with db.write_tx() as conn:
        conn.execute("""INSERT INTO media_assets (
            id,file_path,filename,duration_s,width,height,fps_num,fps_den,sar,dar,pix_fmt,codec_name,
            audio_codec,audio_channels,total_frames,segment_count_600f,ai_traffic_light,ai_notes,ffprobe_json,scanned_at)
            VALUES ('asset','test.mkv','test.mkv',200,720,480,30000,1001,'8:9','4:3','yuv420p10le',
            'ffv1','flac',2,6000,10,'VERDE','OK','{}','2026-12-09T00:00:00Z')""")
    for key in ("modal", "cerebrium"):
        db.upsert_cloud_provider(
            key, enabled=True, hard_cap_usd=100, credits_total_usd=100, max_concurrency=2
        )
    client = TestClient(app, headers={"X-Studio-Session": settings.session_token})
    return client, db


def request(i=0, tier="2.0x"):
    return SegmentDispatchRequest("job", i, "job/segments", tier, 10)


def test_shared_loader_and_cerebrium_worker(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", None)
    load_engine.cache_clear()
    engine = load_engine()
    assert lightning_worker.load_engine is load_engine
    assert callable(engine.run_seedvr2_video_inference) and not hasattr(engine, "app")
    store = LocalArtifactStore(tmp_path)
    monkeypatch.setattr(cerebrium_worker, "_store", lambda: store)
    monkeypatch.setattr(engine, "ComfySeedVR2Session", Mock())
    monkeypatch.setattr(engine, "load_versions_lock", lambda: {})
    source = tmp_path / "source"
    source.write_bytes(b"input")
    store.upload_file(source, "job/seg_0000.mkv")
    paths = []

    def infer(session, **kw):
        assert kw["work_scale_override"] == "2.0x" and kw["vae_accel_mode"] == "eager"
        assert kw["enable_rife"] and kw["cinema_finish_profile_name"] == "demo"
        assert kw["cinema_finish_overrides"] == {"level": 1}
        paths.append(kw["video_path"])
        kw["output_stage2_path"].write_bytes(b"output")
        kw["vfi_decisions_path"].write_text("{}")
        return {"elapsed_s": 1}

    monkeypatch.setattr(engine, "run_seedvr2_video_inference", infer)
    config = dict(
        work_scale="2.0x",
        cinema_finish_overrides={"level": 1},
        cinema_finish_profile_name="demo",
        enable_rife=True,
    )
    for _ in range(2):
        cerebrium_worker.run_segment("job", 0, "job", config)
    assert len(paths) == 1 and not paths[0].exists()
    assert store.exists("job/seg_0000.mp4") and store.exists("job/seg_0000.done.json")
    with pytest.raises(ValueError):
        cerebrium_worker.run_segment("job", 0, "job", {"work_scale": "2.5x"})


def test_hobby_http():
    cfg = tomllib.loads(Path("ops/cerebrium.toml").read_text())["cerebrium"]
    assert cfg["hardware"]["compute"] == "L40S" and not cfg["deployment"]["disable_auth"]
    assert cfg["scaling"] == dict(
        min_replicas=0,
        max_replicas=5,
        cooldown=20,
        replica_concurrency=1,
        compute_tier="interruptible",
    )
    with pytest.raises(ValueError, match="protected"):
        CerebriumProvider(endpoint=ENDPOINT, api_key="opaque", compute_tier="protected")

    def handler(req):
        if req.method == "POST":
            assert (
                req.url.params["async"] == "true" and req.headers["Authorization"] == "Bearer api"
            )
            return httpx.Response(202, json={"run_id": "foo"})
        assert req.headers["Authorization"] == "Bearer control"
        if req.method == "GET" and req.url.path.endswith("/runs"):
            return httpx.Response(200, json={"items": []})
        if req.method == "DELETE":
            return httpx.Response(200, text="ok")
        return httpx.Response(200, json={"status": "success", "runtimeMs": 1200})

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        provider = CerebriumProvider(
            endpoint=ENDPOINT, api_key="api", service_token="control", http=http
        )
        cap = provider.capabilities()
        assert cap.vram_gb == 48 and cap.max_concurrency == 5 and cap.supports_nvenc_10bit
        assert cap.cost_per_gpu_sec_usd * 3600 == pytest.approx(2.301264)
        with pytest.raises(ValueError, match="2.5x"):
            provider.submit_segment(request(tier="2.5x"))
        handle = provider.submit_segment(request())
        assert provider.poll_segment(handle).status == "completed"
        provider.cancel_segment(handle)


def test_vault_redaction(studio):
    client, _ = studio
    values = {
        "CEREBRIUM_SERVICE_ACCOUNT_TOKEN": "opaque-service-value",
        "CEREBRIUM_API_KEY": "opaque-api-value",
    }
    assert client.put("/api/vault/credentials", json=values).status_code == 200
    assert client.app.state.orchestrator.vault.get_provider_env("cerebrium") == values
    assert "opaque" not in redact_modal_cli_output(str(values), values)
    assert "standalone" not in redact_secrets('CEREBRIUM_SERVICE_ACCOUNT_TOKEN="standalone"')
    try:
        raise RuntimeError(values["CEREBRIUM_SERVICE_ACCOUNT_TOKEN"])
    except RuntimeError:
        record = logging.LogRecord(
            "test", 40, "test", 1, "%s", (values["CEREBRIUM_API_KEY"],), sys.exc_info()
        )
        SecretRedactingFilter().filter(record)
        assert "opaque" not in logging.Formatter().format(record)


def test_missing_service_token_never_verified():
    provider = CerebriumProvider(endpoint=ENDPOINT, api_key="key", run_ids=("running",))
    with pytest.raises(ShutdownError) as exc:
        universal_kill_switch([provider])
    report = exc.value.report
    assert not report.verified_zero and report.remaining["cerebrium"] is None
    assert "token de cuenta de servicio" in report.termination_errors["cerebrium"]


@pytest.mark.parametrize("token", [False, True])
def test_http_shutdown(studio, monkeypatch, token):
    client, db = studio
    batch = client.post("/api/batches", json=BODY)
    assert batch.status_code == 201, batch.text
    with db.write_tx() as conn:
        conn.execute(
            "UPDATE segments SET provider_id='cerebrium',provider_run_id='run',status='running' WHERE segment_index=0"
        )
    db.upsert_cloud_provider("cerebrium", enabled=False)
    cancelled = []

    def control(method, url, **kwargs):
        assert token
        if method == "DELETE":
            cancelled.append(url.split("/")[-1])
            result = {}
        elif url.endswith("/runs"):
            result = {"items": [] if "run" in cancelled else [{"id": "run", "status": "running"}]}
        elif url.endswith("/runs/run"):
            result = {"status": "cancelled"}
        else:
            assert url.endswith("/containers/active")
            result = [] if "gpu" in cancelled else [{"containerId": "gpu"}]
        return httpx.Response(200, json=result, request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "request", control)
    if token:
        client.put(
            "/api/vault/credentials", json={"CEREBRIUM_SERVICE_ACCOUNT_TOKEN": "secret-control"}
        )
    result = client.post("/api/cloud/kill-switch").json()
    assert result["verified_zero"] is token and result["live_containers"] == 0
    if token:
        assert cancelled == ["run", "gpu"]
    else:
        assert "token de cuenta de servicio" in result["telemetry_message"]
    assert db.is_kill_switch_frozen()
    if not token:
        assert client.post("/api/cloud/kill-switch/reset").status_code == 409


def test_estimate_and_default(studio, monkeypatch):
    client, db = studio
    monkeypatch.setattr(httpx, "request", lambda *a, **k: pytest.fail("network"))

    def estimate(**kw):
        return client.post("/api/batches/estimate", json=BODY | kw).json()

    with pytest.raises(ValueError):
        db.upsert_cloud_provider("cerebrium", config_json='{"interruptible":false}')
    legacy = estimate()
    assert legacy == estimate(routing_mode="modal_only") and "provider_breakdown" not in legacy
    db.upsert_cloud_provider(
        "cerebrium", expires_at=(datetime.now(UTC) + timedelta(days=1)).isoformat()
    )
    result = estimate(routing_mode="multicloud", vsr_routing_mode="adaptive_2x_2_5x")
    parts = result["provider_breakdown"]
    assert parts["cerebrium"]["alerts"] and parts["modal"]["estimated_usd"] > 0
    assert sum(row["segments"] for row in parts.values()) == 10
    db.upsert_cloud_provider("cerebrium", hard_cap_usd=0.001)
    parts = estimate(routing_mode="multicloud", vsr_routing_mode="fixed_2_0x")["provider_breakdown"]
    assert "hard_cap_usd" in str(parts["cerebrium"]["alerts"])
    assert parts["modal"]["segments"] == 10


def test_mixed_parallel_preemption_accounting(studio, tmp_path):
    client, db = studio
    batch = client.post("/api/batches", json=BODY | {"routing_mode": "multicloud"})
    assert batch.status_code == 201, batch.text
    with db.read_conn() as conn:
        rows = conn.execute(
            "SELECT id,segment_index FROM segments ORDER BY segment_index"
        ).fetchall()
    requests = {r["id"]: request(i, "2.0x" if i < 6 else "2.5x") for i, r in enumerate(rows)}
    store = LocalArtifactStore(tmp_path / "store")
    lock = threading.Lock()
    active, peak, calls = Counter(), Counter(), Counter()
    overlap = threading.Event()

    def fake(key):
        p = Mock()
        p.capabilities.return_value = ProviderCapabilities(
            key, "GPU", 48 if key == "cerebrium" else 96, True, 5, 0.01
        )
        p.estimate_segment_cost.return_value = 0.1
        p.list_active_instances.return_value = []

        def submit(req):
            with lock:
                calls[key, req.segment_id] += 1
                active[key] += 1
                peak[key] = max(peak[key], active[key])
                if all(active[k] for k in ("modal", "cerebrium")):
                    overlap.set()
            return SegmentDispatchHandle(
                key, f"run-{key}-{req.segment_id}", req.job_id, req.segment_id
            )

        def poll(handle):
            assert overlap.wait(3)
            time.sleep(0.01)
            idx = handle.segment_id
            with lock:
                active[key] -= 1
            if idx == 0 and key == "cerebrium":
                return SegmentStatusResult("preempted", {"cost_usd": 0.03})
            req = requests[rows[idx]["id"]]
            path = tmp_path / f"out-{idx}"
            base = f"job/segments/seg_{idx:04d}"
            path.write_bytes(b"data")
            store.upload_file(path, base + ".mp4")
            path.write_text(
                json.dumps(dict(job_id="job", segment_id=idx, config_sha256=fingerprint(req)))
            )
            store.upload_file(path, base + ".done.json")
            return SegmentStatusResult("completed", {"cost_usd": 0.09})

        p.submit_segment.side_effect = submit
        p.poll_segment.side_effect = poll
        return p

    dispatcher = MultiCloudDispatcher(db, [fake("modal"), fake("cerebrium")], store, poll_s=0)
    assert len(dispatcher.dispatch(requests)) == 10
    assert len(dispatcher.dispatch(requests)) == 10
    assert sum(calls.values()) == 11 and calls["modal", 0] == calls["cerebrium", 0] == 1
    assert max(peak.values()) <= 2 and overlap.is_set()
    costs = {r["provider_id"]: r["credits_used_usd"] for r in db.list_cloud_providers()}
    assert costs["modal"] == 0.45 and costs["cerebrium"] == 0.48
    assert db.get_journal_mode().lower() == "wal"
    with db.read_conn() as conn:
        assert conn.execute("SELECT count(*) FROM cost_ledger").fetchone()[0] == 11
        assert (
            conn.execute("SELECT count(*) FROM segments WHERE provider_id='modal'").fetchone()[0]
            == 5
        )


def test_lightning_exit_code():
    sdk = Mock()
    sdk.Job.return_value.status = "failed"
    sdk.Job.return_value.exit_code = 75
    provider = LightningProvider(teamspace="test", image="test", worker_env={}, sdk=sdk)
    assert (
        provider.poll_segment(SegmentDispatchHandle("lightning", "test", "job", 0)).status
        == "preempted"
    )


def test_stage1_to_volume_and_default_dispatch(studio, tmp_path, monkeypatch):
    from apps.api.services import modal_orchestrator as orchestration

    client, db = studio
    orchestrator = client.app.state.orchestrator
    orchestrator._async_dispatch = False
    orchestrator._spawn_segment_cb = Mock(return_value="fc-mock")
    orchestrator._prepare_stage1_cb = Mock()
    uploaded = {}
    orchestrator._upload_file_cb = lambda path, key: uploaded.update({key: path.read_bytes()})
    source = tmp_path / "source.mkv"
    source.write_bytes(b"source")
    with db.write_tx() as conn:
        conn.execute(
            "UPDATE media_assets SET file_path=?, total_frames=600,segment_count_600f=1,duration_s=20",
            (str(source),),
        )
    store = LocalArtifactStore(tmp_path / "bucket")
    manifest = {
        "fps": "30000/1001",
        "chunks": [
            {"segment_index": 0, "work_scale": "2.0x", "useful_start": 0, "useful_end": 600}
        ],
    }
    orchestrator._download_stream_cb = lambda path: [
        json.dumps(manifest).encode() if path.endswith("manifest.json") else b"lossless"
    ]
    monkeypatch.setattr(orchestration, "storage_env", lambda vault: {})
    monkeypatch.setattr(orchestration, "artifact_store", lambda env: store)
    monkeypatch.setattr(CerebriumProvider, "list_active_instances", lambda self: [])

    def submit(self, req):
        assert req.scale_tier == "2.0x" and req.config["fps"] == "30000/1001"
        assert store.exists(req.artifact_prefix + "/seg_0000.mkv")
        out = tmp_path / "output"
        out.write_bytes(b"master")
        store.upload_file(out, req.artifact_prefix + "/seg_0000.mp4")
        out.write_text(
            json.dumps(dict(job_id=req.job_id, segment_id=0, config_sha256=fingerprint(req)))
        )
        store.upload_file(out, req.artifact_prefix + "/seg_0000.done.json")
        return SegmentDispatchHandle("cerebrium", "run-1", req.job_id, 0)

    monkeypatch.setattr(CerebriumProvider, "submit_segment", submit)
    monkeypatch.setattr(
        CerebriumProvider,
        "poll_segment",
        lambda self, h: SegmentStatusResult("completed", {"runtimeMs": 10000}),
    )
    response = client.post(
        "/api/batches",
        json=BODY
        | {"dispatch_cloud": True, "routing_mode": "multicloud", "vsr_routing_mode": "fixed_2_0x"},
    )
    assert response.status_code == 201, response.text
    batch = response.json()
    seg = batch["songs"][0]["segments"][0]
    assert seg["status"] == "done" and seg["provider_id"] == "cerebrium"
    assert uploaded[batch["id"] + "/segments/seg_0000.mp4"] == b"master"
    assert batch["actual_usd"] == pytest.approx(0.0063924)
    with db.read_conn() as conn:
        logs = [r[0] for r in conn.execute("SELECT payload_json FROM app_events WHERE tag='GPU'")]
    assert any("[CRB]" in line for line in logs)
    assert any("[STAGE2_COMPLETADO]" in line for line in logs)
    assert not any("calls Modal" in line for line in logs)
    orchestrator._spawn_segment_cb.assert_not_called()
    response = client.post("/api/batches", json=BODY | {"dispatch_cloud": True})
    assert response.status_code == 201, response.text
    assert response.json()["songs"][0]["segments"][0]["modal_call_id"] == "fc-mock"
    orchestrator._spawn_segment_cb.assert_called_once()


def test_failed_attempt_charged_once(studio):
    client, db = studio
    batch = client.post("/api/batches", json=BODY | {"routing_mode": "multicloud"}).json()
    seg = batch["songs"][0]["segments"][0]["id"]
    provider = Mock()
    provider.capabilities.return_value = ProviderCapabilities("modal", "GPU", 96, True, 1, 0.01)
    provider.list_active_instances.return_value = []
    provider.estimate_segment_cost.return_value = 0.1
    provider.submit_segment.return_value = SegmentDispatchHandle("modal", "fc-failure", "job", 0)
    provider.poll_segment.return_value = SegmentStatusResult("failed", {"cost_usd": 0.07})
    dispatcher = MultiCloudDispatcher(db, [provider])
    for _ in range(2):
        with pytest.raises(RuntimeError, match="fallido"):
            dispatcher.dispatch({seg: request()})
    assert (
        next(r for r in db.list_cloud_providers() if r["provider_id"] == "modal")[
            "credits_used_usd"
        ]
        == 0.07
    )
    with db.read_conn() as conn:
        assert conn.execute("SELECT actual_usd FROM batches").fetchone()[0] == 0.07
