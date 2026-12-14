import os
import threading
from dataclasses import replace
from unittest.mock import Mock

import pytest
from test_multicloud_phase2 import BODY, ENDPOINT, request
from test_multicloud_phase2 import studio as studio
from test_multicloud_phase3 import daytona as daytona
from test_multicloud_phase3 import db as db

from apps.api.services import modal_orchestrator
from apps.api.services.multicloud_dispatcher import MultiCloudDispatcher, external_providers
from core.vsr_cloud.inference_loader import load_engine
from core.vsr_cloud.kill_switch import redact_secrets
from core.vsr_cloud.provider_router import ProviderRouter, ShutdownError, universal_kill_switch
from core.vsr_cloud.providers import CerebriumProvider, LightningProvider
from core.vsr_cloud.providers.base import (
    ProviderBudgetState,
    ProviderCapabilities,
    SegmentDispatchHandle,
    SegmentStatusResult,
)


@pytest.mark.parametrize("source", ["env", "vault"])
@pytest.mark.parametrize(
    "key",
    [
        "CEREBRIUM_API_KEY",
        "CEREBRIUM_SERVICE_ACCOUNT_TOKEN",
        "CEREBRIUM_ENDPOINT",
        "LIGHTNING_API_KEY",
        "LIGHTNING_USER_ID",
        "LIGHTNING_TEAMSPACE",
    ],
)
def test_disabled_without_local_runs_is_verified(studio, monkeypatch, source, key):
    client, database = studio
    orch = client.app.state.orchestrator
    database.upsert_cloud_provider("cerebrium", enabled=False)
    monkeypatch.delenv("CEREBRIUM_ENDPOINT")
    for name in (
        "CEREBRIUM_API_KEY",
        "CEREBRIUM_SERVICE_ACCOUNT_TOKEN",
        "LIGHTNING_API_KEY",
        "LIGHTNING_USER_ID",
        "LIGHTNING_TEAMSPACE",
    ):
        monkeypatch.delenv(name, raising=False)
    if source == "env":
        monkeypatch.setenv(key, "configured")
    else:
        monkeypatch.setattr(orch.vault, "load_credentials", lambda: {key: "configured"})
    monkeypatch.setattr(LightningProvider, "_jobs", Mock(side_effect=RuntimeError))
    providers = external_providers(database, orch.vault, shutdown=True)
    assert [p.capabilities().provider_id for p in providers] == [key.split("_")[0].lower()]
    assert not external_providers(database, orch.vault)
    assert not orch.external_workers_idle()
    with pytest.raises(ShutdownError) as err:
        universal_kill_switch(providers, 1)
    assert not err.value.report.verified_zero


def test_dpapi_sdk_only_and_six_opaque_secrets(studio, monkeypatch):
    client, database = studio
    keys = (
        "LIGHTNING_API_KEY",
        "LIGHTNING_USER_ID",
        "UPCLOUD_S3_ACCESS_KEY_ID",
        "UPCLOUD_S3_SECRET_ACCESS_KEY",
        "R2_ACCESS_KEY_ID",
        "R2_SECRET_ACCESS_KEY",
    )
    values = {k: f"opaque-test-value-{i}" for i, k in enumerate(keys)}
    assert client.put("/api/vault/credentials", json=values).status_code == 200
    monkeypatch.setenv("LIGHTNING_TEAMSPACE", "test")
    monkeypatch.setenv("LIGHTNING_API_KEY", "previous")
    monkeypatch.delenv("LIGHTNING_USER_ID", raising=False)
    database.upsert_cloud_provider("cerebrium", enabled=False)
    database.upsert_cloud_provider("lightning", enabled=True)
    (provider,) = external_providers(database, client.app.state.orchestrator.vault, values)
    for secret in values.values():
        assert secret not in redact_secrets("message " + secret)
    sdk = Mock()
    provider._sdk = sdk

    def check_auth():
        assert all(os.environ[k] == values[k] for k in keys[:2])
        return []

    sdk.Teamspace.return_value.list_jobs.side_effect = check_auth
    provider.submit_segment(request())
    provider.terminate_all()
    assert os.environ["LIGHTNING_API_KEY"] == "previous"
    assert "LIGHTNING_USER_ID" not in os.environ
    args = sdk.Job.run.call_args.kwargs
    assert args["env"] == {}
    assert all(v not in args["command"] for v in values.values())
    with pytest.raises(ValueError):
        provider.submit_segment(replace(request(), config={"LIGHTNING_USER_ID": "other"}))


def test_terminal_jobs_never_stopped():
    sdk = Mock()
    provider = LightningProvider(teamspace="team", image="image", worker_env={}, sdk=sdk)
    done = sdk.Job.return_value
    done.status, done.name = "Completed", "crs-vsr-done"
    live = Mock(status="Running")
    live.name = "crs-vsr-live"
    sdk.Teamspace.return_value.list_jobs.return_value = [done, live]
    provider.poll_segment(SegmentDispatchHandle("lightning", done.name, "job", 0))
    provider.terminate_all()
    done.stop.assert_not_called()
    live.stop.assert_called_once()


def test_timeout_cancels_only_new_cerebrium_runs(monkeypatch):
    provider = CerebriumProvider(
        endpoint=ENDPOINT, api_key="key", service_token="token", run_ids=("known",)
    )
    monkeypatch.setattr(
        provider, "_active_runs", Mock(side_effect=[{"old"}, {"old", "known", "new"}])
    )
    monkeypatch.setattr(provider, "_request", Mock(side_effect=TimeoutError))
    cancel = Mock()
    monkeypatch.setattr(provider, "cancel_segment", cancel)
    with pytest.raises(TimeoutError):
        provider.submit_segment(request())
    cancel.assert_called_once_with(SegmentDispatchHandle("cerebrium", "new", "", 0))


def test_external_mounts(monkeypatch, tmp_path):
    load_engine.cache_clear()
    try:
        for name in ("CACHE_MOUNT", "WORK_MOUNT", "COMFYUI_DIR"):
            monkeypatch.setenv("CRS_" + name, str(tmp_path / name))
        engine = load_engine()
        for name in ("CACHE_MOUNT", "WORK_MOUNT", "COMFYUI_DIR"):
            assert getattr(engine, name) == str(tmp_path / name)
            monkeypatch.delenv("CRS_" + name)
        load_engine.cache_clear()
        engine = load_engine()
        assert (engine.CACHE_MOUNT, engine.WORK_MOUNT, engine.COMFYUI_DIR) == (
            "/cache",
            "/work",
            "/app/comfy",
        )
    finally:
        load_engine.cache_clear()


def test_external_estimate_uses_eager(studio):
    client, _ = studio

    def estimate(mode):
        result = client.post(
            "/api/batches/estimate",
            json=BODY
            | {
                "routing_mode": "multicloud",
                "vsr_routing_mode": "fixed_2_0x",
                "vae_accel_mode": mode,
            },
        )
        assert result.status_code == 200
        return result.json()["provider_breakdown"]["cerebrium"]["estimated_usd"]

    assert estimate("compiled_graph") == estimate("compiled") == estimate("eager") > 0


def gpu():
    provider = Mock()
    provider.capabilities.return_value = ProviderCapabilities("modal", "GPU", 96, True, 2, 0.01)
    provider.list_active_instances.return_value = []
    provider.estimate_segment_cost.return_value = 1
    provider.submit_segment.side_effect = lambda req: SegmentDispatchHandle(
        "modal", f"run-{req.segment_id}", "job", req.segment_id
    )
    return provider


@pytest.fixture
def batch(studio):
    client, database = studio
    assert client.post("/api/batches", json=BODY).status_code == 201
    with database.read_conn() as conn:
        ids = [row[0] for row in conn.execute("SELECT id FROM segments LIMIT 2")]
    return database, ids


def held(database):
    with database.read_conn() as conn:
        return [r[0] for r in conn.execute("SELECT amount FROM provider_reservations")]


def test_gpu_reservation_and_deduplication(batch):
    database, ids = batch
    database.upsert_cloud_provider("modal", hard_cap_usd=1.5)
    provider = gpu()

    def poll(handle):
        assert held(database) == [1.15]
        with pytest.raises(ValueError, match="Saldo"):
            database.reserve_provider("modal", 0.5)
        return SegmentStatusResult("failed", {"cost_usd": 0.2})

    provider.poll_segment.side_effect = poll
    dispatcher = MultiCloudDispatcher(database, [provider])
    for _ in range(2):
        with pytest.raises(RuntimeError, match="fallido"):
            dispatcher.dispatch({ids[0]: request()})
        assert not held(database)
    assert (
        next(
            r["credits_used_usd"]
            for r in database.list_cloud_providers()
            if r["provider_id"] == "modal"
        )
        == 0.2
    )


def test_submission_exception_releases_budget(batch):
    database, ids = batch
    provider = gpu()
    provider.submit_segment.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        MultiCloudDispatcher(database, [provider]).dispatch({ids[0]: request()})
    assert not held(database)


def test_pool_rejection_releases_existing_reservation(batch, monkeypatch):
    database, ids = batch

    def reject(*args):
        assert held(database) == [1.15]
        raise RuntimeError("pool closed")

    monkeypatch.setattr("apps.api.services.multicloud_dispatcher.ThreadPoolExecutor.submit", reject)
    with pytest.raises(RuntimeError, match="pool closed"):
        MultiCloudDispatcher(database, [gpu()]).dispatch({ids[0]: request()})
    assert not held(database)


def test_missing_token_keeps_polling():
    other = gpu()
    missing = CerebriumProvider(endpoint=ENDPOINT, api_key="opaque")
    with pytest.raises(ShutdownError) as exc:
        universal_kill_switch([missing, other], max_verify_rounds=3)
    assert other.list_active_instances.call_count == exc.value.report.rounds == 3
    assert not exc.value.report.verified_zero


def test_abort_wakes_sibling(batch):
    database, ids = batch
    provider = gpu()
    polling = threading.Event()

    def poll(handle):
        if handle.segment_id == 0:
            assert polling.wait(3)
            return SegmentStatusResult("failed")
        assert not polling.is_set()
        polling.set()
        return SegmentStatusResult("running")

    provider.poll_segment.side_effect = poll
    dispatcher = MultiCloudDispatcher(database, [provider], poll_s=5)
    with pytest.raises(RuntimeError, match="fallido"):
        dispatcher.dispatch({seg: request(i) for i, seg in enumerate(ids)})
    provider.cancel_segment.assert_called_once_with(
        SegmentDispatchHandle("modal", "run-1", "job", 1)
    )
    assert not held(database)


def test_preemption_requeues_before_retry(batch):
    database, ids = batch
    provider = gpu()
    provider.poll_segment.side_effect = [
        SegmentStatusResult("failed", {"exit_code": 75}),
        SegmentStatusResult("completed"),
    ]

    def submit(req):
        if provider.submit_segment.call_count == 2:
            with database.read_conn() as conn:
                row = conn.execute(
                    "SELECT status,provider_run_id FROM segments WHERE id=?", (ids[0],)
                ).fetchone()
            assert tuple(row) == ("queued", None)
        return SegmentDispatchHandle("modal", f"run-{provider.submit_segment.call_count}", "job", 0)

    provider.submit_segment.side_effect = submit
    MultiCloudDispatcher(database, [provider]).dispatch({ids[0]: request()})
    assert provider.submit_segment.call_count == 2


@pytest.mark.parametrize(
    ("mode", "enabled", "mirror"),
    [
        ("multicloud", False, False),
        ("multicloud", True, True),
        ("modal_only", False, True),
    ],
)
def test_daytona_minimal_env(studio, batch, monkeypatch, mode, enabled, mirror):
    client, database = studio
    orch = client.app.state.orchestrator
    database.upsert_cloud_provider("modal", enabled=enabled)
    with database.write_tx() as conn:
        conn.execute("UPDATE batches SET routing_mode=?", (mode,))
        job = conn.execute("SELECT id FROM batches").fetchone()[0]
        src = dict(conn.execute("SELECT * FROM media_assets").fetchone())
    provider = Mock()
    provider.run_stage1_remote.return_value = {"elapsed_s": 1}
    monkeypatch.setattr(orch, "_daytona_resources", lambda: (provider, {}))
    monkeypatch.setattr(orch, "_resolve_asset_local_path", Mock())
    monkeypatch.setattr(modal_orchestrator, "artifact_store", Mock())
    tokens = {"MODAL_TOKEN_ID": "id", "MODAL_TOKEN_SECRET": "private"}
    monkeypatch.setattr(orch.vault, "get_modal_subprocess_env", lambda: tokens)
    orch._daytona_stage1(src, job, "fixed_2_0x", False)
    payload, env = provider.run_stage1_remote.call_args.args
    assert payload["mirror_modal"] is mirror
    assert env == (tokens if mirror else {})


def test_daytona_uncertain_inventory_retains_reservation(daytona, db, monkeypatch):
    provider, client, _ = daytona
    monkeypatch.setattr("core.vsr_cloud.providers.daytona_cpu.time.sleep", Mock())
    client.create.side_effect = TimeoutError
    client.list.side_effect = [[], TimeoutError()]
    with pytest.raises(RuntimeError, match="Reserva retenida"):
        provider.run_stage1_remote({}, {})
    assert client.list.call_count == 2 and held(db)[0] > 0


def test_daytona_delayed_allocation_is_deleted(daytona, db, monkeypatch):
    provider, client, box = daytona
    monkeypatch.setattr("core.vsr_cloud.providers.daytona_cpu.time.sleep", Mock())

    def allocate(params, **kwargs):
        box.labels = params.labels
        client.list.side_effect = [[], [box], []]
        raise TimeoutError

    client.create.side_effect = allocate
    with pytest.raises(RuntimeError, match="Falló Daytona"):
        provider.run_stage1_remote({}, {})
    box.delete.assert_called_once_with(wait=True)
    assert not held(db)


@pytest.mark.parametrize("key", ["upcloud_s3", "r2", "nebius", "unknown"])
def test_only_compute_and_transcription_providers(studio, key):
    client, _ = studio
    assert client.put(f"/api/cloud/providers/{key}", json={"enabled": True}).status_code == 422


@pytest.mark.parametrize("credits", [0, 1.14])
def test_direct_router_enforces_credits(credits):
    state = ProviderBudgetState(True, credits, 0, 100)
    decision = ProviderRouter([gpu()]).route(request(), {"modal": state})
    assert decision.provider_id is None and "hard_cap_usd" in decision.rejected["modal"]
