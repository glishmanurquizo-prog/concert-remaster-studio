"""Offline Phase 1 contract tests. No live SDK or bucket access."""

import json
import logging
import signal
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from apps.api.config import StudioSettings
from apps.api.db.connection import StudioDatabase
from apps.api.logging_utils import SecretRedactingFilter
from apps.api.main import create_app
from apps.api.services.vault import PROVIDER_KEYS, CredentialVault
from core.vsr_cloud.artifact_store import LocalArtifactStore, S3ArtifactStore
from core.vsr_cloud.provider_router import ProviderRouter, ShutdownError, universal_kill_switch
from core.vsr_cloud.providers import LightningProvider, ModalProvider
from core.vsr_cloud.providers.base import (
    ActiveInstanceInfo,
    ProviderBudgetState,
    ProviderCapabilities,
    SegmentDispatchRequest,
)
from ops import lightning_worker as worker

NOW = datetime(2026, 12, 14, tzinfo=UTC)
REQUEST = SegmentDispatchRequest("job", 1, "job/chunks", "2.5x", 100)
BUDGET = ProviderBudgetState(True, 100, 0, 100)
ACTIVE = ActiveInstanceInfo("instance", "gpu")


def gpu(name, vram=96, cost=1, nvenc=True, active=0):
    p = Mock()
    p.capabilities.return_value = ProviderCapabilities(name, "RTX", vram, nvenc, 2, 0.01)
    p.estimate_segment_cost.return_value = cost
    p.list_active_instances.return_value = [ACTIVE] * active
    return p


@pytest.mark.parametrize(("tier", "selected"), [("2.0x", "small"), ("2.5x", "large")])
def test_hardware(tier, selected):
    router = ProviderRouter([gpu("small", 48), gpu("large", cost=2), gpu("bad", nvenc=False)])
    result = router.route(
        replace(REQUEST, scale_tier=tier), dict.fromkeys(["small", "large", "bad"], BUDGET)
    )
    assert result.provider_id == selected
    assert "NVENC" in result.rejected["bad"]
    if tier == "2.5x":
        assert "80" in result.rejected["small"]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"expires_at_iso": NOW.isoformat()}, "vencidos"),
        ({"hard_cap_usd": 1.14999}, "hard_cap"),
        ({"credits_used_usd": 99}, "hard_cap"),
        ({"enabled": False}, "deshabilitado"),
        ({"max_concurrency": 1}, "cupo"),
    ],
)
def test_budget_and_slots(change, reason):
    result = ProviderRouter([gpu("a", active=1)]).route(
        REQUEST, {"a": replace(BUDGET, **change)}, now_utc=NOW
    )
    assert result.provider_id is None and reason in result.rejected["a"]


def test_priority_expiry_cost_and_ties():
    router = ProviderRouter([gpu("b", cost=2), gpu("a")])
    states = {
        "a": replace(BUDGET, hard_cap_usd=1.15),
        "b": replace(BUDGET, expires_at_iso=(NOW + timedelta(days=14)).isoformat()),
    }
    assert router.route(REQUEST, states, now_utc=NOW).provider_id == "b"
    states["a"] = replace(states["a"], priority_override=0)
    assert router.route(REQUEST, states, now_utc=NOW).provider_id == "a"
    states["a"] = replace(BUDGET, expires_at_iso=(NOW + timedelta(days=15)).isoformat())
    states["b"] = BUDGET
    assert router.route(REQUEST, states, now_utc=NOW).provider_id == "a"
    assert (
        ProviderRouter([gpu("a", active=1), gpu("b")])
        .route(REQUEST, states, now_utc=NOW)
        .provider_id
        == "b"
    )
    assert (
        ProviderRouter([gpu("b"), gpu("a")]).route(REQUEST, states, now_utc=NOW).provider_id == "a"
    )


def test_shutdown_polls_every_provider():
    a, b = gpu("a"), gpu("b")
    a.list_active_instances.side_effect = [[ACTIVE], []]
    b.list_active_instances.side_effect = [TimeoutError(), []]
    report = universal_kill_switch([a, b])
    assert report.rounds == 2 and report.remaining == {"a": [], "b": []}
    a.terminate_all.assert_called_once()
    b.terminate_all.assert_called_once()


def test_shutdown_residual_and_failed_termination():
    a, b = gpu("a", active=1), gpu("b")
    a.terminate_all.side_effect = RuntimeError("opaque")
    with pytest.raises(ShutdownError) as caught:
        universal_kill_switch([a, b], 2)
    assert caught.value.report.remaining["a"] == ["instance"]
    assert "opaque" not in str(caught.value)
    b.terminate_all.assert_called_once()


def test_local_store(tmp_path):
    store = LocalArtifactStore(tmp_path / "store")
    source = tmp_path / "input"
    source.write_bytes(b"video")
    store.upload_file(source, "job/seg.mkv")
    store.download_file("job/seg.mkv", tmp_path / "out")
    assert (tmp_path / "out").read_bytes() == b"video"
    assert store.presign_url("job/seg.mkv").startswith("file:")
    for key in ["../escape", "../../escape"]:
        with pytest.raises(ValueError):
            store.upload_file(source, key)
    with pytest.raises(ValueError):
        store.delete_prefix("")
    store.delete_prefix("job")
    assert not store.exists("job/seg.mkv")


def test_s3_custom_endpoint_atomic_marker_and_integrity(monkeypatch, tmp_path, caplog):
    boto = Mock()
    cfg = Mock()
    monkeypatch.setitem(sys.modules, "boto3", boto)
    monkeypatch.setitem(sys.modules, "botocore", Mock())
    monkeypatch.setitem(sys.modules, "botocore.config", SimpleNamespace(Config=cfg))
    client = boto.client.return_value
    endpoint = "https://objects.upcloud.invalid"
    store = S3ArtifactStore(
        endpoint_url=endpoint,
        region_name="fi-hel1",
        bucket="art",
        secret_access_key="private-secret",
    )
    assert boto.client.call_args.kwargs["endpoint_url"] == endpoint
    assert cfg.call_args.kwargs["s3"] == {"addressing_style": "path"}
    src = tmp_path / "source"
    src.write_bytes(b"{}")
    client.head_object.return_value = {"ContentLength": 2}
    store.upload_file(src, "job/seg_0000.mp4")
    store.upload_file(src, "job/seg_0000.done.json")
    client.upload_file.assert_called_once()
    assert client.put_object.call_args.kwargs["Body"] == b"{}"
    assert store.exists("job/seg_0000.mp4")
    client.download_file.side_effect = lambda b, k, f: Path(f).write_bytes(b"ok")
    dest = tmp_path / "dest"
    store.download_file("job/seg_0000.mp4", dest)
    assert dest.read_bytes() == b"ok"
    client.head_object.return_value = {"ContentLength": 3}
    with pytest.raises(OSError):
        store.download_file("job/seg_0000.mp4", dest)
    assert dest.read_bytes() == b"ok" and not list(tmp_path.glob("*.tmp"))
    client.get_paginator.return_value.paginate.return_value = [{}, {"Contents": [{"Key": "job/a"}]}]
    assert store.list_prefix("job/") == ["job/a"]
    store.delete_prefix("job")
    client.delete_object.assert_called_once_with(Bucket="art", Key="job/a")
    store.presign_url("job/a", 60)
    assert client.generate_presigned_url.call_args.kwargs["ExpiresIn"] == 60
    assert "private-secret" not in caplog.text


def test_s3_trial():
    options = dict(
        endpoint_url="https://r2.invalid", region_name="auto", bucket="test", client=Mock()
    )
    with pytest.warns(UserWarning):
        S3ArtifactStore(**options, trial_started_at=datetime.now(UTC) - timedelta(days=11))
    with pytest.raises(RuntimeError):
        S3ArtifactStore(**options, trial_started_at=datetime.now(UTC) - timedelta(days=12))


@pytest.fixture
def lightning():
    sdk = Mock()
    sdk.Teamspace.return_value.list_jobs.return_value = []
    provider = LightningProvider(
        teamspace="org/crs",
        image="prepared",
        worker_env={"AWS_SECRET_ACCESS_KEY": "opaque"},
        sdk=sdk,
    )
    return provider, sdk


@pytest.mark.parametrize("status", ["Completed", "Failed", "Stopped", "Preempted"])
def test_lightning_terminal(lightning, status):
    provider, sdk = lightning
    assert provider.capabilities().max_concurrency == 2
    assert provider.estimate_segment_cost(REQUEST) == pytest.approx(4.64 / 36)
    handle = provider.submit_segment(REQUEST)
    args = sdk.Job.run.call_args.kwargs
    assert args["interruptible"] is True and args["max_run_attempts"] == 1
    assert "opaque" not in args["command"]
    sdk.Job.return_value.status = status
    provider.poll_segment(handle)
    sdk.Job.return_value.stop.assert_called_once()


def test_lightning_submit_error_no_fallback(lightning):
    provider, sdk = lightning
    sdk.Job.run.side_effect = TimeoutError()
    with pytest.raises(RuntimeError):
        provider.submit_segment(REQUEST)
    sdk.Job.run.assert_called_once()
    sdk.Job.return_value.stop.assert_called_once()


def test_lightning_cancel_terminate_and_scope(lightning):
    provider, sdk = lightning
    handle = provider.submit_segment(REQUEST)
    job = sdk.Job.return_value
    job.name = handle.instance_id
    job.status = "Running"
    assert provider.poll_segment(handle).status == "running"
    job.stop.assert_not_called()
    provider.cancel_segment(handle)
    job.stop.assert_called_once()
    other = Mock()
    other.name = "unrelated"
    sdk.Teamspace.return_value.list_jobs.return_value = [job, other]
    assert len(provider.list_active_instances()) == 1
    provider.terminate_all()
    assert job.stop.call_count == 2
    other.stop.assert_not_called()


def test_modal_wrapper():
    sdk, executor = Mock(), Mock()
    executor.app_name = "crs"
    executor.cmd_runner.return_value = (0, '[{"id":"abc","app":"crs"}]', "")
    provider = ModalProvider(sdk=sdk, executor=executor)
    assert provider.resources.memory_mib_request == 40960
    assert provider.capabilities().max_concurrency == 10
    handle = provider.submit_segment(REQUEST)
    assert provider.list_active_instances()[0].instance_id == "abc"
    provider.cancel_segment(handle)
    sdk.FunctionCall.from_id.return_value.cancel.assert_called_once_with(terminate_containers=True)
    provider.terminate_all()
    executor.execute.assert_called_once()


def test_engine_without_modal(monkeypatch):
    monkeypatch.setitem(sys.modules, "modal", None)
    worker.load_engine.cache_clear()
    engine = worker.load_engine()
    assert callable(engine.run_seedvr2_video_inference)
    assert not hasattr(engine, "app") and sys.modules["modal"] is None
    assert engine.resolve_effective_trim_bounds(
        609, trim_left=4, trim_right=9, expected_useful_frames=600, prepend_repeat=4
    ) == (0, 9)


@pytest.mark.parametrize("preempt", [True, False])
def test_worker_cli_offline(tmp_path, monkeypatch, preempt):
    store = LocalArtifactStore(tmp_path / "artifacts")
    src = tmp_path / "source"
    src.write_bytes(b"input")
    store.upload_file(src, "job/seg_0001.mkv")
    engine = Mock()
    engine.COMFYUI_DIR = "comfy"
    engine.enforce_vsr_target_resolution.return_value = (1800, 1200)
    monkeypatch.setattr(worker, "_store", lambda: store)
    monkeypatch.setattr(worker, "load_engine", lambda: engine)

    def inference(session, **kwargs):
        assert kwargs["vae_accel_mode"] == "eager" and kwargs["fps"] == Fraction(30000, 1001)
        assert kwargs["cinema_finish_profile_name"] == "test"
        assert kwargs["cinema_finish_overrides"] == {"strength": 1}
        if preempt:
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
        kwargs["output_stage2_path"].write_bytes(b"video")
        kwargs["vfi_decisions_path"].write_bytes(b"[]")
        return {"frames": 1200}

    engine.run_seedvr2_video_inference.side_effect = inference
    config = {
        "enable_rife": True,
        "cinema_finish_profile_name": "test",
        "cinema_finish_overrides": {"strength": 1},
    }
    args = [
        "--job-id",
        "job",
        "--segment-id",
        "1",
        "--artifact-prefix",
        "job",
        "--config-json",
        json.dumps(config),
    ]
    if preempt:
        with pytest.raises(SystemExit) as exc:
            worker.main(args)
        assert exc.value.code == 75
        assert store.list_prefix("job/") == ["job/seg_0001.mkv"]
    else:
        assert worker.main(args) == 0
        assert store.exists("job/seg_0001.done.json")
        assert store.exists("job/seg_0001_vfi_decisions.json")
        assert worker.main(args) == 0
        engine.run_seedvr2_video_inference.assert_called_once()
        with pytest.raises(ValueError):
            worker.run_segment(store, "different", 1, "job", config)
    assert not engine.run_seedvr2_video_inference.call_args.kwargs["video_path"].parent.exists()


def test_database_spend_and_migration(tmp_path):
    path = tmp_path / "db.sqlite"
    db = StudioDatabase(path)
    db.upsert_cloud_provider("lightning", enabled=True, hard_cap_usd=3)
    db.record_provider_spend("lightning", 0.1)
    db.record_provider_spend("lightning", 0.2)
    db = StudioDatabase(path)
    state = ProviderBudgetState.from_row(
        next(r for r in db.list_cloud_providers() if r["provider_id"] == "lightning")
    )
    assert state.credits_used_usd == 0.3 and state.enabled and state.max_concurrency == 2
    assert db.get_journal_mode().lower() == "wal"
    with pytest.raises(ValueError):
        db.record_provider_spend("lightning", -1)
    with pytest.raises(ValueError):
        db.upsert_cloud_provider("lightning", config_json='{"secret":"opaque"}')


def test_session_api_dpapi_and_redaction(tmp_path):
    settings = StudioSettings(
        session_token="ephemeral-token-for-local-tests", app_data_dir=tmp_path
    )
    client = TestClient(create_app(settings))
    headers = {"X-Studio-Session": settings.session_token}
    url = "/api/cloud/providers"
    assert client.get(url).status_code == 403
    assert client.put(url + "/lightning", json={}).status_code == 403
    providers = ["lightning", "upcloud_s3", "cerebrium", "daytona", "deepgram"]
    secrets = {
        key: "opaque-value-" + str(i) for i, p in enumerate(providers) for key in PROVIDER_KEYS[p]
    }
    response = client.put("/api/vault/credentials", headers=headers, json=secrets)
    assert response.status_code == 200
    vault = CredentialVault(settings.resolved_vault_path)
    assert vault.load_credentials() == secrets
    assert vault.get_provider_env("upcloud_s3") == {
        "AWS_ACCESS_KEY_ID": secrets["UPCLOUD_S3_ACCESS_KEY_ID"],
        "AWS_SECRET_ACCESS_KEY": secrets["UPCLOUD_S3_SECRET_ACCESS_KEY"],
    }
    assert all(vault.configured_providers()[p] for p in providers)
    assert "opaque-value" not in settings.resolved_vault_path.read_text()
    assert "opaque-value" not in client.get("/api/vault/credentials", headers=headers).text
    expiry = datetime.now(UTC) + timedelta(days=3)
    result = client.put(
        url + "/lightning",
        headers=headers,
        json={
            "credits_total_usd": 20,
            "hard_cap_usd": 10,
            "enabled": True,
            "expires_at": expiry.isoformat(),
            "priority_override": 0,
        },
    )
    assert result.status_code == 200 and result.json()["configured"]
    assert result.json()["days_to_expiration"] == 3
    assert result.json()["credits_remaining_usd"] == 20
    assert client.put(url + "/lightning", headers=headers, json={"expires_at": None}).json()[
        "enabled"
    ]
    bad = client.put(url + "/lightning", headers=headers, json={"secret": "opaque-value"})
    assert bad.status_code == 422 and "opaque-value" not in bad.text
    listing = client.get(url, headers=headers)
    assert (
        listing.status_code == 200
        and "opaque-value" not in listing.text
        and "config_json" not in listing.text
    )
    record = logging.LogRecord(
        "studio", 20, __file__, 1, "env=%s LIGHTNING_API_KEY=%s", (secrets, "opaque-value"), None
    )
    SecretRedactingFilter().filter(record)
    assert "opaque-value" not in record.getMessage()


def test_shutdown_does_not_hide_duplicate_instances():
    with pytest.raises(ShutdownError):
        universal_kill_switch([gpu("same", active=1), gpu("same")], 1)


def test_lightning_explicit_fallback_only_after_stop(lightning):
    provider, sdk = lightning
    provider.allow_on_demand_fallback = True
    sdk.Job.run.side_effect = [RuntimeError(), Mock()]
    sdk.Job.return_value.status = "Stopped"
    provider.submit_segment(REQUEST)
    assert [call.kwargs["interruptible"] for call in sdk.Job.run.call_args_list] == [True, False]
    sdk.Job.return_value.stop.assert_called_once()


def test_lightning_rejects_command_secrets(lightning):
    provider, sdk = lightning
    with pytest.raises(ValueError):
        provider.submit_segment(replace(REQUEST, config={"secret": "opaque-value"}))
    sdk.Job.run.assert_not_called()


def test_lightning_stops_on_status_exception(lightning):
    provider, sdk = lightning
    handle = provider.submit_segment(REQUEST)

    class Unavailable:
        stop = Mock()

        @property
        def status(self):
            raise TimeoutError

    sdk.Job.return_value = Unavailable()
    with pytest.raises(TimeoutError):
        provider.poll_segment(handle)
    sdk.Job.return_value.stop.assert_called_once()
