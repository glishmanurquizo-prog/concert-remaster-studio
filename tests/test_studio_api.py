"""End-to-end tests for Milestone 1.2 Local Studio App (ADR-07)."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import modal
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from apps.api.config import StudioSettings
from apps.api.db.connection import StudioDatabase
from apps.api.logging_utils import SecretRedactingFilter
from apps.api.main import create_app
from apps.api.services.modal_orchestrator import ModalOrchestrator
from apps.api.services.recovery import reconcile_batch_state
from apps.api.services.vault import CredentialVault


def _make_test_client(
    tmp_path: Path,
    *,
    session_token: str = "test-ephemeral-session-token-xyz",
    orchestrator_kwargs: dict | None = None,
) -> tuple[TestClient, StudioSettings, dict[str, str]]:
    settings = StudioSettings(
        session_token=session_token,
        app_data_dir=tmp_path / "app_data",
    )
    app = create_app(settings, orchestrator_kwargs=orchestrator_kwargs)
    client = TestClient(app)
    headers = {"X-Studio-Session": session_token}
    return client, settings, headers


def test_sqlite_wal_concurrent_writes_and_reads(tmp_path: Path) -> None:
    """SQLite WAL under BEGIN IMMEDIATE handles parallel writers and readers without locks."""
    db = StudioDatabase(tmp_path / "concurrent_studio.db")
    assert db.get_journal_mode() == "wal"

    def writer(worker_id: int) -> int:
        for i in range(15):
            db.append_event(
                "log.line",
                {"tag": "GPU", "level": "INFO", "message": f"w{worker_id}-item{i}"},
                tag="GPU",
            )
        return 15

    def reader() -> int:
        total = 0
        for _ in range(20):
            events = db.fetch_events_since(0, limit=500)
            total += len(events)
        return total

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        write_futs = [pool.submit(writer, wid) for wid in range(4)]
        read_futs = [pool.submit(reader) for _ in range(2)]
        assert sum(f.result() for f in write_futs) == 60
        for rf in read_futs:
            assert rf.result() >= 0

    all_events = db.fetch_events_since(0, limit=200)
    assert len(all_events) == 60
    assert [e["seq"] for e in all_events] == list(range(1, 61))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows DPAPI test requires win32")
def test_dpapi_fernet_vault_real_encryption_and_masked_api(tmp_path: Path) -> None:
    """Real Windows DPAPI+Fernet encrypts vault.enc, decrypts cleanly, and API masks secrets."""
    client, settings, headers = _make_test_client(tmp_path)

    secret_id = "ak-TestModalTokenId987654"
    secret_key = "as-TestModalSecretValue4321"
    hf_secret = "hf_TestHuggingFaceTokenABCD"

    put_resp = client.put(
        "/api/vault/credentials",
        headers=headers,
        json={
            "MODAL_TOKEN_ID": secret_id,
            "MODAL_TOKEN_SECRET": secret_key,
            "HF_TOKEN": hf_secret,
        },
    )
    assert put_resp.status_code == 200
    body = put_resp.json()
    assert body["vault_exists"] is True
    assert body["encryption_mode"] == "DPAPI+Fernet"
    assert body["credentials"]["MODAL_TOKEN_ID"]["configured"] is True
    assert body["credentials"]["MODAL_TOKEN_ID"]["masked_suffix"] == "****7654"
    assert body["credentials"]["MODAL_TOKEN_SECRET"]["masked_suffix"] == "****4321"
    assert body["credentials"]["HF_TOKEN"]["masked_suffix"] == "****ABCD"

    # GET endpoint must NEVER leak plaintext
    get_resp = client.get("/api/vault/credentials", headers=headers)
    assert get_resp.status_code == 200
    raw_json = get_resp.text
    assert secret_id not in raw_json
    assert secret_key not in raw_json
    assert hf_secret not in raw_json

    # On-disk vault.enc must NEVER contain plaintext secrets
    vault_disk_text = settings.resolved_vault_path.read_text(encoding="utf-8")
    assert secret_id not in vault_disk_text
    assert secret_key not in vault_disk_text
    assert hf_secret not in vault_disk_text

    # Real DPAPI + Fernet decryption recovers exact values
    vault = CredentialVault(settings.resolved_vault_path)
    decrypted = vault.load_credentials()
    assert decrypted["MODAL_TOKEN_ID"] == secret_id
    assert decrypted["MODAL_TOKEN_SECRET"] == secret_key
    assert decrypted["HF_TOKEN"] == hf_secret


def test_secret_redacting_log_filter() -> None:
    """Logger filter redacts ak-, as-, hf_, rpa_, and ya29. tokens."""
    flt = SecretRedactingFilter()
    rec = logging.LogRecord(
        name="studio",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Secrets ak-11112222 as-33334444 hf_55556666 rpa_77778888 ya29.9999aaaa",
        args=(),
        exc_info=None,
    )
    assert flt.filter(rec) is True
    for prefix in ("ak-", "as-", "hf_", "rpa_", "ya29."):
        assert prefix not in str(rec.msg)


def test_vault_errors_do_not_expose_tokens_and_modal_client_closes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _, headers = _make_test_client(tmp_path)
    secret = "opaque-example-token"
    bad_payload = client.put(
        "/api/vault/credentials", headers=headers, json={"HF_TOKEN": {"input": secret}}
    )
    assert bad_payload.status_code == 422
    assert secret not in bad_payload.text

    sdk_client = Mock()
    from_credentials = Mock(return_value=sdk_client)
    workspace = Mock()
    workspace.hydrate.side_effect = ValueError(secret)
    monkeypatch.setattr(modal.Client, "from_credentials", from_credentials)
    monkeypatch.setattr(modal.Workspace, "from_context", Mock(return_value=workspace))
    failed_auth = client.post(
        "/api/vault/test-modal", headers=headers, json={"token_id": "id", "token_secret": secret}
    )
    assert failed_auth.json()["ok"] is False
    assert secret not in failed_auth.text
    sdk_client.close.assert_called_once()
    assert all(secret not in str(event) for event in client.app.state.db.fetch_events_since(0))


def test_kill_switch_reset_rejects_unverified_container_count(tmp_path: Path) -> None:
    client, _, headers = _make_test_client(
        tmp_path, orchestrator_kwargs={"cmd_runner": lambda *_: (0, "", "")}
    )
    db: StudioDatabase = client.app.state.db
    db.set_kill_switch_frozen(True)
    reset = client.post("/api/cloud/kill-switch/reset", headers=headers)
    assert reset.status_code == 409
    assert db.is_kill_switch_frozen()
    snapshot = client.get("/api/cloud/status?live=true", headers=headers)
    assert snapshot.json()["live_containers"] is None


def test_csrf_session_header_enforced_on_rest_and_websocket(tmp_path: Path) -> None:
    """All /api/* routes reject missing/invalid X-Studio-Session with 403; WS rejects invalid token."""
    client, _, headers = _make_test_client(tmp_path)

    for path in ("/api/health", "/api/presets", "/api/vault/credentials", "/api/cloud/status"):
        assert client.get(path).status_code == 403
        assert client.get(path, headers={"X-Studio-Session": "wrong-token"}).status_code == 403
        assert client.get(path, headers=headers).status_code == 200

    # Built-in presets seeded cleanly
    presets = client.get("/api/presets", headers=headers).json()
    preset_names = {p["name"] for p in presets}
    assert "Archival 45M + Oklab 10-bit" in preset_names
    assert "Canario 129f" in preset_names

    # WebSocket rejects bad token with 4403
    with pytest.raises(WebSocketDisconnect) as ws_exc:
        with client.websocket_connect("/ws/studio?last_seq=0&token=invalid"):
            pass
    assert ws_exc.value.code == 4403


def test_budget_guard_409_conflict_and_override_ack(tmp_path: Path) -> None:
    """POST /api/batches returns 409 when est_usd * 1.15 > max_usd_cap unless override ack is True."""
    client, _, headers = _make_test_client(tmp_path)
    db: StudioDatabase = client.app.state.db

    # Seed one 5-minute concert asset directly into media_assets
    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO media_assets (
                id, file_path, filename, duration_s, width, height,
                fps_num, fps_den, sar, dar, pix_fmt, codec_name,
                audio_codec, audio_channels, total_frames, segment_count_600f,
                ai_traffic_light, ai_notes, ffprobe_json, scanned_at
            ) VALUES (
                'ast_song01', 'C:\\videos\\song01.vob', 'song01.vob', 300.0, 720, 480,
                30000, 1001, '8:9', '4:3', 'yuv420p', 'mpeg2video',
                'ac3', 2, 8991, 15, 'AMARILLO', 'AC-3', '{}', '2026-12-08T00:00:00+00:00'
            )
            """
        )

    est = client.post(
        "/api/batches/estimate",
        headers=headers,
        json={
            "asset_ids": ["ast_song01"],
            "preset_id": "archival-45m-oklab-10bit",
            "max_usd_cap": 0.10,
        },
    )
    assert est.status_code == 200
    est_data = est.json()
    assert est_data["allowed"] is False
    assert est_data["http_status"] == 409

    # Creating batch without budget_override_ack -> 409 Conflict
    blocked = client.post(
        "/api/batches",
        headers=headers,
        json={
            "name": "Lote Bloqueado",
            "asset_ids": ["ast_song01"],
            "preset_id": "archival-45m-oklab-10bit",
            "max_usd_cap": 0.10,
            "budget_override_ack": False,
        },
    )
    assert blocked.status_code == 409
    assert blocked.json()["code"] == "BUDGET_EXCEEDED"
    assert blocked.json()["requires_override_ack"] is True

    # Creating batch WITH budget_override_ack -> 201 Created with 15 segments persisted
    allowed = client.post(
        "/api/batches",
        headers=headers,
        json={
            "name": "Lote Aprobado",
            "asset_ids": ["ast_song01"],
            "preset_id": "archival-45m-oklab-10bit",
            "max_usd_cap": 0.10,
            "budget_override_ack": True,
        },
    )
    assert allowed.status_code == 201
    batch = allowed.json()
    assert batch["budget_override_ack"] == 1
    assert len(batch["songs"]) == 1
    assert len(batch["songs"][0]["segments"]) == 15


def test_websocket_last_seq_replay_and_live_push(tmp_path: Path) -> None:
    """Connecting to /ws/studio?last_seq=2 replays seq>2 and receives subsequent live events."""
    client, settings, headers = _make_test_client(tmp_path)
    db: StudioDatabase = client.app.state.db

    for idx in range(1, 5):
        db.append_event(
            "log.line",
            {"tag": "STAGE-1", "level": "INFO", "message": f"evento-{idx}"},
            tag="STAGE-1",
        )

    ws_url = f"/ws/studio?last_seq=2&token={settings.session_token}"
    with client.websocket_connect(ws_url) as ws:
        ev3 = ws.receive_json()
        ev4 = ws.receive_json()
        assert ev3["seq"] == 3
        assert ev3["payload"]["message"] == "evento-3"
        assert ev4["seq"] == 4
        assert ev4["payload"]["message"] == "evento-4"

        # Trigger live event via vault update
        resp = client.put(
            "/api/vault/credentials",
            headers=headers,
            json={"HF_TOKEN": "hf_LiveEventCheck1234"},
        )
        assert resp.status_code == 200
        ev5 = ws.receive_json()
        assert ev5["seq"] == 5
        assert ev5["type"] == "log.line"


def test_kill_switch_endpoint_and_batch_recovery(tmp_path: Path) -> None:
    """Kill-Switch freezes SQLite queue, cancels calls, verifies live_containers==0, and blocks new batches."""
    cancelled_calls: list[str] = []
    poll_state = {"calls": 0}

    def fake_runner(cmd: list[str], timeout: float) -> tuple[int, str, str]:
        if cmd[:3] == ["modal", "container", "list"]:
            poll_state["calls"] += 1
            if poll_state["calls"] == 1:
                return (
                    0,
                    json.dumps(
                        [{"Container ID": "ta-LIVE01", "App Name": "concert-remaster-studio-v2"}]
                    ),
                    "",
                )
            return 0, "[]", ""
        return 0, "ok", ""

    spawned_counter = {"n": 0}

    def fake_spawn_canary() -> str:
        spawned_counter["n"] += 1
        return f"fc-canary-{spawned_counter['n']}"

    client, _, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "cmd_runner": fake_runner,
            "cancel_call_cb": lambda cid: cancelled_calls.append(cid),
            "spawn_canary_cb": fake_spawn_canary,
            "auto_watch": False,
        },
    )

    # Spawn a durable Canary 129f batch
    created = client.post(
        "/api/batches",
        headers=headers,
        json={
            "name": "Canario Live",
            "asset_ids": [],
            "preset_id": "canary-129f",
            "max_usd_cap": 0.40,
            "dispatch_cloud": True,
        },
    )
    assert created.status_code == 201
    batch = created.json()
    assert batch["songs"][0]["segments"][0]["modal_call_id"] == "fc-canary-1"

    # Trigger 4-stage Kill-Switch
    ks = client.post("/api/cloud/kill-switch", headers=headers)
    assert ks.status_code == 200
    report = ks.json()
    assert report["verified_zero"] is True
    assert report["live_containers"] == 0
    assert report["cancelled_call_ids"] == ["fc-canary-1"]
    assert report["stopped_container_ids"] == ["ta-LIVE01"]
    assert cancelled_calls == ["fc-canary-1"]

    # Frozen queue rejects new batches with 409
    blocked = client.post(
        "/api/batches",
        headers=headers,
        json={"name": "Blocked", "asset_ids": [], "preset_id": "canary-129f", "max_usd_cap": 0.40},
    )
    assert blocked.status_code == 409
    assert blocked.json()["code"] == "KILL_SWITCH_FROZEN"

    # Unfreeze queue and reconcile persisted batch via recovery.py
    reset = client.post("/api/cloud/kill-switch/reset", headers=headers)
    assert reset.status_code == 200
    assert reset.json()["kill_switch_frozen"] is False

    rec = reconcile_batch_state(
        client.app.state.db,
        client.app.state.vault,
        batch["id"],
        call_poller=lambda _cid: "done",
        volume_lister=lambda _bid: {"seg_0000.done.json"},
    )
    assert rec.reconciled_done == 1


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)
def test_library_scan_real_local_video_with_ffprobe(tmp_path: Path) -> None:
    """POST /api/library/scan probes real local media with ffprobe and persists metadata."""
    clip = tmp_path / "concert_sample.mkv"
    enc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=blue:s=320x240:r=30000/1001:d=0.5",
            "-c:v",
            "ffv1",
            str(clip),
        ],
        capture_output=True,
        check=False,
    )
    assert enc.returncode == 0

    client, _, headers = _make_test_client(tmp_path)
    resp = client.post("/api/library/scan", headers=headers, json={"paths": [str(clip)]})
    assert resp.status_code == 200
    assets = resp.json()
    assert len(assets) == 1
    assert assets[0]["filename"] == "concert_sample.mkv"
    assert assets[0]["width"] == 320
    assert assets[0]["height"] == 240
    assert assets[0]["fps_display"] == "30000/1001"
    assert assets[0]["segment_count_600f"] == 1
    assert assets[0]["ai_traffic_light"] == "VERDE"


@pytest.mark.skipif(sys.platform != "win32", reason="Windows Job Object requires win32")
def test_windows_job_object_kills_descendant_without_zombies() -> None:
    """WindowsJobGuard KILL_ON_JOB_CLOSE terminates child processes cleanly on parent exit."""
    script = (
        "import subprocess, sys, time; "
        "from apps.api.services.windows_job import WindowsJobGuard; "
        "g = WindowsJobGuard(); "
        "ok = g.attach_current_process(); "
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
        "print(f'{ok}:{child.pid}', flush=True); "
        "g.close()"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    line = proc.stdout.strip().splitlines()[0]
    attached_str, child_pid_str = line.split(":", 1)
    assert attached_str == "True"
    child_pid = int(child_pid_str)

    # Verify the sleeping grandchild process was terminated by Windows Job Object (0 zombies)
    check = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            f"if (Get-Process -Id {child_pid} -ErrorAction SilentlyContinue) {{ exit 1 }} else {{ exit 0 }}",
        ],
        capture_output=True,
        timeout=10,
        check=False,
    )
    assert check.returncode == 0, f"Grandchild PID {child_pid} survived Job Object close!"


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)
def test_canary_129f_uploads_real_video_and_downloads_mp4_atomically(tmp_path: Path) -> None:
    """ModalOrchestrator uploads real source video for canary_129f and downloads sealed MP4 atomically."""
    clip = tmp_path / "queen_live_dvd.mkv"
    enc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=160x120:rate=30000/1001",
            "-frames:v",
            "10",
            "-c:v",
            "ffv1",
            str(clip),
        ],
        capture_output=True,
        check=False,
    )
    assert enc.returncode == 0

    uploaded: list[tuple[Path, str]] = []
    spawn_payloads: list[dict] = []

    def fake_upload(local_p: Path, remote_p: str) -> None:
        uploaded.append((local_p, remote_p))

    def fake_spawn_canary(**kwargs) -> str:
        spawn_payloads.append(kwargs)
        return "fc-canary-real-01"

    sealed_bytes = b"\x00\x00\x00\x18ftypmp42" + b"0" * 512

    def fake_call_result(call_id: str) -> dict:
        assert call_id == "fc-canary-real-01"
        return {
            "status": "PASS",
            "verified_frames": 129,
            "remote_output_relpath": "canary/queen_live_dvd/queen_live_dvd_canary_129f.mp4",
            "peak_host_ram_gib": 3.42,
            "peak_vram_gb": 11.8,
        }

    client, settings, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "upload_file_cb": fake_upload,
            "spawn_canary_cb": fake_spawn_canary,
            "call_result_cb": fake_call_result,
            "download_stream_cb": lambda _rel: [sealed_bytes[:128], sealed_bytes[128:]],
        },
    )

    # 1. Scan real local clip into library
    scanned = client.post("/api/library/scan", headers=headers, json={"paths": [str(clip)]})
    assert scanned.status_code == 200
    asset_id = scanned.json()[0]["id"]

    # 2. Launch Canary 129f using the real library asset (no .pt files)
    launched = client.post(
        "/api/batches",
        headers=headers,
        json={
            "name": "Canario Real Queen",
            "asset_ids": [asset_id],
            "preset_id": "canary-129f",
            "max_usd_cap": 0.40,
            "dispatch_cloud": True,
        },
    )
    assert launched.status_code == 201
    batch = launched.json()
    assert len(uploaded) == 1
    assert uploaded[0][0] == clip.resolve()
    expected_input = f"canary/queen_live_dvd/input/{asset_id}/queen_live_dvd.mkv"
    assert uploaded[0][1] == expected_input
    assert spawn_payloads[0]["input_relpath"] == expected_input
    assert spawn_payloads[0]["stem"] == "queen_live_dvd"

    # 3. Collect finished canary via resume endpoint -> atomic download to local outputs/canary/
    resumed = client.post(f"/api/batches/{batch['id']}/resume", headers=headers)
    assert resumed.status_code == 200

    expected_local = (
        settings.resolved_outputs_dir / "canary" / "queen_live_dvd_canary_129f.mp4"
    )
    assert expected_local.is_file()
    assert expected_local.read_bytes() == sealed_bytes
    assert not list(expected_local.parent.glob("*.tmp"))

    updated_batch = client.get(f"/api/batches/{batch['id']}", headers=headers).json()
    assert updated_batch["status"] == "done"
    assert updated_batch["songs"][0]["output_mp4_path"] == str(expected_local)


def test_watcher_detects_remote_failure_and_marks_failed(tmp_path: Path) -> None:
    """Background watcher transitions RUNNING -> FAILED, redacts secrets, and frees slot S01."""
    poll_count = {"n": 0}

    def failing_call_result(call_id: str) -> dict:
        poll_count["n"] += 1
        if poll_count["n"] == 1:
            raise TimeoutError("still running")
        raise RuntimeError("Modal crash-loop with leaked ak-SecretToken99999")

    client, _, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "spawn_canary_cb": lambda **_: "fc-fail-01",
            "call_result_cb": failing_call_result,
            "watch_poll_interval_s": 0.02,
            "auto_watch": True,
        },
    )

    with client:
        resp = client.post(
            "/api/batches",
            headers=headers,
            json={
                "name": "Canario Fail Watcher",
                "asset_ids": [],
                "preset_id": "canary-129f",
                "max_usd_cap": 0.40,
                "dispatch_modal": True,
            },
        )
        assert resp.status_code == 201
        batch_id = resp.json()["id"]

        deadline = time.monotonic() + 3.0
        detail = {}
        while time.monotonic() < deadline:
            detail = client.get(f"/api/batches/{batch_id}", headers=headers).json()
            if detail["status"] == "failed":
                break
            time.sleep(0.03)

        assert detail["status"] == "failed"
        assert detail["error_message"] is not None
        assert "ak-SecretToken99999" not in detail["error_message"]
        assert detail["songs"][0]["status"] == "failed"

        # Slot S01 returned to idle
        cloud = client.get("/api/cloud/status", headers=headers).json()
        assert cloud["slots"][0]["status"] == "idle"


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)
def test_watcher_detects_success_auto_downloads_and_uses_staged_local_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Watcher streams logs, uses staged_local_path for GDRIVE_RCLONE, downloads & verifies MP4."""
    staged_clip = tmp_path / "staged_ssd" / "soda_premaster.mkv"
    staged_clip.parent.mkdir(parents=True, exist_ok=True)
    sealed_mp4 = tmp_path / "remote_sealed.mp4"

    for out_p, codec in ((staged_clip, "ffv1"), (sealed_mp4, "mpeg4")):
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=128x96:rate=30000/1001",
                "-frames:v",
                "8",
                "-c:v",
                codec,
                str(out_p),
            ],
            capture_output=True,
            check=False,
        )
        assert proc.returncode == 0

    sealed_bytes = sealed_mp4.read_bytes()
    uploaded: list[tuple[Path, str]] = []
    poll_count = {"n": 0}

    def fake_call_result(call_id: str) -> dict:
        poll_count["n"] += 1
        if poll_count["n"] == 1:
            raise TimeoutError("booting gpu")
        return {
            "status": "PASS",
            "verified_frames": 8,
            "remote_output_relpath": "canary/soda_premaster/soda_premaster_canary_129f.mp4",
            "peak_host_ram_gib": 2.9,
            "peak_vram_gb": 9.4,
        }

    async def fake_log_stream(call_id: str):
        yield "[CANARY-HW] sm=sm_120 frames=129"
        yield "[VAEEncode] fp16_conv3d=True starting..."

    client, settings, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "upload_file_cb": lambda lp, rp: uploaded.append((lp, rp)),
            "spawn_canary_cb": lambda **_: "fc-ok-01",
            "call_result_cb": fake_call_result,
            "download_stream_cb": lambda _rel: [sealed_bytes],
            "log_stream_cb": fake_log_stream,
            "verify_mp4_cb": lambda p: 8 if p.is_file() and p.stat().st_size > 0 else 0,
            "watch_poll_interval_s": 0.02,
            "auto_watch": True,
        },
    )

    # Seed GDRIVE_RCLONE asset where file_path is bogus but staged_local_path is the real SSD file
    db: StudioDatabase = client.app.state.db
    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO media_assets (
                id, file_path, filename, duration_s, width, height,
                fps_num, fps_den, sar, dar, pix_fmt, codec_name,
                audio_codec, audio_channels, total_frames, segment_count_600f,
                ai_traffic_light, ai_notes, ffprobe_json,
                source_type, remote_path, staged_local_path, scanned_at
            ) VALUES (
                'ast_gdrive_01', 'C:\\nonexistent\\should_not_use.mkv', 'soda_premaster.mkv',
                4.3, 128, 96, 30000, 1001, '1:1', '4:3', 'yuv420p', 'ffv1',
                'none', 0, 8, 1, 'VERDE', 'Staged', '{}',
                'GDRIVE_RCLONE', 'REMASTERS/soda_premaster.mkv', ?, '2026-12-08T00:00:00+00:00'
            )
            """,
            (str(staged_clip),),
        )

    with client:
        resp = client.post(
            "/api/batches",
            headers=headers,
            json={
                "name": "Canario Staged Watcher",
                "asset_ids": ["ast_gdrive_01"],
                "preset_id": "canary-129f",
                "max_usd_cap": 0.40,
                "dispatch_modal": True,
            },
        )
        assert resp.status_code == 201
        batch_id = resp.json()["id"]

        # Confirmed staged_local_path was uploaded directly (never nonexistent file_path)
        assert len(uploaded) == 1
        assert uploaded[0][0] == staged_clip

        deadline = time.monotonic() + 3.0
        detail = {}
        while time.monotonic() < deadline:
            detail = client.get(f"/api/batches/{batch_id}", headers=headers).json()
            if detail["status"] == "done":
                break
            time.sleep(0.03)

        assert detail["status"] == "done"
        expected_local = (
            settings.resolved_outputs_dir / "canary" / "soda_premaster_canary_129f.mp4"
        )
        assert detail["songs"][0]["output_mp4_path"] == str(expected_local)
        assert expected_local.is_file()

        # Verify remote logs and cost.tick were emitted to app_events
        events = db.fetch_events_since(0, limit=200)
        assert any(
            e["type"] == "log.line" and "[VAEEncode]" in str(e["payload"].get("message", ""))
            for e in events
        )
        assert any(e["type"] == "cost.tick" for e in events)

        # Verify POST /api/fs/reveal blocks paths outside outputs/staging and allows outputs_dir
        forbidden = client.post("/api/fs/reveal", headers=headers, json={"path": str(tmp_path)})
        assert forbidden.status_code == 403

        monkeypatch.setattr(subprocess, "Popen", Mock())
        allowed = client.post(
            "/api/fs/reveal", headers=headers, json={"path": str(expected_local)}
        )
        assert allowed.status_code == 200
        assert allowed.json()["revealed"] is True


def test_volume_dedup_skips_reupload_and_retry_on_failed_batch(tmp_path: Path) -> None:
    """Skip re-upload when identical file exists in Volume v2 and retry FAILED batch in 1 click."""
    clip = tmp_path / "queen_premaster.mkv"
    clip.write_bytes(b"real-video-payload-bytes-1234567890" * 10)
    clip_size = clip.stat().st_size

    uploaded_calls: list[tuple[Path, str]] = []
    remote_files: dict[str, list[tuple[str, int]]] = {}
    spawn_seq = {"n": 0}

    def fake_upload(local_p: Path, remote_p: str) -> None:
        uploaded_calls.append((local_p, remote_p))
        parent = remote_p.rsplit("/", 1)[0]
        remote_files.setdefault(parent, []).append((remote_p, local_p.stat().st_size))

    def fake_spawn(**kwargs) -> str:
        spawn_seq["n"] += 1
        return f"fc-retry-{spawn_seq['n']}"

    def fake_call_result(call_id: str) -> dict:
        if call_id == "fc-retry-1":
            raise RuntimeError("ModuleNotFoundError: simulated first failure")
        return {
            "status": "PASS",
            "verified_frames": 129,
            "remote_output_relpath": "canary/queen_premaster/queen_premaster_canary_129f.mp4",
            "peak_host_ram_gib": 3.1,
            "peak_vram_gb": 10.2,
        }

    client, settings, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "upload_file_cb": fake_upload,
            "volume_listdir_cb": lambda parent: remote_files.get(parent, []),
            "spawn_canary_cb": fake_spawn,
            "call_result_cb": fake_call_result,
            "cancel_call_cb": lambda _cid: None,
            "download_stream_cb": lambda _rel: [b"mp4-sealed-content-ok"],
            "verify_mp4_cb": lambda p: 129 if p.is_file() else 0,
            "watch_poll_interval_s": 0.02,
            "auto_watch": True,
        },
    )

    db: StudioDatabase = client.app.state.db
    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO media_assets (
                id, file_path, filename, duration_s, width, height,
                fps_num, fps_den, sar, dar, pix_fmt, codec_name,
                audio_codec, audio_channels, total_frames, segment_count_600f,
                ai_traffic_light, ai_notes, ffprobe_json,
                source_type, remote_path, staged_local_path, scanned_at
            ) VALUES (
                'ast_dedup_01', ?, 'queen_premaster.mkv', 4.3, 720, 480,
                30000, 1001, '8:9', '4:3', 'yuv420p', 'ffv1',
                'none', 0, 129, 1, 'VERDE', 'Staged', '{}',
                'GDRIVE_RCLONE', 'REMASTERS/queen_premaster.mkv', ?, '2026-12-08T00:00:00+00:00'
            )
            """,
            (str(clip), str(clip)),
        )

    with client:
        # 1st attempt uploads once and fails remotely
        created = client.post(
            "/api/batches",
            headers=headers,
            json={
                "name": "Canario Dedup Retry",
                "asset_ids": ["ast_dedup_01"],
                "preset_id": "canary-129f",
                "max_usd_cap": 0.40,
                "dispatch_modal": True,
            },
        )
        assert created.status_code == 201
        batch_id = created.json()["id"]
        assert len(uploaded_calls) == 1
        assert remote_files["canary/queen_premaster/input/ast_dedup_01"][0][1] == clip_size

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if client.get(f"/api/batches/{batch_id}", headers=headers).json()["status"] == "failed":
                break
            time.sleep(0.02)
        assert client.get(f"/api/batches/{batch_id}", headers=headers).json()["status"] == "failed"

        # 1-click Retry MUST skip re-upload because identical size already exists in Volume v2
        retried = client.post(f"/api/batches/{batch_id}/retry", headers=headers)
        assert retried.status_code == 200
        assert len(uploaded_calls) == 1  # ZERO second upload!
        assert client.post(f"/api/batches/{batch_id}/retry", headers=headers).status_code == 409
        assert spawn_seq["n"] == 2

        deadline = time.monotonic() + 3.0
        final_detail = {}
        while time.monotonic() < deadline:
            final_detail = client.get(f"/api/batches/{batch_id}", headers=headers).json()
            if final_detail["status"] == "done":
                break
            time.sleep(0.02)

        assert final_detail["status"] == "done"
        expected_mp4 = (
            settings.resolved_outputs_dir / "canary" / "queen_premaster_canary_129f.mp4"
        )
        assert expected_mp4.is_file()
        events = db.fetch_events_since(0, limit=200)
        assert any(
            "Video ya presente en Volume v2, omitiendo subida" in str(e["payload"].get("message", ""))
            for e in events
        )


def test_partial_dispatch_blocks_retry_until_previous_calls_cancel(tmp_path: Path) -> None:
    clip = tmp_path / "input.mkv"
    clip.write_bytes(b"staged input")
    launches: list[int] = []
    cancelled: list[str] = []
    uploads: dict[str, int] = {}
    allow_cancel = False
    retry_spawning = threading.Event()
    release_retry = threading.Event()

    def spawn(_batch_id: str, segment: int, _width: int, _height: int) -> str:
        launches.append(segment)
        if len(launches) == 2:
            raise RuntimeError("simulated dispatcher failure")
        if len(launches) == 3:
            retry_spawning.set()
            assert release_retry.wait(timeout=5)
        return f"fc-{len(launches)}"

    def cancel(call_id: str) -> None:
        if not allow_cancel:
            raise RuntimeError("simulated cancellation failure")
        cancelled.append(call_id)

    client, _, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "spawn_segment_cb": spawn,
            "cancel_call_cb": cancel,
            "upload_file_cb": lambda path, remote: uploads.update({remote: path.stat().st_size}),
            "volume_listdir_cb": lambda _: list(uploads.items()),
            "auto_watch": False,
        },
    )
    db: StudioDatabase = client.app.state.db
    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO media_assets (id, file_path, filename, total_frames, duration_s, scanned_at)
            VALUES ('ast-partial', ?, 'input.mkv', 601, 21, '2026-12-08')
            """,
            (str(clip),),
        )

    failed = client.post("/api/batches", headers=headers, json={
        "name": "Partial", "asset_ids": ["ast-partial"], "dispatch_cloud": True,
    })
    assert failed.status_code == 502
    batch_id = failed.json()["batch_id"]
    retry_url = f"/api/batches/{batch_id}/retry"
    assert client.post(retry_url, headers=headers).status_code == 409
    detail = client.get(f"/api/batches/{batch_id}", headers=headers).json()
    assert detail["songs"][0]["segments"][0]["modal_call_id"] == "fc-1"
    assert launches == [0, 1]

    allow_cancel = True
    with client, concurrent.futures.ThreadPoolExecutor() as pool:
        retry = pool.submit(client.post, retry_url, headers=headers)
        try:
            assert retry_spawning.wait(timeout=5)
            assert client.post(retry_url, headers=headers).status_code == 409
        finally:
            release_retry.set()
        assert retry.result(timeout=5).status_code == 200
    assert cancelled == ["fc-1"]
    assert launches == [0, 1, 0, 1]


def test_custom_cinema_finish_presets_crud_dispatch_and_brand_assets(tmp_path: Path) -> None:
    """CRUD custom finish presets, resolve base_preset + overrides on Modal dispatch, and serve studio icon/logo."""
    canary_calls: list[dict[str, object]] = []
    segment_calls: list[dict[str, object]] = []

    def _spawn_canary(**kwargs: object) -> str:
        canary_calls.append(dict(kwargs))
        return "fc-custom-canary-01"

    def _spawn_segment(
        batch_id: str,
        seg_idx: int,
        width: int,
        height: int,
        *,
        cinema_finish_preset: str = "",
        cinema_finish_overrides: dict | None = None,
    ) -> str:
        segment_calls.append(
            {
                "batch_id": batch_id,
                "seg_idx": seg_idx,
                "width": width,
                "height": height,
                "cinema_finish_preset": cinema_finish_preset,
                "cinema_finish_overrides": cinema_finish_overrides,
            }
        )
        return f"fc-custom-seg-{seg_idx}"

    client, _, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "spawn_canary_cb": _spawn_canary,
            "spawn_segment_cb": _spawn_segment,
            "upload_file_cb": lambda _src, _dst: None,
            "prepare_stage1_cb": lambda *_a: {},
            "auto_watch": False,
        },
    )

    # 1. Initial GET returns 5 factory presets
    init_resp = client.get("/api/cinema-finish/presets", headers=headers)
    assert init_resp.status_code == 200
    assert len(init_resp.json()) == 5
    assert all(item["is_custom"] is False for item in init_resp.json())

    # 2. Reject overwriting a built-in factory preset name
    bad_resp = client.post(
        "/api/cinema-finish/presets",
        headers=headers,
        json={
            "name": "Micro-Detalle CAS + Cine",
            "base_preset": "Micro-Detalle CAS + Cine",
            "overrides": {"cas_sharpness": 0.65},
        },
    )
    assert bad_resp.status_code == 400

    # 3. Create custom preset "Soda Live Cine"
    create_resp = client.post(
        "/api/cinema-finish/presets",
        headers=headers,
        json={
            "name": "Soda Live Cine",
            "base_preset": "Micro-Detalle CAS + Cine",
            "overrides": {
                "cas_sharpness": 0.56,
                "soft_toe": 0.004,
                "filmic_contrast": 1.11,
                "temperature": 0.08,
                "oklab_vibrance": 0.16,
                "grain_strength_luma": 0.014,
            },
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    preset_id = created["preset_id"]
    assert preset_id.startswith("cfp_")
    assert created["is_custom"] is True
    assert created["name"] == "Soda Live Cine"
    assert created["base_preset"] == "Micro-Detalle CAS + Cine"

    # 4. Upsert same name updates in place with HTTP 200
    update_resp = client.post(
        "/api/cinema-finish/presets",
        headers=headers,
        json={
            "name": "Soda Live Cine",
            "base_preset": "Cine Orgánico + Grano 35mm",
            "overrides": {"filmic_contrast": 1.14, "grain_strength_luma": 0.018},
        },
    )
    assert update_resp.status_code == 200
    updated = update_resp.json()
    assert updated["preset_id"] == preset_id
    assert updated["base_preset"] == "Cine Orgánico + Grano 35mm"
    assert updated["overrides"] == {"filmic_contrast": 1.14, "grain_strength_luma": 0.018}

    # 5. GET lists 5 factory + 1 custom preset
    list_resp = client.get("/api/cinema-finish/presets", headers=headers)
    assert list_resp.status_code == 200
    items = list_resp.json()
    assert len(items) == 6
    custom_items = [i for i in items if i["is_custom"]]
    assert len(custom_items) == 1
    assert custom_items[0]["name"] == "Soda Live Cine"

    # 6. Register dummy local clip and launch both Canary & Production using custom preset name
    clip = tmp_path / "soda_live.mkv"
    clip.write_bytes(b"fake-video")
    db: StudioDatabase = client.app.state.db
    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO media_assets (id, file_path, filename, total_frames, duration_s, sar, dar, scanned_at)
            VALUES ('ast-soda', ?, 'soda_live.mkv', 300, 10.0, '8:9', '4:3', '2026-12-09')
            """,
            (str(clip),),
        )

    est_resp = client.post(
        "/api/batches/estimate",
        headers=headers,
        json={
            "asset_ids": ["ast-soda"],
            "preset_id": "canary-129f",
            "max_usd_cap": 0.40,
            "cinema_finish_preset": "Soda Live Cine",
        },
    )
    assert est_resp.status_code == 200
    assert est_resp.json()["cinema_finish_preset"] == "Soda Live Cine"
    assert est_resp.json()["cinema_finish_base_preset"] == "Cine Orgánico + Grano 35mm"
    assert est_resp.json()["cinema_finish_overrides"] == {
        "filmic_contrast": 1.14,
        "grain_strength_luma": 0.018,
    }

    canary_launch = client.post(
        "/api/batches",
        headers=headers,
        json={
            "name": "Canario Soda Custom",
            "asset_ids": ["ast-soda"],
            "preset_id": "canary-129f",
            "max_usd_cap": 0.40,
            "dispatch_cloud": True,
            "cinema_finish_preset": "Soda Live Cine",
        },
    )
    assert canary_launch.status_code == 201
    assert len(canary_calls) == 1
    assert canary_calls[0]["cinema_finish_preset"] == "Cine Orgánico + Grano 35mm"
    assert canary_calls[0]["cinema_finish_overrides"] == {
        "filmic_contrast": 1.14,
        "grain_strength_luma": 0.018,
    }
    assert canary_calls[0]["sar"] == "8:9"
    assert canary_calls[0]["dar"] == "4:3"

    prod_launch = client.post(
        "/api/batches",
        headers=headers,
        json={
            "name": "Produccion Soda Custom",
            "asset_ids": ["ast-soda"],
            "preset_id": "archival-45m-oklab-10bit",
            "max_usd_cap": 10.0,
            "dispatch_cloud": True,
            "cinema_finish_preset": "Soda Live Cine",
        },
    )
    assert prod_launch.status_code == 201
    assert len(segment_calls) == 1
    assert segment_calls[0]["cinema_finish_preset"] == "Cine Orgánico + Grano 35mm"
    assert segment_calls[0]["cinema_finish_overrides"] == {
        "filmic_contrast": 1.14,
        "grain_strength_luma": 0.018,
    }

    for invalid in (
        {"name": "  "},
        {"name": "Cine Organico + Grano 35mm"},
        {"name": "Invalid", "overrides": {"cas_sharpness": 1.2}},
        {"name": "Invalid", "overrides": {"lut_blend": "0.4"}},
        {"name": "Invalid", "overrides": {"lut_path": "custom.cube"}},
    ):
        assert client.post("/api/cinema-finish/presets", headers=headers, json=invalid).status_code == 400

    batch_id = prod_launch.json()["id"]
    changed = client.post(
        "/api/cinema-finish/presets",
        headers=headers,
        json={"name": "Soda Live Cine", "overrides": {"lut_blend": 1.0}},
    )
    assert changed.status_code == 200

    # 7. DELETE removes custom preset cleanly
    del_resp = client.delete(f"/api/cinema-finish/presets/{preset_id}", headers=headers)
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert client.delete(f"/api/cinema-finish/presets/{preset_id}", headers=headers).status_code == 404
    assert len(client.get("/api/cinema-finish/presets", headers=headers).json()) == 5

    with client.app.state.db.write_tx() as conn:
        conn.execute("UPDATE batches SET status = 'failed' WHERE id = ?", (batch_id,))
        conn.execute("UPDATE segments SET status = 'failed' WHERE song_id IN (SELECT id FROM songs WHERE batch_id = ?)", (batch_id,))
    retried = client.post(f"/api/batches/{batch_id}/retry", headers=headers)
    assert retried.status_code == 200, retried.text
    assert len(segment_calls) == 2
    assert segment_calls[1]["cinema_finish_preset"] == segment_calls[0]["cinema_finish_preset"]
    assert segment_calls[1]["cinema_finish_overrides"] == segment_calls[0]["cinema_finish_overrides"]

    # 8. Brand assets served cleanly for Edge --app taskbar/titlebar icon
    ico_resp = client.get("/favicon.ico")
    assert ico_resp.status_code == 200
    assert ico_resp.content[:4] == b"\x00\x00\x01\x00"
    svg_resp = client.get("/studio-logo.svg")
    assert svg_resp.status_code == 200
    assert b"<svg" in svg_resp.content


def test_studio_cleanup_endpoints_protect_active_batches_and_preserve_disk_files(
    tmp_path: Path,
) -> None:
    """Hito 2.2B cleanup endpoints enforce 409 on active batches, purge caches, and keep source files."""
    client, _settings, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "auto_watch": False,
            "spawn_canary_cb": lambda **_: "fc-cleanup-active",
            "upload_file_cb": lambda _src, _dst: None,
        },
    )
    db = client.app.state.db
    extractor = client.app.state.frame_extractor

    # Create dummy source/output files on disk to verify ZERO video file deletion
    src_active = tmp_path / "source_active.mkv"
    src_idle = tmp_path / "source_idle.mkv"
    src_orphan = tmp_path / "source_orphan.mkv"
    out_done_mp4 = tmp_path / "master_done.mp4"
    qa_report_json = tmp_path / "master_done_qa_report.json"
    for p in (src_active, src_idle, src_orphan, out_done_mp4):
        p.write_bytes(b"fake-video-bytes-untouched")
    qa_report_json.write_text('{"verdict":"PASS"}', encoding="utf-8")

    now = "2026-12-09T12:00:00+00:00"
    with db.write_tx() as conn:
        for aid, fp in (
            ("ast-active", src_active),
            ("ast-idle", src_idle),
            ("ast-orphan", src_orphan),
        ):
            conn.execute(
                """
                INSERT INTO media_assets (
                    id, file_path, filename, duration_s, width, height, fps_num, fps_den,
                    sar, dar, pix_fmt, codec_name, audio_codec, audio_channels,
                    total_frames, segment_count_600f, ai_traffic_light, ai_notes, ffprobe_json, scanned_at
                ) VALUES (?, ?, ?, 120.0, 720, 480, 30000, 1001, '8:9', '4:3', 'yuv420p', 'ffv1', 'pcm_s24le', 2,
                          3600, 6, 'VERDE', 'OK', '{}', ?)
                """,
                (aid, str(fp), fp.name, now),
            )
        conn.execute(
            """
            INSERT INTO batches (id, name, preset_id, status, created_at, updated_at)
            VALUES ('bat-active', 'Activo', 'canary-129f', 'running', ?, ?),
                   ('bat-done', 'Terminado', 'canary-129f', 'done', ?, ?),
                   ('bat-failed', 'Fallido', 'canary-129f', 'failed', ?, ?)
            """,
            (now, now, now, now, now, now),
        )
        conn.execute(
            """
            INSERT INTO songs (id, batch_id, asset_id, status, output_mp4_path, qa_report_path, created_at, updated_at)
            VALUES ('sng-active', 'bat-active', 'ast-active', 'running', NULL, NULL, ?, ?),
                   ('sng-done', 'bat-done', 'ast-idle', 'done', ?, ?, ?, ?),
                   ('sng-failed', 'bat-failed', 'ast-idle', 'failed', NULL, NULL, ?, ?)
            """,
            (now, now, str(out_done_mp4), str(qa_report_json), now, now, now, now),
        )

    # 1. Seed FrameExtractor RAM caches and test POST /api/viewer/cache/clear (filtered & global)
    import torch

    with extractor._lock:
        extractor._cache[(str(out_done_mp4.resolve()), 0, 1800, 1200, 0.0, "30000/1001")] = b"RIFF0000WEBP"
        extractor._rgb_cache[(str(out_done_mp4.resolve()), 1, 1, 0, 1800, 1200, 0.0, "30000/1001")] = torch.zeros(3, 2, 2)
        extractor._rgb_fast_cache[(str(src_idle.resolve()), 1, 1, 0, 900, 600, 0.0, "30000/1001")] = torch.zeros(3, 2, 2)
        extractor._cache[(str(src_active.resolve()), 0, 1800, 1200, 0.0, "30000/1001")] = b"RIFF0000WEBP"

    clear_song_cache = client.post(
        "/api/viewer/cache/clear",
        headers=headers,
        params={"song_id": "sng-done"},
    )
    assert clear_song_cache.status_code == 200
    assert clear_song_cache.json()["removed_entries"]["total"] == 3
    assert extractor.cache_size() == 1  # src_active cache entry untouched

    clear_all_cache = client.post("/api/viewer/cache/clear", headers=headers)
    assert clear_all_cache.status_code == 200
    assert clear_all_cache.json()["removed_entries"]["total"] == 1
    assert extractor.cache_size() == 0

    # 2. DELETE /api/qa/{song_id}: blocks active (409), clears completed QA entry in SQLite
    assert client.delete("/api/qa/sng-active", headers=headers).status_code == 409
    qa_del = client.delete("/api/qa/sng-done", headers=headers)
    assert qa_del.status_code == 200
    assert qa_del.json()["deleted"] is True
    assert qa_del.json()["removed_report"] is False
    assert qa_report_json.exists()
    assert out_done_mp4.is_file()  # Master MP4 preserved on disk!
    assert src_idle.is_file()      # Original source preserved on disk!
    with db.read_conn() as conn:
        row = conn.execute("SELECT output_mp4_path, qa_report_path FROM songs WHERE id = 'sng-done'").fetchone()
        assert row["output_mp4_path"] is None
        assert row["qa_report_path"] is None

    # 3. DELETE /api/batches/{batch_id} & POST /api/batches/clear-history (409 on active batch)
    assert client.delete("/api/batches/bat-active", headers=headers).status_code == 409
    del_failed = client.delete("/api/batches/bat-failed", headers=headers)
    assert del_failed.status_code == 200
    assert del_failed.json()["deleted"] is True

    assert client.post("/api/batches/clear-history", headers=headers).status_code == 409
    assert client.post("/api/library/clear", headers=headers).status_code == 409
    assert client.delete("/api/library/songs/ast-active", headers=headers).status_code == 409
    assert {b["id"] for b in client.get("/api/batches", headers=headers).json()} == {
        "bat-active", "bat-done",
    }

    with db.write_tx() as conn:
        conn.execute("UPDATE batches SET status = 'QUEUED' WHERE id = 'bat-active'")
    assert client.post("/api/batches/clear-history", headers=headers).status_code == 409
    assert client.post("/api/library/clear", headers=headers).status_code == 409
    assert client.delete("/api/batches/bat-active", headers=headers).status_code == 409

    with db.write_tx() as conn:
        conn.execute("UPDATE batches SET status = 'done' WHERE id = 'bat-active'")
    clear_hist = client.post("/api/batches/clear-history", headers=headers)
    assert clear_hist.status_code == 200
    assert clear_hist.json()["deleted_batches"] == 2

    assert client.delete("/api/library/songs/ast-orphan", headers=headers).status_code == 200
    clear_lib = client.post("/api/library/clear", headers=headers)
    assert clear_lib.status_code == 200
    assert clear_lib.json()["deleted_assets"] == 2
    assert all(path.is_file() for path in (src_idle, src_active, src_orphan, out_done_mp4))
    assert client.get("/api/library/assets", headers=headers).json() == []

    # 5. POST /api/monitor/logs/clear clears app_events and emits console.cleared
    db.append_event("log.line", {"tag": "GPU", "message": "linea historica 1"}, tag="GPU")
    db.append_event("log.line", {"tag": "GPU", "message": "linea historica 2"}, tag="GPU")
    clear_logs = client.post("/api/monitor/logs/clear", headers=headers)
    assert clear_logs.status_code == 200
    assert clear_logs.json()["cleared"] is True
    assert clear_logs.json()["deleted_events"] >= 2
    events_after = db.fetch_events_since(0)
    assert len(events_after) == 1
    assert events_after[0]["type"] == "console.cleared"


def test_hito22c_cancel_force_delete_and_clear_stuck_on_running_and_queued_batches(
    tmp_path: Path,
) -> None:
    """Cancel & DELETE ?force=true work on RUNNING/QUEUED batches; without force returns 409."""
    cancelled_calls: list[str] = []
    client, _settings, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "auto_watch": False,
            "cancel_call_cb": lambda cid: cancelled_calls.append(cid),
            "cmd_runner": lambda _cmd, _timeout: (0, "[]", ""),
        },
    )
    db = client.app.state.db
    src_video = tmp_path / "live_concert_source.mkv"
    src_video.write_bytes(b"original-user-video-must-survive")
    now = "2026-12-09T14:00:00+00:00"

    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO media_assets (
                id, file_path, filename, duration_s, width, height, fps_num, fps_den,
                sar, dar, pix_fmt, codec_name, audio_codec, audio_channels,
                total_frames, segment_count_600f, ai_traffic_light, ai_notes, ffprobe_json, scanned_at
            ) VALUES ('ast-22c', ?, 'live_concert_source.mkv', 180.0, 720, 480, 30000, 1001, '8:9', '4:3',
                      'yuv420p', 'ffv1', 'pcm_s24le', 2, 5400, 9, 'VERDE', 'OK', '{}', ?)
            """,
            (str(src_video), now),
        )
        conn.execute(
            """
            INSERT INTO batches (id, name, preset_id, status, created_at, updated_at)
            VALUES ('bat-run', 'Running Lote', 'canary-129f', 'running', ?, ?),
                   ('bat-q1', 'Queued Lote 1', 'canary-129f', 'queued', ?, ?),
                   ('bat-q2', 'Queued Lote 2', 'canary-129f', 'queued', ?, ?)
            """,
            (now, now, now, now, now, now),
        )
        conn.execute(
            """
            INSERT INTO songs (id, batch_id, asset_id, status, created_at, updated_at)
            VALUES ('sng-run', 'bat-run', 'ast-22c', 'running', ?, ?),
                   ('sng-q1', 'bat-q1', 'ast-22c', 'queued', ?, ?),
                   ('sng-q2', 'bat-q2', 'ast-22c', 'queued', ?, ?)
            """,
            (now, now, now, now, now, now),
        )
        conn.execute(
            """
            INSERT INTO segments (id, song_id, batch_id, segment_index, status, slot_index, modal_call_id)
            VALUES ('seg-run', 'sng-run', 'bat-run', 0, 'running', 1, 'fc-live-999'),
                   ('seg-q1', 'sng-q1', 'bat-q1', 0, 'queued', 1, NULL),
                   ('seg-q2', 'sng-q2', 'bat-q2', 0, 'queued', 1, NULL)
            """
        )

    # Without force=true, active RUNNING and QUEUED batches still return 409 Conflict
    assert client.delete("/api/batches/bat-run", headers=headers).status_code == 409
    assert client.delete("/api/batches/bat-q1", headers=headers).status_code == 409

    # POST /api/batches/{id}/cancel cancels live modal_call_id & marks batch canceled
    cancel_resp = client.post("/api/batches/bat-run/cancel", headers=headers)
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["status"] == "canceled"
    assert cancelled_calls == ["fc-live-999"]

    # DELETE /api/batches/{id}?force=true cancels & removes QUEUED batch cleanly (source intact!)
    force_del_q1 = client.delete("/api/batches/bat-q1?force=true", headers=headers)
    assert force_del_q1.status_code == 200
    assert force_del_q1.json()["deleted"] is True
    assert force_del_q1.json()["forced"] is True
    assert src_video.is_file()

    # POST /api/batches/clear-stuck purges remaining stuck QUEUED + canceled history when 0 live
    clear_stuck = client.post("/api/batches/clear-stuck", headers=headers)
    assert clear_stuck.status_code == 200
    body = clear_stuck.json()
    assert "bat-q2" in body["cleared_stuck_batches"]
    assert body["deleted_inactive_batches"] >= 1
    assert client.get("/api/batches", headers=headers).json() == []
    assert src_video.is_file()


def test_hito22c_upload_timeout_and_failure_mark_batch_failed_and_log_error(
    tmp_path: Path,
) -> None:
    """Timeout or exception during SUBIENDO_VOLUME marks batch failed and writes [STAGE-1] [ERROR]."""
    clip = tmp_path / "timeout_clip.mkv"
    clip.write_bytes(b"\x00" * 4096)

    def _slow_upload(_src: Path, _dst: str) -> None:
        time.sleep(0.35)

    client, _settings, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "auto_watch": False,
            "upload_file_cb": _slow_upload,
            "spawn_canary_cb": lambda **_: "fc-never-reached",
            "canary_upload_timeout_s": 0.08,
        },
    )
    db = client.app.state.db
    now = "2026-12-09T14:05:00+00:00"
    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO media_assets (
                id, file_path, filename, duration_s, width, height, fps_num, fps_den,
                sar, dar, pix_fmt, codec_name, audio_codec, audio_channels,
                total_frames, segment_count_600f, ai_traffic_light, ai_notes, ffprobe_json, scanned_at
            ) VALUES ('ast-to', ?, 'timeout_clip.mkv', 60.0, 720, 480, 30000, 1001, '8:9', '4:3',
                      'yuv420p', 'ffv1', 'pcm_s24le', 2, 1800, 3, 'VERDE', 'OK', '{}', ?)
            """,
            (str(clip), now),
        )

    resp = client.post(
        "/api/batches",
        headers=headers,
        json={
            "name": "Canario Timeout Test",
            "asset_ids": ["ast-to"],
            "preset_id": "canary-129f",
            "max_usd_cap": 0.40,
            "dispatch_cloud": True,
        },
    )
    assert resp.status_code == 504
    batch_id = resp.json()["batch_id"]

    detail = client.get(f"/api/batches/{batch_id}", headers=headers).json()
    assert detail["status"] == "failed"
    assert "Timeout" in str(detail["error_message"])
    events = db.fetch_events_since(0)
    assert any(
        ev["type"] == "log.line"
        and ev["tag"] == "STAGE-1"
        and "[STAGE-1] [ERROR]" in str(ev["payload"].get("message", ""))
        for ev in events
    )


def test_hito22c_uploading_phase_reports_zero_active_gpus_until_modal_call_id(
    tmp_path: Path,
) -> None:
    """A batch in local SUBIENDO_VOLUME reports 0 active GPUs until modal_call_id is assigned."""
    client, _settings, headers = _make_test_client(tmp_path, orchestrator_kwargs={"auto_watch": False})
    orch = client.app.state.orchestrator
    db = client.app.state.db
    now = "2026-12-09T14:10:00+00:00"

    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO media_assets (
                id, file_path, filename, duration_s, width, height, fps_num, fps_den,
                sar, dar, pix_fmt, codec_name, audio_codec, audio_channels,
                total_frames, segment_count_600f, ai_traffic_light, ai_notes, ffprobe_json, scanned_at
            ) VALUES ('ast-up', 'C:/dummy.mkv', 'dummy.mkv', 60.0, 720, 480, 30000, 1001, '8:9', '4:3',
                      'yuv420p', 'ffv1', 'pcm_s24le', 2, 1800, 3, 'VERDE', 'OK', '{}', ?)
            """,
            (now,),
        )
        conn.execute(
            "INSERT INTO batches (id, name, preset_id, status, created_at, updated_at) "
            "VALUES ('bat-up', 'Uploading Test', 'canary-129f', 'queued', ?, ?)",
            (now, now),
        )
        conn.execute(
            "INSERT INTO songs (id, batch_id, asset_id, status, created_at, updated_at) "
            "VALUES ('sng-up', 'bat-up', 'ast-up', 'queued', ?, ?)",
            (now, now),
        )
        conn.execute(
            "INSERT INTO segments (id, song_id, batch_id, segment_index, status, slot_index, modal_call_id) "
            "VALUES ('seg-up', 'sng-up', 'bat-up', 0, 'queued', 1, NULL)"
        )

    # Simulate active local SUBIENDO_VOLUME phase
    orch._batch_phases["bat-up"] = "SUBIENDO_VOLUME"
    orch._batch_started_mono["bat-up"] = time.monotonic()

    assert orch.active_gpu_count() == 0
    slots = orch.get_gpu_slots()
    assert slots[0].status == "uploading"
    assert slots[0].phase == "SUBIENDO_VOLUME (LOCAL)"
    assert slots[0].modal_call_id is None
    assert sum(1 for s in slots if s.status in ("running", "sealing")) == 0

    # Once modal_call_id is persisted & phase moves to INFERENCIA_VSR -> 1 active GPU
    with db.write_tx() as conn:
        conn.execute(
            "UPDATE segments SET status = 'running', modal_call_id = 'fc-real-gpu-1' WHERE id = 'seg-up'"
        )
    orch._batch_phases["bat-up"] = "INFERENCIA_VSR"
    assert orch.active_gpu_count() == 1
    slots_live = orch.get_gpu_slots()
    assert slots_live[0].status == "running"
    assert slots_live[0].modal_call_id == "fc-real-gpu-1"


def test_hito22c_canary_estimate_is_realistic_and_dedup_skips_second_upload(
    tmp_path: Path,
) -> None:
    """Canary estimate must reflect fixed Blackwell startup (>= $0.05, < $0.40) and dedup skips re-upload."""
    uploaded_paths: list[str] = []
    existing_remote: dict[str, int] = {}

    def _fake_upload(local_p: Path, remote_p: str) -> None:
        uploaded_paths.append(remote_p)
        existing_remote[remote_p.strip("/")] = local_p.stat().st_size

    def _fake_listdir(parent: str) -> list[tuple[str, int]]:
        prefix = parent.strip("/")
        return [
            (k, sz)
            for k, sz in existing_remote.items()
            if k.startswith(prefix)
        ]

    client, _settings, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "auto_watch": False,
            "upload_file_cb": _fake_upload,
            "volume_listdir_cb": _fake_listdir,
            "spawn_segment_cb": lambda *_a, **_kw: "fc-dedup-seg",
            "prepare_stage1_cb": lambda *_a: {"ok": True},
        },
    )

    # 1. Canary estimate within the expected Blackwell range.
    est_resp = client.post(
        "/api/batches/estimate",
        headers=headers,
        json={
            "asset_ids": [],
            "preset_id": "canary-129f",
            "max_usd_cap": 0.40,
        },
    )
    assert est_resp.status_code == 200
    est = est_resp.json()["estimate"]
    assert est_resp.json()["allowed"] is True
    assert 0.11 <= est["estimated_usd"] <= 0.145, f"Unexpected canary estimate: {est['estimated_usd']}"
    assert est["gpu_seconds_billable"] >= 110.0
    assert est["buffered_usd"] <= 0.40

    # 2. Full-song deduplication in Modal Volume v2 skips second upload (0 MB subidos)
    clip = tmp_path / "full_song.mkv"
    clip.write_bytes(b"concert-video-content-12345" * 200)
    now = "2026-12-09T14:15:00+00:00"
    with client.app.state.db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO media_assets (
                id, file_path, filename, duration_s, width, height, fps_num, fps_den,
                sar, dar, pix_fmt, codec_name, audio_codec, audio_channels,
                total_frames, segment_count_600f, ai_traffic_light, ai_notes, ffprobe_json, scanned_at
            ) VALUES ('ast-full', ?, 'full_song.mkv', 20.0, 720, 480, 30000, 1001, '8:9', '4:3',
                      'yuv420p', 'ffv1', 'pcm_s24le', 2, 600, 1, 'VERDE', 'OK', '{}', ?)
            """,
            (str(clip), now),
        )

    for run_idx in range(2):
        r = client.post(
            "/api/batches",
            headers=headers,
            json={
                "name": f"Dedup Run {run_idx}",
                "asset_ids": ["ast-full"],
                "preset_id": "archival-45m-oklab-10bit",
                "max_usd_cap": 10.0,
                "dispatch_cloud": True,
            },
        )
        assert r.status_code == 201

    assert len(uploaded_paths) == 1
    assert uploaded_paths[0].startswith("inputs/cache/")
    events = client.app.state.db.fetch_events_since(0)
    assert any("Origen ya cacheado en Modal Volume v2 (0 MB subidos)" in str(e["payload"]) for e in events)


@pytest.mark.parametrize("interruption", ["timeout", "cancel"])
def test_canary_trim_kills_and_removes_partial_output(
    interruption: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    original_wait_for = asyncio.wait_for

    async def exercise() -> None:
        entered = asyncio.Event()
        reaped = asyncio.Event()

        class Process:
            returncode = None

            async def wait(self):
                if self.returncode is None:
                    entered.set()
                    await asyncio.Future()
                reaped.set()
                return self.returncode

            def kill(self):
                self.returncode = -9

        async def start(*cmd, **kwargs):
            assert cmd[cmd.index("-ss") + 1] == "1.234568"
            Path(cmd[-1]).write_bytes(b"partial video")
            return Process()

        monkeypatch.setattr(asyncio, "create_subprocess_exec", start)
        if interruption == "timeout":
            async def fast_timeout(awaitable, timeout):
                assert timeout == 45
                return await original_wait_for(awaitable, timeout=0.01)

            monkeypatch.setattr(asyncio, "wait_for", fast_timeout)

        task = asyncio.create_task(
            ModalOrchestrator._trim_local_canary_clip(tmp_path / "original.mkv", start_sec=1.2345678)
        )
        await entered.wait()
        if interruption == "cancel":
            task.cancel()
        with pytest.raises(TimeoutError if interruption == "timeout" else asyncio.CancelledError):
            await task
        assert reaped.is_set()
        assert list(tmp_path.iterdir()) == []

    asyncio.run(exercise())


@pytest.mark.parametrize("canary", [True, False])
def test_force_delete_blocks_dispatch_after_upload_returns(
    canary: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    spawn = Mock(return_value="fc-late")
    stage1 = Mock()
    source = tmp_path / "user-original.mkv"
    source.write_bytes(b"original" * 512)
    scratch = tmp_path / "scratch"
    clip = scratch / "clip.mp4"

    async def fake_trim(src, *, start_sec, fps):
        assert src == source
        scratch.mkdir()
        clip.write_bytes(b"clip")
        return clip

    def upload(path: Path, remote: str) -> None:
        assert path == (clip if canary else source)
        entered.set()
        assert release.wait(timeout=10)

    original_dispatch = ModalOrchestrator._spawn_segments_durable

    def tracked_dispatch(self, **kwargs):
        try:
            return original_dispatch(self, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(ModalOrchestrator, "_trim_local_canary_clip", staticmethod(fake_trim))
    monkeypatch.setattr(ModalOrchestrator, "_spawn_segments_durable", tracked_dispatch)
    client, _, headers = _make_test_client(tmp_path, orchestrator_kwargs={
        "auto_watch": False, "upload_file_cb": upload, "spawn_canary_cb": spawn,
        "spawn_segment_cb": spawn, "prepare_stage1_cb": stage1, "canary_trim_threshold_bytes": 1024,
    })
    db = client.app.state.db
    with db.write_tx() as conn:
        conn.execute(
            """INSERT INTO media_assets (
                id, file_path, filename, duration_s, width, height, fps_num, fps_den,
                sar, dar, pix_fmt, codec_name, audio_codec, audio_channels, total_frames,
                segment_count_600f, ai_traffic_light, ai_notes, ffprobe_json, scanned_at
            ) VALUES ('ast-race', ?, 'original.mkv', 20.0, 720, 480, 30000, 1001, '8:9',
                      '4:3', 'yuv420p', 'ffv1', 'pcm_s24le', 2, 600, 1, 'VERDE', 'OK', '{}', ?)""",
            (str(source), "2026-12-09T14:05:00+00:00"),
        )

    with client, concurrent.futures.ThreadPoolExecutor() as pool:
        pending = pool.submit(client.post, "/api/batches", headers=headers, json={
            "asset_ids": ["ast-race"],
            "preset_id": "canary-129f" if canary else "archival-45m-oklab-10bit",
            "max_usd_cap": 0.40 if canary else 10.0, "dispatch_cloud": True,
        })
        try:
            assert entered.wait(timeout=8)
            batch_id = client.get("/api/batches", headers=headers).json()[0]["id"]
            result = client.delete(f"/api/batches/{batch_id}?force=true", headers=headers)
            assert result.status_code == 200, result.text
            assert pending.result(timeout=5).status_code == 409
            assert client.get(f"/api/batches/{batch_id}", headers=headers).status_code == 404
        finally:
            release.set()
        assert finished.wait(timeout=5)
    spawn.assert_not_called()
    stage1.assert_not_called()
    assert source.is_file()
    assert not scratch.exists()

@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="FFmpeg required")
def test_canary_viewer_samples_same_frames_at_original_offset_and_trim_zero(tmp_path: Path) -> None:
    from fractions import Fraction

    import torch

    from core.qa_lab.frame_extractor import FrameExtractor

    fps = Fraction(30000, 1001)
    width, height = 32, 24
    source = tmp_path / "numbered-frames.mkv"
    # Non-repeating adjacent luma values make any one-frame slip observable after encoding.
    frames = b"".join(bytes([32 + (index * 61) % 176]) * (width * height * 3) for index in range(175))
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0", "-c:v", "ffv1", str(source)],
        input=frames, check=True,
    )
    extractor = FrameExtractor(prefetch_radius=0)
    try:
        for offset in (0.734592, 1.001049):
            loop_factory = asyncio.ProactorEventLoop if sys.platform == "win32" else None
            with asyncio.Runner(loop_factory=loop_factory) as runner:
                clip = runner.run(ModalOrchestrator._trim_local_canary_clip(source, start_sec=offset, fps=fps))
            try:
                for index in (0, 1, 12, 65, 128):
                    params = {
                        "target_w": width, "target_h": height, "fps": fps, "index_from_start": True,
                    }
                    a = extractor.extract_frame_rgb_fp32(source, index, start_sec=offset, **params)
                    b = extractor.extract_frame_rgb_fp32(clip, index, start_sec=0.0, **params)
                    torch.testing.assert_close(a, b, atol=0.02, rtol=0)
            finally:
                clip.unlink()
                clip.parent.rmdir()
    finally:
        extractor.close()


def test_startup_version_change_drains_orphan_queues_and_cancels_modal_calls(tmp_path: Path) -> None:
    """Changing code fingerprint on startup cancels orphan batches/calls cleanly."""
    app_data = tmp_path / "app_data"
    settings = StudioSettings(session_token="tok-v1", app_data_dir=app_data)
    cancelled_calls: list[str] = []

    app_v1 = create_app(
        settings,
        orchestrator_kwargs={
            "spawn_canary_cb": lambda **_: "fc-orphan-99",
            "auto_watch": False,
        },
        code_fingerprint="v1:aaaa",
    )
    headers = {"X-Studio-Session": "tok-v1"}
    with TestClient(app_v1) as c1:
        r = c1.post(
            "/api/batches",
            headers=headers,
            json={
                "name": "Lote Huerfano",
                "asset_ids": [],
                "preset_id": "canary-129f",
                "max_usd_cap": 0.40,
                "dispatch_modal": True,
            },
        )
        assert r.status_code == 201
        batch_id = r.json()["id"]
        assert r.json()["status"] == "running"

    # Restart with new code fingerprint -> must drain queues automatically on lifespan startup
    app_v2 = create_app(
        settings,
        orchestrator_kwargs={
            "cancel_call_cb": lambda cid: cancelled_calls.append(cid),
            "auto_watch": False,
        },
        code_fingerprint="v2:bbbb",
    )
    with TestClient(app_v2) as c2:
        detail = c2.get(f"/api/batches/{batch_id}", headers=headers).json()
        assert detail["status"] == "canceled"
        assert detail["songs"][0]["status"] == "canceled"
        assert detail["songs"][0]["segments"][0]["status"] == "cancelled"
        assert "fc-orphan-99" in cancelled_calls

        events = app_v2.state.db.fetch_events_since(0)
        assert any(
            "Cola detenida automaticamente" in str(ev["payload"].get("message", ""))
            for ev in events
        )
        assert app_v2.state.db.get_setting("code_fingerprint") == "v2:bbbb"


def test_cloud_redeploy_endpoint_drains_queues_before_modal_deploy(tmp_path: Path) -> None:
    """POST /api/cloud/redeploy must drain active queues/calls BEFORE running modal deploy."""
    events_order: list[str] = []

    def fake_runner(cmd: list[str], _timeout: float) -> tuple[int, str, str]:
        if "list" in cmd:
            events_order.append("verify-zero")
            return 0, "[]", ""
        events_order.append("deploy:" + " ".join(cmd[-2:]))
        return 0, "Deployed concert-remaster-studio-v2", ""

    client, _, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "spawn_canary_cb": lambda **_: "fc-pre-redeploy-1",
            "cancel_call_cb": lambda cid: events_order.append(f"cancel:{cid}"),
            "cmd_runner": fake_runner,
            "auto_watch": False,
        },
    )
    with client:
        r = client.post(
            "/api/batches",
            headers=headers,
            json={
                "name": "Lote Pre-Redeploy",
                "asset_ids": [],
                "preset_id": "canary-129f",
                "max_usd_cap": 0.40,
                "dispatch_modal": True,
            },
        )
        assert r.status_code == 201
        batch_id = r.json()["id"]

        dep = client.post("/api/cloud/redeploy", headers=headers)
        assert dep.status_code == 200
        body = dep.json()
        assert body["deployed"] is True
        assert body["drain"]["canceled_batches_count"] == 1
        assert body["drain"]["modal_calls_canceled"] == 1
        assert events_order[:2] == ["cancel:fc-pre-redeploy-1", "verify-zero"]
        assert any(e.startswith("deploy:deploy ") and e.endswith("modal_app.py") for e in events_order)

        detail = client.get(f"/api/batches/{batch_id}", headers=headers).json()
        assert detail["status"] == "canceled"


def test_auto_redeploy_once_on_app_not_found_and_safe_deploy_script(tmp_path: Path) -> None:
    """Dispatch auto-redeploys once on App not found; ops/safe_deploy.py drains, verifies 0, deploys."""
    from ops.safe_deploy import run_safe_deploy

    spawn_attempts = {"n": 0}
    deploy_cmds: list[list[str]] = []

    def spawn_with_initial_not_found(**_kwargs) -> str:
        spawn_attempts["n"] += 1
        if spawn_attempts["n"] == 1:
            raise modal.exception.NotFoundError("App 'concert-remaster-studio-v2' not found")
        return "fc-after-autoredeploy-01"

    def fake_runner(cmd: list[str], _timeout: float) -> tuple[int, str, str]:
        deploy_cmds.append(list(cmd))
        if "list" in cmd:
            return 0, "[]", ""
        return 0, "Deployed OK", ""

    client, settings, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "spawn_canary_cb": spawn_with_initial_not_found,
            "cmd_runner": fake_runner,
            "auto_watch": False,
        },
    )
    with client:
        r = client.post(
            "/api/batches",
            headers=headers,
            json={
                "name": "Canario Auto-Redeploy",
                "asset_ids": [],
                "preset_id": "canary-129f",
                "max_usd_cap": 0.40,
                "dispatch_modal": True,
            },
        )
        assert r.status_code == 201
        assert spawn_attempts["n"] == 2
        assert any("deploy" in c for c in deploy_cmds)

    # Now run ops/safe_deploy.py against the same SQLite DB with an active batch -> drains + verifies 0 + deploys
    safe_cancelled: list[str] = []
    safe_cmds: list[list[str]] = []

    def safe_runner(cmd: list[str], _timeout: float) -> tuple[int, str, str]:
        safe_cmds.append(list(cmd))
        if "list" in cmd:
            return 0, "[]", ""
        return 0, "Safe deploy OK", ""

    report = asyncio.run(
        run_safe_deploy(
            settings=settings,
            reason="actualizacion/redespliegue",
            cmd_runner=safe_runner,
            cancel_call_cb=lambda cid: safe_cancelled.append(cid),
            poll_interval_s=0.0,
        )
    )
    assert report["deployed"] is True
    assert report["live_containers_before_deploy"] == 0
    assert report["drain"]["canceled_batches_count"] == 1
    assert "fc-after-autoredeploy-01" in safe_cancelled
    assert any("list" in c for c in safe_cmds)
    assert any("deploy" in c for c in safe_cmds)


@pytest.mark.parametrize("raised_directly", [False, True])
def test_watcher_cancels_call_immediately_on_modal_init_failure(tmp_path: Path, raised_directly: bool) -> None:
    """Cancel both graph-reported and directly raised Modal startup failures."""
    cancelled: list[str] = []
    diagnostic = "cannot mount volume on non-empty path: '/work'"

    def call_result(_cid):
        if raised_directly:
            raise RuntimeError(diagnostic)
        raise TimeoutError("pending")

    client, _, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "spawn_canary_cb": lambda **_: "fc-init-fail-1",
            "call_result_cb": call_result,
            "call_health_cb": lambda cid: f"{diagnostic} ({cid})",
            "cancel_call_cb": lambda cid: cancelled.append(cid),
            "watch_poll_interval_s": 0.02,
            "auto_watch": True,
        },
    )
    with client:
        r = client.post(
            "/api/batches",
            headers=headers,
            json={
                "name": "Canario Init Fail",
                "asset_ids": [],
                "preset_id": "canary-129f",
                "max_usd_cap": 0.40,
                "dispatch_modal": True,
            },
        )
        assert r.status_code == 201
        batch_id = r.json()["id"]

        deadline = time.monotonic() + 3.0
        detail = {}
        while time.monotonic() < deadline:
            detail = client.get(f"/api/batches/{batch_id}", headers=headers).json()
            if detail["status"] == "failed":
                break
            time.sleep(0.03)

        assert detail["status"] == "failed"
        assert "cannot mount volume" in (detail.get("error_message") or "")
        assert "fc-init-fail-1" in cancelled


def test_cinema_finish_preset_propagates_in_estimate_and_batch_create(tmp_path: Path) -> None:
    """Verify selected cinema_finish_preset propagates accurately to /estimate and POST /api/batches."""
    client, _, headers = _make_test_client(tmp_path, orchestrator_kwargs={"auto_watch": False})
    preset_name = "Micro-Detalle CAS + Cine"

    est = client.post(
        "/api/batches/estimate",
        headers=headers,
        json={
            "asset_ids": [],
            "preset_id": "canary-129f",
            "max_usd_cap": 0.40,
            "cinema_finish_preset": preset_name,
        },
    )
    assert est.status_code == 200
    assert est.json()["cinema_finish_preset"] == preset_name
    assert est.json()["cinema_finish_base_preset"] == preset_name

    created = client.post(
        "/api/batches",
        headers=headers,
        json={
            "name": "Canario CAS",
            "asset_ids": [],
            "preset_id": "canary-129f",
            "max_usd_cap": 0.40,
            "dispatch_cloud": False,
            "cinema_finish_preset": preset_name,
        },
    )
    assert created.status_code == 201
    assert created.json()["cinema_finish_preset"] == preset_name



def test_redeploy_waits_for_zero_and_redacts_exact_vault_values(tmp_path: Path, monkeypatch) -> None:
    commands = []
    reports = iter([
        '[{"Container ID":"ta-busy","App Name":"concert-remaster-studio-v2"}]', '[]',
    ])
    secret = "opaque fixture credential"

    def run(cmd, timeout):
        commands.append(cmd[1:])
        if cmd[1:3] == ["container", "list"]:
            return 0, next(reports), ""
        if cmd[1] == "deploy":
            return 1, "", f"Provider rejected {secret}"
        return 0, "", ""

    client, _, headers = _make_test_client(tmp_path, orchestrator_kwargs={"cmd_runner": run, "auto_watch": False})
    monkeypatch.setattr(client.app.state.vault, "get_modal_subprocess_env", lambda: {"MODAL_TOKEN_SECRET": secret})
    result = client.post("/api/cloud/redeploy", headers=headers)
    assert result.status_code == 502
    assert secret not in result.text
    assert "Provider rejected [REDACTED]" in result.json()["detail"]
    assert [cmd[:2] if cmd[0] == "container" else cmd[:1] for cmd in commands] == [
        ["container", "list"], ["container", "stop"], ["container", "list"], ["deploy"],
    ]
    assert secret not in str(client.app.state.db.fetch_events_since(0))


def test_normal_restart_preserves_running_batches(tmp_path: Path) -> None:
    settings = StudioSettings(session_token="restart-test", app_data_dir=tmp_path / "data")
    app = create_app(settings, code_fingerprint="same-build", orchestrator_kwargs={"auto_watch": False})
    db = app.state.db
    db.set_setting("code_fingerprint", "same-build")
    with db.write_tx() as conn:
        conn.execute(
            "INSERT INTO batches (id, name, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            ("bat-recover", "Recovery", "running", "2026-12-09", "2026-12-09"),
        )
    watcher = Mock()
    app.state.orchestrator.start_watchers_for_running_batches = watcher
    with TestClient(app):
        watcher.assert_called_once()
        with db.read_conn() as conn:
            assert conn.execute("SELECT status FROM batches WHERE id = 'bat-recover'").fetchone()[0] == "running"


@pytest.mark.parametrize(("message", "deploys", "spawns"), [
    ("App 'concert-remaster-studio-v2' not found", 1, 2),
    ("Function 'canary_129f' not found", 0, 1),
])
def test_autodeploy_has_one_attempt_and_requires_missing_app(
    tmp_path: Path, message: str, deploys: int, spawns: int,
) -> None:
    spawn = Mock(side_effect=modal.exception.NotFoundError(message))

    def run(cmd, timeout):
        return (0, "[]", "") if "list" in cmd else (0, "Deployed", "")

    cli = Mock(side_effect=run)
    client, _, headers = _make_test_client(tmp_path, orchestrator_kwargs={
        "spawn_canary_cb": spawn, "cmd_runner": cli, "auto_watch": False,
    })
    response = client.post("/api/batches", headers=headers, json={
        "preset_id": "canary-129f", "max_usd_cap": 0.40, "dispatch_cloud": True,
    })
    assert response.status_code == 502, response.text
    assert message in response.json()["detail"]
    assert spawn.call_count == spawns
    assert sum(call.args[0][1] == "deploy" for call in cli.call_args_list) == deploys


def test_modal_cli_subprocesses_inject_utf8_env_and_encoding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from core.vsr_cloud import kill_switch as ks_mod
    from ops.safe_deploy import run_safe_deploy

    captured_calls: list[dict] = []
    spawn = Mock(side_effect=[
        modal.exception.NotFoundError("App 'concert-remaster-studio-v2' not found"), "fc-utf8-after-deploy",
    ])

    def fake_subprocess_run(cmd, **kwargs):
        captured_calls.append({"cmd": list(cmd), **kwargs})
        stdout = "[]"
        if cmd[1:3] == ["container", "logs"]:
            stdout = "Error: inicialización falló ✓"
        elif cmd[1] == "deploy":
            stdout = "Despliegue terminado ✓"
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setenv("PYTHONIOENCODING", "cp1252")
    monkeypatch.setenv("PYTHONUTF8", "0")
    monkeypatch.setattr(ks_mod.subprocess, "run", fake_subprocess_run)
    client, settings, headers = _make_test_client(tmp_path, orchestrator_kwargs={
        "auto_watch": False, "spawn_canary_cb": spawn, "cancel_call_cb": lambda _cid: None,
    })
    orch: ModalOrchestrator = client.app.state.orchestrator

    deployment = client.post("/api/cloud/redeploy", headers=headers)
    assert deployment.status_code == 200
    assert deployment.json()["output"] == "Despliegue terminado ✓"
    assert orch.poll_live_container_count() == 0
    assert orch._startup_log_detail("ta-utf8") == "Error: inicialización falló ✓"

    auto_deployment = client.post("/api/batches", headers=headers, json={
        "preset_id": "canary-129f", "max_usd_cap": 0.40, "dispatch_cloud": True,
    })
    assert auto_deployment.status_code == 201
    assert spawn.call_count == 2

    stopped = client.post("/api/cloud/kill-switch", headers=headers)
    assert stopped.status_code == 200
    assert stopped.json()["verified_zero"] is True
    report = asyncio.run(run_safe_deploy(settings=settings, poll_interval_s=0))
    assert report["deployed"] is True

    assert sum(call["cmd"][1] == "deploy" for call in captured_calls) == 3
    assert any(call["cmd"][1:3] == ["app", "stop"] for call in captured_calls)
    assert any(call["cmd"][1:3] == ["container", "logs"] for call in captured_calls)
    for call in captured_calls:
        assert call["env"]["PYTHONUTF8"] == "1"
        assert call["env"]["PYTHONIOENCODING"] == "utf-8"
        assert call["encoding"] == "utf-8"
        assert call["errors"] == "replace"


def test_modal_cli_decodes_utf8_and_replaces_invalid_bytes() -> None:
    from core.vsr_cloud.kill_switch import _default_cmd_runner

    rc, stdout, stderr = _default_cmd_runner([
        sys.executable, "-c",
        "import os,sys; print(os.environ['PYTHONUTF8'], sys.stdout.encoding); "
        "sys.stdout.flush(); sys.stdout.buffer.write(bytes([0xe2, 0x9c, 0x93, 0xff])); "
        "sys.stderr.buffer.write(bytes([0xc3, 0xb1, 0xff]))",
    ], 5.0)
    assert rc == 0
    assert stdout.splitlines() == ["1 utf-8", "✓�"]
    assert stderr == "ñ�"


def test_kill_switch_redacts_opaque_modal_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    from core.vsr_cloud.kill_switch import KillSwitchExecutor

    token_id = "opaque id fixture"
    token_secret = "opaque secret fixture"
    monkeypatch.setenv("MODAL_TOKEN_ID", token_id)
    report = KillSwitchExecutor(
        modal_env={"MODAL_TOKEN_SECRET": token_secret},
        cmd_runner=lambda _cmd, _timeout: (1, "", f"{token_id} · {token_secret} · falló"),
        max_poll_attempts=1,
    ).execute()
    payload = report.model_dump_json()
    assert token_id not in payload
    assert token_secret not in payload
    assert "[REDACTED] · [REDACTED] · falló" in payload


@pytest.mark.parametrize("fail", [False, True])
def test_safe_deploy_prints_to_legacy_console(
    fail: bool, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from io import BytesIO, TextIOWrapper

    from ops import safe_deploy

    class LegacyConsole(TextIOWrapper):
        def reconfigure(self, *args, **kwargs):
            raise OSError("stream encoding is fixed")

    async def deploy(**kwargs):
        if fail:
            raise RuntimeError("Falló ✓ opaque credential fixture")
        return {
            "drain": {"message": "Cola detenida ✓"}, "app_name": "concierto",
            "live_containers_before_deploy": 0,
        }

    out = BytesIO()
    stdout = LegacyConsole(out, encoding="cp1252", errors="strict", write_through=True)
    stderr = LegacyConsole(out, encoding="cp1252", errors="strict", write_through=True)
    monkeypatch.setenv("MODAL_TOKEN_SECRET", "opaque credential fixture")
    monkeypatch.setattr(safe_deploy, "run_safe_deploy", deploy)
    with monkeypatch.context() as console:
        console.setattr(sys, "stdout", stdout)
        console.setattr(sys, "stderr", stderr)
        assert safe_deploy.main([]) == int(fail)
    printed = out.getvalue().decode("cp1252")
    assert r"\u2713" in printed
    assert ("Falló" if fail else "Cola detenida") in printed
    if fail:
        assert "[REDACTED]" in printed
        assert "opaque credential fixture" not in printed


def test_canary_completion_updates_daily_spend_in_studio_state_and_audio_only_remux(
    tmp_path: Path,
) -> None:
    """Completing a canary updates /api/studio/state spent_today_usd; Solo Audio + Remux runs at $0.00."""
    import math

    import numpy as np

    from core.audio_master import AUDIO_SAMPLE_RATE, write_wav_float32

    # 1. Canary completion updates daily spend immediately in /api/studio/state and /api/cloud/status
    client, _, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "spawn_canary_cb": lambda **_: "fc-spend-01",
            "call_result_cb": lambda _cid: {
                "status": "PASS",
                "verified_frames": 129,
                "remote_output_relpath": "canary/spend_test/spend_test_canary_129f.mp4",
                "elapsed_s": 78.0,
                "peak_host_ram_gib": 2.9,
                "peak_vram_gb": 10.1,
            },
            "download_stream_cb": lambda _rel: [b"mp4-bytes-ok"],
            "verify_mp4_cb": lambda p: 129 if p.is_file() else 0,
            "watch_poll_interval_s": 0.02,
            "auto_watch": True,
        },
    )

    with client:
        st_before = client.get("/api/studio/state", headers=headers)
        assert st_before.status_code == 200
        assert st_before.json()["spent_today_usd"] == 0.0

        created = client.post(
            "/api/batches",
            headers=headers,
            json={
                "name": "Canario Spend Check",
                "asset_ids": [],
                "preset_id": "canary-129f",
                "max_usd_cap": 0.40,
                "dispatch_modal": True,
            },
        )
        assert created.status_code == 201
        batch_id = created.json()["id"]

        deadline = time.monotonic() + 3.0
        detail = {}
        while time.monotonic() < deadline:
            detail = client.get(f"/api/batches/{batch_id}", headers=headers).json()
            if detail["status"] == "done":
                break
            time.sleep(0.02)

        assert detail["status"] == "done"
        assert detail["actual_usd"] > 0.05

        st_after = client.get("/api/studio/state", headers=headers).json()
        assert st_after["spent_today_usd"] > 0.05
        assert abs(st_after["spent_today_usd"] - detail["actual_usd"]) < 1e-4

        cloud_after = client.get("/api/cloud/status", headers=headers).json()
        assert abs(cloud_after["spent_today_usd"] - detail["actual_usd"]) < 1e-4

        # 2. Solo Audio + Remux ($0.00) with real synthetic MKV if ffmpeg is available
        if shutil.which("ffmpeg") and shutil.which("ffprobe"):
            n = AUDIO_SAMPLE_RATE * 2
            t = np.arange(n, dtype=np.float64) / float(AUDIO_SAMPLE_RATE)
            tone = 0.4 * np.sin(2.0 * math.pi * 440.0 * t)
            sig = np.stack([tone, tone], axis=1).astype(np.float32)
            sig[AUDIO_SAMPLE_RATE // 2, :] = 0.85
            wav_p = write_wav_float32(tmp_path / "audio_only_src.wav", sig, AUDIO_SAMPLE_RATE)
            mkv_p = tmp_path / "audio_only_src.mkv"
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-f", "lavfi", "-i", "testsrc2=size=320x180:rate=30:duration=2",
                    "-i", str(wav_p),
                    "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "pcm_s24le",
                    str(mkv_p),
                ],
                check=True,
            )
            scan = client.post(
                "/api/library/scan",
                headers=headers,
                json={"paths": [str(mkv_p)]},
            )
            assert scan.status_code == 200
            asset_id = scan.json()[0]["id"]

            remux_resp = client.post(
                "/api/batches/audio-only-remux",
                headers=headers,
                json={
                    "asset_ids": [asset_id],
                    "audio_profile": "dsp_clasico",
                    "deliverables": ["mkv_flac", "mp4_aac"],
                    "name": "Test Solo Audio",
                },
            )
            assert remux_resp.status_code == 200, remux_resp.text
            body = remux_resp.json()
            assert body["cost_usd"] == 0.0
            assert body["batch"]["status"] == "done"
            assert body["batch"]["audio_profile"] == "dsp_clasico"
            sync_info = body["audio_sync_results"][0]
            assert sync_info["passed"] is True
            assert abs(sync_info["offset_ms"]) < 5.0
            assert Path(sync_info["mkv_flac_path"]).is_file()
            assert Path(sync_info["mp4_aac_path"]).is_file()



def test_daily_ledger_deduplicates_calls_and_uses_local_calendar_day(tmp_path: Path) -> None:
    from datetime import UTC, datetime, timedelta
    from datetime import time as clock_time

    db = StudioDatabase(tmp_path / "ledger.sqlite3")
    start = datetime.combine(datetime.now().astimezone().date(), clock_time.min).astimezone(UTC)
    with db.write_tx() as conn:
        for value, stamp in ((12.0, start - timedelta(minutes=5)), (99.0, start + timedelta(days=2))):
            conn.execute(
                "INSERT INTO cost_ledger (provider,stage,usd_amount,recorded_at) VALUES ('modal','canary',?,?)",
                (value, stamp.isoformat()),
            )
    for call, inserted in (("fc-first", True), ("fc-first", False), ("fc-retry", True)):
        assert db.record_cost_entry_once(
            provider="modal", stage="canary", segment_id="seg-1", usd_amount=0.0953,
            meta={"modal_call_id": call},
        ) is inserted
    assert db.get_spent_today_usd() == pytest.approx(0.1906)


def test_local_audio_cancel_cleans_scratch_and_never_invokes_modal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from apps.api.services import modal_orchestrator

    source = tmp_path / "original.mkv"
    source.write_bytes(b"original")
    scratch_dirs: list[Path] = []
    entered = threading.Event()
    release = threading.Event()

    def paused_master(_source, folder, **kwargs):
        scratch_dirs.append(folder)
        (folder / "partial.wav").write_bytes(b"partial")
        entered.set()
        assert release.wait(timeout=8)
        raise RuntimeError("interrupted mastering")

    monkeypatch.setattr(modal_orchestrator, "run_audio_mastering_pipeline", paused_master)
    client, _, headers = _make_test_client(tmp_path, orchestrator_kwargs={"auto_watch": False})
    cloud = Mock(side_effect=AssertionError("unexpected Modal access"))
    monkeypatch.setattr(client.app.state.vault, "modal_client", cloud)
    db = client.app.state.db
    with db.write_tx() as conn:
        conn.execute(
            """INSERT INTO media_assets (
                id, file_path, filename, duration_s, width, height, fps_num, fps_den,
                sar, dar, pix_fmt, codec_name, audio_codec, audio_channels, total_frames,
                segment_count_600f, ai_traffic_light, ai_notes, ffprobe_json, scanned_at
            ) VALUES ('ast-audio', ?, 'original.mkv', 20.0, 720, 480, 30000, 1001, '8:9',
                      '4:3', 'yuv420p', 'ffv1', 'pcm_s24le', 2, 600, 1, 'VERDE', 'OK', '{}', ?)""",
            (str(source), "2026-12-09T14:05:00+00:00"),
        )
    url = "/api/batches/audio-only-remux"
    payload = {"asset_ids": ["ast-audio"], "audio_profile": "purista"}
    assert client.post(url, json=payload).status_code == 403
    with client, concurrent.futures.ThreadPoolExecutor() as pool:
        pending = pool.submit(client.post, url, headers=headers, json=payload)
        try:
            assert entered.wait(timeout=5)
            batch_id = client.get("/api/batches", headers=headers).json()[0]["id"]
            response = client.delete(f"/api/batches/{batch_id}?force=true", headers=headers)
            assert response.status_code == 200, response.text
            assert pending.result(timeout=5).status_code == 409
        finally:
            release.set()
        deadline = time.monotonic() + 5
        while scratch_dirs[0].exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not scratch_dirs[0].exists()
    cloud.assert_not_called()
    assert source.read_bytes() == b"original"
    assert db.get_spent_today_usd() == 0


@pytest.mark.parametrize(("action", "missing"), [("retry", True), ("resume", False)])
def test_canary_persists_input_relpath_reuploads_if_missing_on_retry_and_guards_empty(
    tmp_path: Path, action: str, missing: bool,
) -> None:
    """Persist canary input_relpath in SQLite, re-run STAGE-1 if absent on retry, and guard empty locally."""
    clip = tmp_path / "live_trim_source.mkv"
    clip.write_bytes(b"canary-real-bytes-0123456789" * 16)

    uploaded_calls: list[tuple[Path, str]] = []
    remote_files: dict[str, list[tuple[str, int]]] = {}
    spawn_payloads: list[dict] = []

    def fake_upload(local_p: Path, remote_p: str) -> None:
        uploaded_calls.append((local_p, remote_p))
        parent = remote_p.rsplit("/", 1)[0]
        remote_files.setdefault(parent, []).append((remote_p, local_p.stat().st_size))

    def fake_spawn(**kwargs) -> str:
        spawn_payloads.append(dict(kwargs))
        return f"fc-canary-rel-{len(spawn_payloads)}"

    def fake_call_result(call_id: str) -> dict:
        if call_id == "fc-canary-rel-1":
            raise RuntimeError("Simulated worker failure on attempt 1")
        return {
            "status": "PASS",
            "verified_frames": 129,
            "remote_output_relpath": "canary/live_canary_source/live_canary_source_canary_129f.mp4",
        }

    client, _, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "upload_file_cb": fake_upload,
            "volume_listdir_cb": lambda parent: remote_files.get(parent, []),
            "spawn_canary_cb": fake_spawn,
            "call_result_cb": fake_call_result,
            "cancel_call_cb": lambda _cid: None,
            "download_stream_cb": lambda _rel: [b"mp4-sealed-ok"],
            "verify_mp4_cb": lambda p: 129 if p.is_file() else 0,
            "watch_poll_interval_s": 0.02,
            "auto_watch": True,
        },
    )
    db: StudioDatabase = client.app.state.db
    orch: ModalOrchestrator = client.app.state.orchestrator

    # Local pre-guard rejects empty input_relpath without touching Modal GPU
    with pytest.raises(ValueError, match="input_relpath"):
        orch._invoke_canary_spawn(client=None, canary_kwargs={"input_relpath": ""})

    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO media_assets (
                id, file_path, filename, duration_s, width, height,
                fps_num, fps_den, sar, dar, pix_fmt, codec_name,
                audio_codec, audio_channels, total_frames, segment_count_600f,
                ai_traffic_light, ai_notes, ffprobe_json, scanned_at
            ) VALUES (
                'ast_canary_rel_01', ?, 'live_canary_source.mkv', 4.3, 720, 480,
                30000, 1001, '8:9', '4:3', 'yuv420p', 'ffv1',
                'none', 0, 129, 1, 'VERDE', 'OK', '{}', '2026-12-09T00:00:00+00:00'
            )
            """,
            (str(clip),),
        )

    with client:
        created = client.post(
            "/api/batches",
            headers=headers,
            json={
                "name": "Canario Input Relpath",
                "asset_ids": ["ast_canary_rel_01"],
                "preset_id": "canary-129f",
                "canary_start_sec": 0.25,
                "max_usd_cap": 0.40,
                "dispatch_modal": True,
            },
        )
        assert created.status_code == 201
        batch_id = created.json()["id"]
        assert created.json()["vae_accel_mode"] == "eager"
        assert len(uploaded_calls) == 1
        persisted_rel = spawn_payloads[0]["input_relpath"]
        assert persisted_rel

        with db.read_conn() as conn:
            row = conn.execute(
                "SELECT input_relpath FROM songs WHERE batch_id = ?", (batch_id,)
            ).fetchone()
            assert row is not None and row["input_relpath"] == persisted_rel

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            if client.get(f"/api/batches/{batch_id}", headers=headers).json()["status"] == "failed":
                break
            time.sleep(0.02)
        assert client.get(f"/api/batches/{batch_id}", headers=headers).json()["status"] == "failed"

        if missing:
            remote_files.clear()
        else:
            clip.unlink()
        retried = client.post(f"/api/batches/{batch_id}/{action}", headers=headers)
        assert retried.status_code == 200
        assert len(uploaded_calls) == (2 if missing else 1)
        assert len(spawn_payloads) == 2
        assert spawn_payloads[1]["input_relpath"] == persisted_rel
        assert spawn_payloads[1]["start_sec"] == spawn_payloads[0]["start_sec"] == 0.25


def test_safe_deploy_streams_live_lines_with_utf8_and_redaction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ops/safe_deploy.py streams modal deploy lines live with UTF-8 replace and secret redaction."""
    from io import StringIO

    from apps.api.services import modal_orchestrator as mo_mod
    from ops import safe_deploy

    streamed: list[str] = []

    class _FakePopen:
        def __init__(self, cmd, **kwargs) -> None:
            self.cmd = list(cmd)
            self.kwargs = kwargs
            assert kwargs["encoding"] == "utf-8"
            assert kwargs["errors"] == "replace"
            assert kwargs["env"]["PYTHONUNBUFFERED"] == "1"
            self.stdout = StringIO("Building image ✓\nToken ak-secret-live-token-999\nDeployed ok\n")

        def wait(self) -> int:
            return 0

        def kill(self) -> None:
            pass

    monkeypatch.setattr(mo_mod.subprocess, "Popen", _FakePopen)
    monkeypatch.setattr(
        mo_mod,
        "_default_cmd_runner",
        lambda cmd, _timeout, _env=None: (0, "[]", "") if cmd[1:3] == ["container", "list"] else (0, "", ""),
    )

    settings = StudioSettings(
        db_path=tmp_path / "studio.db",
        vault_path=tmp_path / "vault.enc",
        outputs_dir=tmp_path / "outputs",
    )
    report = asyncio.run(
        safe_deploy.run_safe_deploy(
            settings=settings,
            poll_interval_s=0.0,
            on_deploy_line=streamed.append,
        )
    )
    assert report["deployed"] is True
    assert len(streamed) == 3
    assert "Building image ✓" in streamed[0]
    assert "ak-secret-live-token-999" not in streamed[1]
    assert "[REDACTED]" in streamed[1]
    assert "Deployed ok" in streamed[2]


def test_custom_cinema_finish_profile_lifecycle_with_adr09_params(tmp_path: Path) -> None:
    """Create/read/duplicate/validate/use/delete custom profiles end to end (SQLite + API).

    Regression: QA Lab and the Recipe form always send ``intelligence_level`` inside
    ``overrides``; the API used to reject it with 400 "Ajuste de perfil no admitido".
    """
    client, _settings, headers = _make_test_client(
        tmp_path, orchestrator_kwargs={"auto_watch": False}
    )
    db = client.app.state.db
    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO media_assets (
                id, file_path, filename, duration_s, width, height,
                fps_num, fps_den, sar, dar, pix_fmt, codec_name,
                audio_codec, audio_channels, total_frames, segment_count_600f,
                ai_traffic_light, ai_notes, ffprobe_json, scanned_at
            ) VALUES (
                'ast_prof_1', 'C:/tmp/p.mkv', 'p.mkv', 60.0, 720, 480,
                30000, 1001, '8:9', '4:3', 'yuv420p10le', 'ffv1',
                'flac', 2, 1800, 3, 'VERDE', 'OK', '{}', '2026-12-10T00:00:00Z'
            )
            """
        )

    full_overrides = {
        "intelligence_level": "neural_3d_v2",
        "cas_sharpness": 0.4,
        "soft_toe": 0.003,
        "filmic_contrast": 1.05,
        "temperature": 0.0,
        "oklab_vibrance": 0.1,
        "grain_strength_luma": 0.012,
        "halation_strength": 0.05,
        "lut_blend": 0.0,
        "dehaze_strength": 0.3,
        "glow_shield": 0.75,
        "skin_recovery": 0.3,
        "depth_sculpt": 0.35,
    }
    url = "/api/cinema-finish/presets"
    created = client.post(
        url,
        headers=headers,
        json={
            "name": "Soda Live Cine",
            "base_preset": "Micro-Detalle CAS + Cine",
            "overrides": full_overrides,
            "allow_overwrite": False,
        },
    )
    assert created.status_code == 201, created.text
    body = created.json()
    pid = body["preset_id"]
    assert body["intelligence_level"] == "neural_3d_v2"
    assert body["overrides"]["intelligence_level"] == "neural_3d_v2"

    listed = {p["name"]: p for p in client.get(url, headers=headers).json() if p.get("is_custom")}
    assert listed["Soda Live Cine"]["preset_id"] == pid
    assert listed["Soda Live Cine"]["overrides"]["dehaze_strength"] == 0.3
    assert db.get_custom_finish_preset(pid)["name"] == "Soda Live Cine"

    # Duplicate a custom profile (base_preset = custom id) keeps its overrides.
    dup = client.post(
        url,
        headers=headers,
        json={"name": "Soda Live Cine v2", "base_preset": pid, "overrides": {"cas_sharpness": 0.5}},
    )
    assert dup.status_code == 201, dup.text
    dup_body = dup.json()
    assert dup_body["base_preset"] == "Micro-Detalle CAS + Cine"
    assert dup_body["overrides"]["dehaze_strength"] == 0.3
    assert dup_body["overrides"]["cas_sharpness"] == 0.5

    # Duplicate name -> 409; empty name -> 400; factory name -> 400; bad level / range -> 400.
    dup_name = client.post(
        url,
        headers=headers,
        json={"name": "soda live cine", "overrides": {}, "allow_overwrite": False},
    )
    assert dup_name.status_code == 409
    assert "Ya existe" in dup_name.json()["detail"]
    assert client.post(url, headers=headers, json={"name": "  ", "overrides": {}}).status_code == 400
    assert client.post(
        url, headers=headers, json={"name": "Archival Puro (Bypass 100%)", "overrides": {}}
    ).status_code == 400
    assert client.post(
        url, headers=headers, json={"name": "X1", "overrides": {"intelligence_level": "bogus"}}
    ).status_code == 400
    assert client.post(
        url, headers=headers, json={"name": "X2", "overrides": {"cas_sharpness": 9}}
    ).status_code == 400

    # Edit in place (default allow_overwrite) -> 200 and no duplicate row.
    edited = client.post(
        url,
        headers=headers,
        json={"name": "Soda Live Cine", "base_preset": "Micro-Detalle CAS + Cine",
              "overrides": {**full_overrides, "cas_sharpness": 0.6}},
    )
    assert edited.status_code == 200
    assert edited.json()["preset_id"] == pid

    # Real use: create a batch with the custom profile.
    batch = client.post(
        "/api/batches",
        headers=headers,
        json={
            "name": "Lote perfil propio",
            "asset_ids": ["ast_prof_1"],
            "cinema_finish_preset": pid,
            "dispatch_cloud": False,
        },
    )
    assert batch.status_code == 201, batch.text
    assert batch.json()["cinema_finish_preset"] == "Soda Live Cine"

    # Delete one profile; the other survives and unknown id -> 404.
    assert client.delete(f"{url}/{pid}", headers=headers).status_code == 200
    names = [p["name"] for p in client.get(url, headers=headers).json() if p.get("is_custom")]
    assert names == ["Soda Live Cine v2"]
    assert client.delete(f"{url}/{pid}", headers=headers).status_code == 404


def test_async_nonblocking_batch_dispatch_parallel_stage1_dynamic_timeout_and_1800x1200_target(
    tmp_path: Path,
) -> None:
    """POST /api/batches returns immediately in async mode, runs 3-song Stage 1 in parallel with
    >= 1800s dynamic timeout, and passes target=(1800,1200) (never 720x480) to SeedVR2Worker."""
    from apps.api.services.modal_orchestrator import compute_stage1_dispatch_timeout_s

    # 1. Dynamic timeout policy: >= 900s per track and max(1800, 600 * num_songs) total
    per_3, total_3 = compute_stage1_dispatch_timeout_s(3, is_canary=False)
    assert per_3 >= 900.0
    assert total_3 >= 1800.0
    per_5, total_5 = compute_stage1_dispatch_timeout_s(5, is_canary=False)
    assert per_5 >= 900.0
    assert total_5 == 3000.0

    # Production default (no injected mock callbacks) must ALWAYS use non-blocking async dispatch
    prod_client, _prod_settings, _prod_hdrs = _make_test_client(tmp_path / "prod_default")
    assert prod_client.app.state.orchestrator._async_dispatch is True

    # 2. Create 3 real local clips (720x480 SD) and verify parallel Stage 1 + immediate HTTP 201
    stage1_barrier = threading.Barrier(3, timeout=5.0)
    stage1_calls: list[str] = []
    spawned_dims: list[tuple[str, int, int, int]] = []
    dispatch_done = threading.Event()

    def _parallel_stage1(job_id: str, remote_in: str, total_f: int, fps_n: int, fps_d: int, **_kw) -> dict:
        stage1_calls.append(job_id)
        # Barrier proves all 3 songs enter stage1_prepare_chunks CONCURRENTLY (serial would deadlock & fail!)
        stage1_barrier.wait()
        return {"job_id": job_id, "remote_in": remote_in, "total_frames": total_f, "fps": f"{fps_n}/{fps_d}"}

    def _spawn_seg(job_id: str, seg_idx: int, width: int, height: int, **_kw) -> str:
        spawned_dims.append((job_id, seg_idx, width, height))
        if len(spawned_dims) >= 3:
            dispatch_done.set()
        return f"fc-seg-{len(spawned_dims)}"

    client, _settings, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "auto_watch": False,
            "async_dispatch": True,
            "upload_file_cb": lambda _p, _r: None,
            "prepare_stage1_cb": _parallel_stage1,
            "spawn_segment_cb": _spawn_seg,
        },
    )
    db = client.app.state.db
    asset_ids: list[str] = []
    with db.write_tx() as conn:
        for idx in range(3):
            clip = tmp_path / f"song_{idx}.mkv"
            clip.write_bytes(b"SD_VIDEO_BYTES" * 10)
            aid = f"ast_sd_{idx}"
            asset_ids.append(aid)
            conn.execute(
                """
                INSERT INTO media_assets (
                    id, file_path, filename, duration_s, width, height,
                    fps_num, fps_den, sar, dar, pix_fmt, codec_name,
                    audio_codec, audio_channels, total_frames, segment_count_600f,
                    ai_traffic_light, ai_notes, ffprobe_json, scanned_at
                ) VALUES (?, ?, ?, 20.0, 720, 480, 30000, 1001, '8:9', '4:3',
                          'yuv420p10le', 'ffv1', 'flac', 2, 600, 1, 'VERDE',
                          'OK', '{}', '2026-12-10T00:00:00Z')
                """,
                (aid, str(clip), clip.name),
            )

    with client:
        t0 = time.monotonic()
        resp = client.post(
            "/api/batches",
            headers=headers,
            json={
                "name": "Lote 3 Canciones Paralelo",
                "asset_ids": asset_ids,
                "preset_id": "archival-45m-oklab-10bit",
                "max_usd_cap": 10.0,
                "dispatch_cloud": True,
            },
        )
        elapsed_http = time.monotonic() - t0
        assert resp.status_code == 201, resp.text
        assert elapsed_http < 2.0  # Immediate HTTP return without blocking on Stage 1
        assert dispatch_done.wait(timeout=8.0), "Background parallel Stage 1 + segment dispatch did not finish"

    assert len(stage1_calls) == 3
    assert len(set(stage1_calls)) == 3  # Isolated per-song job_ids in multi-song batch
    assert len(spawned_dims) == 3
    # Every SD 720x480 song must dispatch with target=(1800, 1200), NEVER (720, 480)
    assert all((w, h) == (1800, 1200) for _jid, _idx, w, h in spawned_dims)


def test_mastering_configs_crud_sqlite_lifecycle(tmp_path: Path) -> None:
    """Full POST/GET/DELETE /api/mastering-configs persistence cycle with all RecipePanel fields."""
    client, _settings, headers = _make_test_client(
        tmp_path, orchestrator_kwargs={"auto_watch": False}
    )
    url = "/api/mastering-configs"
    assert client.get(url, headers=headers).json() == []

    full_cfg = {
        "preset_id": "archival-45m-oklab-10bit",
        "cinema_finish_preset": "Remate IA SPAN + Cine",
        "intelligence_level": "span_ultra",
        "vsr_routing_mode": "adaptive_2x_2_5x",
        "cloud_provider": "modal",
        "vae_decoder_backend": "compiled_graph",
        "audio_profile": "dsp_clasico",
        "temporal_policy": "29.97p",
        "enable_rife_vfi": True,
        "vae_accel_mode": "compiled",
        "max_usd_cap": 15.0,
        "batch_name": "Soda Live 1997 Master",
        "dispatch_cloud": True,
    }
    created = client.post(
        url,
        headers=headers,
        json={"name": "Produccion Soda 60p", "config": full_cfg, "allow_overwrite": False},
    )
    assert created.status_code == 201, created.text
    body = created.json()
    cid = body["config_id"]
    assert body["name"] == "Produccion Soda 60p"
    assert body["config"] == full_cfg

    # Read back immediately via GET
    listed = client.get(url, headers=headers).json()
    assert len(listed) == 1
    assert listed[0]["config_id"] == cid
    assert listed[0]["config"]["enable_rife_vfi"] is True
    assert listed[0]["config"]["vae_accel_mode"] == "compiled"

    # Empty name -> 400; duplicate with allow_overwrite=False -> 409
    assert client.post(url, headers=headers, json={"name": "   ", "config": full_cfg}).status_code == 400
    assert (
        client.post(
            url,
            headers=headers,
            json={"name": "produccion soda 60p", "config": full_cfg, "allow_overwrite": False},
        ).status_code
        == 409
    )

    # Update in place -> 200 preserving config_id
    updated = client.post(
        url,
        headers=headers,
        json={
            "name": "Produccion Soda 60p",
            "config": {**full_cfg, "max_usd_cap": 20.0},
            "allow_overwrite": True,
        },
    )
    assert updated.status_code == 200
    assert updated.json()["config_id"] == cid
    assert updated.json()["config"]["max_usd_cap"] == 20.0

    # Delete -> 200, then list is empty and repeat delete -> 404
    assert client.delete(f"{url}/{cid}", headers=headers).status_code == 200
    assert client.get(url, headers=headers).json() == []
    assert client.delete(f"{url}/{cid}", headers=headers).status_code == 404


def test_orchestrator_circuit_breaker_aborts_after_two_failures_and_cancels_pending(
    tmp_path: Path,
) -> None:
    """After 2 consecutive segment failures, orchestrator aborts batch, cancels pending Modal calls, and marks FAILED."""
    from apps.api.services.modal_orchestrator import sanitize_remote_log_lines

    assert sanitize_remote_log_lines("   ^  \n  ^^^^  \n\x1b[31mRunner killed (SIGKILL), exit code: 137\x1b[0m\n") == [
        "Runner killed (SIGKILL), exit code: 137"
    ]

    clip = tmp_path / "concert_multi_seg.mkv"
    clip.write_bytes(b"fake-4-segment-video")

    cancelled_calls: list[str] = []
    spawned_calls: list[str] = []

    def fake_spawn_segment(_job_id: str, seg_idx: int, _w: int, _h: int, **_kw: object) -> str:
        cid = f"fc-cb-seg-{seg_idx}"
        spawned_calls.append(cid)
        return cid

    def fake_call_result(call_id: str) -> dict[str, object]:
        if call_id in {"fc-cb-seg-0", "fc-cb-seg-1"}:
            raise RuntimeError("Runner killed (SIGKILL), exit code: 137")
        raise TimeoutError("still running")

    client, _settings, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "upload_file_cb": lambda _p, _r: None,
            "prepare_stage1_cb": lambda _j, _r, _f, _n, _d, **_kw: {"status": "ok"},
            "spawn_segment_cb": fake_spawn_segment,
            "call_result_cb": fake_call_result,
            "cancel_call_cb": lambda cid: cancelled_calls.append(cid),
            "watch_poll_interval_s": 0.02,
            "auto_watch": True,
        },
    )
    with client:
        db: StudioDatabase = client.app.state.db
        with db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO media_assets (id, file_path, filename, total_frames, segment_count_600f, duration_s, width, height, sar, dar, scanned_at)
                VALUES ('ast-cb-4seg', ?, 'concert_multi_seg.mkv', 2400, 4, 80.0, 720, 480, '8:9', '4:3', '2026-12-10')
                """,
                (str(clip),),
            )

        launch = client.post(
            "/api/batches",
            headers=headers,
            json={
                "name": "Lote Circuit Breaker 4seg",
                "asset_ids": ["ast-cb-4seg"],
                "preset_id": "archival-45m-oklab-10bit",
                "max_usd_cap": 15.0,
                "dispatch_cloud": True,
            },
        )
        assert launch.status_code == 201, launch.text
        batch_id = launch.json()["id"]
        assert len(spawned_calls) == 4

        deadline = time.monotonic() + 3.0
        detail: dict[str, object] = {}
        while time.monotonic() < deadline:
            detail = client.get(f"/api/batches/{batch_id}", headers=headers).json()
            if detail.get("status") == "failed":
                break
            time.sleep(0.03)

        assert detail.get("status") == "failed"
        err_msg = str(detail.get("error_message") or "")
        assert "CIRCUIT_BREAKER" in err_msg
        assert "SIGKILL" in err_msg and "137" in err_msg
        # Remaining pending segments 2 and 3 MUST be cancelled in Modal
        assert "fc-cb-seg-2" in cancelled_calls
        assert "fc-cb-seg-3" in cancelled_calls


def test_custom_profile_remasterprincipal_propagates_name_and_overrides(tmp_path: Path) -> None:
    """Custom profile REMASTERPRINCIPAL must propagate profile name, base preset, and overrides to SeedVR2Worker."""
    clip = tmp_path / "remaster_principal.mkv"
    clip.write_bytes(b"fake-video-remasterprincipal")
    segment_calls: list[dict[str, object]] = []

    def fake_spawn_segment(
        job_id: str,
        seg_idx: int,
        width: int,
        height: int,
        **kwargs: object,
    ) -> str:
        segment_calls.append(
            {
                "job_id": job_id,
                "seg_idx": seg_idx,
                "width": width,
                "height": height,
                **kwargs,
            }
        )
        return f"fc-rp-{seg_idx}"

    client, _settings, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "upload_file_cb": lambda _p, _r: None,
            "prepare_stage1_cb": lambda _j, _r, _f, _n, _d, **_kw: {"status": "ok"},
            "spawn_segment_cb": fake_spawn_segment,
            "auto_watch": False,
        },
    )
    with client:
        save_resp = client.post(
            "/api/cinema-finish/presets",
            headers=headers,
            json={
                "name": "REMASTERPRINCIPAL",
                "base_preset": "Cine Orgánico + Grano 35mm",
                "overrides": {
                    "filmic_contrast": 1.15,
                    "grain_strength_luma": 0.014,
                    "intelligence_level": "span_ultra",
                },
            },
        )
        assert save_resp.status_code in (200, 201), save_resp.text

        db: StudioDatabase = client.app.state.db
        with db.write_tx() as conn:
            conn.execute(
                """
                INSERT INTO media_assets (id, file_path, filename, total_frames, segment_count_600f, duration_s, width, height, sar, dar, scanned_at)
                VALUES ('ast-rp', ?, 'remaster_principal.mkv', 600, 1, 20.0, 720, 480, '8:9', '4:3', '2026-12-10')
                """,
                (str(clip),),
            )

        launch = client.post(
            "/api/batches",
            headers=headers,
            json={
                "name": "Lote REMASTERPRINCIPAL",
                "asset_ids": ["ast-rp"],
                "preset_id": "archival-45m-oklab-10bit",
                "max_usd_cap": 10.0,
                "dispatch_cloud": True,
                "cinema_finish_preset": "REMASTERPRINCIPAL",
            },
        )
        assert launch.status_code == 201, launch.text
        assert len(segment_calls) == 1
        assert segment_calls[0]["cinema_finish_preset"] == "Cine Orgánico + Grano 35mm"
        assert segment_calls[0]["cinema_finish_profile_name"] == "REMASTERPRINCIPAL"
        assert segment_calls[0]["cinema_finish_overrides"] == {
            "filmic_contrast": 1.15,
            "grain_strength_luma": 0.014,
            "intelligence_level": "span_ultra",
        }

        events = db.fetch_events_since(0)
        gpu_messages = [
            str(ev["payload"].get("message", ""))
            for ev in events
            if ev["type"] == "log.line" and ev["tag"] == "GPU"
        ]
        assert any(
            "cinema_finish='REMASTERPRINCIPAL' (base='Cine Orgánico + Grano 35mm', overrides=3)" in msg
            for msg in gpu_messages
        )


def test_incremental_retry_13_of_14_skips_stage1_spawns_only_seg0000_and_finalizes_stage3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /api/batches/{id}/retry on 13/14 done + seg_0000 failed skips Stage 1, spawns only seg_0000, and auto-runs Stage 3 + Audio + QA."""
    clip = tmp_path / "DEJARMESOLO_PREMASTER2026_SEEDVR2.mp4"
    clip.write_bytes(b"fake-premaster-bytes")
    batch_id = "bat_f92d414642bb"
    song_id = "sng_b79c2c67c9"
    asset_id = "ast_2bb4e7063abcbf9b"

    stage1_calls: list[tuple[object, ...]] = []
    video_uploads: list[str] = []
    concat_uploads: list[str] = []
    spawned_segments: list[tuple[str, int]] = []
    seal_calls: list[dict[str, object]] = []
    audio_calls: list[dict[str, object]] = []
    qa_calls: list[dict[str, object]] = []

    def _fake_volume_listdir(parent: str) -> list[tuple[str, int]]:
        norm = parent.strip("/")
        if norm == batch_id:
            return [(f"{batch_id}/stage1_manifest.json", 4096)]
        if norm == f"{batch_id}/segments":
            return [(f"{batch_id}/segments/seg_{idx:04d}.mkv", 1024 * 1024) for idx in range(14)]
        return []

    def _fake_upload(_local_path: Path, remote_rel: str) -> None:
        if remote_rel.endswith("stage3_concat.txt"):
            concat_uploads.append(remote_rel)
        else:
            video_uploads.append(remote_rel)

    def _fake_prepare_stage1(*args: object, **_kwargs: object) -> dict[str, object]:
        stage1_calls.append(args)
        return {"status": "ok"}

    def _fake_spawn_segment(job_id: str, seg_idx: int, _w: int, _h: int, **_kw: object) -> str:
        spawned_segments.append((job_id, seg_idx))
        return f"fc-retry-seg-{seg_idx:04d}"

    def _fake_call_result(call_id: str) -> dict[str, object]:
        assert call_id == "fc-retry-seg-0000"
        return {
            "status": "ok",
            "verified_frames": 1200,
            "enable_rife": True,
            "rife_backend": "rife_v4.25_trt_fp16",
            "elapsed_s": 12.5,
        }

    def _fake_seal_song(**kwargs: object) -> dict[str, object]:
        seal_calls.append(dict(kwargs))
        return {
            "status": "ok",
            "seal_lane": "hot_rtx_seal",
            "master_mp4_relpath": f"{batch_id}/masters/{batch_id}_master.mp4",
            "master_mkv_relpath": f"{batch_id}/masters/{batch_id}_master.mkv",
            "elapsed_s": 4.2,
        }

    def _fake_download_stream(remote_rel: str) -> list[bytes]:
        if remote_rel.endswith("_vfi_decisions.json"):
            return [
                json.dumps(
                    {
                        "fps": "60000/1001",
                        "rife_backend": "rife_v4.25_trt_fp16",
                        "source_frames": 600,
                        "output_frames": 1200,
                        "counts": {"INTERPOLATE": 500, "WHIP_PAN": 50, "FLASH": 0, "CUT": 50},
                        "decisions": [],
                    }
                ).encode("utf-8")
            ]
        return [b"sealed-stage3-hevc-10bit-bytes"]

    def _fake_run_qa(video_path: Path, **kwargs: object) -> dict[str, object]:
        qa_calls.append({"video_path": str(video_path), **kwargs})
        rep_path = Path(str(kwargs["report_path"]))
        rep_path.write_text(json.dumps({"verdict": "PASS", "exit_code": 0}), encoding="utf-8")
        return {"verdict": "PASS", "exit_code": 0, "report_path": str(rep_path)}

    client, _settings, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "upload_file_cb": _fake_upload,
            "prepare_stage1_cb": _fake_prepare_stage1,
            "spawn_segment_cb": _fake_spawn_segment,
            "call_result_cb": _fake_call_result,
            "volume_listdir_cb": _fake_volume_listdir,
            "download_stream_cb": _fake_download_stream,
            "seal_song_cb": _fake_seal_song,
            "run_qa_cb": _fake_run_qa,
            "watch_poll_interval_s": 0.02,
            "auto_watch": True,
        },
    )

    orch = client.app.state.orchestrator

    async def _fake_finalize_audio(
        *,
        batch_id: str,
        song_id: str,
        source_media_path: Path,
        video_master_path: Path,
        audio_profile: str = "purista",
        deliverables: list[str] | None = None,
        output_dir: Path | None = None,
        stem_override: str | None = None,
    ) -> dict[str, object]:
        audio_calls.append(
            {
                "batch_id": batch_id,
                "song_id": song_id,
                "source_media_path": str(source_media_path),
                "video_master_path": str(video_master_path),
                "audio_profile": audio_profile,
                "deliverables": list(deliverables or []),
            }
        )
        out_dir = Path(output_dir or tmp_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = stem_override or "master"
        mkv_p = out_dir / f"{stem}.mkv"
        mp4_p = out_dir / f"{stem}.mp4"
        mkv_p.write_bytes(b"final-mkv-flac-24bit")
        mp4_p.write_bytes(b"final-mp4-aac-320k")
        with orch.db.write_tx() as conn:
            conn.execute(
                "UPDATE songs SET output_mkv_path = ?, output_mp4_path = ? WHERE id = ?",
                (str(mkv_p), str(mp4_p), song_id),
            )
        return {
            "audio_sync": {
                "profile_effective": audio_profile,
                "offset_ms": 0.4,
                "drift_ms": 0.1,
                "passed": True,
                "status": "PASS",
                "mkv_flac_path": str(mkv_p),
                "mp4_aac_path": str(mp4_p),
            }
        }

    monkeypatch.setattr(orch, "finalize_local_audio_and_remux", _fake_finalize_audio)

    now = "2026-12-10T17:05:00+00:00"
    db: StudioDatabase = client.app.state.db
    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO media_assets (
                id, file_path, filename, duration_s, width, height, fps_num, fps_den,
                sar, dar, total_frames, segment_count_600f, post_seedvr2_unpad_json, scanned_at
            ) VALUES (?, ?, 'DEJARMESOLO_PREMASTER2026_SEEDVR2.mp4', 260.861, 720, 480,
                      30000, 1001, '1:1', '3:2', 7818, 14, '{"left": 20, "right": 20, "top": 0, "bottom": 0}', ?)
            """,
            (asset_id, str(clip), now),
        )
        conn.execute(
            """
            INSERT INTO batches (
                id, name, preset_id, status, max_usd_cap, max_daily_usd,
                estimated_usd, buffered_usd, actual_usd, budget_override_ack,
                kill_switch_frozen, cinema_finish_preset, cinema_finish_base_preset,
                cinema_finish_overrides_json, audio_profile, deliverables_json,
                vsr_routing_mode, vae_accel_mode, cloud_provider, vae_decoder_backend,
                created_at, updated_at
            ) VALUES (?, 'Concierto Master 10-bit', 'archival-45m-oklab-10bit', 'failed', 17.0, 25.0,
                      4.07, 4.68, 6.36, 0, 0, 'REMASTERPRINCIPAL', 'Cine Orgánico + Grano 35mm',
                      '{"intelligence_level": "span_ultra"}', 'dsp_clasico', '["mkv_flac", "mp4_aac"]',
                      'adaptive_2x_2_5x', 'compiled', 'modal', 'compiled_graph', ?, ?)
            """,
            (batch_id, now, now),
        )
        conn.execute(
            """
            INSERT INTO songs (
                id, batch_id, asset_id, status, temporal_policy, enable_rife_vfi,
                total_segments, completed_segments, estimated_usd, actual_usd,
                error_message, created_at, updated_at
            ) VALUES (?, ?, ?, 'failed', '29.97p', 1, 14, 13, 4.07, 6.36,
                      'Packet count mismatch: verified_frames=1192, expected=1200', ?, ?)
            """,
            (song_id, batch_id, asset_id, now, now),
        )
        for idx in range(14):
            seg_status = "failed" if idx == 0 else "done"
            conn.execute(
                """
                INSERT INTO segments (
                    id, song_id, batch_id, segment_index, status, slot_index,
                    modal_call_id, worker_gpu, useful_frames, started_at, finished_at,
                    elapsed_s, error_message
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'RTX-PRO-6000', ?, ?, ?, ?, ?)
                """,
                (
                    f"seg_{idx:04d}_id",
                    song_id,
                    batch_id,
                    idx,
                    seg_status,
                    (idx % 9) + 1,
                    f"fc-old-{idx:04d}",
                    18 if idx == 13 else 600,
                    now,
                    now,
                    None if idx == 0 else 450.0,
                    "verified_frames=1192, expected=1200" if idx == 0 else None,
                ),
            )

    with client:
        retry_resp = client.post(f"/api/batches/{batch_id}/retry", headers=headers)
        assert retry_resp.status_code == 200, retry_resp.text

        # Stage 1 and video upload MUST NOT re-run; ONLY seg_0000 is spawned!
        assert stage1_calls == []
        assert video_uploads == []
        assert spawned_segments == [(batch_id, 0)]

        # Wait for watcher to complete seg_0000 -> 14/14 -> Stage 3 -> Audio ADR-05 -> QA -> DONE
        deadline = time.monotonic() + 5.0
        final_detail: dict[str, object] = {}
        while time.monotonic() < deadline:
            final_detail = client.get(f"/api/batches/{batch_id}", headers=headers).json()
            if final_detail.get("status") == "done":
                break
            time.sleep(0.03)

        assert final_detail.get("status") == "done", final_detail
        song_view = final_detail["songs"][0]
        assert song_view["completed_segments"] == 14
        assert song_view["total_segments"] == 14
        assert Path(song_view["output_mkv_path"]).is_file()
        assert Path(song_view["output_mp4_path"]).is_file()
        assert Path(song_view["qa_report_path"]).is_file()

        assert len(concat_uploads) == 1
        assert len(seal_calls) == 1
        assert seal_calls[0]["job_id"] == batch_id
        assert seal_calls[0]["fps_num"] == 60000
        assert seal_calls[0]["fps_den"] == 1001
        assert seal_calls[0]["post_seedvr2_unpad"] == {"left": 20, "right": 20, "top": 0, "bottom": 0}
        assert len(audio_calls) == 1
        assert audio_calls[0]["audio_profile"] == "dsp_clasico"
        assert audio_calls[0]["deliverables"] == ["mkv_flac", "mp4_aac"]
        assert len(qa_calls) == 1
        assert qa_calls[0]["expected_width"] == 1760
        assert qa_calls[0]["expected_height"] == 1200
        assert qa_calls[0]["expected_frames"] == 7818 * 2


def test_stage3_cpu_single_file_download_and_qa_real_cost_and_finish_profile(
    tmp_path: Path,
) -> None:
    """Stage 3 CPU downloads ONE master_video.mp4, bills CPU rate (<$0.01), and propagates real cost & profile to QA."""
    premaster = tmp_path / "DEJARMESOLO_PREMASTER.mkv"
    premaster.write_bytes(b"fake-premaster")

    downloaded_relpaths: list[str] = []
    qa_telemetry_seen: list[dict[str, object]] = []
    batch_id = "bat_stage3_cpu_cost_qa"
    song_id = "sng_stage3_cpu_cost_qa"
    asset_id = "ast_stage3_cpu_cost_qa"

    def _fake_seal_cpu(**kwargs: object) -> dict[str, object]:
        assert kwargs["job_id"] == batch_id
        return {
            "status": "ok",
            "seal_lane": "stage3_cpu_seal",
            "copy_mode": True,
            "master_video_relpath": f"{batch_id}/master_video.mp4",
            "master_mp4_relpath": f"{batch_id}/master_video.mp4",
            "elapsed_s": 18.5,
        }

    def _fake_download_stream(remote_rel: str) -> list[bytes]:
        downloaded_relpaths.append(remote_rel)
        return [b"single-master-video-mp4-bytes"]

    def _fake_run_qa(video_path: Path, **kwargs: object) -> dict[str, object]:
        tel = dict(kwargs.get("telemetry") or {})  # type: ignore[arg-type]
        qa_telemetry_seen.append(tel)
        rep_path = Path(str(kwargs["report_path"]))
        payload = {
            "verdict": "PASS",
            "exit_code": 0,
            "report_path": str(rep_path),
            "telemetry": tel,
        }
        rep_path.write_text(json.dumps(payload), encoding="utf-8")
        return payload

    client, _settings, headers = _make_test_client(
        tmp_path,
        orchestrator_kwargs={
            "upload_file_cb": lambda *_a, **_kw: None,
            "download_stream_cb": _fake_download_stream,
            "seal_song_cb": _fake_seal_cpu,
            "run_qa_cb": _fake_run_qa,
            "auto_watch": False,
        },
    )
    orch = client.app.state.orchestrator
    db = client.app.state.db

    async def _fake_finalize_audio(
        *,
        batch_id: str,
        song_id: str,
        source_media_path: Path,
        video_master_path: Path,
        audio_profile: str = "purista",
        deliverables: list[str] | None = None,
        output_dir: Path | None = None,
        stem_override: str | None = None,
    ) -> dict[str, object]:
        _ = (source_media_path, video_master_path, audio_profile, deliverables)
        out_dir = Path(output_dir or tmp_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = stem_override or "DEJARMESOLO_MASTER_10bit"
        mkv = out_dir / f"{stem}_master_flac24.mkv"
        mp4 = out_dir / f"{stem}_master_aac320.mp4"
        mkv.write_bytes(b"local-mkv-flac24")
        mp4.write_bytes(b"local-mp4-aac320")
        with db.write_tx() as conn:
            conn.execute(
                "UPDATE songs SET output_mkv_path = ?, output_mp4_path = ? WHERE id = ?",
                (str(mkv), str(mp4), song_id),
            )
        return {
            "audio_sync": {
                "passed": True,
                "status": "PASS",
                "offset_ms": 0.2,
                "drift_ms": 0.1,
                "mkv_flac_path": str(mkv),
                "mp4_aac_path": str(mp4),
            }
        }

    orch.finalize_local_audio_and_remux = _fake_finalize_audio

    now = "2026-12-10T10:00:00Z"
    with db.write_tx() as conn:
        conn.execute(
            """
            INSERT INTO media_assets (
                id, file_path, filename, duration_s, width, height,
                fps_num, fps_den, sar, dar, pix_fmt, codec_name,
                audio_codec, audio_channels, total_frames, segment_count_600f,
                ai_traffic_light, ai_notes, ffprobe_json, scanned_at
            ) VALUES (?, ?, 'DEJARMESOLO_PREMASTER.mkv', 260.0, 720, 480,
                      30000, 1001, '8:9', '4:3', 'yuv420p10le', 'ffv1',
                      'flac', 2, 7800, 13, 'VERDE', 'OK', '{}', ?)
            """,
            (asset_id, str(premaster), now),
        )
        conn.execute(
            """
            INSERT INTO batches (
                id, name, preset_id, status, max_usd_cap, max_daily_usd,
                estimated_usd, buffered_usd, actual_usd, budget_override_ack,
                kill_switch_frozen, cinema_finish_preset, cinema_finish_base_preset,
                cinema_finish_overrides_json, audio_profile, deliverables_json,
                vsr_routing_mode, vae_accel_mode, cloud_provider, vae_decoder_backend,
                created_at, updated_at
            ) VALUES (?, 'DEJARMESOLO', 'archival-45m-oklab-10bit', 'running', 15.0, 25.0,
                      4.20, 4.83, 6.425, 0, 0, 'REMASTERPRINCIPAL', 'Cine Orgánico + Grano 35mm',
                      '{}', 'dsp_clasico', '["mkv_flac", "mp4_aac"]',
                      'adaptive_2x_2_5x', 'eager', 'modal', 'compiled_graph', ?, ?)
            """,
            (batch_id, now, now),
        )
        conn.execute(
            """
            INSERT INTO songs (
                id, batch_id, asset_id, status, temporal_policy, enable_rife_vfi,
                total_segments, completed_segments, estimated_usd, actual_usd,
                created_at, updated_at
            ) VALUES (?, ?, ?, 'running', '29.97p', 0, 2, 2, 4.20, 6.425, ?, ?)
            """,
            (song_id, batch_id, asset_id, now, now),
        )
        for idx in range(2):
            conn.execute(
                """
                INSERT INTO segments (
                    id, song_id, batch_id, segment_index, status, slot_index,
                    modal_call_id, worker_gpu, useful_frames, started_at, finished_at, elapsed_s
                ) VALUES (?, ?, ?, ?, 'done', 1, ?, 'RTX-PRO-6000', 600, ?, ?, 180.0)
                """,
                (f"seg_cpu_{idx}", song_id, batch_id, idx, f"fc-cpu-{idx}", now, now),
            )

    import asyncio

    res = asyncio.run(orch._finalize_production_song(batch_id, song_id))

    with client:
        # 1. Downloaded ONLY the single master_video.mp4 (not two deliverables)
        assert downloaded_relpaths == [f"{batch_id}/master_video.mp4"]
        assert Path(res["output_mkv_path"]).is_file()
        assert Path(res["output_mp4_path"]).is_file()

        # 2. Stage 3 CPU seal cost is < $0.01 (not RTX PRO 6000 rate!)
        with db.read_conn() as conn:
            stage3_row = conn.execute(
                "SELECT usd_amount FROM cost_ledger WHERE batch_id = ? AND stage = 'stage3_seal'",
                (batch_id,),
            ).fetchone()
        assert stage3_row is not None
        assert 0.0 < float(stage3_row["usd_amount"]) < 0.01

        # 3. Real cost & Cinema Finish profile propagated into QA telemetry
        assert len(qa_telemetry_seen) == 1
        assert float(qa_telemetry_seen[0]["actual_usd"]) == pytest.approx(
            6.425 + float(stage3_row["usd_amount"]), abs=1e-4
        )
        assert qa_telemetry_seen[0]["cinema_finish_profile_name"] == "REMASTERPRINCIPAL"
        assert qa_telemetry_seen[0]["cinema_finish_preset"] == "REMASTERPRINCIPAL"

        # 4. Cached QA report endpoint backfills actual_usd & finish profile even if cached JSON lacked them
        rep_path = Path(res["qa_report"]["report_path"])
        stale_payload = json.loads(rep_path.read_text(encoding="utf-8"))
        stale_payload["telemetry"] = {"peak_vram_gb": 19.2}
        rep_path.write_text(json.dumps(stale_payload), encoding="utf-8")

        qa_resp = client.get(f"/api/qa/{song_id}/report", headers=headers)
        assert qa_resp.status_code == 200
        qa_body = qa_resp.json()
        assert float(qa_body["telemetry"]["actual_usd"]) > 6.42
        assert qa_body["telemetry"]["cinema_finish_profile_name"] == "REMASTERPRINCIPAL"



