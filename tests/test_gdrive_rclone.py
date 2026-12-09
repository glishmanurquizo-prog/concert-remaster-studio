"""Unit and API integration tests for Milestone 1.4 Google Drive rclone connector (ADR-07)."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Awaitable, Callable
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from apps.api.config import StudioSettings
from apps.api.db.connection import StudioDatabase
from apps.api.main import create_app
from apps.api.services.gdrive_rclone import (
    classify_drive_file,
    normalize_remote_subpath,
    parse_rclone_stats_line,
    validate_not_virtual_gdrive_mount,
)


def test_virtual_gdrive_mount_is_strictly_prohibited() -> None:
    """ADR-07 / Hito 1.4: Operating on Drive for Desktop virtual mount G:\\ is banned."""
    with pytest.raises(ValueError, match="G:"):
        validate_not_virtual_gdrive_mount(Path(r"G:\My Drive\REMASTERS"))

    # Local SSD paths pass cleanly
    validate_not_virtual_gdrive_mount(Path(r"C:\Users\DELL\AppData\Local\ConcertRemasterStudio\staging"))


def test_classification_and_rclone_stats_parser() -> None:
    """Verify automatic PREMASTER / MASTER_DONE / RAW_DVD classification and stats parsing."""
    assert classify_drive_file("Queen_1986_PREMASTER_10bit.mkv", "REMASTERS/Queen_1986_PREMASTER_10bit.mkv") == "PREMASTER"
    assert classify_drive_file("Queen_Master.mkv", "REMASTERS/Remasterizados/Queen_Master.mkv") == "MASTER_DONE"
    assert classify_drive_file("VTS_01_1.VOB", "REMASTERS/DVD_Raw/VTS_01_1.VOB") == "RAW_DVD"
    assert classify_drive_file("notes.txt", "REMASTERS/notes.txt") == "OTHER"

    assert normalize_remote_subpath("/REMASTERS\\Sub//") == "REMASTERS/Sub"
    with pytest.raises(ValueError, match="traversal"):
        normalize_remote_subpath("REMASTERS/../secret")

    parsed = parse_rclone_stats_line("128.500 MiB / 257.000 MiB, 50%, 34.250 MiB/s, ETA 3s")
    assert parsed == {"percent": 50, "speed": "34.250 MiB/s", "eta": "3s"}
    assert parse_rclone_stats_line("no percentage here") is None


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)
def test_drive_status_browse_stage_and_sqlite_wal_persistence(tmp_path: Path) -> None:
    """Mock rclone lsjson & rclone copy -> verify staging, WS progress, ffprobe & GDRIVE_RCLONE."""
    # Create a tiny fake rclone executable file so resolve_rclone_binary succeeds cleanly
    fake_rclone = tmp_path / "rclone.exe"
    fake_rclone.write_bytes(b"mock-rclone")

    seen_copy_cmds: list[list[str]] = []

    def fake_sync_runner(cmd: list[str], timeout: float) -> tuple[int, str, str]:
        if cmd[1] == "listremotes":
            return 0, "gdrive:\n", ""
        if cmd[1] == "lsd":
            return 0, "          -1 2026-12-01 10:00:00        -1 Remasterizados\n", ""
        if cmd[1] == "lsjson" and "--dirs-only" in cmd:
            return (
                0,
                json.dumps([{"Name": "Remasterizados", "ModTime": "2026-12-01T10:00:00Z"}]),
                "",
            )
        if cmd[1] == "lsjson" and "--files-only" in cmd:
            return (
                0,
                json.dumps(
                    [
                        {
                            "Name": "Soda_1997_PREMASTER.mkv",
                            "Size": 512000,
                            "ModTime": "2026-12-05T14:30:00Z",
                        },
                        {
                            "Name": "Track01.VOB",
                            "Size": 1024000,
                            "ModTime": "2026-12-04T09:00:00Z",
                        },
                    ]
                ),
                "",
            )
        return 1, "", "unexpected rclone call"

    async def fake_stream_runner(
        cmd: list[str],
        on_line: Callable[[str], Awaitable[None]],
    ) -> tuple[int, str]:
        seen_copy_cmds.append(cmd)
        # Emit realistic rclone --stats-one-line lines
        await on_line("256.000 KiB / 512.000 KiB, 50%, 42.100 MiB/s, ETA 1s")
        await on_line("512.000 KiB / 512.000 KiB, 100%, 48.000 MiB/s, ETA 0s")

        # Land a real tiny valid .mkv into destination dir so ffprobe probes it cleanly
        src_remote = cmd[2]
        dest_dir = Path(cmd[3])
        dest_dir.mkdir(parents=True, exist_ok=True)
        filename = src_remote.split("/")[-1]
        out_file = dest_dir / filename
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
                "6",
                "-c:v",
                "ffv1",
                str(out_file),
            ],
            capture_output=True,
            check=False,
        )
        assert enc.returncode == 0
        return 0, "done"

    token = "drive-test-session-token"
    settings = StudioSettings(
        session_token=token,
        app_data_dir=tmp_path / "app_data",
    )
    app = create_app(
        settings,
        drive_service_kwargs={
            "sync_runner": fake_sync_runner,
            "stream_runner": fake_stream_runner,
        },
    )
    db: StudioDatabase = app.state.db
    db.set_setting("rclone_path", str(fake_rclone))

    client = TestClient(app)
    headers = {"X-Studio-Session": token}

    # 1. GET /api/drive/status
    st = client.get("/api/drive/status", headers=headers)
    assert st.status_code == 200
    st_body = st.json()
    assert st_body["rclone_installed"] is True
    assert st_body["remote_reachable"] is True
    assert st_body["remote_name"] == "gdrive"

    # 2. GET /api/drive/browse?path=REMASTERS
    br = client.get("/api/drive/browse?path=REMASTERS", headers=headers)
    assert br.status_code == 200
    br_body = br.json()
    assert br_body["current_path"] == "REMASTERS"
    assert len(br_body["folders"]) == 1
    assert br_body["folders"][0]["name"] == "Remasterizados"
    by_name = {f["name"]: f for f in br_body["files"]}
    assert by_name["Soda_1997_PREMASTER.mkv"]["category"] == "PREMASTER"
    assert by_name["Soda_1997_PREMASTER.mkv"]["staged_local"] is False
    assert by_name["Track01.VOB"]["category"] == "RAW_DVD"

    # 3. POST /api/library/drive/stage -> rclone copy + WS progress + ffprobe + SQLite WAL
    stage = client.post(
        "/api/library/drive/stage",
        headers=headers,
        json={"remote_paths": ["REMASTERS/Soda_1997_PREMASTER.mkv"]},
    )
    assert stage.status_code == 200
    stage_body = stage.json()
    assert stage_body["failed"] == []
    assert len(stage_body["staged_assets"]) == 1

    asset = stage_body["staged_assets"][0]
    assert asset["source_type"] == "GDRIVE_RCLONE"
    assert asset["remote_path"] == "REMASTERS/Soda_1997_PREMASTER.mkv"
    assert asset["staged_local_path"] is not None
    assert Path(asset["staged_local_path"]).is_file()
    assert asset["width"] == 160
    assert asset["height"] == 120
    assert asset["fps_display"] == "30000/1001"

    # Verify exact required rclone copy flags
    copy_str = " ".join(seen_copy_cmds[0])
    for flag in (
        "--transfers 4",
        "--drive-chunk-size 64M",
        "--tpslimit 8",
        "--stats 1s",
        "--stats-one-line",
    ):
        assert flag in copy_str

    # Verify drive.stage.progress WS events were persisted in app_events
    events = db.fetch_events_since(0, limit=100)
    progress_events = [e for e in events if e["type"] == "drive.stage.progress"]
    assert any(e["payload"].get("percent") == 50 for e in progress_events)
    assert any(e["payload"].get("status") == "done" for e in progress_events)

    # Verify asset appears in GET /api/library/assets as GDRIVE_RCLONE
    lib = client.get("/api/library/assets", headers=headers).json()
    assert len(lib) == 1
    assert lib[0]["source_type"] == "GDRIVE_RCLONE"
    assert lib[0]["staged_local_path"] == asset["staged_local_path"]

    # Verify subsequent browse marks file as staged_local == True ("EN SSD LOCAL")
    br2 = client.get("/api/drive/browse?path=REMASTERS", headers=headers).json()
    by_name2 = {f["name"]: f for f in br2["files"]}
    assert by_name2["Soda_1997_PREMASTER.mkv"]["staged_local"] is True
