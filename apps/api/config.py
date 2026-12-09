"""Configuration and filesystem paths for Concert Remaster Studio v2.0 (ADR-07)."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from pydantic import BaseModel, Field

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WEB_DIST_DIR = REPO_ROOT / "apps" / "web" / "dist"


def get_default_app_data_dir() -> Path:
    """Return ``%LOCALAPPDATA%\\ConcertRemasterStudio`` on Windows (or home fallback)."""
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "ConcertRemasterStudio"
    return Path.home() / ".local" / "share" / "ConcertRemasterStudio"


class StudioSettings(BaseModel):
    """Runtime settings for the local Studio FastAPI server."""

    host: str = "127.0.0.1"
    port: int = 8765
    session_token: str = Field(default_factory=lambda: secrets.token_urlsafe(32))
    app_data_dir: Path = Field(default_factory=get_default_app_data_dir)
    db_path: Path | None = None
    vault_path: Path | None = None
    edge_profile_dir: Path | None = None
    outputs_dir: Path | None = None
    staging_dir: Path | None = None
    web_dist_dir: Path = DEFAULT_WEB_DIST_DIR
    modal_app_name: str = "concert-remaster-studio-v2"

    @property
    def resolved_db_path(self) -> Path:
        return self.db_path or (self.app_data_dir / "studio.db")

    @property
    def resolved_vault_path(self) -> Path:
        return self.vault_path or (self.app_data_dir / "vault.enc")

    @property
    def resolved_edge_profile_dir(self) -> Path:
        return self.edge_profile_dir or (self.app_data_dir / "edge_profile")

    @property
    def resolved_outputs_dir(self) -> Path:
        return self.outputs_dir or (self.app_data_dir / "outputs")

    @property
    def resolved_staging_dir(self) -> Path:
        return self.staging_dir or (self.app_data_dir / "staging")
