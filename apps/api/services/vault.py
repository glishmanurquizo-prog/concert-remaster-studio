"""Encrypted local credential vault using Windows DPAPI + Fernet (ADR-07).

Security invariants:
- The Fernet symmetric key is protected with Windows DPAPI (``CryptProtectData`` /
  ``CryptUnprotectData`` via ``ctypes`` with ``CRYPTPROTECT_UI_FORBIDDEN``), bound
  strictly to the current Windows user account.
- Credential payloads are encrypted with Fernet and persisted atomically to ``vault.enc``.
- ``get_masked_status()`` NEVER exposes raw secrets; only ``configured: bool`` and a
  masked suffix are returned to API/UI callers.
- Modal live test uses ``modal.Client.from_credentials()`` and always closes the client.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import ctypes
import ctypes.wintypes as wintypes
import json
import os
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import modal
from cryptography.fernet import Fernet
from pydantic import BaseModel

from core.vsr_cloud.kill_switch import register_cerebrium_secrets
from core.vsr_cloud.modal_app import atomic_write_bytes

PROVIDER_KEYS = {
    "modal": ("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"),
    "nebius": ("NEBIUS_API_KEY", "NEBIUS_PROJECT_ID"),
    "r2": ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET"),
    "lightning": ("LIGHTNING_API_KEY",),
    "upcloud_s3": ("UPCLOUD_S3_ACCESS_KEY_ID", "UPCLOUD_S3_SECRET_ACCESS_KEY"),
    "cerebrium": ("CEREBRIUM_API_KEY", "CEREBRIUM_SERVICE_ACCOUNT_TOKEN"),
    "daytona": ("DAYTONA_API_KEY",),
    "deepgram": ("DEEPGRAM_API_KEY",),
}

SUPPORTED_CREDENTIAL_KEYS: tuple[str, ...] = (
    "MODAL_TOKEN_ID",
    "MODAL_TOKEN_SECRET",
    "HF_TOKEN",
    "RUNPOD_API_KEY",
    "NEBIUS_API_KEY",
    "NEBIUS_PROJECT_ID",
    "R2_ACCOUNT_ID",
    "R2_ACCESS_KEY_ID",
    "R2_SECRET_ACCESS_KEY",
    "R2_BUCKET",
    "LIGHTNING_USER_ID",
    *PROVIDER_KEYS["lightning"],
    *PROVIDER_KEYS["upcloud_s3"],
    *PROVIDER_KEYS["cerebrium"],
    *PROVIDER_KEYS["daytona"],
    *PROVIDER_KEYS["deepgram"],
)

CRYPTPROTECT_UI_FORBIDDEN = 0x01
_ENV_CLIENT_LOCK = threading.Lock()


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def dpapi_protect(plaintext: bytes, entropy: bytes = b"ConcertRemasterStudioV2") -> bytes:
    """Encrypt bytes using Windows DPAPI ``CryptProtectData``."""
    if sys.platform != "win32":
        raise RuntimeError("Windows DPAPI is only available on win32.")

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB),
        wintypes.LPCWSTR,
        ctypes.POINTER(_DATA_BLOB),
        wintypes.LPVOID,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(_DATA_BLOB),
    ]
    crypt32.CryptProtectData.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    kernel32.LocalFree.restype = wintypes.HLOCAL

    in_buf = ctypes.create_string_buffer(plaintext, len(plaintext))
    in_blob = _DATA_BLOB(len(plaintext), in_buf)

    ent_buf = ctypes.create_string_buffer(entropy, len(entropy))
    ent_blob = _DATA_BLOB(len(entropy), ent_buf)
    out_blob = _DATA_BLOB()

    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "ConcertRemasterStudioVault",
        ctypes.byref(ent_blob),
        None,
        None,
        CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    try:
        if not ok:
            raise ctypes.WinError()
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(out_blob.pbData)


def dpapi_unprotect(ciphertext: bytes, entropy: bytes = b"ConcertRemasterStudioV2") -> bytes:
    """Decrypt bytes using Windows DPAPI ``CryptUnprotectData``."""
    if sys.platform != "win32":
        raise RuntimeError("Windows DPAPI is only available on win32.")

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB),
        ctypes.POINTER(wintypes.LPWSTR),
        ctypes.POINTER(_DATA_BLOB),
        wintypes.LPVOID,
        wintypes.LPVOID,
        wintypes.DWORD,
        ctypes.POINTER(_DATA_BLOB),
    ]
    crypt32.CryptUnprotectData.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    kernel32.LocalFree.restype = wintypes.HLOCAL

    in_buf = ctypes.create_string_buffer(ciphertext, len(ciphertext))
    in_blob = _DATA_BLOB(len(ciphertext), in_buf)

    ent_buf = ctypes.create_string_buffer(entropy, len(entropy))
    ent_blob = _DATA_BLOB(len(entropy), ent_buf)
    out_blob = _DATA_BLOB()

    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        ctypes.byref(ent_blob),
        None,
        None,
        CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    try:
        if not ok:
            raise ctypes.WinError()
        return ctypes.string_at(out_blob.pbData, out_blob.cbData)
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(out_blob.pbData)


def mask_secret_suffix(secret: str | None) -> str:
    """Return a non-reversible masked suffix showing at most the last 4 characters."""
    if not secret:
        return ""
    clean = secret.strip()
    if len(clean) <= 4:
        return "****"
    return f"****{clean[-4:]}"


class MaskedCredentialItem(BaseModel):
    """Safe API representation of one credential slot (never includes plaintext)."""

    key: str
    configured: bool
    masked_suffix: str


class VaultStatusResponse(BaseModel):
    """Masked credential summary returned by ``GET /api/vault/credentials``."""

    vault_exists: bool
    encryption_mode: str = "DPAPI+Fernet"
    credentials: dict[str, MaskedCredentialItem]
    modal_fallback_toml: bool = False


class ModalCredentialTestResult(BaseModel):
    """Result of testing Modal credentials via ``modal.Client.from_credentials()``."""

    ok: bool
    source: str
    detail: str


class CredentialVault:
    """Windows DPAPI + Fernet encrypted credential store (``vault.enc``)."""

    def __init__(self, vault_path: Path) -> None:
        self.vault_path = Path(vault_path)
        self._write_lock = threading.Lock()

    def _load_envelope(self) -> dict[str, Any] | None:
        if not self.vault_path.is_file():
            return None
        raw = self.vault_path.read_text(encoding="utf-8")
        return json.loads(raw)

    def load_credentials(self) -> dict[str, str]:
        """Decrypt and return all stored credentials from ``vault.enc``."""
        envelope = self._load_envelope()
        if not envelope:
            return {}

        protected_key = base64.b64decode(envelope["dpapi_fernet_key_b64"])
        fernet_key = dpapi_unprotect(protected_key)
        ciphertext = base64.b64decode(envelope["ciphertext_b64"])
        plaintext = Fernet(fernet_key).decrypt(ciphertext)
        data = json.loads(plaintext.decode("utf-8"))
        credentials = {str(k): str(v) for k, v in data.items() if isinstance(v, str) and v.strip()}
        register_cerebrium_secrets(credentials)
        return credentials

    def save_credentials(self, updates: dict[str, str | None]) -> VaultStatusResponse:
        """Merge ``updates`` into ``vault.enc`` encrypted with DPAPI + Fernet atomically."""
        with self._write_lock:
            return self._save_credentials(updates)

    def _save_credentials(self, updates: dict[str, str | None]) -> VaultStatusResponse:
        current = self.load_credentials() if self.vault_path.is_file() else {}
        for key, value in updates.items():
            if key not in SUPPORTED_CREDENTIAL_KEYS:
                continue
            if value is None:
                continue
            cleaned = value.strip()
            if cleaned == "":
                current.pop(key, None)
            else:
                current[key] = cleaned

        fernet_key = Fernet.generate_key()
        protected_key = dpapi_protect(fernet_key)
        ciphertext = Fernet(fernet_key).encrypt(json.dumps(current).encode("utf-8"))

        envelope = {
            "version": 1,
            "scheme": "win32-dpapi-fernet",
            "dpapi_fernet_key_b64": base64.b64encode(protected_key).decode("ascii"),
            "ciphertext_b64": base64.b64encode(ciphertext).decode("ascii"),
        }
        atomic_write_bytes(
            self.vault_path,
            json.dumps(envelope, indent=2).encode("utf-8"),
        )
        return self.get_masked_status()

    def get_provider_env(self, provider_id: str) -> dict[str, str]:
        """Restrict the child environment to one provider's credential slots."""
        credentials = self.load_credentials()
        keys = PROVIDER_KEYS[provider_id]
        if not all(credentials.get(key) for key in keys):
            return {}
        if provider_id in ("upcloud_s3", "r2"):
            prefix = provider_id.upper()
            return {
                "AWS_ACCESS_KEY_ID": credentials[f"{prefix}_ACCESS_KEY_ID"],
                "AWS_SECRET_ACCESS_KEY": credentials[f"{prefix}_SECRET_ACCESS_KEY"],
            }
        return {key: credentials[key] for key in keys}

    def configured_providers(self) -> dict[str, bool]:
        credentials = self.load_credentials()
        return {name: all(credentials.get(key) for key in keys)
                for name, keys in PROVIDER_KEYS.items()}

    def get_masked_status(self) -> VaultStatusResponse:
        """Return safe ``configured: bool`` + masked suffix status (zero plaintext)."""
        creds = self.load_credentials() if self.vault_path.is_file() else {}
        items = {
            key: MaskedCredentialItem(
                key=key,
                configured=bool(creds.get(key)),
                masked_suffix=mask_secret_suffix(creds.get(key)),
            )
            for key in SUPPORTED_CREDENTIAL_KEYS
        }
        modal_toml = Path.home() / ".modal.toml"
        return VaultStatusResponse(
            vault_exists=self.vault_path.is_file(),
            credentials=items,
            modal_fallback_toml=modal_toml.is_file(),
        )

    def get_modal_credentials(self) -> tuple[str | None, str | None, str]:
        """Resolve Modal ``(token_id, token_secret, source)`` from Vault, env, or ``~/.modal.toml``."""
        creds = self.load_credentials() if self.vault_path.is_file() else {}
        tid = creds.get("MODAL_TOKEN_ID")
        tsec = creds.get("MODAL_TOKEN_SECRET")
        if tid and tsec:
            return tid, tsec, "vault_dpapi"

        env_tid = os.environ.get("MODAL_TOKEN_ID")
        env_tsec = os.environ.get("MODAL_TOKEN_SECRET")
        if env_tid and env_tsec:
            return env_tid, env_tsec, "env"

        if (Path.home() / ".modal.toml").is_file():
            return None, None, "modal_toml"

        return None, None, "unconfigured"

    def get_modal_subprocess_env(self) -> dict[str, str]:
        """Return env dict for Modal CLI subprocess injection (never logged)."""
        tid, tsec, source = self.get_modal_credentials()
        if source == "vault_dpapi" and tid and tsec:
            return {"MODAL_TOKEN_ID": tid, "MODAL_TOKEN_SECRET": tsec}
        return {}

    def get_nebius_credentials(self) -> tuple[str | None, str | None, str]:
        """Resolve Nebius ``(api_key, project_id, source)`` from DPAPI Vault or env."""
        creds = self.load_credentials() if self.vault_path.is_file() else {}
        api_key = creds.get("NEBIUS_API_KEY")
        project_id = creds.get("NEBIUS_PROJECT_ID")
        if api_key and project_id:
            return api_key, project_id, "vault_dpapi"
        env_key = os.environ.get("NEBIUS_API_KEY")
        env_proj = os.environ.get("NEBIUS_PROJECT_ID")
        if env_key and env_proj:
            return env_key, env_proj, "env"
        return api_key or env_key, project_id or env_proj, "unconfigured"

    def get_nebius_subprocess_env(self) -> dict[str, str]:
        """Return env dict for Nebius worker/subprocess injection (never logged)."""
        api_key, project_id, source = self.get_nebius_credentials()
        if source != "unconfigured" and api_key and project_id:
            return {"NEBIUS_API_KEY": api_key, "NEBIUS_PROJECT_ID": project_id}
        return {}

    def get_r2_credentials(self) -> tuple[dict[str, str] | None, str]:
        """Resolve Cloudflare R2 credentials dict and origin from DPAPI Vault or env."""
        creds = self.load_credentials() if self.vault_path.is_file() else {}
        keys = ("R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_BUCKET")
        if all(creds.get(k) for k in keys):
            return {k: creds[k] for k in keys}, "vault_dpapi"
        if all(os.environ.get(k) for k in keys):
            return {k: str(os.environ[k]) for k in keys}, "env"
        return None, "unconfigured"

    def get_r2_subprocess_env(self) -> dict[str, str]:
        """Return env dict for Cloudflare R2 subprocess injection (never logged)."""
        r2_creds, source = self.get_r2_credentials()
        if source != "unconfigured" and r2_creds:
            return dict(r2_creds)
        return {}

    @contextlib.contextmanager
    def modal_client(
        self, credentials: tuple[str | None, str | None, str] | None = None
    ) -> Iterator[modal.Client]:
        """Scope an authenticated Modal connection to the operation that owns it."""
        token_id, token_secret, _ = credentials or self.get_modal_credentials()
        if token_id and token_secret:
            client = modal.Client.from_credentials(token_id, token_secret)
            try:
                yield client
            finally:
                client.close()
        else:
            # The SDK shares from_env() globally, so only one Studio operation may own it.
            with _ENV_CLIENT_LOCK:
                client = modal.Client.from_env()
                try:
                    yield client
                finally:
                    client.close()


async def test_modal_credentials_live(
    vault: CredentialVault,
    *,
    override_token_id: str | None = None,
    override_token_secret: str | None = None,
) -> ModalCredentialTestResult:
    """Validate Modal credentials using ``modal.Client.from_credentials()`` and always close it."""
    if override_token_id and override_token_secret:
        token_id, token_secret, source = (
            override_token_id.strip(),
            override_token_secret.strip(),
            "inline_test",
        )
    else:
        token_id, token_secret, source = vault.get_modal_credentials()

    if source == "unconfigured":
        return ModalCredentialTestResult(
            ok=False,
            source="unconfigured",
            detail="Credenciales Modal no configuradas en boveda ni en ~/.modal.toml.",
        )

    def check() -> None:
        with vault.modal_client((token_id, token_secret, source)) as client:
            modal.Workspace.from_context(client=client).hydrate()

    try:
        await asyncio.to_thread(check)
        return ModalCredentialTestResult(
            ok=True,
            source=source,
            detail=f"Autenticacion Modal verificada correctamente (origen: {source}).",
        )
    except Exception:
        return ModalCredentialTestResult(
            ok=False,
            source=source,
            detail=f"Fallo de autenticacion Modal (origen: {source}).",
        )
