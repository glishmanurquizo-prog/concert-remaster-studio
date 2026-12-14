"""Segment artifact storage. A single PUT publishes each completion marker."""

import os
import shutil
import tempfile
import warnings
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol


class ArtifactStore(Protocol):
    def upload_file(self, source: Path, key: str) -> None: ...
    def download_file(self, key: str, destination: Path) -> None: ...
    def exists(self, key: str) -> bool: ...
    def list_prefix(self, prefix: str) -> list[str]: ...
    def delete_prefix(self, prefix: str) -> None: ...
    def presign_url(self, key: str, expires_in: int = 3600) -> str: ...


def _atomic_download(destination: Path, size: int, fetch: Callable[[Path], Any]) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as f:
        tmp = Path(f.name)
    try:
        fetch(tmp)
        if tmp.stat().st_size != size:
            raise OSError("Tamaño de artefacto incorrecto")
        os.replace(tmp, destination)
    finally:
        tmp.unlink(missing_ok=True)


def _safe_prefix(prefix: str) -> str:
    if (
        not prefix.strip("/")
        or "\\" in prefix
        or ".." in prefix.split("/")
        or "." in prefix.split("/")
    ):
        raise ValueError("Prefijo no válido")
    return prefix.rstrip("/") + "/"


class LocalArtifactStore:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        path = self.root / key
        if not path.resolve().is_relative_to(self.root) or path.is_symlink():
            raise ValueError("Ruta fuera del almacén")
        return path

    def upload_file(self, source: Path, key: str) -> None:
        _atomic_download(
            self._path(key), source.stat().st_size, lambda p: shutil.copyfile(source, p)
        )

    def download_file(self, key: str, destination: Path) -> None:
        source = self._path(key)
        _atomic_download(destination, source.stat().st_size, lambda p: shutil.copyfile(source, p))

    def exists(self, key: str) -> bool:
        return self._path(key).is_file()

    def list_prefix(self, prefix: str) -> list[str]:
        return sorted(
            key
            for p in self.root.rglob("*")
            if p.is_file() and (key := p.relative_to(self.root).as_posix()).startswith(prefix)
        )

    def delete_prefix(self, prefix: str) -> None:
        for key in self.list_prefix(_safe_prefix(prefix)):
            self._path(key).unlink()

    def presign_url(self, key: str, expires_in: int = 3600) -> str:
        return self._path(key).as_uri()


class S3ArtifactStore:
    def __init__(
        self,
        *,
        endpoint_url: str,
        region_name: str,
        bucket: str,
        addressing_style: str = "path",
        trial_started_at: datetime | None = None,
        client: Any = None,
        access_key_id: str | None = None,
        secret_access_key: str | None = None,
    ):
        self.bucket = bucket
        self.expiry = trial_started_at + timedelta(days=12) if trial_started_at else None
        self._check_trial()
        if client is None:
            try:
                import boto3
                from botocore.config import Config
            except ImportError as exc:
                raise RuntimeError("Se requiere boto3 (extra multicloud)") from exc
            client = boto3.client(
                "s3",
                endpoint_url=endpoint_url,
                region_name=region_name,
                aws_access_key_id=access_key_id,
                aws_secret_access_key=secret_access_key,
                config=Config(signature_version="s3v4", s3={"addressing_style": addressing_style}),
            )
        self.client = client

    def _check_trial(self) -> None:
        if self.expiry:
            remaining = self.expiry - datetime.now(UTC)
            if remaining <= timedelta(0):
                raise RuntimeError("Periodo de prueba S3 vencido")
            if remaining <= timedelta(days=2):
                warnings.warn("Quedan menos de 48 horas de prueba S3", stacklevel=2)

    def _size(self, key: str) -> int:
        return self.client.head_object(Bucket=self.bucket, Key=key)["ContentLength"]

    def upload_file(self, source: Path, key: str) -> None:
        self._check_trial()
        size = source.stat().st_size
        if key.endswith(".done.json"):
            self.client.put_object(
                Bucket=self.bucket,
                Key=key,
                Body=source.read_bytes(),
                ContentType="application/json",
                ContentLength=size,
            )
        else:
            self.client.upload_file(str(source), self.bucket, key)
        if self._size(key) != size:
            raise OSError("Tamaño S3 incorrecto")

    def download_file(self, key: str, destination: Path) -> None:
        _atomic_download(
            destination,
            self._size(key),
            lambda p: self.client.download_file(self.bucket, key, str(p)),
        )

    def exists(self, key: str) -> bool:
        try:
            self._size(key)
            return True
        except Exception as exc:
            if getattr(exc, "response", {}).get("Error", {}).get("Code") in (
                "404",
                "NoSuchKey",
                "NotFound",
            ):
                return False
            raise

    def list_prefix(self, prefix: str) -> list[str]:
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix
        )
        return sorted(obj["Key"] for page in pages for obj in page.get("Contents", []))

    def delete_prefix(self, prefix: str) -> None:
        for key in self.list_prefix(_safe_prefix(prefix)):
            self.client.delete_object(Bucket=self.bucket, Key=key)

    def presign_url(self, key: str, expires_in: int = 3600) -> str:
        return self.client.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=expires_in
        )
