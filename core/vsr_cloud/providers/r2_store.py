"""Cloudflare R2 S3-compatible artifact & checkpoint store ($0.00 egress, ADR-10 Phase C).

Implements:
- Multipart upload with SHA-256 content deduplication (skips redundant uploads).
- Atomic downloads (``.part -> verify size/SHA-256 -> os.replace``).
- Atomic ``seg_XXXX.done.json`` checkpoint persistence and listing for Spot preemption recovery.
- Optional batch temporary object cleanup.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, Field


class S3ClientProtocol(Protocol):
    """Subset of boto3 S3 client methods used by ``R2Store`` (injectable in tests)."""

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]: ...

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes,
        Metadata: dict[str, str] | None = None,
        ContentType: str | None = None,
    ) -> dict[str, Any]: ...

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]: ...

    def create_multipart_upload(
        self, *, Bucket: str, Key: str, Metadata: dict[str, str] | None = None
    ) -> dict[str, Any]: ...

    def upload_part(
        self, *, Bucket: str, Key: str, PartNumber: int, UploadId: str, Body: bytes
    ) -> dict[str, Any]: ...

    def complete_multipart_upload(
        self,
        *,
        Bucket: str,
        Key: str,
        UploadId: str,
        MultipartUpload: dict[str, Any],
    ) -> dict[str, Any]: ...

    def abort_multipart_upload(self, *, Bucket: str, Key: str, UploadId: str) -> dict[str, Any]: ...

    def list_objects_v2(self, *, Bucket: str, Prefix: str) -> dict[str, Any]: ...

    def delete_object(self, *, Bucket: str, Key: str) -> dict[str, Any]: ...


class R2Config(BaseModel):
    """Configuration for Cloudflare R2 S3-compatible storage ($0.00 egress)."""

    account_id: str = Field(min_length=1)
    access_key_id: str = Field(min_length=1, repr=False)
    secret_access_key: str = Field(min_length=1, repr=False)
    bucket: str = Field(min_length=1)
    endpoint_url: str | None = None
    egress_usd_per_gb: float = Field(default=0.0, ge=0.0)
    multipart_threshold_bytes: int = Field(default=64 * 1024 * 1024, gt=0)
    part_size_bytes: int = Field(default=16 * 1024 * 1024, gt=0)

    @property
    def resolved_endpoint_url(self) -> str:
        if self.endpoint_url and self.endpoint_url.strip():
            return self.endpoint_url.strip()
        return f"https://{self.account_id.strip()}.r2.cloudflarestorage.com"


class R2UploadResult(BaseModel):
    """Structured result for an R2 upload with SHA-256 deduplication."""

    bucket: str
    key: str
    sha256: str
    size_bytes: int
    deduplicated: bool = False
    multipart: bool = False
    parts_count: int = 1


def compute_file_sha256(path: Path, *, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    """Stream-compute SHA-256 hex digest of a local file without loading it all into RAM."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            hasher.update(buf)
    return hasher.hexdigest()


class InMemoryR2S3Client:
    """In-memory S3-compatible double for deterministic offline unit tests."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], dict[str, Any]] = {}
        self.uploads: dict[str, dict[str, Any]] = {}
        self._upload_seq: int = 0
        self.put_count: int = 0
        self.multipart_count: int = 0
        self.delete_count: int = 0

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        rec = self.objects.get((Bucket, Key))
        if rec is None:
            raise KeyError(f"404 Not Found: {Bucket}/{Key}")
        return {
            "ContentLength": len(rec["Body"]),
            "Metadata": dict(rec["Metadata"]),
            "ETag": rec["ETag"],
        }

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes,
        Metadata: dict[str, str] | None = None,
        ContentType: str | None = None,
    ) -> dict[str, Any]:
        raw = bytes(Body)
        etag = hashlib.md5(raw, usedforsecurity=False).hexdigest()
        self.objects[(Bucket, Key)] = {
            "Body": raw,
            "Metadata": dict(Metadata or {}),
            "ContentType": ContentType or "application/octet-stream",
            "ETag": etag,
        }
        self.put_count += 1
        return {"ETag": etag}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        rec = self.objects.get((Bucket, Key))
        if rec is None:
            raise KeyError(f"404 Not Found: {Bucket}/{Key}")
        return {
            "Body": io.BytesIO(rec["Body"]),
            "ContentLength": len(rec["Body"]),
            "Metadata": dict(rec["Metadata"]),
            "ETag": rec["ETag"],
        }

    def create_multipart_upload(
        self, *, Bucket: str, Key: str, Metadata: dict[str, str] | None = None
    ) -> dict[str, Any]:
        self._upload_seq += 1
        uid = f"mp-{self._upload_seq:04d}"
        self.uploads[uid] = {
            "Bucket": Bucket,
            "Key": Key,
            "Metadata": dict(Metadata or {}),
            "Parts": {},
        }
        return {"UploadId": uid}

    def upload_part(
        self, *, Bucket: str, Key: str, PartNumber: int, UploadId: str, Body: bytes
    ) -> dict[str, Any]:
        up = self.uploads[UploadId]
        raw = bytes(Body)
        etag = hashlib.md5(raw, usedforsecurity=False).hexdigest()
        up["Parts"][int(PartNumber)] = (raw, etag)
        return {"ETag": etag}

    def complete_multipart_upload(
        self,
        *,
        Bucket: str,
        Key: str,
        UploadId: str,
        MultipartUpload: dict[str, Any],
    ) -> dict[str, Any]:
        up = self.uploads.pop(UploadId)
        ordered = [up["Parts"][p["PartNumber"]][0] for p in MultipartUpload["Parts"]]
        full = b"".join(ordered)
        etag = hashlib.md5(full, usedforsecurity=False).hexdigest()
        self.objects[(Bucket, Key)] = {
            "Body": full,
            "Metadata": up["Metadata"],
            "ContentType": "application/octet-stream",
            "ETag": etag,
        }
        self.multipart_count += 1
        return {"ETag": etag}

    def abort_multipart_upload(self, *, Bucket: str, Key: str, UploadId: str) -> dict[str, Any]:
        self.uploads.pop(UploadId, None)
        return {}

    def list_objects_v2(self, *, Bucket: str, Prefix: str) -> dict[str, Any]:
        contents = [
            {"Key": key, "Size": len(rec["Body"])}
            for (bkt, key), rec in sorted(self.objects.items())
            if bkt == Bucket and key.startswith(Prefix)
        ]
        return {"Contents": contents, "KeyCount": len(contents)}

    def delete_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.objects.pop((Bucket, Key), None)
        self.delete_count += 1
        return {}


class R2Store:
    """S3-compatible Cloudflare R2 client with SHA-256 dedup, atomic downloads, and checkpoints."""

    def __init__(
        self,
        config: R2Config,
        *,
        s3_client: S3ClientProtocol | None = None,
    ) -> None:
        self.config = config
        self._client = s3_client

    def _get_client(self) -> S3ClientProtocol:
        if self._client is not None:
            return self._client
        try:
            import boto3  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "boto3 no instalado; instale boto3 para conectar con Cloudflare R2 en produccion."
            ) from exc
        self._client = boto3.client(
            "s3",
            endpoint_url=self.config.resolved_endpoint_url,
            aws_access_key_id=self.config.access_key_id,
            aws_secret_access_key=self.config.secret_access_key,
            region_name="auto",
        )
        return self._client

    def _remote_matches_sha256(self, remote_key: str, expected_sha: str, expected_size: int) -> bool:
        client = self._get_client()
        try:
            head = client.head_object(Bucket=self.config.bucket, Key=remote_key)
        except Exception:
            return False
        meta = {str(k).lower(): str(v) for k, v in (head.get("Metadata") or {}).items()}
        remote_sha = meta.get("sha256", "")
        remote_len = int(head.get("ContentLength") or -1)
        return bool(remote_sha and remote_sha == expected_sha and remote_len == expected_size)

    def upload_file_dedup(
        self,
        local_path: Path,
        remote_key: str,
        *,
        force: bool = False,
    ) -> R2UploadResult:
        """Upload ``local_path`` to R2 with SHA-256 deduplication and multipart support."""
        src = Path(local_path)
        if not src.is_file():
            raise FileNotFoundError(f"Archivo local no encontrado para subir a R2: {src}")
        size_bytes = src.stat().st_size
        sha256_hex = compute_file_sha256(src)
        clean_key = remote_key.lstrip("/")

        if not force and self._remote_matches_sha256(clean_key, sha256_hex, size_bytes):
            return R2UploadResult(
                bucket=self.config.bucket,
                key=clean_key,
                sha256=sha256_hex,
                size_bytes=size_bytes,
                deduplicated=True,
                multipart=False,
                parts_count=0,
            )

        client = self._get_client()
        meta = {"sha256": sha256_hex}
        if size_bytes <= self.config.multipart_threshold_bytes:
            client.put_object(
                Bucket=self.config.bucket,
                Key=clean_key,
                Body=src.read_bytes(),
                Metadata=meta,
            )
            return R2UploadResult(
                bucket=self.config.bucket,
                key=clean_key,
                sha256=sha256_hex,
                size_bytes=size_bytes,
                deduplicated=False,
                multipart=False,
                parts_count=1,
            )

        # Multipart upload for large video/segment payloads
        created = client.create_multipart_upload(
            Bucket=self.config.bucket, Key=clean_key, Metadata=meta
        )
        upload_id = str(created["UploadId"])
        parts: list[dict[str, Any]] = []
        try:
            with src.open("rb") as fh:
                part_num = 1
                while True:
                    chunk = fh.read(self.config.part_size_bytes)
                    if not chunk:
                        break
                    resp = client.upload_part(
                        Bucket=self.config.bucket,
                        Key=clean_key,
                        PartNumber=part_num,
                        UploadId=upload_id,
                        Body=chunk,
                    )
                    parts.append({"PartNumber": part_num, "ETag": resp["ETag"]})
                    part_num += 1
            client.complete_multipart_upload(
                Bucket=self.config.bucket,
                Key=clean_key,
                UploadId=upload_id,
                MultipartUpload={"Parts": parts},
            )
        except Exception:
            client.abort_multipart_upload(
                Bucket=self.config.bucket, Key=clean_key, UploadId=upload_id
            )
            raise

        return R2UploadResult(
            bucket=self.config.bucket,
            key=clean_key,
            sha256=sha256_hex,
            size_bytes=size_bytes,
            deduplicated=False,
            multipart=True,
            parts_count=len(parts),
        )

    def download_file_atomic(
        self,
        remote_key: str,
        dest_path: Path,
        *,
        expected_sha256: str | None = None,
    ) -> Path:
        """Download an R2 object atomically (``.part -> verify -> os.replace``)."""
        client = self._get_client()
        clean_key = remote_key.lstrip("/")
        dest = Path(dest_path)
        dest.parent.mkdir(parents=True, exist_ok=True)

        obj = client.get_object(Bucket=self.config.bucket, Key=clean_key)
        body = obj["Body"]
        raw = body.read() if hasattr(body, "read") else bytes(body)
        meta = {str(k).lower(): str(v) for k, v in (obj.get("Metadata") or {}).items()}
        target_sha = expected_sha256 or meta.get("sha256") or None

        with tempfile.NamedTemporaryFile(
            dir=dest.parent, prefix=f".{dest.name}.", suffix=".part", delete=False
        ) as tmp:
            part_path = Path(tmp.name)
            try:
                tmp.write(raw)
                tmp.flush()
                tmp.close()
                if part_path.stat().st_size != len(raw):
                    raise OSError(f"Descarga R2 incompleta en {part_path}")
                if target_sha is not None:
                    actual_sha = compute_file_sha256(part_path)
                    if actual_sha != target_sha:
                        raise ValueError(
                            f"Integridad SHA-256 fallida descargando {clean_key}: "
                            f"{actual_sha} != {target_sha}"
                        )
                os.replace(part_path, dest)
            finally:
                tmp.close()
                part_path.unlink(missing_ok=True)
        return dest

    @staticmethod
    def checkpoint_key(batch_id: str, segment_index: int) -> str:
        return f"batches/{batch_id}/segments/seg_{int(segment_index):04d}.done.json"

    def write_segment_checkpoint(
        self,
        batch_id: str,
        segment_index: int,
        payload: dict[str, Any],
    ) -> str:
        """Atomically persist ``seg_XXXX.done.json`` checkpoint in R2."""
        key = self.checkpoint_key(batch_id, segment_index)
        raw = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
        sha = hashlib.sha256(raw).hexdigest()
        self._get_client().put_object(
            Bucket=self.config.bucket,
            Key=key,
            Body=raw,
            Metadata={"sha256": sha},
            ContentType="application/json",
        )
        return key

    def read_segment_checkpoint(
        self,
        batch_id: str,
        segment_index: int,
    ) -> dict[str, Any] | None:
        """Read ``seg_XXXX.done.json`` checkpoint from R2 or return None if absent."""
        key = self.checkpoint_key(batch_id, segment_index)
        try:
            obj = self._get_client().get_object(Bucket=self.config.bucket, Key=key)
        except Exception:
            return None
        body = obj["Body"]
        raw = body.read() if hasattr(body, "read") else bytes(body)
        return json.loads(raw.decode("utf-8"))

    def list_completed_segments(self, batch_id: str) -> list[int]:
        """List sorted segment indices with published ``seg_XXXX.done.json`` checkpoints."""
        prefix = f"batches/{batch_id}/segments/seg_"
        resp = self._get_client().list_objects_v2(Bucket=self.config.bucket, Prefix=prefix)
        indices: list[int] = []
        for entry in resp.get("Contents") or []:
            key = str(entry.get("Key", ""))
            name = key.rsplit("/", 1)[-1]
            if name.startswith("seg_") and name.endswith(".done.json"):
                num_str = name[len("seg_") : -len(".done.json")]
                if num_str.isdigit():
                    indices.append(int(num_str))
        return sorted(set(indices))

    def cleanup_batch_temporaries(
        self,
        batch_id: str,
        *,
        prefixes: Sequence[str] = ("tmp", "segments/tmp"),
    ) -> list[str]:
        """Delete temporary objects created for ``batch_id`` in R2."""
        client = self._get_client()
        deleted: list[str] = []
        for sub in prefixes:
            clean_sub = sub.strip("/")
            prefix = f"batches/{batch_id}/{clean_sub}/"
            resp = client.list_objects_v2(Bucket=self.config.bucket, Prefix=prefix)
            for entry in resp.get("Contents") or []:
                key = str(entry.get("Key", ""))
                if key:
                    client.delete_object(Bucket=self.config.bucket, Key=key)
                    deleted.append(key)
        return deleted


__all__ = [
    "InMemoryR2S3Client",
    "R2Config",
    "R2Store",
    "R2UploadResult",
    "S3ClientProtocol",
    "compute_file_sha256",
]
