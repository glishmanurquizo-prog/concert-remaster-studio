"""Short-lived, labelled CPU sandboxes. No GPU scheduling or SDK import at startup."""

import json
import os
import tempfile
import time
import zipfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from apps.api.db.connection import StudioDatabase
from core.vsr_cloud.providers.base import ActiveInstanceInfo, ProviderCapabilities
from core.vsr_cloud.rate_card import daytona_cost_usd

LABELS = {"studio": "concert-remaster", "role": "cpu"}
STAGE_SECONDS = 900


class DaytonaCPUProvider:
    def __init__(
        self,
        db: StudioDatabase,
        api_key: str,
        *,
        cpu: int = 8,
        memory_gb: int = 16,
        disk_gib: int = 10,
        auto_stop_interval: int = 15,
        client: Any = None,
    ):
        self.db = db
        self._key = api_key
        self.cpu, self.memory_gb, self.disk_gib = cpu, memory_gb, disk_gib
        self.auto_stop_interval = auto_stop_interval
        self._client = client

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities("daytona", "", 0, False, 1, 0)

    @contextmanager
    def _sdk(self) -> Iterator[Any]:
        if not self._key:
            raise ValueError("Falta la clave de Daytona en la bóveda")
        if self._client is not None:
            yield self._client
            return
        try:
            from daytona import Daytona, DaytonaConfig

            root = Daytona(DaytonaConfig(api_key=self._key))
            client = root.v0
        except ImportError:
            raise RuntimeError("Falta el SDK de Daytona. Se requiere el extra daytona.") from None
        except Exception:
            raise RuntimeError("No se pudo inicializar Daytona") from None
        try:
            yield client
        finally:
            root.close()

    @staticmethod
    def _sandboxes(client: Any) -> list[Any]:
        try:
            return [
                box
                for box in client.list()
                if all((box.labels or {}).get(k) == v for k, v in LABELS.items())
            ]
        except Exception:
            raise RuntimeError("No se pudo verificar el inventario de Daytona") from None

    def list_active_instances(self) -> list[ActiveInstanceInfo]:
        with self._sdk() as client:
            return [ActiveInstanceInfo(box.id, "daytona") for box in self._sandboxes(client)]

    def terminate_all(self) -> None:
        with self._sdk() as client:
            failed = False
            for box in self._sandboxes(client):
                try:
                    box.delete(wait=True)
                except Exception:
                    failed = True
            if failed or self._sandboxes(client):
                raise RuntimeError("No se pudo confirmar la eliminación de los sandboxes Daytona")

    def _params(self, env: dict[str, str], token: str) -> Any:
        from daytona.v0 import CreateSandboxFromImageParams, Image, Resources

        image = os.getenv("STUDIO_DAYTONA_IMAGE") or Image.base(
            "python:3.12-bookworm"
        ).run_commands(
            "apt-get update && apt-get install -y ffmpeg",
            "pip install torch --index-url https://download.pytorch.org/whl/cpu",
            "pip install modal numpy psutil pydantic boto3 opencv-python-headless scipy safetensors",
        )
        return CreateSandboxFromImageParams(
            image=image,
            resources=Resources(cpu=self.cpu, memory=self.memory_gb, disk=self.disk_gib),
            auto_stop_interval=self.auto_stop_interval,
            auto_delete_interval=0,
            labels={**LABELS, "reservation": token},
            env_vars=env,
        )

    @staticmethod
    def _execute(box: Any, mode: str, job: dict[str, Any], seconds: int) -> None:
        root = Path(__file__).resolve().parents[3]
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "worker.zip"
            with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
                for source in (root / "core").rglob("*.py"):
                    bundle.write(source, source.relative_to(root))
                for name in ("core/vsr_cloud/versions.lock.json", "ops/daytona_cpu_worker.py"):
                    bundle.write(root / name, name)
                bundle.writestr("job.json", json.dumps(job))
            box.fs.upload_file(str(archive), "/tmp/worker.zip")
        result = box.process.exec(
            "cd /tmp && python -m zipfile -e worker.zip studio && cd studio && "
            f"python -m ops.daytona_cpu_worker --mode {mode} --job job.json",
            timeout=seconds,
        )
        if result.exit_code != 0:
            raise RuntimeError("Falló el worker CPU")

    def _run(
        self, mode: str, job: dict[str, Any], env: dict[str, str], seconds: int
    ) -> dict[str, Any]:
        with self._sdk() as client:
            return self._execute_stage(client, mode, job, env, seconds)

    def _execute_stage(
        self, client: Any, mode: str, job: dict[str, Any], env: dict[str, str], seconds: int
    ) -> dict[str, Any]:
        estimate = daytona_cost_usd(seconds, self.cpu, self.memory_gb, self.disk_gib)
        token = self.db.reserve_provider("daytona", estimate * 1.15)
        box = None
        attempted = False
        try:
            params = self._params(env, token)
            if self.db.is_kill_switch_frozen():
                raise RuntimeError("Cola detenida")
            start = time.perf_counter()
            attempted = True
            box = client.create(params, timeout=seconds)
            if self.db.is_kill_switch_frozen():
                raise RuntimeError("Cola detenida")
            remaining = int(seconds - (time.perf_counter() - start))
            if remaining <= 0:
                raise RuntimeError("Tiempo de Daytona agotado")
            self._execute(box, mode, job, remaining)
        except Exception as exc:
            if not attempted and isinstance(exc, (ValueError, RuntimeError)):
                raise
            raise RuntimeError(f"Falló Daytona en {mode}") from None
        finally:
            targets = []
            if attempted:
                try:
                    # Creation can time out after the provider allocated a sandbox.
                    if box is not None:
                        targets = [box]
                    else:
                        for attempt in range(3):
                            targets = [
                                b for b in self._sandboxes(client)
                                if b.labels.get("reservation") == token
                            ]
                            if targets:
                                break
                            if attempt < 2:
                                time.sleep(0.25)
                    for target in targets:
                        target.delete(wait=True)
                    if any(
                        b.labels.get("reservation") == token or (box and b.id == box.id)
                        for b in self._sandboxes(client)
                    ):
                        raise RuntimeError
                except Exception:
                    raise RuntimeError(
                        "Eliminación Daytona sin confirmar. Reserva retenida."
                    ) from None
            elapsed = time.perf_counter() - start if targets else 0
            cost = daytona_cost_usd(elapsed, self.cpu, self.memory_gb, self.disk_gib)
            self.db.settle_provider(
                token,
                cost,
                stage=mode,
                duration_s=elapsed,
                batch_id=job.get("batch_id"),
                song_id=job.get("song_id"),
            )
        return {"mode": mode, "elapsed_s": elapsed, "estimated_usd": cost, "deleted": True}

    def run_stage1_remote(
        self, job: dict[str, Any], env: dict[str, str], *, seconds: int = STAGE_SECONDS
    ) -> dict[str, Any]:
        return self._run("stage1", job, env, seconds)

    def run_stage3_audio_qa_remote(
        self, job: dict[str, Any], env: dict[str, str], *, seconds: int = STAGE_SECONDS
    ) -> dict[str, Any]:
        return self._run("stage3-audio-qa", job, env, seconds)
