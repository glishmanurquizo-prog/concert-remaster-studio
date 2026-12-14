"""Stage 2 routing, durable attempt accounting and artifact handoff."""

import hashlib
import json
import os
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from apps.api.db.connection import StudioDatabase, utc_now_iso
from apps.api.services.vault import CredentialVault
from core.vsr_cloud.artifact_store import ArtifactStore, S3ArtifactStore
from core.vsr_cloud.kill_switch import register_provider_secrets
from core.vsr_cloud.provider_router import ProviderRouter
from core.vsr_cloud.providers import CerebriumProvider, CloudWorkerProvider, LightningProvider
from core.vsr_cloud.providers.base import ProviderBudgetState, SegmentDispatchRequest
from core.vsr_cloud.providers.daytona_cpu import DaytonaCPUProvider

TAGS = {"modal": "MOD", "cerebrium": "CRB", "lightning": "LGT"}


def storage_env(vault: CredentialVault) -> dict[str, str]:
    backend = os.getenv("STUDIO_ARTIFACT_STORE", "upcloud_s3")
    if backend not in {"upcloud_s3", "r2"}:
        raise ValueError("Almacén de artefactos no admitido")
    env = vault.get_provider_env(backend)
    if not env:
        raise ValueError("Faltan credenciales S3 en bóveda")
    if backend == "r2":
        creds = vault.load_credentials()
        return env | {
            "S3_ENDPOINT_URL": f"https://{creds['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com",
            "S3_REGION": "auto",
            "S3_BUCKET": creds["R2_BUCKET"],
        }
    for key in (
        "S3_ENDPOINT_URL",
        "S3_REGION",
        "S3_BUCKET",
        "S3_TRIAL_STARTED_AT",
        "S3_ADDRESSING_STYLE",
    ):
        if os.getenv(key):
            env[key] = os.environ[key]
    return env


def artifact_store(env: dict[str, str]) -> S3ArtifactStore:
    trial = env.get("S3_TRIAL_STARTED_AT")
    return S3ArtifactStore(
        endpoint_url=env["S3_ENDPOINT_URL"],
        region_name=env["S3_REGION"],
        bucket=env["S3_BUCKET"],
        addressing_style=env.get("S3_ADDRESSING_STYLE", "path"),
        trial_started_at=datetime.fromisoformat(trial) if trial else None,
        access_key_id=env["AWS_ACCESS_KEY_ID"],
        secret_access_key=env["AWS_SECRET_ACCESS_KEY"],
    )


def external_providers(
    db: StudioDatabase,
    vault: CredentialVault | None = None,
    worker_env: dict[str, str] | None = None,
    *,
    shutdown: bool = False,
) -> list[CloudWorkerProvider]:
    rows = {r["provider_id"]: r for r in db.list_cloud_providers() if r["enabled"]}
    runs: dict[str, list[str]] = {}
    if shutdown:
        with db.read_conn() as conn:
            for row in conn.execute(
                """SELECT provider_id, provider_run_id FROM segments
                   WHERE provider_run_id IS NOT NULL OR
                   (provider_id IS NOT NULL AND status IN ('running','cancel_pending'))"""
            ):
                registered = runs.setdefault(row["provider_id"], [])
                if row["provider_run_id"]:
                    registered.append(row["provider_run_id"])
    providers: list[CloudWorkerProvider] = []
    try:
        creds = vault.load_credentials() if vault else {}
    except Exception:
        if not shutdown:
            raise
        # Unknown inventory must never be reported as idle.
        creds = {}
        runs.setdefault("cerebrium", [])
        runs.setdefault("lightning", [])
        runs.setdefault("daytona", [])
    cerebrium = ("CEREBRIUM_API_KEY", "CEREBRIUM_SERVICE_ACCOUNT_TOKEN", "CEREBRIUM_ENDPOINT")
    lightning = ("LIGHTNING_API_KEY", "LIGHTNING_USER_ID", "LIGHTNING_TEAMSPACE")
    config = {k: creds.get(k) or os.getenv(k, "") for k in (*cerebrium, *lightning)}
    if vault or (shutdown and any(config.values())):
        register_provider_secrets(creds | config)
    if shutdown:
        with db.read_conn() as conn:
            pending = conn.execute("SELECT 1 FROM provider_reservations WHERE provider_id='daytona'").fetchone()
        key = creds.get("DAYTONA_API_KEY", "")
        if key or pending or "daytona" in rows or "daytona" in runs:
            providers.append(DaytonaCPUProvider(db, key))
    if "cerebrium" in rows or "cerebrium" in runs or (shutdown and any(config[k] for k in cerebrium)):
        providers.append(
            CerebriumProvider(
                endpoint=config["CEREBRIUM_ENDPOINT"],
                api_key=config["CEREBRIUM_API_KEY"],
                service_token=config["CEREBRIUM_SERVICE_ACCOUNT_TOKEN"],
                run_ids=tuple(runs.get("cerebrium", [])),
            )
        )
    if "lightning" in rows or "lightning" in runs or (shutdown and any(config[k] for k in lightning)):
        row = rows.get("lightning", {})
        providers.append(
            LightningProvider(
                teamspace=config["LIGHTNING_TEAMSPACE"],
                api_key=config["LIGHTNING_API_KEY"],
                user_id=config["LIGHTNING_USER_ID"],
                image=os.getenv("LIGHTNING_IMAGE", ""),
                worker_env={
                    k: os.environ[k] for k in ("CRS_CACHE_MOUNT", "CRS_WORK_MOUNT", "CRS_COMFYUI_DIR")
                    if os.getenv(k)
                } | (worker_env or {}),
                max_concurrency=row.get("max_concurrency", 2),
                **json.loads(row.get("config_json", "{}")),
            )
        )
    return providers


def _base(req: SegmentDispatchRequest) -> str:
    return f"{req.artifact_prefix.rstrip('/')}/seg_{req.segment_id:04d}"


def fingerprint(req: SegmentDispatchRequest) -> str:
    config = req.config | {"work_scale": req.scale_tier}
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


class MultiCloudDispatcher:
    def __init__(
        self,
        db: StudioDatabase,
        providers: Iterable[CloudWorkerProvider],
        store: ArtifactStore | None = None,
        *,
        max_retries: int = 2,
        poll_s: float = 2,
        remote_cpu: bool = False,
    ):
        self.db = db
        self.router = ProviderRouter(providers)
        self.providers = {p.capabilities().provider_id: p for p in self.router.providers}
        self.store = store
        self.max_retries = max_retries
        self.poll_s = poll_s
        self.remote_cpu = remote_cpu

    def _budgets(self) -> dict[str, ProviderBudgetState]:
        states = {}
        for row in self.db.list_cloud_providers():
            key = row["provider_id"]
            if key in self.providers and row["enabled"]:
                states[key] = ProviderBudgetState.from_row(row)
        return states

    def estimate(self, requests: Iterable[SegmentDispatchRequest]) -> dict[str, Any]:
        budgets = self._budgets()
        result = {k: {"segments": 0, "estimated_usd": 0.0, "alerts": []} for k in budgets}
        for key, state in budgets.items():
            if state.expires_at_iso and datetime.fromisoformat(
                state.expires_at_iso
            ) <= datetime.now(UTC) + timedelta(days=14):
                result[key]["alerts"].append("Créditos vencidos o con vencimiento en 14 días")
        for req in requests:
            decision = self.router.route(req, budgets, activity={}, prefer_cerebrium=True)
            for key, reason in decision.rejected.items():
                if (
                    key in result
                    and "hard_cap_usd" in reason
                    and reason not in result[key]["alerts"]
                ):
                    result[key]["alerts"].append(reason)
            key = decision.provider_id
            if not key:
                result.setdefault(
                    "unassigned",
                    {"segments": 0, "estimated_usd": 0.0, "alerts": ["Sin proveedor elegible"]},
                )["segments"] += 1
                continue
            cost = decision.est_cost_usd or 0
            result[key]["segments"] += 1
            result[key]["estimated_usd"] = round(result[key]["estimated_usd"] + cost, 12)
            budgets[key] = replace(
                budgets[key], credits_used_usd=budgets[key].credits_used_usd + cost * 1.15
            )
        return result

    def _marker(self, req: SegmentDispatchRequest) -> dict | None:
        if self.store is None or not self.store.exists(_base(req) + ".done.json"):
            return None
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "done.json"
            self.store.download_file(_base(req) + ".done.json", path)
            marker = json.loads(path.read_text(encoding="utf-8"))
        if (
            marker.get("job_id") != req.job_id
            or marker.get("segment_id") != req.segment_id
            or marker.get("config_sha256") != fingerprint(req)
            or not self.store.exists(_base(req) + ".mp4")
            or (
                req.config.get("enable_rife")
                and not self.store.exists(_base(req) + "_vfi_decisions.json")
            )
        ):
            raise ValueError("Marcador incompatible o artefactos incompletos")
        return marker

    def _settle(
        self, seg: str, key: str, run: str, amount: float, elapsed: float, status: str, source: str,
        reservation: str,
    ) -> None:
        with self.db.write_tx() as conn:
            self.db.release_provider_reservation(reservation, key, conn)
            row = conn.execute(
                "SELECT batch_id,song_id FROM segments WHERE id=?", (seg,)
            ).fetchone()
            if row:
                charged = self.db.record_cost_entry_once(
                    conn=conn,
                    provider=key,
                    stage="stage2_vsr",
                    batch_id=row["batch_id"],
                    song_id=row["song_id"],
                    segment_id=seg,
                    duration_s=elapsed,
                    usd_amount=amount,
                    meta={"modal_call_id": f"{key}/{run}", "source": source, "status": status},
                )
                if charged:
                    self.db.record_provider_spend(key, amount, conn=conn)
                else:
                    return
                conn.execute(
                    """UPDATE segments SET provider_id=?,
                    status=CASE WHEN ?='preempted' AND status='running' THEN 'queued' ELSE status END,
                    provider_run_id=CASE WHEN ?='unknown'
                    THEN provider_run_id ELSE NULL END WHERE id=?""",
                    (key, status, status, seg),
                )
                if status == "completed":
                    conn.execute(
                        """UPDATE segments SET status='done', finished_at=?
                                    WHERE id=? AND status='running'""",
                        (utc_now_iso(), seg),
                    )
                    conn.execute(
                        """UPDATE songs SET completed_segments=(SELECT COUNT(*) FROM segments
                                 WHERE song_id=songs.id AND status='done') WHERE id=?""",
                        (row["song_id"],),
                    )

    def _attempt(
        self,
        seg: str,
        req: SegmentDispatchRequest,
        key: str,
        allowed: Callable[[], bool],
        sync: Callable,
        notify: Callable,
        reservation: str,
        abort: threading.Event,
    ) -> str:
        provider = self.providers[key]
        try:
            if abort.is_set() or not allowed() or self.db.is_kill_switch_frozen():
                raise RuntimeError("Despacho detenido")
            start = time.monotonic()
            handle = provider.submit_segment(req)
        except BaseException:
            abort.set()
            self.db.settle_provider(reservation, 0)
            raise
        status = "unknown"
        data = {}
        try:
            with self.db.write_tx() as conn:
                conn.execute(
                    """UPDATE segments SET provider_id=?,provider_run_id=?,worker_gpu=?,
                    status='running',started_at=? WHERE id=? AND status IN ('queued','running')""",
                    (
                        key,
                        handle.instance_id,
                        provider.capabilities().gpu_model,
                        utc_now_iso(),
                        seg,
                    ),
                )
            notify(f"[{TAGS[key]}] seg_{req.segment_id:04d} {req.scale_tier}")
            while True:
                if (
                    abort.is_set() or not allowed()
                    or self.db.is_kill_switch_frozen()
                    or time.monotonic() - start > 3600
                ):
                    raise RuntimeError("Despacho detenido o tiempo agotado")
                result = provider.poll_segment(handle)
                data = result.result if isinstance(result.result, dict) else {}
                if result.status not in {"running", "pending"}:
                    code = data.get("exit_code", result.result)
                    status = "preempted" if code in (75, "75") else result.status
                    break
                abort.wait(self.poll_s)
            if status == "completed" and key == "modal":
                if self.remote_cpu:
                    # The Stage 3 sandbox transfers and checks the committed Volume artifacts.
                    if data.get("job_id") != req.job_id or data.get("segment_index") != req.segment_id:
                        raise ValueError("Respuesta de Modal incompatible")
                    return status
                sync(req, "modal")
            marker = self._marker(req)
            if marker is not None:
                data = marker | data
                if key != "modal":
                    sync(req, "external")
                status = "completed"
                return status
            if status == "completed" and self.store is not None:
                raise RuntimeError("Falta el marcador de finalización")
            return status
        except Exception:
            abort.set()
            if status == "unknown":
                provider.cancel_segment(handle)
            else:
                status = "failed"
            raise
        finally:
            elapsed = time.monotonic() - start
            source = "local_elapsed"
            if isinstance(data.get("runtimeMs"), (float, int)):
                elapsed, source = data["runtimeMs"] / 1000, "runtimeMs"
            elif isinstance(data.get("elapsed_s"), (float, int)):
                elapsed, source = float(data["elapsed_s"]), "elapsed_s"
            if isinstance(data.get("cost_usd"), (float, int)):
                amount, source = float(data["cost_usd"]), "provider"
            else:
                amount = provider.estimate_segment_cost(replace(req, estimated_gpu_sec=elapsed))
            self._settle(seg, key, handle.instance_id, amount, elapsed, status, source, reservation)

    def dispatch(
        self,
        requests: dict[str, SegmentDispatchRequest],
        *,
        allowed: Callable[[], bool] = lambda: True,
        sync: Callable = lambda req, mode: None,
        notify: Callable = lambda msg: None,
    ) -> list[str]:
        pending = {}
        for seg, req in requests.items():
            if self._marker(req) is None:
                pending[seg] = (0, None)
            else:
                sync(req, "external")
        if not pending:
            return list(requests)
        live = {}
        for key in self._budgets():
            try:
                live[key] = len(self.providers[key].list_active_instances())
            except Exception:
                live[key] = self.providers[key].capabilities().max_concurrency
        active = {}
        abort = threading.Event()
        with ThreadPoolExecutor(
            max_workers=min(
                20, sum(p.capabilities().max_concurrency for p in self.providers.values()) or 1
            )
        ) as pool, ExitStack() as cleanup:
            cleanup.callback(abort.set)
            while pending or active:
                if not allowed() or self.db.is_kill_switch_frozen():
                    raise RuntimeError("Cola detenida")
                budgets = self._budgets()
                slots = Counter(live)
                for _, key, _, cost in active.values():
                    slots[key] += 1
                    if key in budgets:
                        budgets[key] = replace(
                            budgets[key],
                            credits_used_usd=budgets[key].credits_used_usd + cost * 1.15,
                        )
                for seg, (attempt, previous) in list(pending.items()):
                    if abort.is_set():
                        break
                    req = requests[seg]
                    candidates = {k: s for k, s in budgets.items() if k != previous}
                    if (
                        req.scale_tier == "2.0x"
                        and "cerebrium" in candidates
                        and slots["cerebrium"] > live.get("cerebrium", 0)
                    ):
                        best = self.router.route(
                            req, candidates, activity=live, prefer_cerebrium=True
                        )
                        if best.provider_id == "cerebrium":
                            candidates = {"cerebrium": candidates["cerebrium"]}
                    decision = self.router.route(
                        req, candidates, activity=slots, prefer_cerebrium=True
                    )
                    if not decision.provider_id and previous:
                        # Wait for an eligible alternative already busy in this batch.
                        if self.router.route(req, candidates, activity=live).provider_id:
                            continue
                        decision = self.router.route(
                            req, budgets, activity=slots, prefer_cerebrium=True
                        )
                    key = decision.provider_id
                    if not key:
                        continue
                    cost = decision.est_cost_usd or 0
                    slots[key] += 1
                    budgets[key] = replace(
                        budgets[key], credits_used_usd=budgets[key].credits_used_usd + cost * 1.15
                    )
                    reservation = self.db.reserve_provider(key, cost * 1.15)
                    try:
                        future = pool.submit(
                            self._attempt, seg, req, key, allowed, sync, notify, reservation, abort
                        )
                    except BaseException:
                        self.db.settle_provider(reservation, 0)
                        raise
                    active[future] = (seg, key, attempt, cost)
                    del pending[seg]
                if not active:
                    raise RuntimeError(
                        "Sin saldo, cupo o proveedor elegible para los segmentos pendientes"
                    )
                for future in wait(active, return_when=FIRST_COMPLETED).done:
                    seg, key, attempt, _ = active.pop(future)
                    status = future.result()
                    if status == "preempted" and attempt < self.max_retries:
                        pending[seg] = (attempt + 1, key)
                    elif status != "completed":
                        raise RuntimeError(f"Segmento {seg} fallido en {key}")
        return list(requests)
