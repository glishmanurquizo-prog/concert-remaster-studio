"""Crash recovery and durable Modal segment reconciliation (ADR-03 / ADR-07).

Reconciles in-flight segments persisted in SQLite ``segments`` after local crashes or
restarts using ``modal.FunctionCall.from_id()`` and ``modal.Volume.listdir()``.
"""

from __future__ import annotations

from collections.abc import Callable

import modal
from pydantic import BaseModel, Field

from apps.api.db.connection import StudioDatabase, utc_now_iso
from apps.api.services.vault import CredentialVault
from core.vsr_cloud.modal_app import WORK_VOL_NAME


class ReconciliationReport(BaseModel):
    """Summary of reconciling persisted segments against live Modal state."""

    batch_id: str
    reconciled_done: int = 0
    still_running: int = 0
    requeued_pending: int = 0
    failed: int = 0
    notes: list[str] = Field(default_factory=list)


def _poll_modal_call_status(call_id: str, vault: CredentialVault) -> str:
    """Return 'done', 'running', or 'failed' for a persisted Modal ``FunctionCall``."""
    with vault.modal_client() as client:
        fc = modal.FunctionCall.from_id(call_id, client=client)
        try:
            fc.get(timeout=0)
            return "done"
        except TimeoutError:
            return "running"


def _list_volume_done_markers(batch_id: str, vault: CredentialVault) -> set[str]:
    """List completed ``seg_XXXX.done.json`` markers from Modal Volume."""
    with vault.modal_client() as client:
        vol = modal.Volume.from_name(WORK_VOL_NAME, client=client)
        entries = vol.listdir(f"{batch_id}/segments")
    markers: set[str] = set()
    for entry in entries:
        path = str(getattr(entry, "path", ""))
        if path.endswith(".done.json"):
            markers.add(path.rsplit("/", 1)[-1])
    return markers


def reconcile_batch_state(
    db: StudioDatabase,
    vault: CredentialVault,
    batch_id: str,
    *,
    call_poller: Callable[[str], str] | None = None,
    volume_lister: Callable[[str], set[str]] | None = None,
) -> ReconciliationReport:
    """Reconcile all segments of ``batch_id`` via ``FunctionCall.from_id`` + ``Volume.listdir``."""
    report = ReconciliationReport(batch_id=batch_id)

    with db.read_conn() as conn:
        segs = conn.execute(
            """
            SELECT id, song_id, segment_index, status, modal_call_id
            FROM segments
            WHERE batch_id = ?
            ORDER BY segment_index ASC
            """,
            (batch_id,),
        ).fetchall()

    if not segs:
        report.notes.append("No hay segmentos registrados para este lote.")
        return report

    done_markers: set[str] = set()
    lister = volume_lister or (lambda bid: _list_volume_done_markers(bid, vault))
    try:
        done_markers = lister(batch_id)
    except Exception:
        report.notes.append("No se pudo consultar el volumen Modal.")

    poller = call_poller or (lambda cid: _poll_modal_call_status(cid, vault))
    now = utc_now_iso()

    with db.write_tx() as conn:
        for seg in segs:
            seg_id = str(seg["id"])
            seg_idx = int(seg["segment_index"])
            status = str(seg["status"])
            call_id = seg["modal_call_id"]
            marker_name = f"seg_{seg_idx:04d}.done.json"

            if status == "done":
                report.reconciled_done += 1
                continue

            if marker_name in done_markers:
                conn.execute(
                    "UPDATE segments SET status = 'done', finished_at = COALESCE(finished_at, ?) WHERE id = ?",
                    (now, seg_id),
                )
                report.reconciled_done += 1
                continue

            if call_id:
                try:
                    remote_state = poller(str(call_id))
                except Exception:
                    report.still_running += 1
                    report.notes.append(f"No se pudo verificar la llamada Modal {call_id}.")
                    continue

                if remote_state == "done":
                    conn.execute(
                        "UPDATE segments SET status = 'done', finished_at = ? WHERE id = ?",
                        (now, seg_id),
                    )
                    report.reconciled_done += 1
                elif remote_state == "running":
                    conn.execute(
                        "UPDATE segments SET status = 'running' WHERE id = ?",
                        (seg_id,),
                    )
                    report.still_running += 1
                else:
                    conn.execute(
                        "UPDATE segments SET status = 'queued', modal_call_id = NULL WHERE id = ?",
                        (seg_id,),
                    )
                    report.requeued_pending += 1
            else:
                conn.execute(
                    "UPDATE segments SET status = 'queued' WHERE id = ?",
                    (seg_id,),
                )
                report.requeued_pending += 1

        # Refresh song completion counts
        song_rows = conn.execute(
            "SELECT id FROM songs WHERE batch_id = ?",
            (batch_id,),
        ).fetchall()
        for srow in song_rows:
            sid = str(srow["id"])
            counts = conn.execute(
                """
                SELECT COUNT(*) AS total,
                       SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done_cnt
                FROM segments
                WHERE song_id = ?
                """,
                (sid,),
            ).fetchone()
            total_c = int(counts["total"] or 0)
            done_c = int(counts["done_cnt"] or 0)
            song_status = "done" if (total_c > 0 and done_c == total_c) else "queued"
            if report.still_running > 0 and song_status != "done":
                song_status = "running"
            conn.execute(
                """
                UPDATE songs
                SET completed_segments = ?, status = ?, updated_at = ?
                WHERE id = ?
                """,
                (done_c, song_status, now, sid),
            )

        batch_status = (
            "done"
            if (report.reconciled_done == len(segs))
            else ("running" if report.still_running > 0 else "queued")
        )
        conn.execute(
            """
            UPDATE batches
            SET status = ?, kill_switch_frozen = 0, updated_at = ?
            WHERE id = ?
            """,
            (batch_status, now, batch_id),
        )

    return report
