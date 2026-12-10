"""Two-class reconciliation (Task 9): PG is the single source of truth; Milvus
is derived state that can drift in exactly two ways on this stack.

  Class 1 — orphans: a Milvus row whose id has NO active PG chunk. Sources:
  delete_document's failed Milvus leg, a lost write race, PG-side wipes (the
  known test_pg_schema TRUNCATE pollution). Action: delete the rows (one
  ids= delete per target) + one audit row per purged id (actor="reconcile",
  action="purge_orphan", target=<chunk id>,
  evidence={"target": uri, "reason": "not_active_in_pg"}).

  Class 2 — expired-window desync (Task 6 known issue "同 uri 变内容 Milvus
  旧行 NULL→新旧并存"): a version switch / window close updated PG, but the
  old Milvus row still carries expired_at NULL, so old and new rows coexist
  in retrieval. Action: UPDATE the row's expired_at to the PG value via
  upsert — NOT delete: history queryability by date must survive, and the
  retrieval time filter already excludes expired rows. Plus one audit row per
  synced id (action="sync_expired", evidence={"target": uri, "expired_at": v}).

Scan discipline (ruling): both classes iterate Milvus rows via
query_iterator id extraction — get_collection_stats row_count lags on growing
segments (Task 6 fact) and is never consulted here.

Boundaries: reconcile does NOT touch MinIO (evidence retention is not a
reconcile concern) and does NOT physically compact (the 30d physical purge is
Plan B). Re-syncing pending_reindex documents the other direction (PG truth
missing in Milvus) is also out of scope — Plan B's dual-track pipeline owns
it; this job only removes / corrects rows Milvus should not still serve.

Operational discipline (fix round 1): do NOT run ingest batches concurrently
with reconcile (对账期间不得并发运行 ingest 批量导入). Idempotency is
DIRECTIONAL: missed deletions are picked up by the next run, but over-deletion
is permanent — the next diff cannot see rows already deleted, the writer's
sha256 gate makes a re-ingest skip, and pending_reindex re-sync is Plan B.
The pre-delete PG re-read (race guard below) narrows the racing-ingest window
to the read→delete gap but cannot close it; the single-operator dev guarantee
closes it, and Plan B's dual-track pipeline is the concurrent-correct
solution.

Per-target failures are captured in the report (an "error" entry) instead of
aborting the remaining targets; `make reconcile` exits 1 when any target
errored (ruling 4).
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass, field

from services.common import pg
from services.common.milvus import COLLECTION, ensure_collection, get_client
from services.common.settings import milvus_targets

logger = logging.getLogger(__name__)

ITER_BATCH = 1000  # query_iterator page size for the id scans
UPSERT_EXPR_BATCH = 500  # ids per `id in [...]` fetch before upsert

# upsert needs every non-function-output field (sparse is produced server-side
# by the BM25 Function, dense is fetched back verbatim)
FULL_ROW_FIELDS = [
    "id",
    "text",
    "dense",
    "doc_id",
    "version_id",
    "acl_labels",
    "acl_domain",
    "effective_at",
    "expired_at",
    "status",
]


@dataclass
class ReconcileReport:
    """Per-target outcome of one reconcile() run.

    targets[uri] = {"purged_orphans": n, "synced_expired": n}, or
    {"error": "..."} when the target itself failed (its classes were not
    completed — counts for it are not reported).
    """

    targets: dict[str, dict[str, int | str]] = field(default_factory=dict)

    @property
    def purged_total(self) -> int:
        return sum(int(t.get("purged_orphans", 0)) for t in self.targets.values())

    @property
    def synced_total(self) -> int:
        return sum(int(t.get("synced_expired", 0)) for t in self.targets.values())

    @property
    def failed(self) -> list[str]:
        return [uri for uri, t in self.targets.items() if "error" in t]


def _iter_ids(client, filter_expr: str) -> set[int]:
    """Query-iteration id extraction (ruling: never get_collection_stats)."""
    ids: set[int] = set()
    iterator = client.query_iterator(
        COLLECTION, batch_size=ITER_BATCH, filter=filter_expr, output_fields=["id"]
    )
    try:
        while True:
            batch = iterator.next()
            if not batch:
                break
            ids.update(int(row["id"]) for row in batch)
    finally:
        iterator.close()
    return ids


def reconcile(
    targets: list[str] | None = None, *, now_ts: int | None = None
) -> ReconcileReport:
    """Diff PG truth against every Milvus target: purge orphans (class 1),
    sync closed windows (class 2). Returns per-target counts.

    PG truth is snapshotted once for the diff, and the class-1 candidate set
    is RE-READ from PG immediately before the delete call (race guard, fix
    round 1): only ids still absent from fresh PG truth get purged. Idempotency
    is directional — missed deletions are picked up by the next run;
    over-deletion is NOT self-healing (the next diff cannot see rows already
    deleted, the writer's sha256 gate makes re-ingest skip, pending_reindex
    re-sync is Plan B), which is exactly what the double-check guards. The
    residual read→delete window is closed operationally: 对账期间不得并发
    运行 ingest 批量导入 (module docstring).
    """
    now_ts = int(time.time()) if now_ts is None else int(now_ts)
    target_uris = list(targets) if targets is not None else milvus_targets()

    active_ids = pg.active_chunk_ids()
    expired_map = pg.expired_chunk_windows(now_ts)

    report = ReconcileReport()
    for uri in target_uris:
        try:
            report.targets[uri] = _reconcile_target(uri, active_ids, expired_map)
        except Exception as exc:
            logger.exception("reconcile failed on target %s", uri)
            report.targets[uri] = {"error": f"{type(exc).__name__}: {exc}"}
    return report


def _reconcile_target(
    uri: str, active_ids: set[int], expired_map: dict[int, int]
) -> dict[str, int]:
    """One target: class 1 purge, then class 2 sync. Purge runs FIRST so an
    orphan can never be re-upserted by the sync pass."""
    ensure_collection(uri)  # writer startup discipline, idempotent
    client = get_client(uri)

    # ---- class 1: milvus-only ids (orphans) -> delete + audit ----
    candidates = sorted(_iter_ids(client, "id >= 0") - active_ids)
    if candidates:
        # RACE GUARD (fix round 1): active_ids was snapshotted before the
        # Milvus scan, so rows an ingest committed in between are not in it
        # and would be purged — permanently, with no self-heal path (the
        # next diff cannot see deleted rows, sha256 re-ingest skips,
        # pending_reindex re-sync is Plan B). Re-read PG truth at the last
        # possible moment: only ids STILL absent from fresh truth get
        # purged. This is the narrowest window one read allows (read→delete
        # gap, milliseconds); 对账期间不得并发运行 ingest 批量导入.
        fresh_active = pg.active_chunk_ids()
        orphans = [cid for cid in candidates if cid not in fresh_active]
        rescued = len(candidates) - len(orphans)
        if rescued:
            logger.info(
                "target %s: race guard rescued %d row(s) committed during the scan",
                uri, rescued,
            )
    else:
        orphans = []
    if orphans:
        client.delete(COLLECTION, ids=orphans)
        client.flush(COLLECTION)
    for chunk_id in orphans:
        pg.write_audit(
            actor="reconcile",
            action="purge_orphan",
            target=str(chunk_id),
            evidence={"target": uri, "reason": "not_active_in_pg"},
        )
    if orphans:
        logger.info("target %s: purged %d orphan vector(s)", uri, len(orphans))

    # ---- class 2: PG window closed but milvus row still NULL -> upsert ----
    stale = sorted(_iter_ids(client, "expired_at IS NULL") & set(expired_map))
    synced = 0
    for start in range(0, len(stale), UPSERT_EXPR_BATCH):
        batch_ids = stale[start : start + UPSERT_EXPR_BATCH]
        rows = client.query(
            COLLECTION, filter=f"id in {batch_ids}", output_fields=FULL_ROW_FIELDS
        )
        upserts: list[dict] = []
        for entity in rows:
            row = dict(entity)
            chunk_id = int(row["id"])
            if chunk_id not in expired_map:
                continue  # vanished between the two scans — nothing to sync
            row["expired_at"] = expired_map[chunk_id]
            upserts.append(row)
        if upserts:
            client.upsert(COLLECTION, data=upserts)
            client.flush(COLLECTION)
        for row in upserts:
            chunk_id = int(row["id"])
            pg.write_audit(
                actor="reconcile",
                action="sync_expired",
                target=str(chunk_id),
                evidence={"target": uri, "expired_at": row["expired_at"]},
            )
        synced += len(upserts)
    if stale:
        logger.info("target %s: synced %d expired row(s)", uri, synced)

    return {"purged_orphans": len(orphans), "synced_expired": synced}


def main() -> int:
    """`make reconcile` entry (ruling 4): per-target class-1/class-2 counts,
    exit code 1 when the reconcile itself errored (any target failed, or the
    PG/Milvus work could not run at all)."""
    started = time.perf_counter()
    try:
        report = reconcile()
    except Exception as exc:
        print(f"reconcile FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    for uri, outcome in report.targets.items():
        if "error" in outcome:
            print(f"{uri}: FAILED ({outcome['error']})")
        else:
            print(
                f"{uri}: class1 purged_orphans={outcome['purged_orphans']} "
                f"class2 synced_expired={outcome['synced_expired']}"
            )
    print(
        f"reconcile done in {time.perf_counter() - started:.1f}s — "
        f"purged_orphans={report.purged_total} synced_expired={report.synced_total}"
        + (f" — FAILED targets: {', '.join(report.failed)}" if report.failed else "")
    )
    return 1 if report.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
