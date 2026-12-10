"""Soft-delete chain (Task 9, R4): PG truth flip -> Milvus delete fan-out ->
MinIO evidence retained (查询不可达口径).

delete_document(doc_id), in the ruling-2 order:

1. pg.mark_deleted — transactional status flip (documents + chunks 1 -> 0)
   plus the PG-side system audit row. Idempotent: an unknown or already
   deleted doc flips nothing and returns [].
2. Per-target Milvus delete by the flipped chunk ids (MILVUS_TARGETS fan-out,
   bounded retries). Deleting a non-existent id is a server-side no-op (it
   returns a count, never errors — verified on Milvus 2.6.0), so re-deleting
   after a partial failure is safe.
3. MinIO evidence is deliberately RETAINED (design 3.9): the content becomes
   unreachable through retrieval, the evidence objects stay for audit /
   traceability. No physical compaction either — the 30d physical purge is
   Plan B scope.
4. One admin audit row (actor="admin_cli", action="delete_document") recording
   the flipped chunk ids and the per-target outcome — operation metadata only,
   never content fragments (R4). Written only when step 1 actually flipped
   something: a no-op repeat has no Milvus work to record, and pg.mark_deleted
   has already journaled the (empty) delete itself.

Degradation stance (R2, same as the ingest writer): the PG flip is the source
of truth and has already committed, so a failing Milvus target is recorded in
the audit row and returned in targets_failed — delete_document does NOT raise.
Residue rows (ids no longer PG-active) become class-1 orphans that
reconcile() purges on its next run.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from services.common import pg
from services.common.milvus import COLLECTION, get_client
from services.common.settings import milvus_targets

logger = logging.getLogger(__name__)

DELETE_RETRIES = 3  # per target, bounded — the admin path must terminate
RETRY_BACKOFF_S = 1.0


@dataclass
class DeleteResult:
    """Outcome of one delete_document call (chunk_ids empty = no-op)."""

    doc_id: int
    chunk_ids: list[int]
    targets_ok: list[str] = field(default_factory=list)
    targets_failed: list[str] = field(default_factory=list)


def delete_document(doc_id: int, *, targets: list[str] | None = None) -> DeleteResult:
    """Soft-delete one document across the whole chain.

    Idempotent: a second call (or an unknown doc_id) is a no-op returning
    empty lists — no state flip, no Milvus traffic, no second admin audit row
    (pg.mark_deleted's own per-call audit row is its recorded semantics).
    """
    target_uris = list(targets) if targets is not None else milvus_targets()

    # 1. PG truth first — one transaction (status flip + system audit row)
    chunk_ids = pg.mark_deleted(doc_id)
    if not chunk_ids:
        return DeleteResult(doc_id, [], [], [])

    # 2. Milvus derived state, per target, idempotent with bounded retries
    targets_ok: list[str] = []
    targets_failed: list[str] = []
    for uri in target_uris:
        deleted = False
        for attempt in range(1, DELETE_RETRIES + 1):
            try:
                get_client(uri).delete(COLLECTION, ids=chunk_ids)
                deleted = True
                break
            except Exception as exc:
                logger.warning(
                    "milvus delete attempt %d/%d on %s failed for doc %s: %s",
                    attempt, DELETE_RETRIES, uri, doc_id, exc,
                )
                time.sleep(RETRY_BACKOFF_S * attempt)
        (targets_ok if deleted else targets_failed).append(uri)

    # 3. MinIO evidence retained by omission — see module docstring.
    # 4. admin audit row (operation metadata only, R4)
    pg.write_audit(
        actor="admin_cli",
        action="delete_document",
        target=str(doc_id),
        evidence={
            "chunk_ids": chunk_ids,
            "targets_ok": targets_ok,
            "targets_failed": targets_failed,
        },
    )
    if targets_failed:
        logger.error(
            "delete_document(%s): milvus targets failed (%s) — residue rows become "
            "reconcile class-1 orphans",
            doc_id,
            ", ".join(targets_failed),
        )
    return DeleteResult(doc_id, chunk_ids, targets_ok, targets_failed)
