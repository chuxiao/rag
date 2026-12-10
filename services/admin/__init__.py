"""Admin operations (Task 9): soft-delete chain + two-class reconciliation.

Modules:
- delete.py: delete_document(doc_id) — PG truth flip, per-target Milvus
  delete (idempotent), MinIO evidence retained, admin audit row.
- reconcile.py: reconcile() — purge Milvus orphans (class 1) and sync
  closed-window rows whose Milvus expired_at is still NULL (class 2),
  per target, via query iteration; per-target counts for `make reconcile`.

Both reuse the pg.py / milvus.py helpers (Task 9 incremental additions:
pg.active_chunk_ids / pg.expired_chunk_windows / pg.write_audit,
milvus.get_client) instead of opening their own connections.
"""
