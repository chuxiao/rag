-- Core RAG knowledge layer (design doc §3.8) — PG is the single source of
-- truth; Milvus collections are rebuilt from these tables (§3.9).
--
-- Applied two ways:
--   1. docker-entrypoint-initdb.d on first container init (compose mounts
--      docker/initdb), i.e. only for freshly created pg-data volumes;
--   2. re-applied at will via services/common/pg.py::ensure_schema() — every
--      statement is idempotent (IF NOT EXISTS) so volumes created before this
--      file existed get the same tables.
--
-- Conventions (binding for all tables):
--   * timestamps are unix seconds (BIGINT); NULL expired_at = open-ended;
--   * status: 1 = active, 0 = expired/deleted (soft delete is a status change
--     inside a transaction, never a row delete until the §3.9 purge job);
--   * time-versioned rows: effective_at <= T < expired_at reads "state at T".

-- documents.status: 0 = deleted, 1 = active, 2 = pending_reindex (Task 6:
-- PG truth written but a Milvus target failed -> reconcile job re-syncs).
CREATE TABLE IF NOT EXISTS documents (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_uri   TEXT     NOT NULL,
    content_hash TEXT     NOT NULL,
    status       SMALLINT NOT NULL DEFAULT 1 CHECK (status IN (0, 1, 2)),
    created_at   BIGINT   NOT NULL DEFAULT (extract(epoch FROM now())::bigint)
);

CREATE TABLE IF NOT EXISTS document_versions (
    id            BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    doc_id        BIGINT   NOT NULL REFERENCES documents(id),
    version       INT      NOT NULL,
    effective_at  BIGINT   NOT NULL,
    expired_at    BIGINT,  -- NULL = still the current version
    approved_by   TEXT,
    evidence_refs TEXT[]   NOT NULL DEFAULT '{}',
    UNIQUE (doc_id, version)
);

CREATE TABLE IF NOT EXISTS chunks (
    id           BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    doc_id       BIGINT   NOT NULL REFERENCES documents(id),
    version_id   BIGINT   NOT NULL REFERENCES document_versions(id),
    seq          INT      NOT NULL,
    text         TEXT     NOT NULL,
    meta_jsonb   JSONB    NOT NULL DEFAULT '{}'::jsonb,
    acl_labels   TEXT[]   NOT NULL DEFAULT '{}',   -- group-tag snapshot
    acl_domain   VARCHAR  NOT NULL DEFAULT '',     -- single partition key (Milvus)
    effective_at BIGINT   NOT NULL,
    expired_at   BIGINT,  -- NULL = open-ended
    status       SMALLINT NOT NULL DEFAULT 1 CHECK (status IN (0, 1)),
    UNIQUE (version_id, seq)
);

CREATE TABLE IF NOT EXISTS audit_log (
    id       BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    actor    TEXT   NOT NULL,
    action   TEXT   NOT NULL,
    target   TEXT   NOT NULL,
    evidence JSONB,  -- operation metadata only; never document content (R4)
    ts       BIGINT NOT NULL DEFAULT (extract(epoch FROM now())::bigint)
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_status
    ON chunks (doc_id, status, effective_at);
CREATE INDEX IF NOT EXISTS idx_chunks_version ON chunks (version_id);
CREATE INDEX IF NOT EXISTS idx_document_versions_doc
    ON document_versions (doc_id, effective_at);

-- Task 6 migration (idempotent): volumes created before Task 6 carry the old
-- status CHECK (0, 1); pg.ensure_schema() re-applies this file, so the drop +
-- re-add below widens documents.status to allow 2 = pending_reindex in place.
ALTER TABLE documents DROP CONSTRAINT IF EXISTS documents_status_check;
ALTER TABLE documents
    ADD CONSTRAINT documents_status_check CHECK (status IN (0, 1, 2));
