"""Ingest CLI — `make ingest BATCH=200` (Task 6).

Scales to 100k+ real documents: files are processed in batches of BATCH
(default 200), every file is content-hash idempotent (re-runs skip what was
already ingested), per-file failures (including format rejections) never
crash the batch, and per-stage timing totals are printed at the end. The
exit code is honest: 0 only when every file landed (or was skipped), 1 when
ANY failure occurred — the batch still completes and prints the summary.

Startup order: PG schema (idempotent) -> chunks_v1 on EVERY MILVUS_TARGET
(ruling 5) -> batch loop. Host-side callers must override EMBED_SVC_BASE and
OLLAMA_BASE to the published ports — the Makefile ingest target does this.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from services.common import pg
from services.ingest.writer import ensure_milvus_targets, ingest_batch

logger = logging.getLogger("services.ingest")

DEFAULT_BATCH_SIZE = 200


def collect_files(paths: list[Path]) -> list[Path]:
    """Expand dirs into sorted file lists. Unknown extensions are NOT filtered
    here — the format router must see them and reject (fail-closed ruling)."""
    files: list[Path] = []
    for path in paths:
        if path.is_dir():
            files.extend(sorted(p for p in path.rglob("*") if p.is_file()))
        else:
            files.append(path)
    return sorted(dict.fromkeys(files))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m services.ingest.cli",
        description="Ingest documents into PG (truth) + Milvus (vectors) + MinIO (evidence).",
    )
    parser.add_argument(
        "--paths", nargs="*", default=["data/samples"],
        help="files or directories to ingest (default: data/samples)",
    )
    parser.add_argument(
        "--batch", type=int, default=DEFAULT_BATCH_SIZE,
        help="files per batch (default 200; make ingest BATCH=200)",
    )
    parser.add_argument("--acl-domain", default="", help="partition-key domain (empty -> 'public')")
    parser.add_argument("--approved-by", default=None, help="approver recorded on the version row")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    pg.ensure_schema()  # idempotent; carries the Task 6 status=2 migration
    targets = ensure_milvus_targets()  # chunks_v1 on every MILVUS_TARGET
    logger.info("milvus targets: %s", targets)

    files = collect_files([Path(p) for p in args.paths])
    logger.info("collected %d files in %d batch(es) of <=%d", len(files), -(-len(files) // args.batch), args.batch)

    totals = {
        "counts": {},
        "failures": [],
        "timings": {},
        "chunks_written": 0,
        "chunks_prefixed": 0,
        "chunks_flagged": 0,
    }
    for start in range(0, len(files), args.batch):
        batch = files[start : start + args.batch]
        summary = ingest_batch(
            batch, acl_domain=args.acl_domain, approved_by=args.approved_by
        )
        totals["chunks_written"] += summary["chunks_written"]
        totals["chunks_prefixed"] += summary["chunks_prefixed"]
        totals["chunks_flagged"] += summary["chunks_flagged"]
        totals["failures"].extend(summary["failures"])
        for status, count in summary["counts"].items():
            totals["counts"][status] = totals["counts"].get(status, 0) + count
        for stage, seconds in summary["timings"].items():
            totals["timings"][stage] = totals["timings"].get(stage, 0.0) + seconds

    counts = totals["counts"]
    timings = totals["timings"]
    print("\n=== ingest summary ===")
    print(f"files          : {len(files)}")
    print(f"chunks written  : {totals['chunks_written']}")
    print(
        f"chunks prefixed : {totals['chunks_flagged']} flagged / "
        f"{totals['chunks_prefixed']} filled (tier-2, ~10% design target)"
    )
    for status in ("created", "updated", "skipped", "pending_reindex", "empty"):
        if counts.get(status):
            print(f"{status:<15}: {counts[status]}")
    if totals["failures"]:
        print(f"failures       : {len(totals['failures'])}")
        for name, error in totals["failures"]:
            print(f"  - {name}: {error}")
    stage_order = ["parse", "chunk", "prefix", "chunk_prefix", "embed", "pg", "minio", "milvus"]
    print("per-stage totals (s):")
    for stage in stage_order:
        if stage in timings:
            print(f"  {stage:<12}: {timings[stage]:.2f}")
    print(f"  total   : {sum(timings.values()):.2f}")
    # Honest exit code (final-review Important #5): ANY failure — including
    # the expected malformed.bin-style format rejection in the sample corpus —
    # exits 1. The batch itself always completes and prints this summary; the
    # exit code only reports that something in the batch did not land.
    return 1 if totals["failures"] else 0


if __name__ == "__main__":
    sys.exit(main())
