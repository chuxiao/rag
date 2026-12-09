"""Fixtures shared by the test suite (beyond the global pytest options in the
repo-root conftest.py)."""

import pytest

_pg_ensured = False


@pytest.fixture(scope="session")
def pg_pool():
    """Session-wide psycopg pool for the PG knowledge layer (lazy creation)."""
    from services.common import pg

    return pg.get_pool()


@pytest.fixture
def pg_ready(request: pytest.FixtureRequest, pg_pool):
    """Dial postgres and apply the knowledge-layer schema once per session.

    Same discipline as tests/test_infra.py: unreachable PG FAILs by default
    and downgrades to SKIP under --skip-infra. The schema is (re-)applied
    idempotently because the docker-entrypoint-initdb.d mount only runs on
    first container init and the pg-data volume predates the schema file.
    """
    global _pg_ensured
    if _pg_ensured:
        return

    import psycopg

    from services.common import pg
    from services.common.settings import settings

    def _dial():
        with psycopg.connect(settings.PG_DSN, connect_timeout=5) as conn:
            conn.execute("SELECT 1")

    try:
        _dial()
        pg.ensure_schema(pg_pool)
        _pg_ensured = True
    except Exception as exc:  # transport error == component down
        message = f"postgres unreachable: {type(exc).__name__}: {exc}"
        if request.config.getoption("--skip-infra"):
            pytest.skip(message)
        pytest.fail(message, pytrace=False)
