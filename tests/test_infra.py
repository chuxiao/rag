"""Infra health checks (Task 1): pg / milvus / minio / redis real connectivity.

Each test dials the component through its native client health API
(list_databases / get_server_version / bucket_exists / ping) and FAILS when
the component is unreachable. Start the stack with `make up` first;
`make test ARGS=--skip-infra` downgrades unreachable components to skips for
development without the stack running.
"""

import urllib3
import pytest

from services.common.settings import settings

CONNECT_TIMEOUT_S = 5.0
EVIDENCE_BUCKET = "rag-evidence"


@pytest.fixture
def dial(request: pytest.FixtureRequest):
    """Dial a component: transport error -> FAIL by default, SKIP under --skip-infra."""

    def _dial(label: str, fn):
        try:
            return fn()
        except Exception as exc:  # any client transport error means the component is down
            message = f"{label} unreachable: {type(exc).__name__}: {exc}"
            if request.config.getoption("--skip-infra"):
                pytest.skip(message)
            pytest.fail(message, pytrace=False)

    return _dial


def test_postgres_lists_databases(dial):
    import psycopg

    def _list_databases():
        with psycopg.connect(
            settings.PG_DSN, connect_timeout=int(CONNECT_TIMEOUT_S)
        ) as conn:
            return [row[0] for row in conn.execute("SELECT datname FROM pg_database")]

    databases = dial("postgres", _list_databases)
    assert databases, "postgres is up but returned no databases"


def test_milvus_reports_server_version(dial):
    from pymilvus import MilvusClient

    # MilvusClient.__init__ connects eagerly, so build it inside the dial.
    def _get_server_version():
        return MilvusClient(
            uri=settings.MILVUS_URI, timeout=CONNECT_TIMEOUT_S
        ).get_server_version()

    version = dial("milvus", _get_server_version)
    assert version, "milvus is up but returned no server version"


def test_minio_bucket_exists(dial):
    from minio import Minio

    client = Minio(
        settings.MINIO_ENDPOINT,
        access_key="minioadmin",
        secret_key="minioadmin",
        secure=False,
        http_client=urllib3.PoolManager(
            timeout=urllib3.Timeout(connect=CONNECT_TIMEOUT_S, read=CONNECT_TIMEOUT_S)
        ),
    )
    exists = dial("minio", lambda: client.bucket_exists(EVIDENCE_BUCKET))
    assert isinstance(exists, bool), "bucket_exists did not return a bool"


def test_redis_ping(dial):
    import redis

    client = redis.Redis.from_url(
        settings.REDIS_URL,
        socket_connect_timeout=CONNECT_TIMEOUT_S,
        socket_timeout=CONNECT_TIMEOUT_S,
    )
    assert dial("redis", client.ping) is True
