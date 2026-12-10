"""Milvus collection management for the knowledge layer (Task 3).

Single collection `chunks_v1`: dense HNSW + server-side BM25 sparse path.
The sparse field is produced inside Milvus by a BM25 Function (design §3.6
pilot for risk R3) — the client never computes sparse vectors itself.

Values below are the binding brief values; only the analyzer config is a
decision made against the live server: Milvus 2.6.0 builds the Chinese
analyzer from a tokenizer spec, so the brief's "jieba" maps to
`{"tokenizer": "jieba"}` (the server-side default `type: "chinese"` is
equivalent and also accepted, verified on this stack).
"""

from pymilvus import DataType, Function, FunctionType, MilvusClient

from services.common.settings import settings

COLLECTION = "chunks_v1"
DENSE_DIM = 512  # HA-B (§3.4): 512-dim embeddings arrive in Task 4
TEXT_MAX_LENGTH = 8192
ACL_LABEL_MAX_LENGTH = 64  # VARCHAR(64) per label (brief)
ACL_LABEL_MAX_CAPACITY = 32  # Milvus arrays need a max element count; cap on labels per chunk
ACL_DOMAIN_MAX_LENGTH = 64

ANALYZER_PARAMS = {"tokenizer": "jieba"}


def build_schema():
    """`chunks_v1` schema mirroring the PG knowledge layer (design §3.8):
    PG `chunks` row + vectors, keyed by the PG chunk id."""
    schema = MilvusClient.create_schema(auto_id=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field(
        "text",
        DataType.VARCHAR,
        max_length=TEXT_MAX_LENGTH,
        enable_analyzer=True,
        analyzer_params=ANALYZER_PARAMS,
    )
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=DENSE_DIM)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("doc_id", DataType.INT64)
    schema.add_field("version_id", DataType.INT64)
    schema.add_field(
        "acl_labels",
        DataType.ARRAY,
        element_type=DataType.VARCHAR,
        max_length=ACL_LABEL_MAX_LENGTH,
        max_capacity=ACL_LABEL_MAX_CAPACITY,
    )
    # Partition key: ACL filtering first prunes partitions (design §3.10)
    schema.add_field(
        "acl_domain", DataType.VARCHAR, max_length=ACL_DOMAIN_MAX_LENGTH,
        is_partition_key=True,
    )
    schema.add_field("effective_at", DataType.INT64)
    # PG allows NULL expired_at (open-ended window) — mirror with nullable
    schema.add_field("expired_at", DataType.INT64, nullable=True)
    schema.add_field("status", DataType.INT8)

    # BM25 Function: server tokenizes `text` and produces the sparse vector.
    # Milvus 2.6.0 rejects k1/b overrides ("BM25 function accepts no params"),
    # so the built-in defaults apply (k1=1.2, b=0.75).
    schema.add_function(
        Function(
            name="text_bm25",
            function_type=FunctionType.BM25,
            input_field_names=["text"],
            output_field_names=["sparse"],
        )
    )
    return schema


def build_index_params():
    """dense: HNSW (§3.5, M=24) — sparse: inverted index over BM25 output."""
    index_params = MilvusClient.prepare_index_params()
    index_params.add_index(
        field_name="dense",
        index_type="HNSW",
        metric_type="COSINE",
        params={"M": 24, "efConstruction": 200},
    )
    index_params.add_index(
        field_name="sparse",
        index_type="SPARSE_INVERTED_INDEX",
        metric_type="BM25",
    )
    return index_params


_clients: dict[str, MilvusClient] = {}


def get_client(uri: str | None = None) -> MilvusClient:
    """Process-wide cached MilvusClient per uri (Task 9 admin layer: delete /
    reconcile fan out over MILVUS_TARGETS). Connection only — the caller
    ensures the collection exists (writer startup discipline)."""
    uri = uri if uri is not None else settings.MILVUS_URI
    if uri not in _clients:
        _clients[uri] = MilvusClient(uri=uri, timeout=60.0)
    return _clients[uri]


def ensure_collection(uri: str | None = None) -> None:
    """Create `chunks_v1` (schema + indexes) on the configured Milvus if absent.

    `uri=None` targets settings.MILVUS_URI (single instance); the multi-instance
    MILVUS_TARGETS list is the Task 6 writer-layer concern, not this module's.
    """
    uri = uri if uri is not None else settings.MILVUS_URI
    client = MilvusClient(uri=uri)
    if client.has_collection(COLLECTION):
        return
    client.create_collection(
        COLLECTION, schema=build_schema(), index_params=build_index_params()
    )
