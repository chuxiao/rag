"""Task 3: Milvus `chunks_v1` collection schema + Chinese BM25 verification.

No mocks: every test runs against the live Milvus (design §3.6 — this suite
is the R3 verification point: built-in BM25 + jieba tokenizer must prove
itself on Chinese queries or the design falls back to an external ES).
"""

import json

import pytest

from services.common import milvus

COLLECTION = milvus.COLLECTION

EXPECTED_FIELDS = {
    "id",
    "text",
    "dense",
    "sparse",
    "doc_id",
    "version_id",
    "acl_labels",
    "acl_domain",
    "effective_at",
    "expired_at",
    "status",
}


@pytest.fixture(autouse=True)
def clean_collection(milvus_ready):
    """Start each test from a dropped collection so `ensure` is exercised fresh."""
    milvus_ready.drop_collection(COLLECTION)
    yield
    milvus_ready.drop_collection(COLLECTION)


def _field_by_name(fields, name):
    (field,) = [f for f in fields if f["name"] == name]
    return field


def _dense_vectors(kind: str) -> list[float]:
    """Dummy 512-d vectors (the embedding service arrives in Task 4); only
    enough separation that the two rows are distinct rows."""
    base = 0.1 if kind == "target" else 0.9
    return [base] * 512


def test_ensure_collection_creates_full_schema(milvus_ready):
    from pymilvus import DataType, FunctionType

    assert milvus_ready.has_collection(COLLECTION) is False

    milvus.ensure_collection()
    # idempotent: a second call must not raise / recreate
    milvus.ensure_collection()

    assert milvus_ready.has_collection(COLLECTION) is True
    desc = milvus_ready.describe_collection(COLLECTION)
    names = {f["name"] for f in desc["fields"]}
    assert names == EXPECTED_FIELDS, f"schema mismatch: {sorted(names)}"

    # primary key: INT64 id, no auto-id (ids come from the PG knowledge layer)
    id_field = _field_by_name(desc["fields"], "id")
    assert DataType(id_field["type"]) is DataType.INT64
    assert id_field["is_primary"] is True
    assert desc.get("auto_id") is False

    # text: VARCHAR(8192) with a Chinese analyzer (jieba tokenizer)
    text_field = _field_by_name(desc["fields"], "text")
    assert DataType(text_field["type"]) is DataType.VARCHAR
    assert text_field["params"]["max_length"] == 8192
    analyzer = json.loads(text_field["params"]["analyzer_params"])
    assert analyzer == {"tokenizer": "jieba"}

    # dense: FLOAT_VECTOR(512)
    dense_field = _field_by_name(desc["fields"], "dense")
    assert DataType(dense_field["type"]) is DataType.FLOAT_VECTOR
    assert dense_field["params"]["dim"] == 512

    # sparse: SPARSE_FLOAT_VECTOR produced by the BM25 function (text -> sparse)
    sparse_field = _field_by_name(desc["fields"], "sparse")
    assert DataType(sparse_field["type"]) is DataType.SPARSE_FLOAT_VECTOR
    assert sparse_field.get("is_function_output") is True
    (fn,) = desc["functions"]
    assert fn["type"] == FunctionType.BM25.value
    assert list(fn["input_field_names"]) == ["text"]
    assert list(fn["output_field_names"]) == ["sparse"]

    # ACL columns: labels array snapshot + partition-keyed domain
    labels_field = _field_by_name(desc["fields"], "acl_labels")
    assert DataType(labels_field["type"]) is DataType.ARRAY
    assert DataType(labels_field["element_type"]) is DataType.VARCHAR
    assert labels_field["params"]["max_length"] == 64
    domain_field = _field_by_name(desc["fields"], "acl_domain")
    assert DataType(domain_field["type"]) is DataType.VARCHAR
    assert domain_field["params"]["max_length"] == 64
    assert domain_field["is_partition_key"] is True

    # time window mirrors PG semantics: effective_at required, expired_at open-ended
    assert DataType(_field_by_name(desc["fields"], "effective_at")["type"]) is DataType.INT64
    expired_field = _field_by_name(desc["fields"], "expired_at")
    assert DataType(expired_field["type"]) is DataType.INT64
    assert expired_field.get("nullable") is True
    assert DataType(_field_by_name(desc["fields"], "status")["type"]) is DataType.INT8

    # indexes: dense HNSW(M=24, efConstruction=200), sparse inverted BM25
    dense_idx = milvus_ready.describe_index(COLLECTION, "dense")
    assert dense_idx["index_type"] == "HNSW"
    assert dense_idx["metric_type"] == "COSINE"
    assert int(dense_idx["M"]) == 24
    assert int(dense_idx["efConstruction"]) == 200
    sparse_idx = milvus_ready.describe_index(COLLECTION, "sparse")
    assert sparse_idx["index_type"] == "SPARSE_INVERTED_INDEX"
    assert sparse_idx["metric_type"] == "BM25"


def test_chinese_bm25_smoke_target_ranks_first(milvus_ready):
    """R3 gate: the Chinese chunk must win over a topically-identical English
    chunk when the sparse path is queried in Chinese."""
    milvus.ensure_collection()

    target_id = 101
    english_id = 102
    rows = [
        {
            "id": target_id,
            "text": "本店支持7天无理由退款，退款政策如下：商品需保持原包装并附凭证。",
            "dense": _dense_vectors("target"),
            "doc_id": 1,
            "version_id": 1,
            "acl_labels": ["g-hr"],
            "acl_domain": "hr",
            "effective_at": 100,
            "status": 1,
        },
        {
            "id": english_id,
            "text": "Refund policy: customers may request a full refund within "
            "30 days of delivery, provided the item remains unopened.",
            "dense": _dense_vectors("english"),
            "doc_id": 2,
            "version_id": 1,
            "acl_labels": ["g-hr"],
            "acl_domain": "hr",
            "effective_at": 100,
            "status": 1,
        },
    ]
    milvus_ready.insert(COLLECTION, rows)
    milvus_ready.flush(COLLECTION)

    results = milvus_ready.search(
        COLLECTION,
        data=["退款政策"],
        anns_field="sparse",
        limit=5,
        output_fields=["id"],
    )
    hits = [(hit["id"], hit["distance"]) for hit in results[0]]
    assert hits, "sparse BM25 search returned nothing for a Chinese query (R3)"
    assert hits[0][0] == target_id, f"ranking: {hits}"


def test_chinese_bm25_keeps_related_terms_distinct(milvus_ready):
    """R3 evidence beyond the gate: tokenization must not blend 退款 with 退货
    or 付款, and 政策-bearing target must outrank a 退款-free sibling."""
    milvus.ensure_collection()

    target_id = 201
    rows = [
        {
            "id": target_id,
            "text": "根据本店退款政策，商品签收后7天内可申请全额退款。",
            "dense": _dense_vectors("target"),
            "doc_id": 3,
            "version_id": 1,
            "acl_labels": ["g-all"],
            "acl_domain": "general",
            "effective_at": 100,
            "status": 1,
        },
        {
            "id": 202,
            "text": "本店目前仅提供退货换货服务，付款方式为货到付款。",
            "dense": _dense_vectors("english"),
            "doc_id": 4,
            "version_id": 1,
            "acl_labels": ["g-all"],
            "acl_domain": "general",
            "effective_at": 100,
            "status": 1,
        },
        {
            "id": 203,
            "text": "发票抬头需与订单下单人一致，跨月发票不予重开。",
            "dense": _dense_vectors("english"),
            "doc_id": 5,
            "version_id": 1,
            "acl_labels": ["g-all"],
            "acl_domain": "general",
            "effective_at": 100,
            "status": 1,
        },
    ]
    milvus_ready.insert(COLLECTION, rows)
    milvus_ready.flush(COLLECTION)

    results = milvus_ready.search(
        COLLECTION,
        data=["退款政策"],
        anns_field="sparse",
        limit=5,
        output_fields=["id"],
    )
    ranked = [hit["id"] for hit in results[0]]
    assert ranked, "no Chinese BM25 hits at all"
    assert ranked[0] == target_id, f"ranking: {ranked}"
    assert 203 not in ranked, f"unrelated chunk matched refund query: {ranked}"
