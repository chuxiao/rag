from services.common.settings import Settings, settings
from services.ingest import writer
from services.rag_api import retrieval


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class _FakeClient:
    def __init__(self, calls, payload, **kwargs):
        self.calls = calls
        self.payload = payload
        self.init_kwargs = kwargs

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, url, json=None):
        self.calls.append((url, json))
        return _FakeResponse(self.payload)


def test_embed_texts_uses_embed_svc_base(monkeypatch):
    calls = []
    clients = []

    def fake_client(**kwargs):
        client = _FakeClient(calls, {"vectors": [[0.0] * 512]}, **kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(settings, "EMBED_SVC_BASE", "http://embed-svc:8001")
    monkeypatch.setattr(writer.httpx, "Client", fake_client)
    writer.embed_texts(["hello"])
    assert calls[0][0] == "http://embed-svc:8001/embed"
    assert clients[0].init_kwargs.get("trust_env") is False


def test_rerank_uses_rerank_svc_base(monkeypatch):
    calls = []
    clients = []

    def fake_client(**kwargs):
        client = _FakeClient(calls, [{"index": 0, "score": 0.9}], **kwargs)
        clients.append(client)
        return client

    monkeypatch.setattr(settings, "RERANK_SVC_BASE", "http://rerank-svc:8001")
    monkeypatch.setattr(retrieval.httpx, "Client", fake_client)
    ranked = retrieval._rerank("q", ["a"], timeout=1.0)
    assert calls[0][0] == "http://rerank-svc:8001/rerank"
    assert ranked == [(0, 0.9)]
    assert clients[0].init_kwargs.get("trust_env") is False


def test_service_base_defaults():
    assert Settings.model_fields["EMBED_SVC_BASE"].default == "http://embed-svc:8001"
    assert Settings.model_fields["RERANK_SVC_BASE"].default == "http://rerank-svc:8001"


def test_legacy_model_svc_base_is_gone():
    assert "MODEL_SVC_BASE" not in Settings.model_fields
    assert "EMBED_SVC_BASE" in Settings.model_fields
    assert "RERANK_SVC_BASE" in Settings.model_fields
