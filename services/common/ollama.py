"""Shared Ollama chat client (Task 7) — the ONE chat client for the codebase.

Controller ruling 5 (plan-layout defect fix): Task 8 (rag_api generation) must
use THIS client instead of minting a second private httpx Ollama call, and
services.ingest.contextualize was swapped onto it in the same task — its
payload shape and behavior are unchanged (verified by the Task 6 tests).

Contract:
    POST {OLLAMA_BASE}/api/chat
    {"model": settings.OLLAMA_MODEL, "messages": [...], "stream": false, ...options}
    -> response.json()["message"]["content"]

`options` merge at the TOP LEVEL of the payload: Ollama's qwen3 accepts
`think: false` there (the exact position Task 6 verified); an Ollama sampling
block would be passed as {"options": {...}} by the caller.

chat() raises on transport / HTTP / shape errors — the degradation policy
belongs to the caller (contextualize degrades to ""; Task 8 generation
surfaces an error to the API layer).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import httpx

from services.common.settings import settings

CHAT_TIMEOUT_S = 60.0  # ruling 5: 60s default for chat turns


@runtime_checkable
class ChatClient(Protocol):
    """Anything that can complete one chat turn. Task 8 generation code should
    type its dependency against this protocol, not against OllamaClient, so
    tests and future providers can substitute freely."""

    def chat(self, messages: list[dict], *, options: dict | None = None) -> str: ...


class OllamaClient:
    """ChatClient against the Ollama /api/chat endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        model: str | None = None,
        timeout: float = CHAT_TIMEOUT_S,
    ) -> None:
        self.base_url = (base_url or settings.OLLAMA_BASE).rstrip("/")
        self.model = model or settings.OLLAMA_MODEL
        self.timeout = timeout

    def chat(self, messages: list[dict], *, options: dict | None = None) -> str:
        payload: dict = {"model": self.model, "messages": messages, "stream": False}
        if options:
            payload.update(options)
        with httpx.Client(trust_env=False, timeout=self.timeout) as client:
            # trust_env=False: system proxy settings hijack localhost calls
            # (observed in Task 4: connect refused -> 60s hang).
            response = client.post(f"{self.base_url}/api/chat", json=payload)
        response.raise_for_status()
        return response.json()["message"]["content"]
