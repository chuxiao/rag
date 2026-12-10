"""Generation layer (Task 8): prompt assembly + citation guard + one retry.

Pure logic over an injected ChatClient (services.common.ollama.ChatClient —
the ONE chat client of the codebase; production vLLM/OpenAI-compatible
implementations swap in behind the same protocol with zero changes here).
Everything in this module is decidable offline except the single chat() call,
so tests substitute a scripted client at that boundary and nothing else.

Controller rulings baked into this module:

1. System prompt hard rules: 仅基于提供的材料回答；材料不足时输出"信息不足"；
   引用标记格式 [n]（n = 材料编号）；不得编造引用编号。 temperature 0.2,
   stream off (stream/model are OllamaClient's own payload keys — they must
   NEVER ride in options, the known-minor payload.update override hazard).

2. Citation guard: materials are numbered [1]..[N] in the user turn, so a
   citation [n] maps to chunks[n-1] and is valid iff n ∈ 1..N — that is the
   "must map to a chunk id in THIS retrieval result set" ruling. List-form
   brackets ("[1,2]") are parsed number-by-number, so every member is checked
   (a forged member trips the guard even next to valid ones). A violation
   retries ONCE with a corrective message appended (assistant's bad answer +
   user's correction); still violating -> GenerationResult.degraded=True with
   the answer RETURNED and flagged (user gets answer + warning, never a
   rejection), citations carrying only the refs that DO map.

3. "信息不足" detection: exact match after normalization (whitespace and
   punctuation variants stripped) -> answer text "信息不足", citations=[],
   NOT an error and NOT a guard violation (no retry).

Score semantics note (carried over from retrieval.py): degraded retrieval
scores are NOT comparable to normal ones, so generation never thresholds on
scores — the guard is membership-based only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from services.common.ollama import ChatClient

INSUFFICIENT_ANSWER = "信息不足"

SYSTEM_PROMPT = (
    "你是一个严格基于给定材料回答问题的企业知识库助手。硬性规则：\n"
    "1. 仅基于提供的材料回答，不得使用材料之外的任何知识。\n"
    "2. 材料不足以回答时，只输出四个字：信息不足。\n"
    "3. 引用标记格式为 [n]，n 对应材料编号（材料在下方按 [1]、[2]… 编号）。\n"
    "4. 不得编造引用编号，只能引用本次提供的材料编号。\n"
)

# Ruling 1: temperature 0.2. `think` is the TOP-LEVEL payload key Task 6
# verified for qwen3; sampling params live in the nested Ollama `options`
# block. stream/model stay out (OllamaClient pins stream=False itself).
GEN_OPTIONS: dict = {
    "think": False,
    "options": {"temperature": 0.2, "num_predict": 512},
}

# Bracket citation groups: a group of digits possibly joined by list
# separators — "[3]" but also "[1,2]" / "[1、2]" / "[1, 2，3]". The numbers
# inside one group are split and validated INDIVIDUALLY downstream: "[1,2]"
# reports both refs, while a forged member like "[2,99]" still trips the
# citation guard (the old single-number pattern silently matched NEITHER).
_CITATION_RE = re.compile(r"\[([\d,、，\s]+)\]")
_CITE_SEP_RE = re.compile(r"[,、，\s]+")
_NON_WORD_RE = re.compile(r"[\W_]+", re.UNICODE)  # whitespace + punctuation (ASCII & CJK)

_CORRECTIVE_TEMPLATE = (
    "你上一轮回答引用了编号 {invalid}，这些编号不在本次提供的材料编号范围（1-{n}）内，"
    "属于无效引用。请重新回答：仅基于上述材料，引用标记只使用 [n] 且 n 在 1-{n} 范围内；"
    "若材料不足以回答，只输出『信息不足』。"
)


@dataclass
class GenerationResult:
    """One generation turn: answer + verified citations + quality flag.

    degraded=True means the citation guard could not verify the answer even
    after the single retry — the answer is still returned (ruling 2), with
    `warning` naming the offending refs. citations never contain a chunk id
    outside the retrieval result set they were generated from.
    """

    answer: str
    citations: list[dict] = field(default_factory=list)  # [{chunk_id, doc_id}]
    degraded: bool = False
    warning: str | None = None


def normalize_answer(text: str) -> str:
    """Strip whitespace/punctuation variants (ASCII + full-width CJK) so
    "信息不足。" / " 信 息 不 足 " / "「信息不足」" all match exactly."""
    return _NON_WORD_RE.sub("", text or "")


def is_insufficient(text: str) -> bool:
    """Ruling 3: exact/normalized match ONLY — answers that merely mention
    信息不足 in a longer sentence are real answers, not refusals."""
    return normalize_answer(text) == INSUFFICIENT_ANSWER


def parse_citations(answer: str) -> list[int]:
    """All [n] refs in order of appearance (duplicates kept; the guard and
    citations_for() handle dedup). Bracket LIST forms are split on their
    separators, so "[1,2]" yields [1, 2] and every number is validated
    individually downstream — a forged member ("[2,99]") cannot hide inside a
    valid-looking group. [0] parses fine and is invalid downstream (materials
    are numbered from 1)."""
    refs: list[int] = []
    for group in _CITATION_RE.findall(answer or ""):
        for token in _CITE_SEP_RE.split(group):
            if token:
                refs.append(int(token))
    return refs


def citations_for(refs: list[int], chunks: list) -> list[dict]:
    """Map valid refs to their chunks as [{chunk_id, doc_id}], first-appearance
    order, deduped. Refs outside 1..len(chunks) are silently dropped here —
    the guard decides whether that means a retry or a degraded flag."""
    out: list[dict] = []
    seen: set[int] = set()
    for n in refs:
        if 1 <= n <= len(chunks) and n not in seen:
            seen.add(n)
            out.append({"chunk_id": chunks[n - 1].id, "doc_id": chunks[n - 1].doc_id})
    return out


def build_user_content(question: str, chunks: list) -> str:
    """Materials numbered [1]..[N] followed by the question (ruling 1's
    citation format is defined BY this numbering)."""
    parts = ["材料："]
    parts += [f"[{i}] {chunk.text}" for i, chunk in enumerate(chunks, start=1)]
    parts.append("")
    parts.append(f"问题：{question}")
    return "\n".join(parts)


def build_messages(
    question: str,
    chunks: list,
    history: list[dict] | None = None,
) -> list[dict]:
    """[system] + history as-is (ruling 5: no rewriting, no session state —
    full multi-turn is Plan D) + [user: numbered materials + question]."""
    messages: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history or []:
        messages.append({"role": turn["role"], "content": turn["content"]})
    messages.append({"role": "user", "content": build_user_content(question, chunks)})
    return messages


def generate_answer(
    question: str,
    chunks: list,
    chat: ChatClient,
    history: list[dict] | None = None,
) -> GenerationResult:
    """One generate turn with the citation guard + single retry (ruling 2).

    chat() exceptions propagate — surfacing them is the API layer's job (the
    503 检索直出 degradation); this module only owns prompt/guard logic.
    """
    messages = build_messages(question, chunks, history)

    answer = chat.chat(messages, options=GEN_OPTIONS)
    if is_insufficient(answer):
        return GenerationResult(INSUFFICIENT_ANSWER, [], False, None)

    invalid = [n for n in parse_citations(answer) if not 1 <= n <= len(chunks)]
    if not invalid:
        return GenerationResult(
            answer.strip(), citations_for(parse_citations(answer), chunks), False, None
        )

    # Ruling 2: retry ONCE with a corrective message appended.
    corrective = _CORRECTIVE_TEMPLATE.format(
        invalid="、".join(f"[{n}]" for n in sorted(set(invalid))), n=len(chunks)
    )
    retry_messages = [
        *messages,
        {"role": "assistant", "content": answer},
        {"role": "user", "content": corrective},
    ]
    answer2 = chat.chat(retry_messages, options=GEN_OPTIONS)
    if is_insufficient(answer2):
        return GenerationResult(INSUFFICIENT_ANSWER, [], False, None)

    refs2 = parse_citations(answer2)
    invalid2 = sorted({n for n in refs2 if not 1 <= n <= len(chunks)})
    citations2 = citations_for(refs2, chunks)
    if not invalid2:
        return GenerationResult(answer2.strip(), citations2, False, None)

    return GenerationResult(
        answer2.strip(),
        citations2,  # valid refs kept; forged ones dropped
        True,
        f"citation guard: refs {invalid2} not in result set (1-{len(chunks)}) after one retry",
    )
