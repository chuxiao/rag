"""Generation-layer unit tests (Task 8): prompt assembly + citation guard.

Pure logic, NO network and NO infra: the ChatClient dependency is substituted
with a scripted fake (the sanctioned ChatClient boundary from the controller
ruling — the e2e file uses the same seam for (d)/(e); everything else there is
live). The guard, retry, 信息不足 detection and prompt assembly must be
decidable offline per the task's "pure-logic-testable" requirement.

Controller rulings pinned here:
1. System prompt hard rules (仅基于材料 / 信息不足 / [n] / 不得编造) + temperature
   0.2 with think off; stream/model never ride in options (known-minor ruling).
2. Citation guard: [n] must map into THIS result set (n ∈ 1..len(chunks));
   violation -> retry ONCE with a corrective message appended; still violating
   -> degraded=true with the answer RETURNED (flagged, not rejected).
3. 信息不足 exact/normalized match (whitespace/punctuation variants) ->
   answer "信息不足", citations=[], NOT an error, no retry.
"""

import pytest

from services.common.ollama import ChatClient
from services.rag_api.retrieval import RetrievedChunk

Q = "星尘-7 数据同步服务默认最多重试几次？"


def _chunks():
    return [
        RetrievedChunk(
            id=11, doc_id=1,
            text="星尘-7 数据同步服务默认最多重试 5 次。",
            score=0.9, acl_domain="public",
        ),
        RetrievedChunk(
            id=22, doc_id=2,
            text="重试采用指数退避，初始间隔 200ms。",
            score=0.8, acl_domain="public",
        ),
        RetrievedChunk(
            id=33, doc_id=3,
            text="重试全部失败后写入死信队列并告警。",
            score=0.7, acl_domain="public",
        ),
    ]


class ScriptedChat:
    """Fake ChatClient: pops scripted responses, records every call."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = list(responses)
        self.calls: list[list[dict]] = []
        self.option_calls: list[dict | None] = []

    def chat(self, messages: list[dict], *, options: dict | None = None) -> str:
        self.calls.append([dict(m) for m in messages])
        self.option_calls.append(options)
        if not self.responses:  # a 3rd call would blow up loudly
            raise AssertionError("unexpected extra chat call (retry must fire at most once)")
        return self.responses.pop(0)


# --------------------------------------------------------------------------- #
# Prompt assembly (ruling 1)
# --------------------------------------------------------------------------- #


def test_system_prompt_pins_hard_rules():
    from services.rag_api.generation import build_messages

    system = build_messages(Q, _chunks())[0]
    assert system["role"] == "system"
    for needle in ("仅基于", "信息不足", "[n]", "编造"):
        assert needle in system["content"], f"system prompt missing hard rule: {needle}"


def test_materials_are_numbered_and_question_is_last():
    from services.rag_api.generation import build_messages

    body = build_messages(Q, _chunks())[-1]
    assert body["role"] == "user"
    for i, chunk in enumerate(_chunks(), start=1):
        assert f"[{i}] {chunk.text}" in body["content"], f"material {i} not numbered"
    assert Q in body["content"]


def test_history_sits_between_system_and_user_passed_verbatim():
    from services.rag_api.generation import build_messages

    history = [
        {"role": "user", "content": "我们刚才聊到星尘-7。"},
        {"role": "assistant", "content": "好的，星尘-7 是数据同步服务。"},
    ]
    messages = build_messages(Q, _chunks(), history=history)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1] == history[0]  # passed through as-is (ruling 5)
    assert messages[2] == history[1]
    assert Q in messages[-1]["content"]


def test_generation_options_pin_temperature_and_think_off():
    """Ruling 1: temperature 0.2, stream off (stream is OllamaClient's own
    payload key — options must NOT carry stream/model reserved keys)."""
    from services.rag_api.generation import GEN_OPTIONS

    assert GEN_OPTIONS["think"] is False
    assert GEN_OPTIONS["options"]["temperature"] == pytest.approx(0.2)
    assert "stream" not in GEN_OPTIONS and "model" not in GEN_OPTIONS


def test_scripted_client_satisfies_chatclient_protocol():
    assert isinstance(ScriptedChat(["x"]), ChatClient)


# --------------------------------------------------------------------------- #
# Citation parsing + guard (ruling 2)
# --------------------------------------------------------------------------- #


def test_parse_citations_reads_bracket_numbers_in_order():
    from services.rag_api.generation import parse_citations

    assert parse_citations("先看 [2]，再看 [1]，重复 [2]。") == [2, 1, 2]
    assert parse_citations("没有任何引用标记。") == []
    assert parse_citations("引用了 [0] 和 [99]") == [0, 99]


def test_parse_citations_splits_list_brackets_and_multi_digit_refs():
    """Final-review pin: bracket LIST forms split into their numbers — but a
    two-digit single ref stays one ref ([12] is material 12, not 1 and 2)."""
    from services.rag_api.generation import parse_citations

    assert parse_citations("结论见 [1,2]。") == [1, 2]
    assert parse_citations("结论见 [1、2]，另见 [3, 4]。") == [1, 2, 3, 4]
    assert parse_citations("全文见 [12]。") == [12]
    assert parse_citations("空括号 [] 不是引用。") == []


def test_comma_list_citation_with_valid_refs_cites_both():
    """Final-review Important #3: "[1,2]" must report BOTH refs — the old
    single-number pattern matched none, silently dropping legit citations."""
    from services.rag_api.generation import generate_answer

    chat = ScriptedChat(["要点如下 [1,2]：默认重试 5 次，退避间隔 200ms。"])
    result = generate_answer(Q, _chunks(), chat)

    assert len(chat.calls) == 1, "all refs valid -> no retry"
    assert result.degraded is False
    assert result.warning is None
    assert result.citations == [
        {"chunk_id": 11, "doc_id": 1},
        {"chunk_id": 22, "doc_id": 2},
    ]


def test_comma_list_citation_with_forged_member_trips_guard():
    """Final-review Important #3: "[2,99]" — the forged 99 hides inside a
    group next to a valid ref. The guard must fire exactly as it does for a
    bare [99]: retry ONCE, then degraded (valid refs kept, forged dropped)."""
    from services.rag_api.generation import generate_answer

    chat = ScriptedChat(["结论见 [2,99]。", "结合 [2,99] 可知：退避间隔 200ms。"])
    result = generate_answer(Q, _chunks(), chat)

    assert len(chat.calls) == 2, "forged member must trigger the one retry"
    corrective = chat.calls[1][3]
    assert corrective["role"] == "user"
    assert "99" in corrective["content"], "corrective message must name the bad ref"
    assert result.degraded is True
    assert result.warning is not None and "99" in result.warning
    assert result.citations == [{"chunk_id": 22, "doc_id": 2}], (
        "the valid member of the group still maps to its chunk"
    )


def test_valid_citations_map_to_result_chunks_in_first_appearance_order():
    from services.rag_api.generation import generate_answer

    chat = ScriptedChat(["要点见 [2] 与 [1]，另可参考 [2]。"])
    result = generate_answer(Q, _chunks(), chat)
    assert len(chat.calls) == 1
    assert result.degraded is False
    assert result.warning is None
    assert result.citations == [
        {"chunk_id": 22, "doc_id": 2},
        {"chunk_id": 11, "doc_id": 1},
    ]


def test_answer_without_markers_passes_guard_with_empty_citations():
    from services.rag_api.generation import generate_answer

    chat = ScriptedChat(["默认最多重试 5 次。"])
    result = generate_answer(Q, _chunks(), chat)
    assert result.degraded is False
    assert result.citations == []
    assert len(chat.calls) == 1  # guard only fires on INVALID refs


def test_forged_citation_retries_once_with_corrective_message():
    from services.rag_api.generation import generate_answer

    chat = ScriptedChat([
        "根据材料第 [99] 条，默认最多重试 5 次。",
        "星尘-7 默认最多重试 5 次 [1]。",
    ])
    result = generate_answer(Q, _chunks(), chat)

    assert len(chat.calls) == 2, "retry must fire exactly once"
    first, second = chat.calls
    assert len(first) == 2, "first call is system + user only"
    assert second[2]["role"] == "assistant" and "[99]" in second[2]["content"]
    assert second[3]["role"] == "user"
    assert "99" in second[3]["content"], "corrective message must name the bad ref"
    assert "1-3" in second[3]["content"], "corrective message must state the valid range"

    assert result.degraded is False
    assert result.answer == "星尘-7 默认最多重试 5 次 [1]。"
    assert result.citations == [{"chunk_id": 11, "doc_id": 1}]


def test_forged_citation_still_invalid_after_retry_is_degraded_but_returned():
    """Ruling 2: still violating -> degraded=true, answer RETURNED with the
    flag (not rejected), retry budget exactly one."""
    from services.rag_api.generation import generate_answer

    chat = ScriptedChat(["结论是 [99]。", "仍是 [99]，别无他法。"])
    result = generate_answer(Q, _chunks(), chat)

    assert len(chat.calls) == 2
    assert result.degraded is True
    assert result.answer == "仍是 [99]，别无他法。"
    assert result.warning is not None and "99" in result.warning
    assert result.citations == []  # no valid refs in the final answer


def test_mixed_citations_after_failed_retry_keep_valid_only():
    """Valid refs still map to real chunks; only the forged ones are dropped."""
    from services.rag_api.generation import generate_answer

    chat = ScriptedChat(["先说 [99]。", "结合 [2] 与 [99] 可知。"])
    result = generate_answer(Q, _chunks(), chat)
    assert result.degraded is True
    assert result.citations == [{"chunk_id": 22, "doc_id": 2}]


def test_empty_result_set_makes_any_citation_invalid_until_insufficient():
    from services.rag_api.generation import generate_answer

    chat = ScriptedChat(["无材料可用 [1]。", "信息不足"])
    result = generate_answer(Q, [], chat)
    assert len(chat.calls) == 2  # [1] is out of range for 0 materials -> retry
    assert result.answer == "信息不足"
    assert result.citations == []
    assert result.degraded is False


# --------------------------------------------------------------------------- #
# 信息不足 detection (ruling 3)
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "raw",
    ["信息不足", "信息不足。", "  信 息 不 足  ", "「信息不足」", "信息不足！"],
)
def test_insufficient_variants_normalized_and_not_retried(raw):
    from services.rag_api.generation import generate_answer

    chat = ScriptedChat([raw])
    result = generate_answer(Q, _chunks(), chat)
    assert result.answer == "信息不足"
    assert result.citations == []
    assert result.degraded is False
    assert result.warning is None
    assert len(chat.calls) == 1, "信息不足 is not a guard violation — no retry"


def test_normalization_does_not_flag_answers_merely_mentioning_insufficiency():
    from services.rag_api.generation import is_insufficient

    assert not is_insufficient("材料只讲重试策略，信息不足无法判断蛋糕做法")
    assert is_insufficient("信息不足")
