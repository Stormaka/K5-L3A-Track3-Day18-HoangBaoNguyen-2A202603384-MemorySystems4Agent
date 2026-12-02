from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from live_utils import invoke_with_retry, pace_between_live_turns
from memory_store import (
    compose_topic_answer,
    detect_question_topics,
    estimate_tokens,
    extract_profile_updates,
    is_question_like,
    merge_facts,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages

BASELINE_ACK = "Mình đã ghi nhận thông tin bạn chia sẻ trong phiên này."
BASELINE_NO_INFO = "Mình chưa có thông tin này trong phiên hiện tại."

BASELINE_LIVE_SYSTEM = (
    "Bạn là trợ lý AI tiếng Việt. Trả lời ngắn gọn, rõ ý, bằng tiếng Việt."
)


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A — within-session memory: lịch sử theo thread, không có persistent memory.

    Live mode (bonus B3) dùng LangChain `create_agent` + `InMemorySaver`: lịch sử
    hội thoại gắn với `thread_id` trong RAM của checkpointer, vẫn KHÔNG ghi file
    hay mang fact sang thread mới — đúng tinh thần đối chứng của Baseline.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # Bonus B3: live chỉ bật khi .env cấu hình provider và không ép offline;
        # test/benchmark core luôn ép offline nên không bao giờ gọi mạng.
        self._live = bool(self.config.live_mode) and not force_offline
        self.langchain_agent = self._maybe_build_langchain_agent() if self._live else None
        # Tổng usage thật provider báo về (đối chứng chi phí live trong bonus B3).
        self.live_api_usage = {"input": 0, "output": 0, "calls": 0}

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về dict có `response` (str) cùng prompt token của lượt đó."""

        if self._live:
            return self._reply_live(thread_id, message)
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    # ------------------------------------------------------------------
    # Offline (CP2)
    # ------------------------------------------------------------------

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """Một lượt offline: append -> đo prompt -> sinh response -> append -> cộng counter.

        Prompt của lượt = toàn bộ lịch sử thread TẠI THỜI ĐIỂM XỬ LÝ lượt đó
        (chưa gồm câu trả lời đang sinh), đo bằng estimator dùng chung.
        """

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = sum(estimate_tokens(item["content"]) for item in session.messages)
        session.prompt_tokens_processed += prompt_tokens
        response_text = self._generate_reply(session, message)
        session.messages.append({"role": "assistant", "content": response_text})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)
        return {"response": response_text, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _generate_reply(self, session: SessionState, message: str) -> str:
        """Câu hỏi thì tìm fact trong lịch sử thread; câu thường thì xác nhận đã ghi nhận."""

        if not is_question_like(message):
            return BASELINE_ACK
        facts: dict[str, list[str]] = {}
        for item in session.messages:
            if item["role"] == "user":
                facts = merge_facts(facts, extract_profile_updates(item["content"]))
        topics = detect_question_topics(message)
        return compose_topic_answer(facts, topics, BASELINE_NO_INFO)

    # ------------------------------------------------------------------
    # Bonus B3: live mode
    # ------------------------------------------------------------------

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        """Một lượt live: model thật + checkpointer theo thread_id (within-session).

        Gọi qua `invoke_with_retry` (bonus B3): reseller API có thể trả 429 rate
        limit hoặc request treo, khi đó backoff rồi thử lại thay vì làm sập cả benchmark.
        """

        result = invoke_with_retry(
            lambda: self.langchain_agent.invoke(
                {"messages": [{"role": "user", "content": message}]},
                {"configurable": {"thread_id": thread_id}},
            )
        )
        pace_between_live_turns()
        print(f"[live baseline] thread={thread_id}", flush=True)
        messages = turn_messages(result["messages"])
        response_text = message_text(messages[-1]) if messages else ""
        api_input = input_tokens_from_usage(messages)
        api_output = sum(
            int(getattr(m, "usage_metadata", {}).get("output_tokens", 0))
            for m in messages
            if getattr(m, "usage_metadata", None)
        )
        self.live_api_usage["input"] += api_input or 0
        self.live_api_usage["output"] += api_output
        self.live_api_usage["calls"] += 1

        # Prompt counter live dùng input tokens thật provider báo về; agent tokens
        # vẫn đo bằng estimator dùng chung để so sánh trực tiếp với bản offline.
        session = self.sessions.setdefault(thread_id, SessionState())
        session.prompt_tokens_processed += api_input or 0
        session.token_usage += estimate_tokens(message) + estimate_tokens(response_text)
        session.messages.append({"role": "user", "content": message})
        session.messages.append({"role": "assistant", "content": response_text})
        return {
            "response": response_text,
            "prompt_tokens": api_input,
            "mode": "live",
            "api_input_tokens": api_input,
            "api_output_tokens": api_output,
        }

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — LangChain agent cho Baseline live.

        `build_chat_model(self.config.model)` chạy với mọi provider được hỗ trợ;
        `InMemorySaver` + `thread_id` giữ lịch sử trong phiên — và vì checkpointer
        chỉ nằm trên RAM, Baseline vẫn "quên" khi benchmark dùng thread mới.
        """

        from langchain.agents import create_agent
        from langgraph.checkpoint.memory import InMemorySaver

        model = build_chat_model(self.config.model)
        # Reseller thi thoảng giữ request treo: giới hạn 60s để client tự thoát
        # và `invoke_with_retry` lo phần thử lại. Thuộc tính tuỳ provider, gán
        # không được thì dùng default — không ảnh hưởng giao thức benchmark.
        try:
            model.request_timeout = 60
        except Exception:  # noqa: BLE001 - pydantic có thể chặn gán field
            pass
        return create_agent(
            model,
            tools=[],
            system_prompt=BASELINE_LIVE_SYSTEM,
            checkpointer=InMemorySaver(),
        )
