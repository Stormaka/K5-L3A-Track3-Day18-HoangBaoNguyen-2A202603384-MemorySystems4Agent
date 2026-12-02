from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    compose_topic_answer,
    detect_question_topics,
    estimate_tokens,
    extract_profile_updates,
    is_question_like,
    merge_facts,
)
from model_provider import build_chat_model

BASELINE_ACK = "Mình đã ghi nhận thông tin bạn chia sẻ trong phiên này."
BASELINE_NO_INFO = "Mình chưa có thông tin này trong phiên hiện tại."


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """TODO CP2: implement Agent A.

    Baseline chỉ có within-session memory:
    - Lịch sử gắn với `thread_id`; thread mới bắt đầu không có fact cũ.
    - Không tạo/đọc `User.md` — `memory_file_size` và compaction luôn là 0.
    - Trả lời câu hỏi bằng fact có TRONG THREAD (dùng lại heuristic trích fact),
      thread trống thì trả lời chưa có thông tin, không bịa fact.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về dict có `response` (str) cùng prompt token của lượt đó.

        Live mode là bonus; bản nộp offline luôn để `langchain_agent = None`
        nên mọi lượt đều đi đường offline xác định, không gọi mạng.
        """

        if self.langchain_agent is not None:
            raise NotImplementedError("Live mode là bonus, chưa bật trong bản nộp offline.")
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

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        raise NotImplementedError
