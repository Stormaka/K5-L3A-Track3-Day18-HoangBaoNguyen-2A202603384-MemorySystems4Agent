from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    compose_topic_answer,
    detect_question_topics,
    estimate_tokens,
    extract_profile_updates,
    is_question_like,
    merge_facts,
    parse_profile,
    render_profile,
)
from model_provider import build_chat_model

ADVANCED_ACK = "Mình đã ghi nhận thông tin bạn chia sẻ."
ADVANCED_NO_INFO = "Mình chưa có thông tin này trong hồ sơ của bạn."


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """TODO CP3: implement Agent B / Advanced Agent.

    Ba lớp nhớ:
    1. Recent messages: `CompactMemoryManager` giữ `keep_messages` message gần nhất.
    2. Persistent memory: `User.md` riêng từng user, đọc lại được sau khi tạo
       instance mới — đây là lớp giúp recall qua phiên.
    3. Summary: phần lịch sử cũ của thread được nén lại, kế thừa summary trước.

    Thứ tự xử lý một lượt (theo student_guide):
    extract fact -> ghi/cập nhật hồ sơ -> append user message vào compact memory
    -> đo prompt (profile + summary + recent, message hiện tại tính đúng một lần)
    -> sinh response từ hồ sơ -> append assistant -> cộng counter.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}

        # (Tuỳ chọn, bonus) bật live mode khi config cho phép, ví dụ:
        # if not force_offline and self.config.live_mode:
        #     self.langchain_agent = self._maybe_build_langchain_agent()
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về dict có `response` (str) cùng prompt token của lượt đó.

        Live mode là bonus; bản nộp offline luôn đi đường deterministic.
        """

        if self.langchain_agent is not None:
            raise NotImplementedError("Live mode là bonus, chưa bật trong bản nộp offline.")
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Một lượt offline theo pipeline: extraction -> profile -> append -> prompt -> response."""

        updates = extract_profile_updates(message)
        if updates:
            self._update_profile(user_id, updates)
        self.compact_memory.append(thread_id, "user", message)
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)
        response_text = self._offline_response(user_id, thread_id, message)
        self.compact_memory.append(thread_id, "assistant", response_text)
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(response_text)
        )
        self.thread_prompt_tokens[thread_id] = (
            self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        )
        return {"response": response_text, "prompt_tokens": prompt_tokens, "mode": "offline"}

    def _update_profile(self, user_id: str, updates: dict[str, str]) -> str:
        """Gộp fact mới vào User.md: correction thay giá trị cũ, preference tích luỹ."""

        facts = merge_facts(parse_profile(self.profile_store.read_text(user_id)), updates)
        return str(self.profile_store.write_text(user_id, render_profile(user_id, facts)))

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        """Context một lượt = User.md + summary + recent messages (gồm message hiện tại).

        Message hiện tại đã nằm trong recent nên chỉ tính một lần duy nhất.
        Đo bằng cùng `estimate_tokens` với Baseline để hai agent so sánh được.
        """

        context = self.compact_memory.context(thread_id)
        total = estimate_tokens(self.profile_store.read_text(user_id))
        total += estimate_tokens(str(context["summary"]))
        for message in context["messages"]:  # type: ignore[index]
            total += estimate_tokens(message["content"])
        return total

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        """Trả lời câu hỏi từ hồ sơ bền vững; câu thường xác nhận đã ghi nhận.

        Chỉ dùng field có thật trong User.md nên correction được phản ánh đúng:
        giá trị cũ đã bị thay sẽ không bao giờ xuất hiện lại trong câu trả lời.
        """

        if not is_question_like(message):
            return ADVANCED_ACK
        facts = parse_profile(self.profile_store.read_text(user_id))
        topics = detect_question_topics(message)
        return compose_topic_answer(facts, topics, ADVANCED_NO_INFO)

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Wire a live agent with tools and compact middleware.

        High-level design:
        - `build_chat_model(self.config.model)` for the selected provider
        - `InMemorySaver` for short-term thread state
        - tool to read `User.md`
        - tool to write/edit `User.md`
        - dynamic prompt that injects profile memory
        - summarization middleware for long threads
        """

        raise NotImplementedError
