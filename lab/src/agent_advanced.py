from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

from config import LabConfig, load_config
from live_utils import invoke_with_retry, pace_between_live_turns
from memory_store import (
    CompactMemoryManager,
    UserProfileStore,
    apply_memory_decay,
    compose_topic_answer,
    detect_question_topics,
    estimate_tokens,
    extract_facts_with_confidence,
    filter_by_confidence,
    is_question_like,
    merge_facts,
    now_iso,
    parse_profile,
    parse_profile_with_meta,
    render_profile,
    render_profile_with_meta,
    touch_meta,
)
from model_provider import build_chat_model, input_tokens_from_usage, message_text, turn_messages

ADVANCED_ACK = "Mình đã ghi nhận thông tin bạn chia sẻ."
ADVANCED_NO_INFO = "Mình chưa có thông tin này trong hồ sơ của bạn."

ADVANCED_LIVE_SYSTEM = """\
Bạn là trợ lý AI tiếng Việt có bộ nhớ lâu dài cho MỘT người dùng duy nhất.

Quy tắc hồ sơ (bắt buộc):
- TRƯỚC KHI trả lời bất kỳ câu hỏi nào về người dùng (tên, nơi ở, nghề nghiệp, \
sở thích, đồ uống, món ăn, thú cưng, style trả lời...), PHẢI gọi tool `read_profile`.
- KHI người dùng chia sẻ thông tin cá nhân ổn định (tên, nơi ở, nghề, sở thích, \
preference), gọi tool `write_profile` với hồ sơ markdown cập nhật: giữ nguyên \
các fact cũ còn đúng, THAY THẾ fact cũ khi người dùng đính chính, bỏ câu hỏi, \
câu đùa và nơi chỉ đi công tác/hoặc họp.
- Không bao giờ bịa fact không có trong hội thoại hoặc hồ sơ.

Style trả lời: ngắn gọn, rõ ý, tiếng Việt."""


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B / Advanced Agent — ba lớp nhớ: recent + User.md + summary.

    Bonus:
    - B1: fact chỉ ghi vào User.md khi confidence >= `config.confidence_threshold`.
    - B2: `MEMORY_DECAY_DAYS` (mặc định 0 = tắt) bỏ fact không được nhắc trong
      cửa sổ decay; metadata `updated`/`used` lưu trong section `## meta`.
    - B3: live mode dùng LangChain agent với tool đọc/ghi User.md, checkpointer
      theo thread và summarization middleware cho thread dài.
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
        # Bonus B2: 0 = tắt decay; dương = số ngày cửa sổ decay.
        self.decay_days = float(os.getenv("MEMORY_DECAY_DAYS", "0") or 0)

        # Bonus B3: live mode bật qua .env (LLM_PROVIDER + credentials); test và
        # benchmark core luôn ép offline nên không bao giờ đụng đường mạng.
        self._live = bool(self.config.live_mode) and not force_offline
        self._live_agents: dict[str, Any] = {}
        self.langchain_agent = None
        # Tổng usage thật provider báo về (đối chứng chi phí live trong bonus B3).
        self.live_api_usage = {"input": 0, "output": 0, "calls": 0}

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về dict có `response` (str) cùng prompt token của lượt đó."""

        if self._live:
            return self._reply_live(user_id, thread_id, message)
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return self.compact_memory.compaction_count(thread_id)

    # ------------------------------------------------------------------
    # Offline (CP3 + bonus B1/B2)
    # ------------------------------------------------------------------

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Một lượt offline theo pipeline: extraction -> profile -> append -> prompt -> response."""

        scored = extract_facts_with_confidence(message)
        if scored:
            self._update_profile(user_id, scored)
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

    def _update_profile(self, user_id: str, scored: dict[str, tuple[str, float]]) -> None:
        """Gộp fact mới vào User.md theo bonus B1 (ngưỡng confidence) và B2 (decay).

        - Fact dưới `confidence_threshold` bị bỏ, không đụng file (B1).
        - Nếu decay bật: fact cũ hết cửa sổ decay bị dọn trước khi merge (B2).
        - Field vừa đổi được gắn metadata `updated` để decay đo được (B2).
        """

        updates = filter_by_confidence(scored, self.config.confidence_threshold)
        if not updates:
            return
        text = self.profile_store.read_text(user_id)
        if self.decay_days > 0:
            facts, meta = parse_profile_with_meta(text)
            facts, _ = apply_memory_decay(facts, meta, _utc_now(), self.decay_days)
            merged = merge_facts(facts, updates)
            meta = touch_meta(meta, updates.keys(), "updated", now_iso())
            self.profile_store.write_text(user_id, render_profile_with_meta(user_id, merged, meta))
        else:
            # Decay tắt: hồ sơ giữ đúng format của core, không thêm metadata —
            # bonus không được làm đổi kết quả benchmark của phần 100 điểm.
            merged = merge_facts(parse_profile(text), updates)
            self.profile_store.write_text(user_id, render_profile(user_id, merged))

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

        Bonus B2: khi decay bật, field hết cửa sổ decay không được dùng để trả lời
        và bị dọn khỏi file; field vừa dùng được `touch` lại `used` (tần suất dùng
        cũng làm mới fact).
        """

        if not is_question_like(message):
            return ADVANCED_ACK
        if self.decay_days > 0:
            facts, meta = parse_profile_with_meta(self.profile_store.read_text(user_id))
            facts, decayed = apply_memory_decay(facts, meta, _utc_now(), self.decay_days)
            topics = detect_question_topics(message)
            answer = compose_topic_answer(facts, topics, ADVANCED_NO_INFO)
            used_fields = [field for field in topics if facts.get(field)]
            if decayed or used_fields:
                meta = touch_meta(meta, used_fields, "used", now_iso())
                for field in decayed:
                    meta.pop(f"{field}.used", None)
                    meta.pop(f"{field}.updated", None)
                kept = {key: values for key, values in facts.items() if key not in decayed}
                self.profile_store.write_text(
                    user_id, render_profile_with_meta(user_id, kept, meta)
                )
            return answer
        facts = parse_profile(self.profile_store.read_text(user_id))
        return compose_topic_answer(facts, detect_question_topics(message), ADVANCED_NO_INFO)

    # ------------------------------------------------------------------
    # Bonus B3: live mode (LangChain agent + tool User.md + checkpointer)
    # ------------------------------------------------------------------

    def _reply_live(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Một lượt live: LangChain agent quản lý memory qua tool, theo thread_id.

        Gọi qua `invoke_with_retry` (bonus B3): reseller API có thể trả 429 rate
        limit, khi đó chờ backoff rồi thử lại thay vì làm sập cả benchmark.
        """

        agent = self._live_agents.get(user_id)
        if agent is None:
            agent = self._maybe_build_langchain_agent(user_id)
            self._live_agents[user_id] = agent
        result = invoke_with_retry(
            lambda: agent.invoke(
                {"messages": [{"role": "user", "content": message}]},
                {"configurable": {"thread_id": f"{user_id}::{thread_id}"}},
            )
        )
        pace_between_live_turns()
        print(f"[live advanced] user={user_id} thread={thread_id}", flush=True)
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

        prompt_tokens = api_input if api_input is not None else self._estimate_prompt_context_tokens(user_id, thread_id)
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        self.thread_tokens[thread_id] = (
            self.thread_tokens.get(thread_id, 0)
            + estimate_tokens(message)
            + estimate_tokens(response_text)
        )
        return {
            "response": response_text,
            "prompt_tokens": prompt_tokens,
            "mode": "live",
            "api_input_tokens": api_input,
            "api_output_tokens": api_output,
        }

    def _maybe_build_langchain_agent(self, user_id: str):
        """Bonus B3: dựng live agent cho một user với tool đọc/ghi `User.md`.

        Thiết kế theo scaffold: `build_chat_model(self.config.model)` cho provider
        đang chọn; `InMemorySaver` làm short-term theo thread; tool read/write
        hồ sơ; system prompt yêu cầu đọc hồ sơ trước khi trả lời recall; và
        summarization middleware cho thread dài.
        """

        from langchain.agents import create_agent
        from langchain.agents.middleware import SummarizationMiddleware
        from langgraph.checkpoint.memory import InMemorySaver
        from langchain_core.tools import tool

        store = self.profile_store

        @tool
        def read_profile() -> str:
            """Đọc hồ sơ markdown của người dùng hiện tại. Gọi TRƯỚC KHI trả lời \
            câu hỏi về thông tin cá nhân của người dùng."""

            content = store.read_text(user_id)
            return content if content.strip() else "(chưa có hồ sơ)"

        @tool
        def write_profile(content: str) -> str:
            """Ghi đè hồ sơ markdown của người dùng hiện tại sau khi cập nhật \
            fact mới. Giữ fact cũ còn đúng, thay fact bị đính chính."""

            store.write_text(user_id, content)
            return "Đã cập nhật hồ sơ."

        model = build_chat_model(self.config.model)
        middleware = [
            # Nén lịch sử khi vượt ngưỡng token của lab, giữ part recent gần nhất —
            # tương tự CompactMemoryManager offline nhưng do LLM viết summary.
            SummarizationMiddleware(
                model=build_chat_model(self.config.model),
                trigger=("tokens", self.config.compact_threshold_tokens),
                keep=("messages", self.config.compact_keep_messages),
            )
        ]
        # Reseller thi thoảng giữ request treo: giới hạn 60s cho mọi lời gọi model.
        try:
            model.request_timeout = 60
            middleware[0].model.request_timeout = 60
        except Exception:  # noqa: BLE001 - pydantic có thể chặn gán field
            pass
        return create_agent(
            model,
            tools=[read_profile, write_profile],
            system_prompt=ADVANCED_LIVE_SYSTEM,
            middleware=middleware,
            checkpointer=InMemorySaver(),
        )


def _utc_now():
    from datetime import datetime, timezone

    return datetime.now(timezone.utc)
