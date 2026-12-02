from __future__ import annotations

import dataclasses
import json
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """Đọc dataset JSON và chuẩn hoá cấu trúc (id, user_id, turns, recall_questions).

    `expected_contains` chỉ đi vào hàm chấm, không bao giờ được đưa vào agent.
    """

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Dataset {path} phải là list các conversation")
    conversations: list[dict[str, Any]] = []
    for item in data:
        conversations.append({
            "id": str(item["id"]),
            "user_id": str(item["user_id"]),
            "turns": [str(turn) for turn in item.get("turns", [])],
            "recall_questions": [
                {
                    "question": str(recall["question"]),
                    "expected_contains": [str(part) for part in recall.get("expected_contains", [])],
                }
                for recall in item.get("recall_questions", [])
            ],
        })
    return conversations


def _norm(text: str) -> str:
    """Chuẩn hoá NFC + casefold trước khi so khớp chuỗi (theo contract)."""

    return unicodedata.normalize("NFC", text or "").casefold()


def _count_hits(answer: str, expected: list[str]) -> int:
    normed = _norm(answer)
    return sum(1 for part in expected if _norm(part) in normed)


def recall_points(answer: str, expected: list[str]) -> float:
    """Chấm recall 0 / 0.5 / 1 theo contract.

    - expected rỗng -> 0 (không có gì để chấm).
    - đủ mọi chuỗi kỳ vọng -> 1; không có chuỗi nào -> 0; một phần -> 0.5.
    """

    if not expected:
        return 0.0
    hits = _count_hits(answer, expected)
    if hits == 0:
        return 0.0
    if hits == len(expected):
        return 1.0
    return 0.5


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Chấm chất lượng heuristic trong 0–5 (công thức ghi vào báo cáo CP5):

    quality = 1.0 (có trả lời)
            + 2.0 * (số chuỗi kỳ vọng xuất hiện / tổng chuỗi kỳ vọng)
            + 1.0  nếu bắt được đủ mọi chuỗi kỳ vọng
            + 1.0  nếu câu trả lời gọn (≤300 ký tự) / 0.5 nếu ≤700 ký tự
    Trả lời rỗng -> 0. Đây là heuristic của mô phỏng offline, không phải
    đánh giá ngữ nghĩa của một LLM thật.
    """

    text = (answer or "").strip()
    if not text:
        return 0.0
    score = 1.0
    if expected:
        ratio = _count_hits(text, expected) / len(expected)
        score += 2.0 * ratio
        if ratio == 1.0:
            score += 1.0
    if len(text) <= 300:
        score += 1.0
    elif len(text) <= 700:
        score += 0.5
    return min(5.0, max(0.0, score))


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent qua toàn bộ conversations của một suite.

    Giao thức (theo contract):
    1. Ghi lại kích thước hồ sơ MỚI chạy các user của suite (đo memory growth).
    2. Mỗi conversation: nạp turns vào MỘT training thread riêng; ngay sau đó hỏi
       từng câu recall, mỗi câu MỘT thread mới chưa có message nào.
    3. Token/prompt/compaction cộng dồn qua mọi training + recall thread.
    4. Agent chỉ nhận câu chữ user; `expected_contains` chỉ dùng cho hàm chấm.
    """

    users: list[str] = []
    for conversation in conversations:
        if conversation["user_id"] not in users:
            users.append(conversation["user_id"])
    size_before = {user: agent.memory_file_size(user) for user in users}

    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []
    for conversation in conversations:
        train_thread = f"{conversation['user_id']}::{conversation['id']}::train"
        threads.append(train_thread)
        for turn in conversation["turns"]:
            agent.reply(conversation["user_id"], train_thread, turn)
        for index, recall in enumerate(conversation["recall_questions"]):
            recall_thread = f"{conversation['user_id']}::{conversation['id']}::recall-{index}"
            threads.append(recall_thread)
            result = agent.reply(conversation["user_id"], recall_thread, recall["question"])
            answer = result["response"] if isinstance(result, dict) else str(result)
            recall_scores.append(recall_points(answer, recall["expected_contains"]))
            quality_scores.append(heuristic_quality(answer, recall["expected_contains"]))

    agent_tokens = sum(agent.token_usage(thread) for thread in threads)
    prompt_tokens = sum(agent.prompt_token_usage(thread) for thread in threads)
    compactions = sum(agent.compaction_count(thread) for thread in threads)
    growth = sum(agent.memory_file_size(user) - size_before[user] for user in users)
    recall_score = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
    response_quality = sum(quality_scores) / len(quality_scores) if quality_scores else 0.0
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=agent_tokens,
        prompt_tokens_processed=prompt_tokens,
        recall_score=recall_score,
        response_quality=response_quality,
        memory_growth_bytes=growth,
        compactions=compactions,
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """In bảng markdown với sáu chỉ số bắt buộc theo contract."""

    headers = [
        "Agent",
        "Agent tokens only",
        "Prompt tokens processed",
        "Cross-session recall",
        "Response quality",
        "Memory growth (bytes)",
        "Compactions",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "|" + "|".join(["---"] * len(headers)) + "|",
    ]
    for row in rows:
        lines.append(
            f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} "
            f"| {row.recall_score:.2f} | {row.response_quality:.2f} "
            f"| {row.memory_growth_bytes} | {row.compactions} |"
        )
    return "\n".join(lines)


def main() -> None:
    """Chạy hai suite benchmark: Standard và Long-Context Stress.

    - Mỗi suite dùng thư mục state tạm riêng (TemporaryDirectory) nên chạy lại
      luôn bắt đầu sạch, không giữ hồ sơ của lần trước.
    - Hai agent nhận cùng conversations theo cùng thứ tự, đều chạy offline.
    """

    config = load_config(Path(__file__).resolve().parents[2])
    standard = load_conversations(config.data_dir / "conversations.json")
    stress = load_conversations(config.data_dir / "advanced_long_context.json")

    for suite_name, conversations in (
        ("Standard", standard),
        ("Long-Context Stress", stress),
    ):
        with tempfile.TemporaryDirectory(prefix=f"lab-benchmark-{suite_name.lower().replace('-', '')}-") as tmp:
            suite_config = dataclasses.replace(config, state_dir=Path(tmp))
            baseline = BaselineAgent(suite_config, force_offline=True)
            advanced = AdvancedAgent(suite_config, force_offline=True)
            rows = [
                run_agent_benchmark("Baseline", baseline, conversations, suite_config),
                run_agent_benchmark("Advanced", advanced, conversations, suite_config),
            ]
            total_turns = sum(len(item["turns"]) for item in conversations)
            total_recalls = sum(len(item["recall_questions"]) for item in conversations)
            print(
                f"== {suite_name} benchmark: {len(conversations)} conversations, "
                f"{total_turns} turns, {total_recalls} recall questions =="
            )
            print(format_rows(rows))
            print()


if __name__ == "__main__":
    main()
