"""Bonus B3 — đối chứng offline vs live mode trên cùng giao thức benchmark.

Chạy (môi trường đã cài `lab/config/requirements-live.txt`):

    python lab/src/live_compare.py

Yêu cầu `.env` ở root cấu hình provider (LLM_PROVIDER, LLM_MODEL, credentials).
Core 100 điểm KHÔNG cần script này; nó chỉ chạy cho phần bonus và luôn tự loại
secret (`sk-...`) khỏi output trước khi ghi log `lab/results/live-compare.txt`.

Subset cố định: conv-01 (fact ban đầu), conv-06 (correction nghề backend -> MLOps
và tái khẳng định nơi ở) — đủ fact mới, đính chính và câu hỏi recall chéo phiên
để thấy khác biệt giữa offline simulation và LLM thật.
"""

from __future__ import annotations

import dataclasses
import re
import sys
import tempfile
from pathlib import Path

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from benchmark import load_conversations, run_agent_benchmark
from config import load_config

# Giá niêm yết của OpenAI cho gpt-4o-mini (USD / 1M tokens) — chỉ để ƯỚC TÍNH
# chi phí tham khảo; giá reseller thực tế do nhà cung cấp quyết định.
PRICE_INPUT_PER_MTOK = 0.15
PRICE_OUTPUT_PER_MTOK = 0.60
SELECTED_CONVERSATIONS = ("conv-01", "conv-06")
_SECRET_PATTERN = re.compile(r"sk-[A-Za-z0-9_-]{8,}")


def redact_secrets(text: str) -> str:
    """Thay mọi chuỗi giống API key bằng placeholder trước khi in/lưu log."""

    return _SECRET_PATTERN.sub("sk-***REDACTED***", text)


def describe_row(row, api_usage=None) -> str:
    parts = (
        f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} "
        f"| {row.recall_score:.2f} | {row.response_quality:.2f} "
        f"| {row.memory_growth_bytes} | {row.compactions} |"
    )
    if api_usage is not None:
        cost = (
            api_usage["input"] * PRICE_INPUT_PER_MTOK / 1_000_000
            + api_usage["output"] * PRICE_OUTPUT_PER_MTOK / 1_000_000
        )
        parts += (
            f" {api_usage['input']} input | {api_usage['output']} output "
            f"| {api_usage['calls']} calls | ~${cost:.4f} |"
        )
    return parts


def main() -> None:
    config = load_config(Path(__file__).resolve().parents[2])
    if not config.live_mode:
        print("Live mode đang TẮT. Cần .env với LLM_PROVIDER + credentials để chạy bonus B3.", flush=True)
        print("Core 100 điểm vẫn chạy offline không cần file này.", flush=True)
        sys.exit(1)

    print(f"Provider: {config.model.provider} | Model: {config.model.model_name} | live_mode=True", flush=True)
    print(f"Endpoint base URL: {redact_secrets(config.model.base_url or '(default)')}", flush=True)
    conversations = [
        item
        for item in load_conversations(config.data_dir / "conversations.json")
        if item["id"] in SELECTED_CONVERSATIONS
    ]
    total_turns = sum(len(item["turns"]) for item in conversations)
    total_recalls = sum(len(item["recall_questions"]) for item in conversations)
    print(
        f"Subset: {len(conversations)} conversations ({', '.join(SELECTED_CONVERSATIONS)}), "
        f"{total_turns} turns, {total_recalls} recall questions\n",
        flush=True,
    )

    header = (
        "| Agent | Agent tokens only (est) | Prompt tokens processed | Cross-session recall "
        "| Response quality | Memory growth (bytes) | Compactions | API input | API output | Calls | ~Chi phí |"
    )
    lines = [
        f"# Live vs offline — bonus B3 (model: {config.model.model_name})",
        "",
        f"Subset benchmark: {len(conversations)} conversations, {total_turns} turns, "
        f"{total_recalls} recall questions; cùng giao thức `run_agent_benchmark`, "
        "state tạm riêng cho mỗi agent, recall mỗi câu một thread mới.",
        "",
        header,
        "|" + "---|" * 11,
    ]

    runs = (
        ("Baseline offline", BaselineAgent, True),
        ("Baseline live", BaselineAgent, False),
        ("Advanced offline", AdvancedAgent, True),
        ("Advanced live", AdvancedAgent, False),
    )
    for name, agent_class, force_offline in runs:
        print(f"--- Đang chạy: {name} ---", flush=True)
        with tempfile.TemporaryDirectory(prefix="lab-live-compare-") as tmp:
            suite_config = dataclasses.replace(config, state_dir=Path(tmp))
            agent = agent_class(suite_config, force_offline=force_offline)
            row = run_agent_benchmark(name, agent, conversations, suite_config)
            usage = None if force_offline else dict(agent.live_api_usage)
            lines.append(describe_row(row, usage))
            print(describe_row(row, usage), flush=True)

    lines += [
        "",
        "Ghi chú:",
        f"- ~Chi phí ước tính theo giá niêm yết OpenAI cho {config.model.model_name} "
        f"(${PRICE_INPUT_PER_MTOK}/1M input, ${PRICE_OUTPUT_PER_MTOK}/1M output); "
        "giá thực tế của reseller có thể khác.",
        "- 'Prompt tokens processed' của live là input tokens thật provider báo về;",
        "'Agent tokens only (est)' vẫn dùng estimator len/4 chung với offline để so trực tiếp.",
        "- Log đã tự loại secret: mọi chuỗi `sk-...` được thay bằng sk-***REDACTED***.",
    ]
    output = redact_secrets("\n".join(lines)) + "\n"
    results = Path(__file__).resolve().parents[2] / "lab" / "results" / "live-compare.txt"
    results.write_text(output, encoding="utf-8")
    print(f"\nĐã lưu log (đã loại secret): {results}", flush=True)


if __name__ == "__main__":
    main()
