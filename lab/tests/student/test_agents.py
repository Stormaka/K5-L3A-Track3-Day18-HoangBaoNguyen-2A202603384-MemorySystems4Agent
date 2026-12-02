from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore

pytestmark = pytest.mark.cp5


def _norm(text: str) -> str:
    """So khớp không phụ thuộc kiểu gõ NFD/NFC hay hoa/thường (giống hàm chấm benchmark)."""

    return unicodedata.normalize("NFC", text or "").casefold()


def make_config(tmp_path: Path):
    """TODO CP5: build an isolated config for tests."""

    # State nằm trong tmp_path nên các test không đụng hồ sơ runtime thật;
    # ngưỡng compact hạ thấp để compaction xảy ra nhanh trong test ngắn.
    config = load_config(tmp_path)
    config.state_dir = tmp_path / "agent-state"
    config.state_dir.mkdir(parents=True, exist_ok=True)
    config.compact_threshold_tokens = 40
    config.compact_keep_messages = 2
    return config


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """TODO CP5: verify `User.md` can be created, updated, and edited."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("sinh_vien_a") == ""  # chưa có file -> chuỗi rỗng, không lỗi

    path = store.write_text("sinh_vien_a", "Nơi ở: Huế. Nghề: MLOps engineer.")
    store.write_text("sinh_vien_b", "Nơi ở: Hà Nội.")
    assert Path(path) == store.path_for("sinh_vien_a")
    # File thật nằm trên đĩa và đọc lại đúng nội dung vừa ghi.
    assert path.read_text(encoding="utf-8") == "Nơi ở: Huế. Nghề: MLOps engineer."
    assert store.read_text("sinh_vien_a") == "Nơi ở: Huế. Nghề: MLOps engineer."

    # edit_text thay đúng MỘT lần xuất hiện đầu tiên.
    assert store.edit_text("sinh_vien_a", "Huế", "Đà Nẵng") is True
    assert store.read_text("sinh_vien_a") == "Nơi ở: Đà Nẵng. Nghề: MLOps engineer."
    assert store.edit_text("sinh_vien_a", "không có chuỗi này", "x") is False
    # User chưa từng ghi -> chưa có file -> edit báo False thay vì tạo file rỗng.
    assert store.edit_text("chua_co_file", "abc", "xyz") is False
    assert not store.path_for("chua_co_file").exists()

    # Hai user dùng hai file riêng; kích thước tính bằng byte UTF-8 thật.
    assert store.read_text("sinh_vien_b") == "Nơi ở: Hà Nội."
    assert store.file_size("sinh_vien_b") == len("Nơi ở: Hà Nội.".encode("utf-8"))
    assert store.file_size("sinh_vien_a") == len("Nơi ở: Đà Nẵng. Nghề: MLOps engineer.".encode("utf-8"))

    # Instance mới đọc lại được cùng file -> persistent thật sự.
    assert UserProfileStore(tmp_path / "profiles").read_text("sinh_vien_a").startswith("Nơi ở: Đà Nẵng")


def test_compact_trigger(tmp_path: Path) -> None:
    """TODO CP5: verify long threads trigger compaction."""

    manager = CompactMemoryManager(threshold_tokens=40, keep_messages=2)
    manager.append("thread-1", "user", "Fact ổn định: mình tên là Ngọc An.")
    for index in range(8):
        manager.append(
            "thread-1", "user",
            f"Nội dung kỹ thuật dài để ép compact xảy ra lần {index} trong thread.",
        )

    context = manager.context("thread-1")
    # Có compact thật, recent giữ đúng 2 message cuối, fact cũ sống sót trong summary.
    assert manager.compaction_count("thread-1") >= 1
    assert context["compactions"] == manager.compaction_count("thread-1")
    assert len(context["messages"]) == 2
    assert context["messages"][-1]["content"] == (
        "Nội dung kỹ thuật dài để ép compact xảy ra lần 7 trong thread."
    )
    assert "ngọc an" in _norm(context["summary"])
    assert context["summary"].strip() != ""

    # Thread khác hoàn toàn độc lập: không compact, không message.
    assert manager.compaction_count("thread-2") == 0
    assert manager.context("thread-2")["messages"] == []


def test_cross_session_recall(tmp_path: Path) -> None:
    """TODO CP5: verify advanced remembers across sessions and baseline does not."""

    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    advanced.reply("sv_recall", "learn", "Mình tên là Lan Anh. Mình đang sống ở Nha Trang.")

    # Hồ sơ được ghi thật ra đĩa (persistent memory, không chỉ dict trên RAM).
    profile_files = list(config.state_dir.rglob("User.md"))
    assert profile_files and all(p.stat().st_size > 0 for p in profile_files)

    # Instance mới + thread mới vẫn nhớ: đây là khác biệt cốt lõi với Baseline.
    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply(
        "sv_recall", "fresh", "Tên mình là gì và mình đang sống ở đâu?"
    )["response"]
    normed = _norm(answer)
    assert "lan anh" in normed and "nha trang" in normed

    # Baseline cùng input: nhớ trong thread đang dùng, quên ở thread mới.
    baseline = BaselineAgent(config, force_offline=True)
    baseline.reply("sv_recall", "learn", "Mình tên là Lan Anh.")
    same_thread = baseline.reply("sv_recall", "learn", "Mình tên gì?")["response"]
    new_thread = baseline.reply("sv_recall", "other", "Mình tên gì?")["response"]
    assert "lan anh" in _norm(same_thread)
    assert "lan anh" not in _norm(new_thread)
    assert baseline.memory_file_size("sv_recall") == 0


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """TODO CP5: compare prompt load of baseline vs advanced on a long thread."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)

    for index in range(30):
        message = ("Tin về hệ thống phân tán và bối cảnh kỹ thuật rất dài. " * 12) + str(index)
        baseline.reply("reader", "long", message)
        advanced.reply("reader", "long", message)

    # Advanced đã compact; prompt nó xử lý nhỏ hơn Baseline giữ nguyên lịch sử.
    assert advanced.compaction_count("long") > 0
    advanced_prompt = advanced.prompt_token_usage("long")
    assert 0 < advanced_prompt < baseline.prompt_token_usage("long")

    # Cả hai vẫn đếm đúng token agent (user + assistant) của cùng một thread.
    assert baseline.token_usage("long") > 0
    assert advanced.token_usage("long") > 0
    assert advanced.token_usage("unseen") == advanced.prompt_token_usage("unseen") == 0
