from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import (
    UserProfileStore,
    apply_memory_decay,
    extract_facts_with_confidence,
    extract_profile_updates,
    filter_by_confidence,
    parse_profile,
    parse_profile_with_meta,
    render_profile_with_meta,
    sentence_confidence,
    touch_meta,
)

pytestmark = [pytest.mark.cp5]


def _norm(text: str) -> str:
    import unicodedata

    return unicodedata.normalize("NFC", text or "").casefold()


def _config(tmp_path: Path, threshold: float = 0.7):
    config = load_config(tmp_path)
    config.state_dir = tmp_path / "bonus-state"
    config.state_dir.mkdir(parents=True, exist_ok=True)
    config.compact_threshold_tokens = 40
    config.compact_keep_messages = 2
    config.confidence_threshold = threshold
    return config


# ---------------------------------------------------------------------------
# Bonus B1 — confidence threshold có tác dụng thật sự
# ---------------------------------------------------------------------------


def test_b1_hedge_sentence_scores_lower_than_direct_assertion():
    """Câu suy đoán phải kém tin cậy hơn câu khẳng định trực tiếp."""

    assert sentence_confidence("Mình đang sống ở Huế.") == 1.0
    assert sentence_confidence("Hình như mình sắp chuyển sang làm product manager.") == 0.4
    # Cùng thông tin, khác cách nói -> khác confidence.
    scored = extract_facts_with_confidence("Hình như mình sắp chuyển sang làm product manager.")
    assert scored["profession"][1] == 0.4
    scored = extract_facts_with_confidence("Mình chuyển sang làm product manager.")
    assert scored["profession"][1] == 1.0


def test_b1_threshold_blocks_low_confidence_fact(tmp_path: Path):
    """Ngưỡng 0.7 phải chặn fact từ câu suy đoán nhưng cho fact khẳng định qua."""

    agent = AdvancedAgent(_config(tmp_path), force_offline=True)
    agent.reply("sv_b1", "t1", "Hình như mình sắp chuyển sang làm product manager.")
    # Fact confidence 0.4 < 0.7 -> KHÔNG được ghi vào User.md.
    assert "product manager" not in _norm(agent.profile_store.read_text("sv_b1"))
    assert agent.memory_file_size("sv_b1") == 0  # chưa có file, không tốn byte

    agent.reply("sv_b1", "t1", "Mình chuyển sang làm MLOps engineer.")
    # Fact khẳng định trực tiếp (1.0 >= 0.7) -> được ghi và recall được.
    assert "mlops engineer" in _norm(agent.profile_store.read_text("sv_b1"))
    answer = agent.reply("sv_b1", "t2", "Hiện tại mình làm nghề gì?")["response"]
    assert "mlops engineer" in _norm(answer)
    assert "product manager" not in _norm(answer)


def test_b1_lowering_threshold_admits_previously_blocked_fact(tmp_path: Path):
    """So trước/sau khi hạ ngưỡng: cùng câu, fact bị chặn ở 0.7 lại được ghi ở 0.3."""

    message = "Hình như mình sắp chuyển sang làm product manager."

    strict = AdvancedAgent(_config(tmp_path / "strict", threshold=0.7), force_offline=True)
    strict.reply("sv_b1", "t", message)
    assert "product manager" not in _norm(strict.profile_store.read_text("sv_b1"))

    loose = AdvancedAgent(_config(tmp_path / "loose", threshold=0.3), force_offline=True)
    loose.reply("sv_b1", "t", message)
    assert "product manager" in _norm(loose.profile_store.read_text("sv_b1"))
    # filter_by_confidence kiểm soát trực tiếp: cùng scored, hai ngưỡng hai kết quả.
    scored = extract_facts_with_confidence(message)
    assert "profession" not in filter_by_confidence(scored, 0.7)
    assert "profession" in filter_by_confidence(scored, 0.3)


# ---------------------------------------------------------------------------
# Bonus B2 — memory decay có kiểm soát
# ---------------------------------------------------------------------------


def test_b2_decay_drops_stale_fact_but_keeps_recent_one(tmp_path: Path):
    """Fact cũ hơn cửa sổ decay bị bỏ; fact trong cửa sổ sống sót (thời gian xác định)."""

    now = datetime(2026, 12, 2, 12, 0, 0, tzinfo=timezone.utc)
    facts = {"location": ["Huế"], "profession": ["MLOps engineer"]}
    meta = {
        "location.updated": (now - timedelta(days=100)).isoformat(timespec="seconds"),
        "profession.updated": (now - timedelta(days=5)).isoformat(timespec="seconds"),
    }
    surviving, decayed = apply_memory_decay(facts, meta, now, decay_days=30)
    assert decayed == ["location"] and "location" not in surviving
    assert surviving["profession"] == ["MLOps engineer"]
    # decay_days <= 0 tắt decay hoàn toàn — cấu hình mặc định của core.
    surviving_off, decayed_off = apply_memory_decay(facts, meta, now, decay_days=0)
    assert not decayed_off and set(surviving_off) == set(facts)


def test_b2_recent_use_refreshes_fact_lifespan():
    """Tần suất dùng làm mới fact: `used` gần đây thắng `updated` cũ 100 ngày."""

    now = datetime(2026, 12, 2, 12, 0, 0, tzinfo=timezone.utc)
    facts = {"name": ["Lan Anh"]}
    meta = {
        "name.updated": (now - timedelta(days=100)).isoformat(timespec="seconds"),
        "name.used": (now - timedelta(days=1)).isoformat(timespec="seconds"),
    }
    surviving, decayed = apply_memory_decay(facts, meta, now, decay_days=30)
    assert not decayed and surviving["name"] == ["Lan Anh"]


def test_b2_agent_decays_stale_fact_between_answers(tmp_path: Path, monkeypatch):
    """End-to-end: set MEMORY_DECAY_DAYS, backdate metadata -> agent quên fact cũ đúng chỗ.

    Đây cũng là bằng chứng cho rủi ro của decay: fact "tên" vẫn đúng nhưng vì
    lâu không nhắc tới nên bị dọn — đánh đổi cần ghi rõ trong báo cáo.
    """

    config = _config(tmp_path)
    monkeypatch.setenv("MEMORY_DECAY_DAYS", "30")
    agent = AdvancedAgent(config, force_offline=True)
    assert agent.decay_days == 30.0

    agent.reply("sv_b2", "t", "Mình tên là Lan Anh. Mình đang sống ở Nha Trang.")
    assert "lan anh" in _norm(agent.reply("sv_b2", "t", "Mình tên gì?")["response"])

    # Backdate metadata của `name` 100 ngày như thể người dùng 100 ngày không nhắc tên.
    facts, meta = parse_profile_with_meta(agent.profile_store.read_text("sv_b2"))
    old = (datetime.now(timezone.utc) - timedelta(days=100)).isoformat(timespec="seconds")
    meta = dict.fromkeys(("name.updated", "name.used"), old) | {
        k: v for k, v in meta.items() if not k.startswith("name.")
    }
    agent.profile_store.write_text("sv_b2", render_profile_with_meta("sv_b2", facts, meta))

    # Hỏi tên -> fact đã decay nên không xuất hiện; hỏi nơi ở (vừa dùng) vẫn còn.
    answer = agent.reply("sv_b2", "t", "Mình tên gì?")["response"]
    assert "lan anh" not in _norm(answer)
    place = agent.reply("sv_b2", "t", "Mình đang sống ở đâu?")["response"]
    assert "nha trang" in _norm(place)
    # Fact decay bị dọn khỏi file luôn (decay có kiểm soát, không chỉ ẩn câu trả lời).
    stored = parse_profile(agent.profile_store.read_text("sv_b2"))
    assert "name" not in stored and "location" in stored


def test_b2_meta_survives_parse_roundtrip(tmp_path: Path):
    """Metadata render/parse khớp nhau và không lọt vào facts khi đọc thường."""

    store = UserProfileStore(tmp_path / "p")
    store.write_text(
        "u",
        render_profile_with_meta(
            "u", {"pet": ["một bé corgi tên Bơ"]}, {"pet.updated": "2026-12-02T00:00:00+00:00"}
        ),
    )
    facts, meta = parse_profile_with_meta(store.read_text("u"))
    assert facts["pet"] == ["một bé corgi tên Bơ"] and "pet.updated" in meta
    # parse_profile (dùng ở core) không bị meta làm nhiễu.
    assert parse_profile(store.read_text("u"))["pet"] == ["một bé corgi tên Bơ"]
    # touch_meta cập nhật đúng loại timestamp.
    assert touch_meta({}, ["pet"], "used", "2026-12-02T00:00:00+00:00") == {
        "pet.used": "2026-12-02T00:00:00+00:00"
    }
    # Confidence filter không phá extraction gốc dùng cho core.
    assert extract_profile_updates("Mình đang sống ở Huế.") == {"location": "Huế"}
