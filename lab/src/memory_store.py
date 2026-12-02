from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field mang tính "tích luỹ" (người dùng bổ sung dần, không đính chính nhau):
# giữ mọi giá trị đã nói để câu trả lời recall không mất fact cũ. Field còn lại là
# "thay thế": đính chính mới ghi đè giá trị cũ (ví dụ nơi ở Huế -> Đà Nẵng).
MULTI_VALUE_FIELDS = frozenset({"response_style", "interests"})

# Ngăn cách nhiều giá trị của cùng một field khi ghi vào User.md.
_VALUE_SEPARATOR = " || "

# Hệ số ước lượng: ~4 ký tự/token — xấp xỉ phổ biến cho văn bản tiếng Việt lẫn tiếng Anh.
_CHARS_PER_TOKEN = 4


def _norm(text: str) -> str:
    """Chuẩn hoá NFC + casefold để so khớp không phụ thuộc kiểu gõ hay hoa/thường."""

    return unicodedata.normalize("NFC", text or "").casefold()


def estimate_tokens(text: str) -> int:
    """Ước lượng token ổn định, dùng chung cho hai agent và benchmark.

    Quy ước: chuỗi rỗng/toàn khoảng trắng -> 0; chuỗi có nội dung -> ceil(len/4),
    luôn là số nguyên dương. Cùng estimator ở mọi chỗ để hai agent so sánh được nhau.
    """

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return (len(stripped) + _CHARS_PER_TOKEN - 1) // _CHARS_PER_TOKEN


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`.

    - Mỗi user id ánh xạ sang đúng một file `User.md` riêng dưới `root_dir`.
    - Slug hoá id + thêm hash ngắn để hai id khác nhau không bao giờ cùng file
      (kể cả khi slug giống nhau sau khi thay ký tự lạ).
    - ID nguy hiểm (chứa `..`, ổ đĩa `C:/`...) bị chuẩn hoá mất ký tự séparateur,
      và đường dẫn cuối cùng luôn được kiểm tra nằm trong `root_dir`.
    """

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("user_id rỗng không tạo được hồ sơ")
        slug = re.sub(r"[^A-Za-z0-9_-]+", "_", user_id.strip()).strip("_-") or "user"
        digest = hashlib.sha256(user_id.strip().encode("utf-8")).hexdigest()[:10]
        directory = Path(self.root_dir) / f"{slug}_{digest}"
        if not directory.resolve().is_relative_to(Path(self.root_dir).resolve()):
            raise ValueError(f"user_id không an toàn: {user_id!r}")
        return directory / "User.md"

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content or "", encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        content = self.read_text(user_id)
        if not search_text or search_text not in content:
            return False
        self.write_text(user_id, content.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        try:
            return path.stat().st_size
        except OSError:
            return 0


# ---------------------------------------------------------------------------
# Trích fact từ văn bản tiếng Việt
# ---------------------------------------------------------------------------

# Câu hỏi/request: không được lưu thành fact (contract: "Không lưu câu hỏi thành fact").
# Lưu ý: không dùng marker ' ai '/'đâu' trần vì trùng từ "AI" (Python, AI ứng dụng...)
# và "đi đâu cả" trong câu khẳng định; các câu hỏi có "ai"/"đâu" đều kết thúc bằng '?'.
_QUESTION_MARKERS = (
    " là gì", " là ai", " ai không", " ở đâu", " như thế nào", "bao nhiêu",
    "phải không", "đúng không", " không?", "gì", "nhắc lại", "nhớ lại",
    "tóm tắt", "mô tả", "có biết",
)
# Thêm các marker "đề nghị/yêu cầu" khi trích fact: câu mang chỉ thị không phải khẳng định.
_REQUEST_MARKERS = (
    "ghi nhớ", "thử nhớ", "chuẩn bị", "sẽ hỏi", "hỏi lại", "hỏi về", "sẽ quay lại",
    "lưu giúp", "nhớ giúp", "đừng", "câu đùa", "đùa với", "đặc biệt nhớ", "trả lời giúp",
)

# Từ phủ định trong cửa sổ TRƯỚC một chỗ khớp: fact ở đó là thông tin cũ/sai cần bỏ.
_NEGATION_BEFORE = (
    "không còn", "không sống", "không ở", "không làm", "không thích", "không muốn",
    "không phải", "chưa", "đừng", "chỉ là", "câu đùa", "trước đó", "trước đây",
    "trước kia", "lúc đầu", "từng", "đã rời", "nhắc lại",
)
# Nhiễu "địa danh nhưng không phải nơi ở" trong cửa sổ SAU một địa danh hợp lệ.
_LOCATION_NOISE_AFTER = (
    "như ví dụ", "ví dụ cũ", "đi họp", "nơi đi họp", "công tác", "du lịch",
    "đi phượt", "để thăm", "chỉ là",
)
# Giá trị bắt đầu bằng các TỪ ĐẦU này là mệnh đề so sánh/chỉ dẫn, không phải fact.
# So khớp theo từ đầu tiên (không dùng startswith thô) để không vứt oan "làm ..." —
# "làm" khác "là" nhưng startswith("là") là True.
_VALUE_DROP_PREFIXES = frozenset({"hơn", "thì", "là", "mình", "tôi", "bạn"})
# Dừng lấy giá trị tại các từ nối đầu tiên (tính theo từng field ở _FIELD_STOPS dưới).
_FIELD_STOPS: dict[str, tuple[str, ...]] = {
    "name": (",", " và ", " nhưng ", " nhé"),
    "location": (),
    "profession": (",", " cho ", " tại ", " ở ", " nhưng ", " chứ ", " nhé", " vì ", " thì ", " để "),
    "favorite_drink": (",", " nhưng ", " và ", " nhé", " vì ", " nên ", " để ", " mỗi ", " như "),
    "favorite_food": (",", " và ", " nhưng ", " nhé", " vì ", " thấy ", " nên ", " để "),
    "pet": (",", " và ", " nhưng ", " vì ", " nên ", " nhé"),
    "response_style": (" hơn là ", " như mình", " nhé", " vì ", " để ", " khi ", " chứ ", " thì ", " của "),
    "interests": (" vì ", " nhé", " hơn là ", " nên ", " để "),
}

# Mẫu khẳng định theo field: khớp trên câu gốc (giữ nguyên hoa/thường của giá trị),
# phần phủ định kiểm tra bằng cửa sổ 25 ký tự TRƯỚC chỗ khớp.
_FIELD_PATTERNS: dict[str, str] = {
    "name": r"\bmình\s+tên\s+(?:là\s+)?(.+)|\btên\s+(?:của\s+)?mình(?:\s+là)?\s+(.+)",
    "profession": (
        r"\bmình\s+(?:(?:vẫn|đang|hay|thường)\s+)*làm\s+(?!việc)(.+)"
        r"|\bnghề(?:\s+nghiệp)?\s*(?:(?:của\s+mình|thì|vẫn|hiện|mới|đang)\s+)*là\s+(.+)"
        r"|\bchuyển\s+(?:sang|làm|qua)\s+(?!sống)(.+)"
    ),
    "favorite_drink": (
        r"đồ\s+uống\s+yêu\s+thích(?:\s+của\s+mình)?\s+là\s+(.+)"
        r"|\bmình\s+(?:(?:vẫn|hay|thường)\s+)*uống\s+(.+)"
    ),
    "favorite_food": (
        r"món\s+ăn\s+yêu\s+thích(?:\s+của\s+mình)?\s+là\s+(.+)"
        r"|\bmình\s+(?:(?:vẫn|hay|thường)\s+)*ăn\s+(.+)"
    ),
    "pet": r"\bmình\s+nuôi\s+(?:một\s+bé\s+|một\s+|1\s+)?(.+)",
    "response_style": r"trả\s+lời\s+(.+)",
    "interests": (
        r"\bmình\s+(?:(?:vẫn|rất|hay|còn)\s+)*thích\s+(.+)"
        r"|\bmình\s+(?:đang\s+)?quan\s+tâm\s+(?:(?:nhiều|nhất)\s+)?(?:đến|tới)\s+(.+)"
    ),
}
_FIELD_PATTERNS = {k: re.compile(v, re.IGNORECASE) for k, v in _FIELD_PATTERNS.items()}


def is_question_like(text: str) -> bool:
    """Câu hỏi theo dấu ? hoặc theo từ để hỏi tiếng Việt (dùng cho cả response path)."""

    normalized = normalize_text(text)
    if not normalized:
        return False
    if normalized.endswith("?"):
        return True
    folded = normalized.casefold()
    return any(marker in folded for marker in _QUESTION_MARKERS)


def _is_skippable_sentence(sentence: str) -> bool:
    """Câu hỏi, câu đề nghị hoặc câu đùa không được trích fact."""

    if is_question_like(sentence):
        return True
    folded = sentence.casefold()
    return any(marker in folded for marker in _REQUEST_MARKERS)


def _clean_value(raw: str, field: str) -> str:
    """Làm sạch giá trị: bỏ dấu câu, cắt tại từ nối đầu tiên, bỏ mệnh đề so sánh."""

    value = re.sub(r"\s+", " ", raw or "").strip().strip(".,;:!?'\"…").strip()
    for stop in _FIELD_STOPS.get(field, ()):
        index = value.casefold().find(stop)
        if index > 0:
            value = value[:index].strip(".,;: ").strip()
    value = value.strip(".,;:!?'\"…").strip()
    if not value or value.casefold().split(" ", 1)[0] in _VALUE_DROP_PREFIXES:
        return ""
    return value


def _iter_pattern_values(sentence: str, field: str):
    """Duyệt mọi chỗ khớp của một field, bỏ qua chỗ bị phủ định ngay trước đó."""

    pattern = _FIELD_PATTERNS[field]
    for match in pattern.finditer(sentence):
        window = sentence[max(0, match.start() - 25):match.start()].casefold()
        if any(word in window for word in _NEGATION_BEFORE):
            continue
        for group in match.groups():
            if group is None:
                continue
            value = _clean_value(group, field)
            if value:
                yield value
            break


def _extract_location(sentence: str) -> str | None:
    """Chọn nơi ở hiện tại: địa danh có tín hiệu cư trú, không bị phủ định/nhiễu.

    Nếu nhiều địa danh cùng vượt qua bộ lọc thì lấy vị trí CUỐI (khẳng định mới nhất),
    ví dụ "nơi ở đã cập nhật từ Huế sang Đà Nẵng" -> Đà Nẵng.
    """

    folded = sentence.casefold()
    if any(marker in folded for marker in ("đùa", "chỉ là", "đừng", "nhắc lại")):
        return None
    hits = find_known_locations(sentence)
    if not hits:
        return None
    # Cần tín hiệu cư trú trong câu ('ở'/'sống'/'đang'), nếu không thì địa danh
    # có thể chỉ là nơi đi ngang (họp, du lịch...) hoặc chủ đề khác.
    if not re.search(r"(?:^|\s)(?:ở|sống|đang|nơi\s+ở|chỗ\s+ở)(?:\s|$)", folded):
        return None
    chosen = None
    for name, position in hits:
        before = folded[max(0, position - 30):position]
        after = folded[position + len(name):position + len(name) + 30]
        if any(word in before for word in _NEGATION_BEFORE):
            continue
        if any(word in after for word in _LOCATION_NOISE_AFTER):
            continue
        chosen = name
    return chosen


def extract_profile_updates(message: str) -> dict[str, str]:
    """TODO CP1: convert raw user text into stable profile facts.

    Nguyên tắc:
    - Tách câu; bỏ câu hỏi, câu đề nghị ("hãy ghi nhớ...", "nhắc lại...") và câu đùa.
    - Mỗi field khớp theo pattern khẳng định; giá trị bị phủ định ngay trước đó
      ("không còn ở...") hoặc chứa từ để hỏi bị loại.
    - Nơi ở xử lý riêng bằng danh sách địa danh + cửa sổ ngữ cảnh trước/sau để
      bỏ noise (nơi đi họp, ví dụ cũ, du lịch) và lấy thông tin đính chính mới.
    - Trong một message, field đơn giá trị lấy khớp hợp lệ ĐẦU (mệnh đề chính),
      field tích luỹ cũng chỉ lấy một giá trị tốt nhất mỗi message.
    """

    facts: dict[str, str] = {}
    if not isinstance(message, str) or not message.strip():
        return facts
    for sentence in split_sentences(message):
        if _is_skippable_sentence(sentence):
            continue
        location = _extract_location(sentence)
        if location:
            facts.setdefault("location", location)
        for field in _FIELD_PATTERNS:
            if field == "location" or field in facts:
                continue
            for value in _iter_pattern_values(sentence, field):
                facts[field] = value
                break
    return facts


# ---------------------------------------------------------------------------
# Bonus B1: confidence cho từng fact
# ---------------------------------------------------------------------------

# Từ suy đoán/thử nghiệm khiến câu khẳng định kém tin cậy: fact từ những câu này
# chỉ được ghi vào User.md khi ngưỡng confidence hạ thấp.
_HEDGE_MARKERS = (
    "hình như", "có vẻ", "chắc", "tạm thời", "đang cân nhắc", "nghĩ về chuyện",
    "hay là", "có thể", "chưa chắc", "đang thử", "tính",
)
_HEDGE_CONFIDENCE = 0.4
_FULL_CONFIDENCE = 1.0


def sentence_confidence(sentence: str) -> float:
    """Độ tin cậy của một câu: 1.0 cho khẳng định trực tiếp, 0.4 khi có từ suy đoán."""

    folded = sentence.casefold()
    if any(marker in folded for marker in _HEDGE_MARKERS):
        return _HEDGE_CONFIDENCE
    return _FULL_CONFIDENCE


def extract_facts_with_confidence(message: str) -> dict[str, tuple[str, float]]:
    """Như `extract_profile_updates` nhưng kèm confidence từng fact (bonus B1).

    Trả về dict field -> (giá trị, confidence). Agent dùng confidence này để
    quyết định fact nào đủ tin cậy để ghi vào User.md theo `confidence_threshold`.
    """

    scored: dict[str, tuple[str, float]] = {}
    if not isinstance(message, str) or not message.strip():
        return scored
    for sentence in split_sentences(message):
        if _is_skippable_sentence(sentence):
            continue
        confidence = sentence_confidence(sentence)
        location = _extract_location(sentence)
        if location:
            scored.setdefault("location", (location, confidence))
        for field in _FIELD_PATTERNS:
            if field == "location" or field in scored:
                continue
            for value in _iter_pattern_values(sentence, field):
                scored[field] = (value, confidence)
                break
    return scored


def filter_by_confidence(
    scored: dict[str, tuple[str, float]], threshold: float
) -> dict[str, str]:
    """Giữ lại fact đủ confidence, trả về dạng field -> giá trị như extraction gốc."""

    return {
        field: value
        for field, (value, confidence) in scored.items()
        if confidence >= threshold
    }


# ---------------------------------------------------------------------------
# Compact memory: summary + recent messages
# ---------------------------------------------------------------------------

# Số dòng tối đa của summary: giữ các dòng CŨ nhất (fact ổn định nói sớm phải sống sót
# qua nhiều lần compact); phần tràn được bỏ để summary luôn ngắn hơn lịch sử thay thế.
_MAX_SUMMARY_LINES = 40
_DIGEST_CHARS = 80


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """Nén danh sách message cũ thành các dòng digest: câu đầu của mỗi message.

    Dedup theo nội dung để chuỗi lặp lại (thông báo giống nhau mỗi lượt) không
    làm summary phình to. Mỗi lần compact đưa tối đa `max_items` dòng mới.
    """

    lines: list[str] = []
    seen: set[str] = set()
    for item in messages:
        role = item.get("role", "user") if isinstance(item, dict) else "user"
        content = item.get("content", "") if isinstance(item, dict) else str(item)
        sentences = split_sentences(content)
        digest = (sentences[0] if sentences else content).strip()
        if len(digest) > _DIGEST_CHARS:
            digest = digest[:_DIGEST_CHARS].rstrip() + "…"
        line = f"{role}: {digest}"
        key = _norm(line)
        if key in seen:
            continue
        seen.add(key)
        lines.append(line)
        if len(lines) >= max_items:
            break
    return "\n".join(lines)


def _merge_summary(existing: str, addition: str) -> str:
    """Kế thừa summary cũ: dòng cũ giữ nguyên ở đầu, dòng mới nối sau, dedup + trần dòng."""

    lines = [line for line in (existing or "").splitlines() if line.strip()]
    seen = {_norm(line) for line in lines}
    for line in (addition or "").splitlines():
        key = _norm(line)
        if line.strip() and key not in seen:
            seen.add(key)
            lines.append(line)
    if len(lines) > _MAX_SUMMARY_LINES:
        lines = lines[:_MAX_SUMMARY_LINES]
    return "\n".join(lines)


@dataclass
class CompactMemoryManager:
    """TODO CP1: implement compact memory for long threads.

    - `append` thêm message rồi kiểm tra ngưỡng: vượt `threshold_tokens` và còn
      message cũ hơn phần `keep_messages` gần nhất thì compact.
    - Phần cũ chuyển thành summary (kế thừa summary trước), phần recent giữ nguyên.
    - Counter chỉ tăng khi thực sự có message cũ được nén; thread độc lập nhau.
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def _thread_state(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            thread = {"messages": [], "summary": "", "compactions": 0}
            self.state[thread_id] = thread
        return thread

    def _context_tokens(self, thread: dict[str, object]) -> int:
        total = estimate_tokens(str(thread["summary"]))
        for message in thread["messages"]:  # type: ignore[index]
            total += estimate_tokens(message["content"])
        return total

    def _compact(self, thread_id: str) -> None:
        thread = self._thread_state(thread_id)
        keep = max(1, self.keep_messages)
        while True:
            if self._context_tokens(thread) <= self.threshold_tokens:
                break
            messages = thread["messages"]
            if len(messages) <= keep:  # type: ignore[arg-type]
                break
            older = messages[:-keep]  # type: ignore[index]
            thread["messages"] = messages[-keep:]  # type: ignore[index]
            thread["summary"] = _merge_summary(
                str(thread["summary"]), summarize_messages(older)
            )
            thread["compactions"] = int(thread["compactions"]) + 1

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread_state(thread_id)
        thread["messages"].append({"role": role, "content": content})  # type: ignore[union-attr]
        self._compact(thread_id)

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self._thread_state(thread_id)
        return {
            "messages": [dict(message) for message in thread["messages"]],  # type: ignore[index]
            "summary": str(thread["summary"]),
            "compactions": int(thread["compactions"]),
        }

    def compaction_count(self, thread_id: str) -> int:
        return int(self._thread_state(thread_id)["compactions"])


# ---------------------------------------------------------------------------
# User.md rendering / parsing + gộp fact dùng chung cho hai agent
# ---------------------------------------------------------------------------


def render_profile(user_id: str, facts: dict[str, list[str]]) -> str:
    """Ghi User.md dạng markdown: mỗi field một dòng `- key: value`.

    Field tích luỹ nối nhiều giá trị bằng ' || ' để đọc lại thành list.
    """

    lines = [f"# Hồ sơ người dùng: {user_id}", ""]
    for key in PROFILE_FIELDS:
        values = facts.get(key) or []
        if values:
            lines.append(f"- {key}: " + _VALUE_SEPARATOR.join(values))
    extra = [k for k in facts if k not in PROFILE_FIELDS and facts[k]]
    for key in extra:
        lines.append(f"- {key}: " + _VALUE_SEPARATOR.join(facts[key]))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Bonus B2: memory decay có kiểm soát
#
# Metadata nằm trong section `## meta` của User.md, mỗi dòng
# `- <field>.updated: <ISO-8601>` (lần cuối fact được ghi) hoặc
# `- <field>.used: <ISO-8601>` (lần cuối fact được dùng để trả lời).
# Decay chỉ bỏ field khi CÓ timestamp và timestamp cũ hơn cửa sổ decay;
# field chưa từng có metadata sẽ không bị decay (an toàn với hồ sơ cũ).
# ---------------------------------------------------------------------------

_META_HEADING = "## meta"


def now_iso() -> str:
    """Timestamp UTC ISO-8601 cho metadata (deterministic theo UTC)."""

    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _parse_iso(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp)


def render_profile_with_meta(
    user_id: str, facts: dict[str, list[str]], meta: dict[str, str]
) -> str:
    """Hồ sơ chuẩn + section metadata; không có meta nào thì lược bỏ section."""

    body = render_profile(user_id, facts)
    if not meta:
        return body
    lines = [body.rstrip("\n"), "", _META_HEADING]
    for key in sorted(meta):
        lines.append(f"- {key}: {meta[key]}")
    return "\n".join(lines) + "\n"


def parse_profile_with_meta(text: str) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Đọc cả fact và metadata; dùng cho decay, ưu tiên timestamp mới nhất."""

    facts = parse_profile(text)
    meta: dict[str, str] = {}
    in_meta = False
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped == _META_HEADING:
            in_meta = True
            continue
        if in_meta and stripped.startswith("- ") and ": " in stripped:
            key, value = stripped[2:].split(": ", 1)
            old = meta.get(key)
            if old is None or (_parse_iso(value) >= _parse_iso(old) if "T" in value and "T" in old else False):
                meta[key] = value
    return facts, meta


def touch_meta(meta: dict[str, str], fields, kind: str, stamp: str) -> dict[str, str]:
    """Cập nhật metadata `updated`/`used` cho các field vừa ghi hoặc vừa dùng."""

    updated = dict(meta)
    for field in fields:
        updated[f"{field}.{kind}"] = stamp
    return updated


def apply_memory_decay(
    facts: dict[str, list[str]],
    meta: dict[str, str],
    now: datetime,
    decay_days: float,
) -> tuple[dict[str, list[str]], list[str]]:
    """Bỏ field không được ghi hay nhắc tới trong `decay_days` gần nhất.

    Nguyên tắc "mới nhất thắng": timestamp `used` (fact vừa dùng để trả lời)
    được ưu tiên so với `updated` (fact vừa ghi). `decay_days <= 0` tắt decay,
    giữ nguyên mọi field — đây là cấu hình mặc định để không đổi hành vi core.
    Trả về (facts sống sót, danh sách field bị decay).
    """

    if decay_days <= 0 or not facts:
        return {key: list(values) for key, values in facts.items()}, []
    cutoff = now - timedelta(days=decay_days)
    surviving: dict[str, list[str]] = {}
    decayed: list[str] = []
    for field, values in facts.items():
        stamp = meta.get(f"{field}.used") or meta.get(f"{field}.updated")
        if stamp:
            try:
                when = _parse_iso(stamp)
            except ValueError:
                surviving[field] = list(values)
                continue
            if when < cutoff:
                decayed.append(field)
                continue
        surviving[field] = list(values)
    return surviving, decayed


def parse_profile(text: str) -> dict[str, list[str]]:
    """Đọc lại User.md thành dict field -> list giá trị (persistent recall).

    Bỏ qua phần metadata `## meta` (bonus B2) nếu có để hàm này luôn trả đúng fact.
    """

    facts: dict[str, list[str]] = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if line.startswith("## "):
            break  # phần sau heading là metadata, không phải fact
        if not line.startswith("- ") or ": " not in line:
            continue
        key, value = line[2:].split(": ", 1)
        values = [part.strip() for part in value.split(_VALUE_SEPARATOR) if part.strip()]
        if values:
            facts[key] = values
    return facts


def merge_facts(existing: dict[str, list[str]], updates: dict[str, str]) -> dict[str, list[str]]:
    """Gộp fact mới vào hồ sơ: field tích luỹ append + dedup, field còn lại thay thế."""

    merged = {key: list(values) for key, values in existing.items() if values}
    for field, value in updates.items():
        if not value:
            continue
        if field in MULTI_VALUE_FIELDS:
            values = merged.setdefault(field, [])
            if value not in values:
                values.append(value)
        else:
            merged[field] = [value]
    return {key: values for key, values in merged.items() if values}


# ---------------------------------------------------------------------------
# Sinh câu trả lời offline từ fact (dùng chung baseline/advanced)
# ---------------------------------------------------------------------------

# Thứ tự khai báo = thứ tự ưu tiên khớp chủ đề trong câu hỏi.
_TOPIC_KEYWORDS: dict[str, tuple[str, ...]] = {
    "name": ("tên",),
    "location": ("nơi ở", "ở đâu", "đang ở", "còn ở", "sống ở", "đang sống", "nơi mình", "chỗ ở", " ở "),
    "profession": ("nghề", "công việc", "làm gì"),
    "favorite_drink": ("đồ uống", "uống"),
    "favorite_food": ("món ăn", "món ruột", "món", "ăn gì", "ăn"),
    "pet": ("nuôi", "thú cưng", "con gì", "con corgi", "con vật"),
    "response_style": ("style", "kiểu trả lời", "cách trả lời", "trả lời"),
    "interests": ("quan tâm", "sở thích", "mối quan tâm"),
}

ANSWER_TEMPLATES: dict[str, str] = {
    "name": "Tên bạn là {}.",
    "location": "Hiện tại bạn đang sống ở {}.",
    "profession": "Hiện tại bạn làm {}.",
    "favorite_drink": "Đồ uống yêu thích của bạn là {}.",
    "favorite_food": "Món ăn yêu thích của bạn là {}.",
    "pet": "Bạn nuôi {}.",
    "response_style": "Bạn thích được trả lời theo kiểu: {}.",
    "interests": "Mối quan tâm chính của bạn: {}.",
}

NO_TOPIC_ANSWER = "Mình chưa hiểu bạn đang hỏi điều gì."


def detect_question_topics(question: str) -> list[str]:
    """Nhận diện chủ đề câu hỏi dựa trên từ khoá (tên, nơi ở, nghề, ...)."""

    folded = _norm(question)
    return [field for field, keywords in _TOPIC_KEYWORDS.items()
            if any(keyword in folded for keyword in keywords)]


def compose_topic_answer(
    facts: dict[str, list[str]], topics: list[str], fallback: str
) -> str:
    """Ghép câu trả lời từ các field tương ứng chủ đề câu hỏi.

    Trả về `fallback` khi không có chủ đề nào hoặc hồ sơ chưa có field đó —
    tránh bịa fact chưa từng được nói tới.
    """

    parts: list[str] = []
    for field in topics:
        values = facts.get(field) or []
        if values:
            parts.append(ANSWER_TEMPLATES[field].format("; ".join(values)))
    if not parts:
        return fallback
    return " ".join(parts)
