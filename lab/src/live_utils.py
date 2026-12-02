"""Helper cho bonus B3 (live mode) — KHÔNG thuộc phần core 100 điểm.

`invoke_with_retry`: gọi `agent.invoke` với retry/backoff khi reseller API trả
429 rate limit (giới hạn tần suất), và pacing nhẹ giữa các lượt để không gọi
dồn dập vào endpoint. Core offline không import module này.
"""

from __future__ import annotations

import time

# Mức backoff (giây) giữa các lần thử lại sau 429: 5s, 10s, 20s, 40s, 80s.
_BACKOFF_DELAYS = (5.0, 10.0, 20.0, 40.0, 80.0)
# Nghỉ ngắn sau MỖI lượt live thành công để giảm khả năng dính 429.
_TURN_PACING_SECONDS = 2.5

_RATE_LIMIT_MARKERS = (
    "429",
    "rate limit",
    "rate_limit",
    "ratelimit",
    "vượt quá giới hạn",
    "giới hạn tần suất",
)


def is_rate_limit_error(error: BaseException) -> bool:
    """Nhận diện lỗi rate limit (kèm thông điệp tiếng Việt của reseller)."""

    message = str(error).casefold()
    return any(marker in message for marker in _RATE_LIMIT_MARKERS)


def invoke_with_retry(invoke, max_attempts: int = 6):
    """Chạy `invoke()`; lỗi tạm thời (429, timeout, đứt kết nối) thì backoff rồi thử lại.

    Lỗi được thử lại: rate limit và các lỗi mạng/timeout tạm thời của reseller
    (APITimeoutError, APIConnectionError, request treo). Sau `max_attempts` lần
    vẫn lỗi thì ném exception gốc lên — không che lỗi thật.
    """

    last_error: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return invoke()
        except Exception as error:  # noqa: BLE001 - cần bắt cả OpenAI/LangChain errors
            if attempt == max_attempts or not _is_transient(error):
                raise
            last_error = error
            delay = _BACKOFF_DELAYS[min(attempt - 1, len(_BACKOFF_DELAYS) - 1)]
            kind = "rate limit (429)" if is_rate_limit_error(error) else "lỗi tạm thời"
            print(
                f"[live] {kind}, chờ {delay:.0f}s rồi thử lại lần {attempt} "
                f"({type(error).__name__})...",
                flush=True,
            )
            time.sleep(delay)
    raise RuntimeError(f"unreachable (last error: {last_error})")


def _is_transient(error: BaseException) -> bool:
    """Lỗi tạm thời của hạ tầng: rate limit, timeout, mất kết nối, lỗi 5xx."""

    if is_rate_limit_error(error):
        return True
    name = type(error).__name__
    if name in {"APITimeoutError", "APIConnectionError", "ConnectTimeout", "ReadTimeout"}:
        return True
    status = getattr(error, "status_code", None) or getattr(
        getattr(error, "response", None), "status_code", None
    )
    if isinstance(status, int) and 500 <= status < 600:
        return True
    message = str(error).casefold()
    return any(marker in message for marker in ("timed out", "timeout", "connection", "connection error"))


def pace_between_live_turns() -> None:
    """Nghỉ ngắn giữa hai lượt live liên tiếp (pacing chống 429)."""

    time.sleep(_TURN_PACING_SECONDS)
