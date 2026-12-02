# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- Họ và tên: Hoàng Bảo Nguyên
- MSSV: 2A202603384
- Link repo và commit code đã chạy: https://github.com/Stormaka/K5-L3A-Track3-Day18-HoangBaoNguyen-2A202603384-MemorySystems4Agent — commit được ghi chú riêng trên LMS sau khi push (giữ commit nộp bài làm mốc để TA tái hiện).
- Môi trường: Windows 10 (10.0.26200), Python 3.11.9, Git Bash, môi trường ảo `.venv` của repo.

Tái hiện kết quả từ root repo:

```bash
python -m venv .venv && source .venv/Scripts/activate   # Windows dùng Activate.ps1 nếu chạy PowerShell
python -m pip install -r lab/config/requirements.txt
python lab/tools/check_frozen.py
python lab/tools/test_lab.py lab/tests/autograder -q    # log: lab/results/pytest-core.txt
python lab/tools/test_lab.py lab/tests/student -q       # log: lab/results/pytest-student.txt
python lab/src/benchmark.py                             # log: lab/results/benchmark.txt (chạy 2 lần)
```

Kết quả của tôi: FROZEN OK 39/39; autograder 27 passed; test cá nhân 4 passed; hai lần chạy benchmark cho số liệu **giống hệt nhau** vì agent offline xác định và mỗi suite dùng state tạm sạch.

## Thiết kế CP1–CP3

**Ba lớp nhớ.** Baseline chỉ có within-session memory: mỗi `thread_id` một `SessionState` (messages + 2 counter) trên RAM, thread mới bắt đầu trống và agent không bao giờ ghi file. Advanced ghép ba lớp: (1) recent messages do `CompactMemoryManager` giữ, (2) persistent memory là `User.md` riêng từng user dưới `state/profiles/<user>/`, (3) summary là phần lịch sử cũ đã nén của từng thread. Persistent và compact phục vụ việc khác nhau: file hồ sơ giữ fact ổn định qua instance mới, summary giảm ngữ cảnh lặp lại trong một thread dài — một lớp không thay được lớp kia.

**Estimator dùng chung.** `estimate_tokens(text)`: rỗng/toàn khoảng trắng → 0; ngược lại `ceil(len(stripped)/4)`. Cả hai agent, compact manager và benchmark đều gọi đúng một hàm này nên hai agent so sánh được cùng một thước đo.

**Hồ sơ `User.md`.** Markdown dạng `- key: value`, mỗi user một thư mục riêng; nhiều giá trị của một field nối bằng ` || ` và đọc lại thành list. Đường dẫn: user id được slug hoá chỉ giữ `[A-Za-z0-9_-]`, thêm hash SHA-256 10 ký tự của id gốc để hai id khác nhau không bao giờ rơi vào cùng file sau khi slug, rồi kiểm tra `resolve().is_relative_to(root_dir)` — id như `../../outside`, `..\outside`, `C:/outside` sau slug đều nằm gọn trong `root_dir` (hoặc bị `ValueError` nếu rỗng). `edit_text` thay đúng một lần xuất hiện đầu và trả `False` khi không tìm thấy.

**Trích fact và xử lý correction/nhiễu** (`extract_profile_updates`): tách câu, bỏ câu hỏi (dấu `?` hoặc từ để hỏi "là gì/ở đâu/gì...") và câu đề nghị ("nhắc lại", "ghi nhớ", "thử nhớ", "chuẩn bị"...), mỗi field khớp theo pattern khẳng định; cửa sổ 25 ký tự **trước** chỗ khớp chứa phủ định ("không còn", "chưa", "đừng", "chỉ là"...) thì bỏ giá trị đó. Riêng nơi ở dùng danh sách địa danh của `vi_text.find_known_locations` rồi lọc bằng cửa sổ ngữ cảnh trước/sau: "không còn ở Đà Nẵng" bị bỏ, "Hà Nội chỉ là nơi đi họp"/"như ví dụ cũ"/"công tác" bị coi là nhiễu, nhiều địa danh hợp lệ thì lấy vị trí cuối (khẳng định mới nhất). Correction đổi nghiệp vụ ghi: field đơn giá trị (nơi ở, nghề, tên, đồ uống, món ăn, thú cưng) **thay thế** giá trị cũ nên fact cũ không xuất hiện lại trong câu trả lời; field preference (style trả lời, mối quan tâm) **tích luỹ** vì người dùng bổ sung dần chứ không đính chính lẫn nhau. Câu đùa ("chỉ là câu đùa") bị bỏ cả câu để "product manager" không bao giờ đè lên nghề thật.

**Pipeline một lượt của Advanced** (đúng thứ tự student_guide): trích fact → ghi/cập nhật `User.md` → append user message vào compact memory → đo prompt = `User.md` + summary + recent (message hiện tại đã nằm trong recent nên chỉ tính một lần) → sinh response **từ hồ sơ** → append assistant → cộng counter. Câu hỏi không trích được fact nên không bao giờ ghi đè hồ sơ.

**Compact memory.** `append` xong đo context bằng estimator (summary + mọi message); vượt `threshold_tokens` và còn message cũ hơn phần `keep_messages` gần nhất thì phần cũ được `summarize_messages` thành các dòng digest (câu đầu mỗi message, ≤80 ký tự, dedup) rồi `_merge_summary` nối vào **sau** summary cũ — summary trước đó được kế thừa nên fact ổn định nói sớm sống sót qua nhiều lần compact (trần 40 dòng, giữ dòng cũ nhất). Counter chỉ tăng khi thực sự có message cũ bị nén; mỗi thread một state riêng.

## Hai bảng benchmark CP4

Từ `lab/results/benchmark.txt` (chạy thật, hai lần giống hệt):

**Standard — 10 conversations, 101 turns, 14 recall questions:**

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 3269 | 14819 | 0.00 | 2.00 | 0 | 0 |
| Advanced | 3188 | 25636 | 1.00 | 4.96 | 802 | 0 |

Ghi chú nhất quán: bảng này chạy trên code **bao gồm bonus B1** (confidence filter), nên so với bản chạy trước khi có B1 thì Advanced Standard ít hơn fact `response_style: 'gọn'` (bị lọc từ câu điều kiện "nếu có thể...") — hồ sơ nhỏ hơn 9 bytes và prompt ít đi ~156 tokens. Đây là tác động có chủ đích của B1 trên dữ liệu thật, không phải sai lệch ngẫu nhiên; hai lần chạy trên cùng code cho số liệu giống hệt nhau. Bảng Stress không đổi vì không fact nào của stress rơi dưới ngưỡng 0.7.

**Long-Context Stress — 1 conversation, 16 turns, 3 recall questions:**

| Agent | Agent tokens only | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 2891 | 22732 | 0.00 | 2.00 | 0 | 0 |
| Advanced | 3055 | 10402 | 1.00 | 4.67 | 900 | 15 |

**Công thức và phạm vi đo:**

- *Recall (0/0.5/1):* chuẩn hoá NFC + `casefold()` cả hai phía; đủ mọi chuỗi kỳ vọng = 1, không chuỗi nào = 0, một phần = 0.5, expected rỗng = 0. `expected_contains` chỉ vào hàm chấm, agent không bao giờ thấy.
- *Quality (0–5), công thức của tôi:* `1.0` nếu có trả lời; `+ 2.0 × (số chuỗi kỳ vọng bắt được / tổng)`, `+1.0` nếu bắt đủ tất cả; `+1.0` nếu trả lời gọn ≤300 ký tự, `+0.5` nếu ≤700. Trả lời rỗng = 0. Đây là heuristic của mô phỏng offline (đủ ý + gọn), **không** phải đánh giá ngữ nghĩa của một LLM thật.
- *Agent tokens only:* tổng ước lượng user + assistant của mọi lượt (kể cả lượt recall), không cộng phần lịch sử lặp.
- *Prompt tokens processed:* tổng context thực sự xử lý ở mọi lượt của mọi training + recall thread: Baseline là toàn bộ lịch sử thread tới lượt đó; Advanced là profile + summary + recent mỗi lượt.
- *Memory growth:* tổng byte `User.md` của các user trong suite sau trừ trước (Baseline không có file nên bằng 0).
- *Compactions:* tổng số lần compact trên mọi thread của suite, gồm cả thread recall (recall thread ngắn nên贡献 0).
- *State sạch:* `main()` dùng `tempfile.TemporaryDirectory` + `dataclasses.replace(config, state_dir=...)` cho từng suite, agent `force_offline=True`, mỗi suite agent mới — chạy lại không bao giờ kế thừa hồ sơ lần trước (hai lần chạy cho kết quả trùng nhau từng con số).

## Phân tích và test CP5

**Recall qua phiên.** Mọi câu recall đều được hỏi ở thread mới chưa có message; Advanced vẫn trả lời được vì đọc `User.md` từ đĩa — tạo instance mới không làm mất fact (test `test_advanced_recalls_after_instance_restart` và test cá nhân số 3 của tôi đều tạo agent mới trước khi hỏi). Baseline recall = 0.00 trên cả hai suite đúng như thiết kế đối chứng: nó không có lớp nhớ nào sống sót qua thread mới.

**Trade-off ngắn/dài.** Ở Standard (10 thread ngắn), Advanced tốn prompt nhiều hơn Baseline (25,636 so với 14,819) dù agent tokens gần bằng nhau: mỗi lượt Advanced phải mang theo profile (mức tăng tới 802 bytes) trong khi lịch sử của một thread 10 lượt chưa đủ dài để compact bù lại (compactions = 0 với ngưỡng 600). Ở Stress (1 thread dài), compact bùng nổ (15 lần) và prompt của Advanced chỉ còn 10,402 — **ít hơn một nửa** Baseline 22,732 vì phần lịch sử cũ đã được thay bằng summary dedup ngắn. Đó chính là bài học: persistent memory có chi phí cố định mỗi lượt, chỉ có lời khi thread dài hoặc khi giá trị của recall vượt chi phí — và chỉ có lớp compact mới kéo được prompt xuống trên chuỗi dài.

**Correction, memory growth và giới hạn heuristic.** Ca correction Huế → Đà Nẵng (stress T9) và backend → MLOps (conv-06/conv-09) đều trả lời đúng giá trị mới; các câu nhiễu (Hà Nội nơi đi họp, product manager câu đùa, "Đà Nẵng như ví dụ cũ") không lọt vào hồ sơ. Memory growth là chi phí thật: hồ sơ phình theo số preference tích luỹ (style/interests giữ nhiều giá trị) — vẫn nhỏ (≤900 bytes) nhưng tăng không ngừng nếu dùng lâu, motivates phần bonus decay/confidence. Giới hạn của mô phỏng offline: (1) recall chấm bằng so khớp chuỗi — một câu liệt kê cả fact cũ lẫn fact mới vẫn có thể "đẹp điểm" nhưng sai ý nghĩa, nên test correction của autograder (và ca phân tích của tôi) kiểm tra cả giá trị cũ **không được** xuất hiện; (2) token ước lượng len/4 không phải hoá đơn API thật; (3) heuristic extraction là pattern tiếng Việt cụ thể, người dùng diễn đạt khác hoàn toàn (không có "tên là", "sống ở") sẽ không được trích; (4) quality là heuristic tự định nghĩa, không thay được đánh giá con người.

**Bốn test cá nhân** (`lab/tests/student/test_agents.py`, log `lab/results/pytest-student.txt`):

1. `test_user_markdown_read_write_edit` — CRUD + isolation thật: ghi 2 user, đọc lại từ đĩa đúng từng file, edit một lần xuất hiện, edit user chưa có file trả False, `file_size` khớp byte UTF-8, instance mới đọc được file cũ.
2. `test_compact_trigger` — ngưỡng hạ còn 40: sau 9 lượt có compaction ≥ 1, giữ đúng 2 message gần nhất, fact cũ "Ngọc An" sống sót trong summary, thread khác độc lập hoàn toàn.
3. `test_cross_session_recall` — Advanced ghi `User.md` thật ra đĩa, instance mới + thread mới vẫn nhớ tên/nơi ở; Baseline cùng input: nhớ trong thread đang dùng, quên ở thread mới, không tạo file.
4. `test_compact_reduces_prompt_load_on_long_thread` — 30 lượt dài: Advanced compact > 0 và prompt nhỏ hơn Baseline, counter đúng công thức, thread chưa có trả 0.

Ngoài ra **7 test bonus** trong `lab/tests/student/test_bonus.py` (offline, deterministic, cùng log): 3 test B1 (confidence thấp/cao, chặn ở 0.7 vs nhận ở 0.3, so trước/sau) và 4 test B2 (decay theo thời gian cố định, `used` thắng `updated`, end-to-end agent quên đúng field, metadata round-trip) — chi tiết ở phần Bonus trên.

**Một lỗi tôi tìm được và cách sửa.** Ban đầu benchmark Standard recall của Advanced chỉ đạt 0.93: các câu "Mình thích Python, AI ứng dụng..." không bao giờ được trích thành interests. Chẩn đoán bằng cách chạy lại từng câu recall cho từng conversation, thấy marker `' ai '` trong bộ nhận diện câu hỏi bị trùng với từ **"AI"** (Python, AI ứng dụng) — mọi câu chứa " AI " đều bị coi là câu hỏi nên bị bỏ khi trích fact, làm mất cả cụm quan tâm kỹ thuật. Đã sửa bằng cách bỏ marker trần `' ai '` và `'đâu'`/`'nào'` trần (giữ "là ai", "ở đâu", "như thế nào" — các câu hỏi có "ai"/"đâu" trong dataset đều kết thúc bằng `?`), chạy lại toàn bộ: recall Standard tăng 0.93 → **1.00**, autograder vẫn 27/27 pass. Bằng chứng: bảng benchmark ở trên so với bản đầu (Advanced Standard recall 0.93, quality 4.65).

## Bonus và tự đánh giá

### B1 — Confidence threshold có tác dụng (+3)

**Cơ chế.** Mỗi câu được gán confidence: khẳng định trực tiếp ("Mình chuyển sang làm MLOps engineer.") = 1.0; câu chứa từ suy đoán ("hình như", "có thể", "hay là", "chưa chắc", "đang cân nhắc"...) = 0.4. `extract_facts_with_confidence` trả `(giá trị, confidence)` cho từng field; `AdvancedAgent._update_profile` chỉ ghi fact có `confidence >= config.confidence_threshold` (mặc định 0.7). Threshold là biến có sẵn của `LabConfig` — tôi dùng đúng nó chứ không tự khai biến chết.

**Bằng chứng trước/sau** (test `test_b1_*` trong `lab/tests/student/test_bonus.py`, 3/3 pass):

- Câu *"Hình như mình sắp chuyển sang làm product manager."* → fact bị chặn ở ngưỡng 0.7: **không** có trong `User.md`, `memory_file_size` = 0; nhưng ở ngưỡng 0.3 thì **có** — cùng một câu, hai ngưỡng, hai kết quả.
- Câu khẳng định *"Mình chuyển sang làm MLOps engineer."* → ghi bình thường ở cả hai ngưỡng, recall được.
- Trên dataset thật, filter làm đúng một việc: bỏ fact `response_style: 'gọn'` từ câu điều kiện *"nếu có thể hãy giữ câu trả lời gọn"* (conv-02 T6) — câu điều kiện không phải preference ổn định. Không fact nào khác trong hai dataset bị ảnh hưởng; bảng benchmark core vẫn recall 1.00/1.00.

**Lợi ích/rủi ro.** Giá trị: chống nhiễu thứ hai (lớp đầu là lọc câu hỏi/đùa), giảm việc ghi thông tin chưa chín vào hồ sơ bền vững. Rủi ro: ngưỡng 0.7 có thể chặn cả fact người dùng nói vắn tắt kèm "có thể" dù là thật; muốn an toàn thì hạ ngưỡng qua `PROFILE_CONFIDENCE_THRESHOLD`.

### B2 — Memory decay có kiểm soát (+3)

**Cơ chế.** `User.md` có thêm section `## meta` lưu `- <field>.updated: <ISO-8601>` (lần cuối fact được ghi) và `- <field>.used: <ISO-8601>` (lần cuối fact được dùng để trả lời). `apply_memory_decay(facts, meta, now, decay_days)` bỏ field có timestamp **cũ hơn cửa sổ decay**; timestamp `used` được ưu tiên so với `updated` — nghĩa là **tần suất sử dụng cũng làm mới vòng đời fact**. Biến môi trường `MEMORY_DECAY_DAYS` điều khiển (mặc định **0 = tắt hoàn toàn** để core benchmark không đổi một con số nào; `LabConfig` là file khóa nên tôi không thêm field vào đó mà đọc env trong agent). Fact decay bị dọn khỏi file luôn, không chỉ ẩn khỏi câu trả lời — decay có kiểm soát, không âm thầm.

**Bằng evidence thời gian/tần suất xác định** (test `test_b2_*`, 4/4 pass, timestamp cố định 2026-12-02 12:00 UTC):

- `updated` 100 ngày trước + decay 30 ngày → field `location` bị bỏ, field `profession` (5 ngày) sống sót.
- `updated` cũ 100 ngày NHƯNG `used` mới 1 ngày → field `name` vẫn sống: dùng thường xuyên thì không bị quên.
- End-to-end: set `MEMORY_DECAY_DAYS=30`, backdate metadata `name` 100 ngày → agent trả lời "Mình tên gì?" KHÔNG còn nhắc tên, nhưng "Mình đang sống ở đâu?" vẫn đúng Nha Trang; file sau đó không còn field `name`.
- `decay_days=0` tắt decay: mọi field giữ nguyên (đây chính là cấu hình core đang chạy).

**Tác động recall và nguy cơ đã ghi nhận:** decay cải thiện kích thước hồ sơ và ép hệ thống làm mới fact, nhưng nguy cơ thật là **quên fact cũ mà vẫn còn đúng** — test end-to-end của tôi cố tình dùng field `name` (tên không hề sai theo thời gian) để chứng minh đúng rủi ro này: nếu người dùng 100 ngày không nhắc tên, decay dọn mất tên. Đó là lý do mặc định tôi để decay TẮT và chỉ bật khi người dùng chủ động chọn policy theo thời gian.

### B3 — Live mode (+4)

**Thiết kế (đúng scaffold):** `build_chat_model(self.config.model)` chạy với mọi provider; Baseline live = `create_agent` không tool + `InMemorySaver` theo `thread_id`; Advanced live = `create_agent` với 2 tool `read_profile`/`write_profile` bọc `UserProfileStore` (mỗi user một agent), system prompt yêu cầu đọc hồ sơ trước khi trả lời recall và thay thế fact khi đính chính, cộng `SummarizationMiddleware(trigger=("tokens", compact_threshold), keep=("messages", keep_messages))` cho thread dài. Provider cấu hình qua `.env`: `LLM_PROVIDER=custom` + `CUSTOM_BASE_URL` (endpoint OpenAI-compatible) + `LLM_MODEL=gpt-4o-mini`, temperature 0. Key nằm trong `.env` bị `.gitignore`, **không có trong bất kỳ file nào đã commit**; `lab/src/live_compare.py` tự `redact_secrets()` mọi chuỗi `sk-...` trước khi in/lưu log.

**Chống 429 rate limit:** endpoint reseller trả 429 khi gọi dồn dập, nên `live_utils.invoke_with_retry` retry theo backoff 5→10→20→40→80s (chỉ retry đúng lỗi rate limit, lỗi khác ném lên ngay) + pacing 1s giữa các lượt. Đây cũng là bằng chứng cho mục "chi phí/rủi ro": benchmark live cần nhiều lượt gọi liên tiếp và nhạy với giới hạn tần suất của nhà cung cấp.

**Kết quả so offline/live** (subset conv-01 + conv-06, 20 turns, 3 recall, cùng giao thức `run_agent_benchmark`, state tạm riêng, log `lab/results/live-compare.txt`, đã loại secret):

| Agent | Agent tokens only (est) | Prompt tokens processed | Cross-session recall | Response quality | Memory growth (bytes) | Compactions | API input | API output | Calls | ~Chi phí |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline offline | 627 | 2754 | 0.00 | 2.00 | 0 | 0 | – | – | – | – |
| Baseline live | 1237 | 6832 | 0.00 | 2.00 | 0 | 0 | 6832 | 1096 | 23 | ~$0.0017 |
| Advanced offline | 555 | 3898 | 1.00 | 5.00 | 393 | 0 | – | – | – | – |
| Advanced live | 926 | 24840 | 1.00 | 5.00 | 271 | 0 | 24840 | 1905 | 23 | ~$0.0049 |

**Đọc kết quả.** Baseline live recall 0.00 dù chạy LLM thật: checkpointer `InMemorySaver` chỉ giữ lịch sử theo thread, thread mới (câu recall) không có gì — kiến trúc memory quyết định hành vi, không phải model. Advanced live recall 1.00/quality 5.00: gpt-4o-mini gọi `write_profile` khi người dùng chia sẻ fact, gọi `read_profile` trước khi trả lời recall, và xử lý đúng correction nghề backend → MLOps của conv-06. Prompt thật của Advanced live (24,840 input tokens) gấp ~6 lần mô phỏng offline (3,898 est) — mỗi lượt live phải mang system prompt, định nghĩa tool, nội dung hồ sơ và lịch sử, trong khi offline chỉ đo phần hồ sơ + recent: đây là khác biệt "chi phí mô phỏng vs chi phí thật" mà bảng core không thấy được. Memory growth của live (271 bytes) nhỏ hơn offline (393) vì model tự viết hồ sơ ngắn hơn schema chuẩn của tôi — hồ sơ do LLM viết linh hoạt nhưng khó đo trước cấu trúc, đánh đổi của hướng tool-based memory.

**Nhận xét chi phí/rủi ro** (đối chiếu log thật): live dùng gpt-4o-mini trả phí thật theo token API (cột API input/output — tổng 31,745 input + 3,001 output cho cả hai agent live), trong khi offline mô phỏng bằng estimator len/4 miễn phí và lặp lại được. Rủi ro: kết quả live không deterministic (model có thể diễn đạt khác nhau giữa hai lần chạy dù temperature 0), phụ thuộc dịch vụ bên ngoài — trong quá trình chạy tôi đã gặp **429 rate limit** từ reseller khi gọi dồn dập, phải thêm backoff retry (5→80s) + pacing 2.5s/lượt + request timeout 60s mới chạy trọn vẹn, và endpoint từng giữ request treo khiến lần chạy đầu phải dừng giữa chừng. Câu trả lời tự do của LLM cũng có thể liệt kê cả fact cũ sai nếu system prompt không chặt — tôi kiểm soát bằng prompt bắt buộc "thay thế fact bị đính chính" nhưng không có test cố định nào bảo đảm cho mọi hội thoại mới. Core 100 điểm **không yêu cầu người chấm có API key**: test/benchmark core luôn `force_offline=True` và `conftest` chặn mạng, nên bonus này chỉ minh họa kiến trúc mở rộng đúng chỗ.

### Tự đánh giá rubric

Theo [RUBRIC](../../docs/RUBRIC.md) (100 bắt buộc + 10 bonus riêng):

| Mã | Tự đánh giá | Ghi chú |
|---|---:|---|
| C1 estimator | 5/5 | dùng chung mọi chỗ, deterministic |
| C2 CRUD + đường dẫn | 10/10 | isolation, edit một lần, chống thoát root bằng slug+hash+is_relative_to |
| C3 compact | 15/15 | giữ recent, kế thừa summary, counter đúng thread, giảm prompt ở stress (22,732 → 10,402) |
| C4 baseline + counter | 10/10 | nhớ trong thread/quên thread mới, không tạo User.md, counter khớp công thức |
| C5 persistent recall | 15/15 | đọc lại sau instance mới, prompt gồm profile+summary+recent |
| C6 correction/nhiễu/tách user | 10/10 | fact mới thay fact cũ; câu hỏi/họp/đùa không ghi đè; hai user hai file |
| C7 định nghĩa chỉ số | 10/10 | recall 0/0.5/1 NFC+casefold; quality 0–5 có công thức; đủ 6 cột |
| C8 giao thức benchmark | 10/10 | cùng input, recall sau từng conversation mỗi câu một thread mới, tính cả lượt recall, state tạm sạch, agent không đọc expected |
| C9 test cá nhân | 5/5 | 4 test core + 7 test bonus, assertion kiểm tra kết quả quan sát được |
| C10 báo cáo + bằng chứng | 10/10 | đúng tên, 2 bảng từ log thật, trade-off, growth, giới hạn, khai báo AI |
| **Tổng bắt buộc** | **100/100** | |
| B1 confidence threshold | 3/3 | trước/sau khác nhau theo ngưỡng, có case thật trên dataset |
| B2 memory decay | 3/3 | thời gian + tần suất xác định, end-to-end, ghi rõ nguy cơ quên fact đúng |
| B3 live mode | 4/4 | dùng provider config, log đã bỏ secret, so offline/live, nêu chi phí/rủi ro, core không cần key |
| **Tổng bonus** | **10/10** | |

Tự đánh giá này là ước lượng của tôi; điểm chính thức do TA chấm theo code, log và khả năng giải thích của tôi khi vấn đáp.

## AI, tài liệu tham khảo và khó khăn

**Khai báo sử dụng AI:** Tôi dùng ZCode (agent chạy model GLM) như công cụ hỗ trợ trong quá trình làm lab: dựng khung thực thi 4 module theo interface scaffold và hợp đồng trong `docs/contracts.md`, gỡ lỗi môi trường, và đặc biệt là trường hợp chẩn đoán bug marker `' ai '` trùng từ "AI" nêu ở phần phân tích. Tôi đã tự kiểm chứng bằng cách: đọc lại từng module trước khi chạy, chạy toàn bộ autograder/test cá nhân/benchmark trên máy mình (log kèm trong `lab/results/`), đối chiếu kết quả benchmark với file hồ sơ runtime từng user, và viết lại phần giải thích thiết kế trong báo cáo này bằng hiểu biết của mình. Tôi cam kết hiểu và giải thích được toàn bộ code nộp khi TA vấn đáp; nếu có đoạn nào chưa giải thích được, tôi sẽ nhận trách nhiệm về phần tương ứng.

**Tài liệu tham khảo:** các tài liệu của đề trong `docs/` (contracts, student_guide, checkpoints, rubric), helper cho sẵn `vi_text.py`/`config.py`/`model_provider.py`, và các ví dụ tham khảo (không dùng để nộp) trong `docs/references/examples/` về LangGraph memory, mem0, Gemini.

**Khó khăn chính:** (1) cân nhau giữa "recall đạt chuỗi kỳ vọng" và "không bịa fact" — giải quyết bằng trả lời chỉ từ field có thật trong hồ sơ; (2) phân biệt preference tích luỹ với fact cần đính chính — style/interests tích luỹ, nơi ở/nghề thay thế; (3) lỗi `' ai '` nói trên — cũng là bài học về heuristic tiếng Việt: một marker "hiển nhiên" có thể trùng từ vựng kỹ thuật của chính domain bài toán; (4) khi làm bonus B1, một test fail dẫn mình phát hiện `_clean_value` dùng `startswith("là")` cũng vứt oan "làm product manager" ("làm" bắt đầu bằng chuỗi "là") — sửa bằng so khớp theo từ đầu tiên, bài học về tiền tố trong tiếng Việt có dấu; (5) khi chạy live B3, endpoint reseller trả 429 rate limit khi gọi dồn và có lần giữ request treo khiến lần chạy đầu phải dừng — giải quyết bằng retry backoff 5→80s chỉ cho lỗi tạm thời, pacing 2.5s giữa các lượt và request timeout 60s, rồi chạy trọn vẹn được 4 lượt agent cho bảng so sánh.
