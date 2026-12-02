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
| Advanced | 3193 | 25792 | 1.00 | 4.96 | 811 | 0 |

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

**Trade-off ngắn/dài.** Ở Standard (10 thread ngắn), Advanced tốn prompt nhiều hơn Baseline (25,792 so với 14,819) dù agent tokens gần bằng nhau: mỗi lượt Advanced phải mang theo profile (mức tăng tới 811 bytes) trong khi lịch sử của một thread 10 lượt chưa đủ dài để compact bù lại (compactions = 0 với ngưỡng 600). Ở Stress (1 thread dài), compact bùng nổ (15 lần) và prompt của Advanced chỉ còn 10,402 — **ít hơn một nửa** Baseline 22,732 vì phần lịch sử cũ đã được thay bằng summary dedup ngắn. Đó chính là bài học: persistent memory có chi phí cố định mỗi lượt, chỉ có lời khi thread dài hoặc khi giá trị của recall vượt chi phí — và chỉ có lớp compact mới kéo được prompt xuống trên chuỗi dài.

**Correction, memory growth và giới hạn heuristic.** Ca correction Huế → Đà Nẵng (stress T9) và backend → MLOps (conv-06/conv-09) đều trả lời đúng giá trị mới; các câu nhiễu (Hà Nội nơi đi họp, product manager câu đùa, "Đà Nẵng như ví dụ cũ") không lọt vào hồ sơ. Memory growth là chi phí thật: hồ sơ phình theo số preference tích luỹ (style/interests giữ nhiều giá trị) — vẫn nhỏ (≤900 bytes) nhưng tăng không ngừng nếu dùng lâu, motivates phần bonus decay/confidence. Giới hạn của mô phỏng offline: (1) recall chấm bằng so khớp chuỗi — một câu liệt kê cả fact cũ lẫn fact mới vẫn có thể "đẹp điểm" nhưng sai ý nghĩa, nên test correction của autograder (và ca phân tích của tôi) kiểm tra cả giá trị cũ **không được** xuất hiện; (2) token ước lượng len/4 không phải hoá đơn API thật; (3) heuristic extraction là pattern tiếng Việt cụ thể, người dùng diễn đạt khác hoàn toàn (không có "tên là", "sống ở") sẽ không được trích; (4) quality là heuristic tự định nghĩa, không thay được đánh giá con người.

**Bốn test cá nhân** (`lab/tests/student/test_agents.py`, log `lab/results/pytest-student.txt`):

1. `test_user_markdown_read_write_edit` — CRUD + isolation thật: ghi 2 user, đọc lại từ đĩa đúng từng file, edit một lần xuất hiện, edit user chưa có file trả False, `file_size` khớp byte UTF-8, instance mới đọc được file cũ.
2. `test_compact_trigger` — ngưỡng hạ còn 40: sau 9 lượt có compaction ≥ 1, giữ đúng 2 message gần nhất, fact cũ "Ngọc An" sống sót trong summary, thread khác độc lập hoàn toàn.
3. `test_cross_session_recall` — Advanced ghi `User.md` thật ra đĩa, instance mới + thread mới vẫn nhớ tên/nơi ở; Baseline cùng input: nhớ trong thread đang dùng, quên ở thread mới, không tạo file.
4. `test_compact_reduces_prompt_load_on_long_thread` — 30 lượt dài: Advanced compact > 0 và prompt nhỏ hơn Baseline, counter đúng công thức, thread chưa có trả 0.

**Một lỗi tôi tìm được và cách sửa.** Ban đầu benchmark Standard recall của Advanced chỉ đạt 0.93: các câu "Mình thích Python, AI ứng dụng..." không bao giờ được trích thành interests. Chẩn đoán bằng cách chạy lại từng câu recall cho từng conversation, thấy marker `' ai '` trong bộ nhận diện câu hỏi bị trùng với từ **"AI"** (Python, AI ứng dụng) — mọi câu chứa " AI " đều bị coi là câu hỏi nên bị bỏ khi trích fact, làm mất cả cụm quan tâm kỹ thuật. Đã sửa bằng cách bỏ marker trần `' ai '` và `'đâu'`/`'nào'` trần (giữ "là ai", "ở đâu", "như thế nào" — các câu hỏi có "ai"/"đâu" trong dataset đều kết thúc bằng `?`), chạy lại toàn bộ: recall Standard tăng 0.93 → **1.00**, autograder vẫn 27/27 pass. Bằng chứng: bảng benchmark ở trên so với bản đầu (Advanced Standard recall 0.93, quality 4.65).

## Bonus và tự đánh giá

**Bonus: không thực hiện** (B1 confidence threshold, B2 memory decay, B3 live mode). Lý do: ưu tiên hoàn thiện 100 điểm bắt buộc và phần bắt buộc chạy offline; các biến `confidence_threshold` trong `LabConfig` và đường `_maybe_build_langchain_agent` vẫn giữ nguyên scaffold cho phần mở rộng sau.

Tự đánh giá theo [RUBRIC](../../docs/RUBRIC.md) (thang 100 + bonus riêng):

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
| C9 test cá nhân | 5/5 | 4 test, assertion kiểm tra kết quả quan sát được |
| C10 báo cáo + bằng chứng | 10/10 | đúng tên, 2 bảng từ log thật, trade-off, growth, giới hạn, khai báo AI |
| **Tổng tự đánh giá** | **100/100** | bonus 0/10 |

Tự đánh giá này là ước lượng của tôi; điểm chính thức do TA chấm theo code, log và khả năng giải thích của tôi khi vấn đáp.

## AI, tài liệu tham khảo và khó khăn

**Khai báo sử dụng AI:** Tôi dùng ZCode (agent chạy model GLM) như công cụ hỗ trợ trong quá trình làm lab: dựng khung thực thi 4 module theo interface scaffold và hợp đồng trong `docs/contracts.md`, gỡ lỗi môi trường, và đặc biệt là trường hợp chẩn đoán bug marker `' ai '` trùng từ "AI" nêu ở phần phân tích. Tôi đã tự kiểm chứng bằng cách: đọc lại từng module trước khi chạy, chạy toàn bộ autograder/test cá nhân/benchmark trên máy mình (log kèm trong `lab/results/`), đối chiếu kết quả benchmark với file hồ sơ runtime từng user, và viết lại phần giải thích thiết kế trong báo cáo này bằng hiểu biết của mình. Tôi cam kết hiểu và giải thích được toàn bộ code nộp khi TA vấn đáp; nếu có đoạn nào chưa giải thích được, tôi sẽ nhận trách nhiệm về phần tương ứng.

**Tài liệu tham khảo:** các tài liệu của đề trong `docs/` (contracts, student_guide, checkpoints, rubric), helper cho sẵn `vi_text.py`/`config.py`/`model_provider.py`, và các ví dụ tham khảo (không dùng để nộp) trong `docs/references/examples/` về LangGraph memory, mem0, Gemini.

**Khó khăn chính:** (1) cân nhau giữa "recall đạt chuỗi kỳ vọng" và "không bịa fact" — giải quyết bằng trả lời chỉ từ field có thật trong hồ sơ; (2) phân biệt preference tích luỹ với fact cần đính chính — style/interests tích luỹ, nơi ở/nghề thay thế; (3) lỗi `' ai '` nói trên — cũng là bài học về heuristic tiếng Việt: một marker "hiển nhiên" có thể trùng từ vựng kỹ thuật của chính domain bài toán.
