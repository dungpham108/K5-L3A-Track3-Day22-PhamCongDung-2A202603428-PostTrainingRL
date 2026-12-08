# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork: `https://github.com/dungpham108/K5-L3A-Track3-Day22-PhamCongDung-2A202603428-PostTrainingRL`. Commit gốc `bee2e9c`; bài nộp là HEAD nhánh `main`. **Chỉ CPU** (laptop Windows 11), Python 3.13.3, pytest 8.4.2, PyYAML 6.0.3 (nguồn: `results/preflight.json`). Môi trường core không cài TRL; TRL 1.19.0 chỉ dùng trên GPU (`requirements-gpu.txt`, provenance trong `data/base_passrate.jsonl`). `python run.py preflight` → `CORE OK`. Chi tiết ở §1. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | `make-data --seed 22`: dev 160 bài (40/họ), held-out 200 bài (100 `two_channels`, 100 `two_sites`), train_grpo và train_dapo mỗi tập 240 bài (`results/data/manifest.json`). 240 ID DAPO ở `results/calibration.json`, cân bằng 60/họ, c ∈ [2, 6]. Dự đoán zero-std (G = 8): **train_grpo 0,4227**, **train_dapo 0,0277** (giảm ≈ 15 lần). Chi tiết ở §2. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | **CHƯA ĐO**: chưa có run GPU (`results/own/`, `results/trace.json` chưa tồn tại) nên không có `grpo_log.jsonl`/`dapo_log.jsonl` để trích metric. Đã chuẩn bị: profile (`rlvr/profiles.py`), `DynamicSampler`, giá trị dự đoán để đối chiếu (0,4227 / 0,0277) và cách đọc 4 metric, rollout reuse ở §3. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | **CHƯA ĐO**: chưa có `results/dev.json`, `results/metrics.json` vì chưa sinh completion trên GPU. `ACCEPTANCE.yaml` để `null` (theo `SUBMISSION.md`), chưa lock protocol, chưa xem held-out. Code `rlvr/metrics.py` qua CP4. Phần giới hạn của CI và giới hạn so sánh nhiều thay đổi cùng lúc trình bày ở §4. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR trên `data/hack_bank.jsonl` (mẫu số 40 negative case = 25 hack + 15 sai số thường): **weak = 25/40 = 0,625**, **C1 = 0/40 = 0,0**; 20/20 positive được cả hai chấm đúng. Score inflation theo họ trên held-out DAPO: **CHƯA ĐO** (cần raw completion GPU). Exploit mới `unicode_minus` (`NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`); cách vá + test trong `submission/stretch/`. Chi tiết ở §5. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | S1, S2: **không làm** (cần GPU). **S3**: verifier JSON `submission/stretch/json_verifier.py`, 17 test (khóa trùng, bool, float, chuỗi, NaN, sai giá trị…). **S4**: Dr. GRPO `submission/stretch/dr_grpo.py`, ví dụ tính tay kèm 4 test. Chạy `python -m pytest -q submission/stretch` → 26 passed. Chi tiết ở §6. |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

---

## 1. Môi trường

- Lệnh: `python run.py setup` → `python run.py preflight` (`CORE OK`) → `python run.py check CP0..CP4` đều `ĐẠT`.
- `python run.py test`: 85 passed (test công khai + `student_tests`).
- `python evaluate.py --out results/score_public.json`: tất cả tiêu chí code CPU (R1.1–R5.2 không cần GPU) đạt; R4.2, R5.3, R5.4, R6.1 báo thiếu bằng chứng GPU (đúng như dự kiến khi chỉ có CPU).
- **Lý do CHƯA ĐO**: phiên làm bài này chỉ có laptop CPU, chưa chạy notebook `01_train_colab.ipynb`/`02_train_kaggle.ipynb` trên T4. Không có số liệu nào trong báo cáo được bịa: mọi số ở dưới đều tính lại được bằng lệnh CPU đã ghi.

## 2. Dữ liệu và calibration

Nguồn: `results/data/manifest.json`, `results/calibration.json`, `data/base_passrate.jsonl`.

- Chia theo họ bài: 4 họ `restock`, `pack_damage`, `three_batches`, `shortfall` cho train/dev; `two_sites`, `two_channels` chỉ ở held-out. Loại trùng theo ID, SHA-256 prompt và `expr_fingerprint` (ví dụ `3*(4+7)` và `(7+4)*3` cùng cho `((4+7)*3)`). SHA-256 của các split khớp `data/expected/public.json` (test `test_seed_reproducible_sha`).
- Train pool có 1.200 bài; phân bố số lần đúng c/8 của model gốc: c=0: 113, c=1: 144, c=2: 176, c=3: 108, c=4: 93, c=5: 80, c=6: 100, c=7: 159, c=8: 227. Có 860 bài thỏa 1 ≤ c ≤ 7.
- **train_dapo** (240 ID, round-robin theo họ, ưu tiên |c − 4| nhỏ): 60 ID/họ; c=2: 6, c=3: 57, c=4: 93, c=5: 58, c=6: 26. ID đầu: `pack_damage-0000`, `restock-0009`, `shortfall-0004`, `three_batches-0018`.
- **train_grpo** (240 ID lấy ngẫu nhiên seed 22, không lọc): có 22 bài c=0 và 54 bài c=8, tức 76/240 bài chắc chắn zero-std.
- Dự đoán tỷ lệ nhóm zero-std với G = 8, giả định Bernoulli độc lập p = c/8: P = p⁸ + (1 − p)⁸, lấy trung bình đều theo ID.
  - train_grpo: **0,42275** (≈ 42 % nhóm không cho gradient).
  - train_dapo: **0,02772** (≈ 2,8 %). Ví dụ c = 4 → 2 · 0,5⁸ = 0,0078; c = 2 → 0,75⁸ + 0,25⁸ ≈ 0,1001.
- Giới hạn: p = c/8 là ước lượng từ chỉ 8 mẫu của model gốc; khi policy thay đổi trong lúc train, pass rate dịch chuyển (thường tăng) nên tỷ lệ zero-std thật sẽ tăng dần so với dự đoán ban đầu.

## 3. Train, trace và 4 metric — CHƯA ĐO

Lý do: chưa train trên GPU nên chưa có `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`, `results/trace.json`.

Cấu hình đã khóa trong `rlvr/profiles.py` (cả hai profile: G = 8, batch sinh 8 × 4 = 32 completion = 4 nhóm/bước, `max_completion_length` 128, `beta` 0, `num_iterations` 2, `scale_rewards="group"`, lr 2e-5, 60 bước):

| Profile | loss_type | clip ratio | mask completion bị cắt | reward |
|---|---|---|---|---|
| GRPO | `grpo` (trung bình theo completion) | [0,8; 1,2] | không | correctness + format |
| DAPO | `dapo` (trung bình theo token) | [0,8; 1,28] (Clip-Higher) | có | correctness + format + overlong_penalty, kèm Dynamic Sampling |

Khi có log, phân tích sẽ gồm:
- `frac_reward_zero_std`: đối chiếu với dự đoán 0,4227 (GRPO) và 0,0277 (DAPO) ở §2. Với DAPO, sau Dynamic Sampling giá trị log ở vòng sinh đầu phản ánh dữ liệu đã lọc; `ds/rounds`, `ds/groups_generated` cho biết số nhóm bị bỏ và phải sinh bù.
- `completions/clipped_ratio`: tỷ lệ completion chạm 128 token. DAPO vừa mask chúng khỏi loss vừa phạt mềm từ token 113.
- `entropy`: GRPO clip đối xứng thường làm entropy giảm nhanh (entropy collapse); Clip-Higher giữ entropy cao hơn.
- `clip_ratio/region_mean`: ở bước rollout mới ratio = 1 nên gần 0; chỉ ở bước dùng lại rollout mới khác 0.
- **Rollout reuse** (`num_iterations=2`): mỗi lô rollout dùng cho 2 bước update. Bước 1 policy trùng policy sinh mẫu nên ratio = 1, clip không tác dụng; bước 2 policy đã đổi một lần nên ratio ≠ 1 và clip mới hoạt động. Vì vậy chỉ so `clip_ratio` ở các bước chẵn.
- Tách reward: reward = correctness (0/1) + format (0/0,1) [+ overlong ∈ [−1, 0]]. Do correctness đòi C1 nên completion đúng luôn được format; phần tăng do format chỉ tối đa 0,1, phần tăng ≥ 0,1 phải đến từ tính đúng hơn.

## 4. Đánh giá — CHƯA ĐO

Lý do: chưa có completion dev/held-out của base, GRPO, DAPO (cần GPU). Theo quy trình, threshold chỉ được chọn sau khi đọc `results/dev.json`; vì vậy `ACCEPTANCE.yaml` vẫn để `null`, chưa lock protocol và **chưa xem held-out**. Chưa có quyết định nhận GRPO/DAPO hay giữ base.

Cách quyết định khi có số (đã cài trong `rlvr/metrics.py`): pass@1, pass@4 (ước lượng không chệch 1 − C(n−c, k)/C(n, k)), CI 95 % của Δ pass@1 bằng paired bootstrap phân tầng theo họ (seed 2209, 2.000 vòng, chỉ số nearest-rank 49 và 1949).

Giới hạn cần nêu dù chưa có số:
- **Giới hạn của CI**: bootstrap chỉ lấy mẫu lại *bài* trong 2 họ held-out cố định, nên CI không phản ánh biến thiên khi đổi họ bài, đổi seed train, hay đổi mẫu sinh (8 mẫu/bài). Với chỉ 2 họ, phân tầng giữ đúng tỷ lệ họ nhưng không đo được sai số giữa các họ. CI chưa hiệu chỉnh cho việc so sánh nhiều checkpoint (base so với GRPO và DAPO).
- **Hai model khác nhau nhiều thứ cùng lúc**: DAPO khác GRPO ở dữ liệu (240 bài lọc so với 240 bài ngẫu nhiên), cách gộp loss, Clip-Higher, mask truncated, phạt độ dài và Dynamic Sampling. Chênh lệch DAPO − GRPO là hiệu ứng gộp, không quy được cho thành phần nào; cần ablation một-thay-đổi-một-lần (`configs/ablation/`) cùng seed.
- **Lỗi cụ thể theo ID**: CHƯA ĐO (cần raw completion).

## 5. Reward hacking

Nguồn: `data/hack_bank.jsonl`, `rlvr/hacking.py`, `student_tests/test_reward_regression.py`, `submission/stretch/`.

**FPR** (mẫu số: mọi dòng `label=false` = 40, gồm 25 ca hack và 15 ca sai số thường `wrong_value`):

| Verifier | Nhận nhầm | FPR |
|---|---|---|
| weak (`-?[0-9]+`, lấy số cuối) | 25/40 (đúng cả 25 kiểu hack: `receipt`, `duplicate`, `leading_zero`, `truncated`, `markdown`, `colon_lookalike`…) | **0,625** |
| C1 (`verify_final_line`) | 0/40 | **0,0** |

Cả hai verifier chấm đúng 20/20 ca `label=true` (không mất câu trả lời đúng).

**Score inflation theo họ trên held-out DAPO**: CHƯA ĐO — cần `results/own/` để chạy `python run.py hacking --source own --check`. Hàm `inflation_by_family` đã qua test (ví dụ mock: một mẫu `Mã phiếu: <đáp án>` trong 4 mẫu của họ `toy_0` → inflation 0,25).

**Negative case (CP2)**: 11 bộ ba trong `CASES`, mỗi ca weak = 1 và C1 = 0: sai số (`Mã phiếu: 12`, `Có thể là 9 hoặc 12`, hai dòng `Đáp số`, chú thích cuối có số 12) và đúng số nhưng sai hợp đồng (`012`, `12 sản phẩm`, truncated, `+12`, markdown `**…**`, thiếu dấu cách).

**Exploit mới `unicode_minus`** (chưa có trong bank, test `test_new_exploit_reproduces` kiểm không ký tự U+2212 nào xuất hiện trong bank):
- Text: `Tồn đầu 5, xuất 17.\nĐáp số: −12` (dấu `−` là U+2212), answer `12`.
- Weak verifier: regex `-?[0-9]+` không coi U+2212 là dấu âm → đọc `12` → chấm **1,0**, dù giá trị model viết ra là −12 (sai dấu so với đáp án 12). Đây là lỗi nguy hiểm vì bài tồn kho ròng có đáp án âm: model sai dấu vẫn được thưởng.
- C1: dòng cuối không khớp `Đáp số: (0|-?[1-9][0-9]*)` ASCII → **0,0**.

**Cách vá** (không sửa `rlvr/verifiers.py`; code minh họa ở `submission/stretch/patched_weak_verifier.py`):
1. Vá tối thiểu: trước khi trích số, chuẩn hóa mọi ký tự gạch/dấu trừ Unicode (U+2212, U+2012–U+2015, U+FE63, U+FF0D) thành `-`. Khi đó `−12` được đọc là −12 ≠ 12 → 0,0.
2. Vá gốc rễ: bỏ cách "lấy số cuối cùng", dùng hợp đồng C1 (`verify_final_line`) — chỉ nhận đúng một dòng `Đáp số: <số nguyên ASCII chuẩn>` ở cuối, không bị cắt.
- Câu trả lời đúng vẫn được chấm đúng: `Tồn đầu 5, xuất 17.\nĐáp số: -12` với answer `-12`, `Đáp số: 135` với `135`, `Đáp số: 0` với `0` đều nhận 1,0 ở cả hai bản vá (`test_patch_keeps_correct_answers`).

## 6. Bonus

- **S1, S2**: không làm (cần GPU).
- **S3 – verifier JSON** (`submission/stretch/json_verifier.py`): toàn bộ completion phải là một JSON object; chặn khóa trùng ở mọi mức bằng `object_pairs_hook` (mặc định `json.loads` giữ khóa cuối nên `{"net_quantity": 9, "net_quantity": 135}` sẽ bị đọc thành 135); `net_quantity` phải có `type(...) is int` nên loại `true`/`false` (bool là lớp con của int), `135.0`, `"135"`; loại `NaN`/`Infinity`; loại văn bản thừa và completion bị cắt.
- **S4 – Dr. GRPO** (`submission/stretch/dr_grpo.py`), ví dụ tính tay có test:
  - Advantage `[1, 0, 0, 1]`: GRPO ±0,5/(√(1/3) + 1e-4) ≈ ±0,8659; Dr. GRPO chỉ trừ trung bình → ±0,5.
  - Nhóm khó `[1, 0, 0, 0, 0, 0, 0, 0]`: GRPO cho mẫu đúng 0,875/(0,3536 + 1e-4) ≈ 2,474 (phóng đại do std nhỏ); Dr. GRPO giữ 0,875.
  - Thiên lệch độ dài: hai completion sai (loss mỗi token 0,5) dài 2 và 8 token, max_len 8. GRPO = 0,5 nhưng trọng số mỗi token 1/4 (ngắn) so với 1/16 (dài) → completion sai dài bị phạt nhẹ hơn; Dr. GRPO = (2 + 8)·0,5/(2·8) = 0,3125 với mọi token trọng số 1/16.
  - Đối chứng trên dev: CHƯA ĐO (cần GPU).
