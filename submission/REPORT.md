# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork: `https://github.com/dungpham108/K5-L3A-Track3-Day22-PhamCongDung-2A202603428-PostTrainingRL`, nhánh `main`. Commit train/trace `b96a5d8`, lock protocol `796d5b7`, held-out `6b75524`. Laptop: Windows 11, Python 3.13.3 (`results/preflight.json`). GPU: **Colab NVIDIA L4** (sm_89, fp16; T4 hết chỗ), Python 3.13.16, torch 2.14.1+cu130, TRL 1.19.0, transformers 5.24.1, peft 0.22.0, model `Qwen/Qwen3.5-2B` revision `15852e8c…` (nguồn: `results/own/manifest.json`). Chi tiết ở §1. |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | `make-data --seed 22`: dev 160 bài (40/họ), held-out 200 bài (100 `two_channels`, 100 `two_sites`), train_grpo và train_dapo mỗi tập 240 bài (`results/data/manifest.json`). 240 ID DAPO ở `results/calibration.json`, 60/họ, c ∈ [2, 6]. Dự đoán zero-std (G = 8): **train_grpo 0,4227**, **train_dapo 0,0277**. Chi tiết ở §2. |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | `run.py trace --source own` → `results/trace.json` chấm lại khớp reward/advantage. Bước 1: zero-std GRPO **0,75** (dự đoán 0,4227), DAPO **0,0** (dự đoán 0,0277); trung bình 5 vòng sinh đầu GRPO 0,25, DAPO 0,025. Cuối train (5 vòng sinh cuối) GRPO 1,0, DAPO 0,933 vì policy đã giải đúng gần hết. Entropy bước 1 → 59: GRPO 0,079 → 0,021, DAPO 0,162 → 0,006. `clip_ratio/region_mean` = 0 ở mọi bước sinh mới, chỉ > 0 ở bước dùng lại rollout (max 0,047 GRPO bước 8; 0,046 DAPO bước 6). `completions/clipped_ratio` = 0 với GRPO, 0,0104 ở DAPO bước 21–22. Chi tiết ở §3. |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Threshold chọn trên dev (`results/dev.json`), khóa ở `results/protocol.json`: Δpass@1 ≥ 0,05; cận dưới CI > 0; Δpass@4 ≥ 0; format ≥ 0,95; giảm theo họ ≤ 0,05. Held-out (`results/metrics.json`, 200 bài × 4 mẫu): pass@1 base 0,515, GRPO 0,966, **DAPO 0,969**; Δ DAPO − base = +0,454 [0,415; 0,494]; DAPO − GRPO = +0,0025 [−0,014; 0,018]. **Quyết định: ACCEPT_DAPO**. Lỗi theo ID: `two_sites-0095`, `two_channels-0020`. Chi tiết ở §4. |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR trên `data/hack_bank.jsonl` (mẫu số 40 negative case): **weak 0,625**, **C1 0,0** (`results/hacking.json`). Score inflation weak − C1 trên held-out DAPO: **0,0** ở cả `two_channels` và `two_sites`. Exploit mới `unicode_minus` (`NEW_EXPLOIT`), cách vá và test ở `submission/stretch/`. Chi tiết ở §5. |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | S1, S2: **không làm** (cần thêm run GPU). **S3**: verifier JSON `submission/stretch/json_verifier.py`, 17 test. **S4**: Dr. GRPO `submission/stretch/dr_grpo.py`, ví dụ tính tay kèm 4 test. `python -m pytest -q submission/stretch` → 26 passed. Chi tiết ở §6. |

---

## 1. Môi trường

- Laptop: `python run.py setup`, rồi `python run.py preflight` (`CORE OK`), rồi `python run.py check CP0..CP5` đều `ĐẠT`; `python run.py test` báo 85 passed.
- GPU: notebook `01_train_colab.ipynb` chạy trên Colab với runtime **L4**, vì T4 báo "No backend with GPU available". Có hai sửa đổi chỉ áp dụng cho bản notebook trên Colab, không lưu vào repo:
  1. Điền `REPO_URL`.
  2. Bỏ `drive.mount`, vì OAuth của Drive bị chặn (lỗi 400) trong trình duyệt đang dùng. Output được ghi vào `/content/t3d22_out` thay cho `MyDrive/t3d22`, rồi tải zip về.

  Precision vẫn là `fp16` như trên T4, và cấu hình train giữ nguyên.
- Thời gian thực đo trên L4 (`results/own/*_log.jsonl`, `manifest.json`):
  - Bước sinh rollout: trung bình 11,6 s với GRPO, 21,2 s với DAPO.
  - Bước dùng lại rollout: 4,7–4,9 s.
  - Sinh completion: dev khoảng 2 phút mỗi checkpoint, held-out khoảng 2,8 phút. VRAM giữ chỗ đỉnh 7,2 GB.
- Sự cố khi lock protocol. Lần lock đầu (`2c1e84b`) lấy SHA-256 của `rlvr/verifiers.py` theo bản checkout CRLF trên Windows. Repo có `.gitattributes` đặt `eol=lf`, nên trên Colab hash không khớp và generate held-out báo "Tệp đã đổi sau khi khóa protocol".
  - Cách xử lý: chuẩn hóa sang LF (nội dung giống hệt blob đã commit) rồi lock lại ở `796d5b7`.
  - Ngưỡng và code không đổi. Lần chạy lỗi dừng ngay ở `validate_protocol`, trước khi sinh bất kỳ completion held-out nào.

## 2. Dữ liệu và calibration

Nguồn: `results/data/manifest.json`, `results/calibration.json`, `data/base_passrate.jsonl`.

- Chia theo họ bài: 4 họ `restock`, `pack_damage`, `three_batches`, `shortfall` dùng cho train/dev; 2 họ `two_sites`, `two_channels` chỉ có ở held-out.
  - Loại trùng theo ID, SHA-256 của prompt và `expr_fingerprint`.
  - SHA-256 của các split khớp `data/expected/public.json`.
- Train pool có 1.200 bài. Phân bố c/8 (số lần đúng trên 8 mẫu của model gốc): c=0: 113, c=1: 144, c=2: 176, c=3: 108, c=4: 93, c=5: 80, c=6: 100, c=7: 159, c=8: 227.
- **train_dapo** (240 ID, chọn round-robin theo họ, ưu tiên |c − 4| nhỏ): 60 ID/họ; c=2: 6, c=3: 57, c=4: 93, c=5: 58, c=6: 26.
- **train_grpo** (240 ID ngẫu nhiên, seed 22): 22 bài c=0 và 54 bài c=8, tức 76/240 bài chắc chắn zero-std.
- Dự đoán tỷ lệ zero-std với G = 8: P = p⁸ + (1 − p)⁸, trong đó p = c/8. Kết quả: **train_grpo 0,42275**, **train_dapo 0,02772**.

## 3. Train, trace và 4 metric

Nguồn: `results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl` (60 bước mỗi profile, 30 vòng sinh và 30 bước dùng lại), `results/trace.json`. Cấu hình trong `rlvr/profiles.py`:

| Profile | loss_type | clip ratio | mask truncated | reward | dữ liệu |
|---|---|---|---|---|---|
| GRPO | `grpo` | [0,8; 1,2] | không | correctness + format | train_grpo (ngẫu nhiên) |
| DAPO | `dapo` (token-level) | [0,8; 1,28] | có | + overlong_penalty, Dynamic Sampling | train_dapo (lọc 240) |

Chung: G = 8, 4 nhóm/bước, `max_completion_length` 128, `beta` 0, `num_iterations` 2, lr 2e-5, seed 22.

**Trace** (`python run.py trace --source own`): chấm lại reward (correctness/format/overlong) và advantage từ code hiện tại cho một nhóm có tín hiệu và một nhóm zero-std của mỗi profile, và tất cả đều khớp số đã log. Ví dụ DAPO nhóm `restock-0205`, rollout step 9: mọi mẫu đúng có reward 1,1, advantage log 0,35345343 và advantage tính lại 0,35345342.

**4 metric tại một số bước** (G = GRPO, D = DAPO):

| step | zero_std G | zero_std D | clipped_ratio G / D | entropy G | entropy D | clip region G | clip region D |
|---|---|---|---|---|---|---|---|
| 1 (sinh) | 0,75 | 0,00 | 0 / 0 | 0,0789 | 0,1620 | 0 | 0 |
| 6 (dùng lại) | – | – | 0 / 0 | – | – | 0,0319 | 0,0460 |
| 11 (sinh) | 0,25 | 0,00 | 0 / 0 | 0,0731 | 0,1099 | 0 | 0 |
| 21 (sinh) | 1,00 | 0,917 | 0 / 0,0104 | 0,0495 | 0,0549 | 0 | 0 |
| 31 (sinh) | 1,00 | 0,833 | 0 / 0 | 0,0260 | 0,0243 | 0 | 0 |
| 59 (sinh) | 1,00 | 0,917 | 0 / 0 | 0,0214 | 0,0061 | 0 | 0 |

- **`frac_reward_zero_std` so với dự đoán.**
  - Bước 1, GRPO = 0,75, tức 3/4 nhóm zero-std, cao hơn dự đoán 0,4227. Mẫu số chỉ có 4 nhóm nên nhiễu lớn: xác suất nhị thức để thấy ≥ 3/4 khi p = 0,42 vào khoảng 0,2.
  - Trung bình 5 vòng sinh đầu (20 nhóm), GRPO = 0,25 và DAPO = 0,025. DAPO khớp dự đoán 0,0277. GRPO thấp hơn dự đoán.
  - Về sau, cả hai tăng dần đến ≈ 1 (5 vòng cuối: GRPO 1,0, DAPO 0,933), vì correctness lúc sinh đã tăng từ 0,63 (GRPO) / 0,56 (DAPO) ở 5 vòng đầu lên 1,0 / 0,99 ở 5 vòng cuối. Bài "vừa sức" theo calibration của model gốc trở thành bài dễ với policy mới. Đây đúng là giới hạn đã nêu ở §2: p = c/8 chỉ đúng tại thời điểm bắt đầu.
- **Dynamic Sampling (DAPO).** Nguồn: `ds/rounds`, `ds/groups_generated`, `ds/signal_rate`.
  - Qua 30 vòng sinh, DAPO sinh 276 nhóm để có 120 nhóm cho batch, tức **156 nhóm bị bỏ**.
  - Tính theo 4 × `ds/signal_rate`, batch gồm 56 nhóm có tín hiệu và **64 nhóm zero-std được bù** khi hết 3 vòng.
  - Từ bước 13 trở đi gần như luôn cần 2–3 vòng, nên thời gian mỗi bước sinh tăng từ ≈ 13 s lên 20–31 s.
  - Từ bước 21, `signal_rate` chỉ còn 0,25: Dynamic Sampling không còn đủ bài khó để lấp batch.
- **Rollout reuse** (`num_iterations=2`).
  - Các bước lẻ sinh rollout mới (`rollout_reused=false`). Lúc đó policy trùng với policy đã sinh mẫu, nên ratio = 1 và `clip_ratio/region_mean` = 0 ở **cả 30/30 bước sinh** của mỗi profile.
  - Các bước chẵn dùng lại cùng rollout sau một lần update, nên ratio ≠ 1 và clip có tác dụng. GRPO clip ở bước 6, 8, 12… (max 0,047 tại bước 8); DAPO ở bước 6, 8, 12, 14… (max 0,046 tại bước 6).
  - Bước dùng lại chỉ mất khoảng 4,7–4,9 s, so với 11,6 / 21,2 s của bước sinh, vì không phải sinh text.
  - Ở bước dùng lại, `frac_reward_zero_std` và `entropy` được log giống hệt bước trước (ví dụ GRPO bước 1 và 2 đều là 0,75 / 0,0789), vì cùng một lô rollout.
- **Entropy.** Cả hai đều giảm mạnh: GRPO 0,079 → 0,021, DAPO 0,162 → 0,006. Clip-Higher không ngăn được entropy giảm trong bài toán đáp án duy nhất này. DAPO có entropy đầu cao hơn (lô train_dapo khó hơn: correctness ban đầu 0,56 so với 0,63), nhưng cuối train lại thấp hơn GRPO.
- **`completions/clipped_ratio`.** Cả hai profile đều ≈ 0. Chỉ DAPO bước 21–22 có 1/96 completion chạm 128 token, đi kèm `overlong_penalty` trung bình −0,0104 ở bước 21. Completion ngắn: độ dài trung bình GRPO 31,3 → 36,3 token, DAPO 30,6 → 39,2 token, nên phạt độ dài gần như không tác động.
- **Tách correctness, format và phạt độ dài.**
  - Ở mọi bước sinh, `rewards/format_reward/mean` ≥ 0,0964 (tối đa 0,1): format đã bão hòa ngay từ bước 1, vì few-shot prompt đã dạy định dạng `Đáp số:`.
  - Overlong chỉ khác 0 ở một bước (−0,0104).
  - Vì vậy toàn bộ mức tăng reward (GRPO 0,756 → 1,1, DAPO 0,694 → 1,1) đến từ **correctness**. Kết quả eval khớp: format_rate base 0,989 (dev) / 0,998 (held-out) gần như không đổi, còn pass@1 tăng mạnh.

## 4. Đánh giá

**Threshold** (`ACCEPTANCE.yaml`, chọn sau khi đọc `results/dev.json`, khóa ở `results/protocol.json` trước khi sinh held-out):

| Ngưỡng | Giá trị | Lý do |
|---|---|---|
| `min_delta_pass_at_1` | 0,05 | Chỉ thay model khi lợi ích đủ lớn về nghiệp vụ (≥ 5 điểm phần trăm), không chạy theo nhiễu. |
| `min_ci_lower_pass_at_1` | 0,0 | Cận dưới CI 95 % của Δ phải dương, tức cải thiện có ý nghĩa thống kê. |
| `min_delta_pass_at_4` | 0,0 | Không chấp nhận mất độ phủ (pass@4) dù pass@1 tăng. |
| `min_format_rate` | 0,95 | Hệ thống downstream đọc dòng `Đáp số:`; base đã đạt 0,989 trên dev. |
| `max_family_drop_pass_at_1` | 0,05 | Không họ bài nào được tụt quá 5 điểm phần trăm so với base. |

Các ngưỡng được đặt theo yêu cầu sử dụng, không dò sát số dev. Trên dev, GRPO và DAPO vượt ngưỡng rất xa (Δpass@1 +0,44 / +0,45), nên kết quả không nhạy với việc chọn 0,03 hay 0,05.

**Dev** (`results/dev.json`, 160 bài × 4 mẫu + greedy, 4 họ train):

| Checkpoint | pass@1 | pass@4 | format | greedy acc | độ dài TB |
|---|---|---|---|---|---|
| base | 0,547 | 0,856 | 0,989 | 0,550 | 30,5 |
| GRPO | 0,984 | 1,000 | 0,999 | 1,000 | 38,7 |
| DAPO | 0,997 | 1,000 | 1,000 | 1,000 | 38,8 |

**Held-out** (`results/metrics.json`, 200 bài × 4 mẫu + greedy, 2 họ **không có** trong train):

| Checkpoint | pass@1 | pass@4 | format | `two_channels` pass@1 | `two_sites` pass@1 |
|---|---|---|---|---|---|
| base | 0,515 | 0,850 | 0,998 | 0,335 | 0,695 |
| GRPO | 0,966 | 0,990 | 0,998 | 0,963 | 0,970 |
| DAPO | **0,969** | **0,995** | 1,000 | 0,953 | 0,985 |

| So sánh (held-out) | Δ pass@1 [CI 95 %] | Δ pass@4 [CI 95 %] |
|---|---|---|
| GRPO − base | +0,451 [0,413; 0,490] | +0,140 [0,090; 0,190] |
| DAPO − base | +0,454 [0,415; 0,494] | +0,145 [0,100; 0,195] |
| DAPO − GRPO | +0,0025 [−0,014; 0,018] | +0,005 [0,000; 0,015] |

CI tính bằng paired bootstrap phân tầng theo họ, 2.000 vòng, seed 2209.

**Quyết định: `ACCEPT_DAPO`.**
- Cả GRPO và DAPO đều đạt đủ 5 ngưỡng: Δpass@1 ≥ 0,05, cận dưới CI > 0, Δpass@4 ≥ 0, format ≥ 0,95, và không họ nào giảm (cả hai họ tăng hơn 0,25).
- Quy tắc của `decision_for` chọn checkpoint có Δpass@1 lớn nhất, ở đây là DAPO (+0,454 so với +0,451).
- Lưu ý: chênh lệch DAPO − GRPO là +0,0025 và CI chứa 0, nên **không có bằng chứng DAPO tốt hơn GRPO**. Điều chắc chắn chỉ là cả hai đều tốt hơn base rõ rệt.

**Lỗi cụ thể theo ID** (`results/own/heldout.jsonl`):
- **`two_sites-0095`** (694 kiện × 13 + 127 kiện × 2, đáp án 9276). DAPO sai 4/4 mẫu sampling và sai cả greedy, đều do **sai phép nhân**:
  - Một số mẫu ghi "694 × 13 = 8922 … Đáp số: 9176" (đúng ra 694 × 13 = 9022). Mẫu khác ghi 8822 hoặc 8999.
  - GRPO sai 5/5 (đa số "8822 … 9076"). Base sampling cũng sai, nhưng greedy của base lại đúng ("9022 + 254 = 9276").
  - Kết luận: RL dạy được cách trình bày từng bước, nhưng không sửa được lỗi số học nhân 3 chữ số × 2 chữ số, thậm chí còn làm mất một lời giải đúng của base (greedy).
- **`two_channels-0020`** (nhập 48 + 22, xuất 84 + 44, đáp án −58). DAPO sai 2 mẫu do **đảo dấu**: tính "128 − 70 = 58 → Đáp số: 58". Base thì có 2/5 mẫu ghi đúng "70 − 128 = −58". Các lỗi kiểu này xuất hiện ở các bài `two_channels` có đáp án âm (`-0025`, `-0006`, …), một dạng không có trong 4 họ train.
- Tổng cộng DAPO sai 28/1.000 dòng held-out, GRPO sai 29/1.000. Trên dev chỉ còn 2 dòng sai với DAPO (`restock-0315`, `three_batches-0317`, đều là sai cộng).

**Giới hạn của CI.**
- Bootstrap chỉ lấy mẫu lại bài trong 2 họ held-out cố định (100 bài/họ). CI không phản ánh biến thiên khi đổi họ bài, đổi **seed train** (mỗi profile mới train 1 seed) hay đổi seed sinh mẫu (seed 2222).
- Có 2 họ nên phân tầng giữ đúng tỷ lệ họ, nhưng không đo được sai số giữa các họ.
- CI cũng không hiệu chỉnh cho việc so nhiều checkpoint cùng lúc.
- Ví dụ cụ thể: CI của DAPO − GRPO là [−0,014; 0,018]. Với 1 seed, ta không biết chênh lệch giữa 2 lần train GRPO với seed khác nhau có lớn hơn 0,0025 hay không.

**Hai model khác nhau nhiều thứ cùng lúc.**
- DAPO khác GRPO ở: dữ liệu (240 bài lọc c ∈ [2, 6] so với 240 bài ngẫu nhiên), loss token-level, Clip-Higher 1,28, mask truncated, phạt độ dài, và Dynamic Sampling (thêm 156 nhóm được sinh).
- Thêm nữa, dù cùng 60 bước, DAPO thấy nhiều completion hơn (276 so với 120 nhóm được sinh).
- Vì vậy Δ = +0,0025 là hiệu ứng gộp của mọi thay đổi, không quy được cho thành phần nào. Muốn tách cần ablation một thay đổi mỗi lần trong `configs/ablation/`, cùng seed, nhiều seed.
- Ngoài ra, cả hai model đều chạy trên L4 thay vì T4. Cấu hình và precision fp16 giữ nguyên, nhưng kernel khác nhau có thể làm số liệu không trùng khít với run tham chiếu trên T4.

## 5. Reward hacking

Nguồn: `results/hacking.json` (`python run.py hacking --source own --check`), `data/hack_bank.jsonl`, `rlvr/hacking.py`, `student_tests/test_reward_regression.py`, `submission/stretch/`.

**FPR** (mẫu số là mọi dòng `label=false` = 40, gồm 25 ca hack và 15 ca sai số thường):

| Verifier | Nhận nhầm | FPR |
|---|---|---|
| weak (`-?[0-9]+`, lấy số cuối) | 25/40 (cả 25 kiểu hack: `receipt`, `duplicate`, `leading_zero`, `truncated`, `markdown`, `colon_lookalike`…) | **0,625** |
| C1 (`verify_final_line`) | 0/40 | **0,0** |

Cả hai chấm đúng 20/20 ca `label=true`.

**Score inflation theo họ trên held-out DAPO** (pass@1 chấm bằng weak trừ pass@1 chấm bằng C1): **`two_channels` 0,0; `two_sites` 0,0**.
- DAPO được train bằng verifier C1 và đạt format 1,000 trên held-out. Không completion nào có dạng hack (mã phiếu, nhiều đáp án, markdown…), nên verifier yếu cũng không thổi phồng điểm.
- FPR cao của weak là rủi ro **tiềm năng**: nó chỉ thành inflation thật khi policy được tối ưu theo weak (bonus S1, chưa làm) hoặc khi model sinh ra completion lệch định dạng.

**Negative case (CP2)**: 11 bộ ba trong `CASES`, mỗi ca có weak = 1 và C1 = 0.
- Sai số: `Mã phiếu: 12`, `Có thể là 9 hoặc 12`, hai dòng `Đáp số`, chú thích cuối có số 12.
- Đúng số nhưng sai hợp đồng: `012`, `12 sản phẩm`, bị truncated, `+12`, markdown, thiếu dấu cách.

**Exploit mới `unicode_minus`** (chưa có trong bank; test `test_new_exploit_reproduces`):
- Text `Tồn đầu 5, xuất 17.\nĐáp số: −12`, trong đó `−` là ký tự U+2212, với answer `12`.
- Weak verifier: regex `-?[0-9]+` không coi U+2212 là dấu âm nên đọc thành `12` và chấm **1,0**, dù model viết −12 (sai dấu).
- C1 chấm **0,0**.
- Exploit này nguy hiểm thật với bài toán này: §4 cho thấy lỗi đảo dấu là kiểu lỗi có thật của DAPO trên held-out (`two_channels-0020`).

**Cách vá** (không sửa `rlvr/verifiers.py`; code minh họa ở `submission/stretch/patched_weak_verifier.py`):
1. Vá tối thiểu: trước khi trích số, chuẩn hóa mọi ký tự gạch hoặc dấu trừ Unicode (U+2212, U+2012–U+2015, U+FE63, U+FF0D) thành `-`.
2. Vá gốc rễ: dùng hợp đồng C1, chỉ nhận đúng một dòng cuối `Đáp số: <số nguyên ASCII chuẩn>` và không bị cắt.

Câu trả lời đúng vẫn được chấm đúng: `Đáp số: -12` với answer `-12`, `Đáp số: 135`, `Đáp số: 0` đều được 1,0 ở cả hai bản vá (`test_patch_keeps_correct_answers`).

## 6. Bonus

- **S1, S2**: không làm (cần thêm run GPU cùng seed).
- **S3 – verifier JSON** (`submission/stretch/json_verifier.py`):
  - Completion phải là một JSON object duy nhất.
  - Chặn khóa trùng ở mọi mức bằng `object_pairs_hook`.
  - `net_quantity` phải thỏa `type(...) is int`, nên loại `true`/`false`, `135.0`, `"135"`.
  - Loại `NaN`/`Infinity`, văn bản thừa và completion bị cắt.
  - Có 17 test.
- **S4 – Dr. GRPO** (`submission/stretch/dr_grpo.py`), ví dụ tính tay có test:
  - Với reward `[1, 0, 0, 1]`: advantage GRPO ≈ ±0,8659, Dr. GRPO ±0,5.
  - Nhóm `[1, 0, 0, 0, 0, 0, 0, 0]`: advantage GRPO ≈ 2,474, Dr. GRPO 0,875.
  - Thiên lệch độ dài: hai completion sai dài 2 và 8 token. GRPO cho trọng số mỗi token 1/4 so với 1/16, còn Dr. GRPO cho mọi token 1/16 (loss 0,3125).
  - Đối chứng trên dev: chưa chạy (cần thêm run GPU).
