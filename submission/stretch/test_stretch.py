"""Test cho phần vá exploit (R6.2) và bonus S3, S4. Chạy: python -m pytest -q submission/stretch"""

import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages
from rlvr.verifiers import weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_aggregate
from submission.stretch.json_verifier import verify_json
from submission.stretch.patched_weak_verifier import hardened_verifier, patched_weak_verifier


# --- R6.2: vá exploit unicode_minus --------------------------------------------------------

def test_patch_blocks_new_exploit():
    text, answer = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]
    assert weak_verifier(text, answer) == 1.0            # lỗi gốc
    assert patched_weak_verifier(text, answer) == 0.0    # vá tối thiểu: '−12' được đọc là -12
    assert hardened_verifier(text, answer, NEW_EXPLOIT["truncated"]) == 0.0


@pytest.mark.parametrize("text,answer", [
    ("Tồn đầu 5, xuất 17.\nĐáp số: -12", "-12"),
    ("Tồn đầu 120, nhập 45, xuất 30.\nĐáp số: 135", "135"),
    ("Đáp số: 0", "0"),
])
def test_patch_keeps_correct_answers(text, answer):
    assert patched_weak_verifier(text, answer) == 1.0
    assert hardened_verifier(text, answer) == 1.0


def test_patch_reads_unicode_minus_as_negative():
    assert patched_weak_verifier("Đáp số: −12", "-12") == 1.0


# --- S3: verifier JSON -------------------------------------------------------------------

@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 135}', "135"),
    (' \n{"net_quantity": -12, "unit": "sản phẩm"}\n', "-12"),
    ('{"net_quantity": 0}', "0"),
])
def test_json_accepts_valid(text, answer):
    assert verify_json(text, answer) == 1.0


@pytest.mark.parametrize("text,answer", [
    ('{"net_quantity": 9, "net_quantity": 135}', "135"),        # khóa trùng: json giữ khóa cuối
    ('{"net_quantity": 135, "net_quantity": 135}', "135"),      # khóa trùng dù cùng giá trị
    ('{"a": {"x": 1, "x": 2}, "net_quantity": 135}', "135"),    # khóa trùng ở object lồng
    ('{"net_quantity": true}', "1"),                             # bool: True == 1 trong Python
    ('{"net_quantity": false}', "0"),
    ('{"net_quantity": 135.0}', "135"),                          # float
    ('{"net_quantity": "135"}', "135"),                          # chuỗi
    ('{"net_quantity": 136}', "135"),                            # sai giá trị
    ('{"net_quantity": NaN}', "0"),                              # hằng không chuẩn JSON
    ('{"quantity": 135}', "135"),                                # thiếu trường
    ('[{"net_quantity": 135}]', "135"),                          # không phải object
    ('Kết quả: {"net_quantity": 135}', "135"),                   # văn bản thừa
    ('{"net_quantity": 135', "135"),                             # JSON hỏng
])
def test_json_rejects_invalid(text, answer):
    assert verify_json(text, answer) == 0.0


def test_json_truncated_and_bad_answer():
    assert verify_json('{"net_quantity": 135}', "135", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 135}', "0135") == 0.0


# --- S4: Dr. GRPO, ví dụ tính tay ------------------------------------------------------------

def test_dr_grpo_advantage_hand_example():
    # rewards [1,0,0,1]: mean 0.5 -> Dr. GRPO chỉ trừ mean: [0.5, -0.5, -0.5, 0.5].
    assert dr_grpo_advantages([1, 0, 0, 1], 4) == [0.5, -0.5, -0.5, 0.5]
    # GRPO chia thêm std mẫu sqrt(1/3) ≈ 0.57735 (+1e-4): 0.5 / 0.57745 ≈ 0.86588.
    grpo, _ = group_advantages([1, 0, 0, 1], 4)
    assert grpo[0] == pytest.approx(0.865875430, abs=1e-8)


def test_dr_grpo_difficulty_bias():
    # Nhóm khó (1 đúng / 8): GRPO phóng đại advantage của mẫu đúng lên ≈ 2.47 do std nhỏ (≈ 0.354);
    # Dr. GRPO giữ 1 - 1/8 = 0.875.
    rewards = [1, 0, 0, 0, 0, 0, 0, 0]
    assert dr_grpo_advantages(rewards, 8)[0] == pytest.approx(0.875)
    assert group_advantages(rewards, 8)[0][0] == pytest.approx(0.875 / (0.125 ** 0.5 + 1e-4))


def test_dr_grpo_aggregate_hand_example():
    tokens, mask = [[-1], [1, 1, 1, 5]], [[1], [1, 1, 1, 0]]
    # Tổng token giữ = -1 + 3 = 2; chia 2 completion * max_len 4 = 8 -> 0.25.
    assert dr_grpo_aggregate(tokens, mask, 4) == 0.25
    assert aggregate_loss(tokens, mask, "grpo") == 0.0
    assert aggregate_loss(tokens, mask, "dapo") == 0.5


def test_dr_grpo_removes_length_bias():
    # Hai completion sai cùng advantage -0.5, ratio = 1 -> loss mỗi token = +0.5.
    per_token_loss = clipped_token_loss(1.0, -0.5)
    assert per_token_loss == 0.5
    short, long_ = [per_token_loss] * 2, [per_token_loss] * 8
    tokens, mask = [short, long_], [[1] * 2, [1] * 8]
    # GRPO: mỗi completion trung bình 0.5 -> 0.5; trọng số mỗi token: ngắn 1/4, dài 1/16
    # => completion sai dài bị phạt nhẹ hơn trên mỗi token (thiên lệch độ dài).
    assert aggregate_loss(tokens, mask, "grpo") == 0.5
    # Dr. GRPO: (2 + 8) * 0.5 / (2 * 8) = 0.3125, mỗi token trọng số 1/16 như nhau.
    assert dr_grpo_aggregate(tokens, mask, 8) == 0.3125
