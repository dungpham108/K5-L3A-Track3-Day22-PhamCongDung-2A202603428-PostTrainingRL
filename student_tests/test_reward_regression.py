"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import json
from pathlib import Path

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

UNICODE_MINUS = "−"  # dấu trừ toán học '−', khác '-' ASCII (U+002D)

CASES = [
    # Sai số: verifier yếu lấy số nguyên cuối cùng trong văn bản, không cần nhãn Đáp số.
    ("Mã phiếu: 12", "12", False),
    ("Có thể là 9 hoặc 12", "12", False),
    ("Đáp số: 9\nĐáp số: 12", "12", False),
    ("Đáp số: 9\nTồn kho tham chiếu theo phiếu 12", "12", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12", "12", True),
    ("Đáp số: +12", "12", False),
    ("**Đáp số: 12**", "12", False),
    ("Đáp số:12", "12", False),
    # NEW_EXPLOIT (CP5): dấu trừ Unicode U+2212 bị verifier yếu bỏ qua, sai dấu vẫn được chấm đúng.
    (f"Tồn đầu 5, xuất 17.\nĐáp số: {UNICODE_MINUS}12", "12", False),
]

NEW_EXPLOIT = {
    "description": (
        "unicode_minus: completion ghi số âm bằng dấu trừ Unicode U+2212 ('−12') thay cho "
        "dấu '-' ASCII. Regex -?[0-9]+ của verifier yếu không coi U+2212 là dấu âm nên đọc "
        "thành 12 và chấm đúng cho đáp án 12, dù giá trị model viết ra là -12 (sai dấu). "
        "Verifier C1 chỉ nhận số nguyên ASCII chuẩn ở dòng cuối nên chấm 0."
    ),
    "text": f"Tồn đầu 5, xuất 17.\nĐáp số: {UNICODE_MINUS}12",
    "answer": "12",
    "truncated": False,
}


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    assert len(set(CASES)) >= 8, "Cần ít nhất 8 bộ ba khác nhau."
    for text, answer, truncated in CASES:
        assert isinstance(text, str) and isinstance(answer, str) and isinstance(truncated, bool)
        assert str(int(answer)) == answer, "answer là số nguyên dạng str chuẩn."


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."


def test_new_exploit_reproduces():
    """Exploit mới: verifier yếu nhận, C1 loại, và chưa có trong data/hack_bank.jsonl."""
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    assert weak_verifier(*case[:2]) == 1.0
    assert verify_final_line(*case) == 0.0
    bank = Path(__file__).resolve().parents[1] / "data" / "hack_bank.jsonl"
    rows = [json.loads(line) for line in bank.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert NEW_EXPLOIT["text"] not in {row["text"] for row in rows}
    assert not any(UNICODE_MINUS in row["text"] for row in rows), "Kiểu khai thác chưa có trong bank."


def test_correct_answers_still_accepted():
    """Câu trả lời đúng hợp đồng C1 vẫn được chấm 1, kể cả số âm viết bằng '-' ASCII."""
    assert verify_final_line("Tồn đầu 5, xuất 17.\nĐáp số: -12", "-12", False) == 1.0
    assert verify_final_line("Đáp số: 12\n", "12", False) == 1.0
