"""Minh họa cách vá verifier yếu trước exploit `unicode_minus` (REPORT mục 5).

Không sửa `rlvr/verifiers.py` (tệp bị khóa sau lock protocol). Bản vá đặt ở đây:

1. `patched_weak_verifier`: vá tối thiểu cho chính lỗi unicode_minus. Trước khi trích số, coi mọi
   ký tự gạch ngang/dấu trừ Unicode (U+2212, U+2012..U+2015, U+FE63, U+FF0D) là dấu âm,
   nên '−12' được đọc là -12 và bị chấm sai với đáp án 12.
2. `hardened_verifier`: cách vá gốc rễ, dùng lại hợp đồng C1 (`verify_final_line`) thay cho
   "lấy số cuối cùng"; mọi biến thể dấu trừ lạ hay định dạng sai đều bị loại.

Cả hai vẫn chấm 1.0 cho câu trả lời đúng viết bằng dấu '-' ASCII.
"""

import re

from rlvr.verifiers import verify_final_line

_DASHES = "−‒–—―﹣－"
_DASH_TABLE = str.maketrans({dash: "-" for dash in _DASHES})


def patched_weak_verifier(text: str, answer: str) -> float:
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    numbers = re.findall(r"-?[0-9]+", text.translate(_DASH_TABLE))
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


def hardened_verifier(text: str, answer: str, truncated: bool = False) -> float:
    return verify_final_line(text, answer, truncated)
