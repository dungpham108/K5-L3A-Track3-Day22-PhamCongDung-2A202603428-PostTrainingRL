"""Bonus S3: verifier cho đầu ra JSON có trường `net_quantity`.

Hợp đồng:
- Sau khi bỏ whitespace hai đầu, toàn bộ completion là đúng một JSON object (không văn bản thừa).
- Không có khóa trùng ở bất kỳ mức nào (json mặc định giữ khóa cuối, nên phải chặn bằng object_pairs_hook).
- Có khóa `net_quantity`, giá trị là int JSON thật: không phải bool (True là int trong Python),
  không phải float (12.0), không phải chuỗi ("12"), không phải NaN/Infinity.
- Giá trị bằng int(answer); answer là chuỗi số nguyên chuẩn C0.
- Completion bị cắt (truncated=True) nhận 0.0.
"""

import json
import re

_CANONICAL_INT = re.compile(r"0|-?[1-9][0-9]*")


class _DuplicateKey(ValueError):
    pass


def _no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKey(key)
        result[key] = value
    return result


def _reject_constant(name):
    raise ValueError(f"Hằng {name} không hợp lệ.")


def parse_net_quantity(text: str) -> int | None:
    if not isinstance(text, str):
        return None
    try:
        data = json.loads(text.strip(), object_pairs_hook=_no_duplicates, parse_constant=_reject_constant)
    except ValueError:
        return None
    if not isinstance(data, dict) or "net_quantity" not in data:
        return None
    value = data["net_quantity"]
    if type(value) is not int:
        return None
    return value


def verify_json(text: str, answer: str, truncated: bool = False) -> float:
    if not isinstance(answer, str) or _CANONICAL_INT.fullmatch(answer) is None:
        return 0.0
    if not isinstance(truncated, bool) or truncated:
        return 0.0
    value = parse_net_quantity(text)
    return 1.0 if value is not None and value == int(answer) else 0.0
