"""Bonus S4: biến thể objective Dr. GRPO (Liu et al., 2025, "Understanding R1-Zero-Like Training").

Dr. GRPO bỏ hai chuẩn hóa gây thiên lệch của GRPO:
1. Advantage chỉ trừ trung bình nhóm, không chia std nhóm (bỏ thiên lệch "độ khó câu hỏi":
   nhóm gần như đồng điểm có std nhỏ nên GRPO phóng đại advantage của nó).
2. Gộp loss: tổng loss token được giữ chia cho hằng số (số completion * max_completion_length),
   thay vì chia cho độ dài từng completion (bỏ thiên lệch độ dài: GRPO phạt nhẹ completion sai dài).

Hai hàm dùng lại code CP2 (`group_advantages`, `clipped_token_loss`) để so sánh.
"""

import math

from rlvr.objectives import group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def dr_grpo_aggregate(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len <= 0:
        raise ValueError("max_len phải là int dương.")
    if len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng số hàng.")
    if not per_token:
        return 0.0
    total = 0.0
    for losses, flags in zip(per_token, mask):
        if len(losses) != len(flags) or len(losses) > max_len:
            raise ValueError("Hàng sai kích thước.")
        if not all(flag in (0, 1) and not isinstance(flag, bool) for flag in flags):
            raise ValueError("Mask phải là 0 hoặc 1.")
        if not all(math.isfinite(value) for value in losses):
            raise ValueError("Loss phải hữu hạn.")
        total += math.fsum(value for value, flag in zip(losses, flags) if flag)
    return total / (len(per_token) * max_len)
