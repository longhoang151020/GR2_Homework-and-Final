
import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight


def get_class_weights(labels, num_classes, device):
    """
    Tính trọng số cho từng lớp dựa trên phân bố nhãn.

    Args:
        labels: Nhãn của tập train.
        num_classes: Số lượng lớp.
        device: CPU hoặc CUDA.

    Returns:
        Tensor chứa trọng số của từng lớp.
    """

    labels = np.asarray(labels)
    classes = np.arange(num_classes)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=labels
    )

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=device
    )
