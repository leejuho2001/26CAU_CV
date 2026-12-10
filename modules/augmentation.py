"""model.ipynb와 동일한 학습용 온라인 증강."""
import cv2
import numpy as np
from torch.utils.data import Dataset


def augment_target(target, angle_min=0, angle_max=90, scale_min=0.7, scale_max=1.1,
                   shift=20, brightness_min=0.85, brightness_max=1.15):
    image = target["input"].copy()
    uv = target["label"]["uv"].copy()
    valid_uv = target["valid"]["uv"].copy()
    _, height, width = image.shape
    center = ((width - 1) / 2.0, (height - 1) / 2.0)
    rotation = np.eye(3, dtype=np.float64)
    rotation[:2] = cv2.getRotationMatrix2D(center, np.random.uniform(angle_min, angle_max), 1.0)
    scale = np.eye(3, dtype=np.float64)
    scale[:2] = cv2.getRotationMatrix2D(center, 0.0, np.random.uniform(scale_min, scale_max))
    shift_x = np.random.uniform(-shift, shift)
    shift_y = np.random.uniform(-shift, shift)
    translation = np.array([[1.0, 0.0, shift_x], [0.0, 1.0, shift_y], [0.0, 0.0, 1.0]])
    matrix = translation @ scale @ rotation
    image_hwc = np.ascontiguousarray(image.transpose(1, 2, 0))
    image_hwc = cv2.warpAffine(image_hwc, matrix[:2], (width, height),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                               borderValue=(0, 0, 0))
    uv_homogeneous = np.concatenate([uv, np.ones((len(uv), 1), dtype=np.float32)], axis=1)
    augmented_uv = uv_homogeneous @ matrix[:2].T
    inside = (np.isfinite(augmented_uv).all(axis=1)
              & (augmented_uv[:, 0] >= 0) & (augmented_uv[:, 0] <= width - 1)
              & (augmented_uv[:, 1] >= 0) & (augmented_uv[:, 1] <= height - 1))
    valid_uv &= inside
    augmented_uv[~valid_uv] = 0.0
    brightness = np.random.uniform(brightness_min, brightness_max)
    image_hwc = np.clip(image_hwc * brightness, 0.0, 1.0).astype(np.float32)
    return {"input": np.ascontiguousarray(image_hwc.transpose(2, 0, 1)),
            "label": {"uv": augmented_uv.astype(np.float32), "z": target["label"]["z"].copy()},
            "valid": {"uv": valid_uv.astype(bool), "z": target["valid"]["z"].copy()}}


class AugmentedDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return augment_target(self.dataset[index])
