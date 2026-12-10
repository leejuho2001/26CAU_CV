"""RHD 데이터셋 및 기존 노트북과 동일한 2.5D 타깃 전처리."""
import pickle
from pathlib import Path
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from rhd_preprocess import crop_hands


def make_rhd_target(sample):
    """기존 노트북과 같은 palm, scale, 유효 관절 정의."""
    uv = sample["label"]["uv"].copy()
    xyz = sample["label"]["xyz"].copy()
    valid_uv = sample["valid"]["uv"].copy()
    valid_xyz = sample["valid"]["xyz"].copy()
    palm_valid = bool(valid_xyz[0] and valid_xyz[12])
    palm = 0.5 * (xyz[0] + xyz[12])
    xyz[0], valid_xyz[0] = palm, palm_valid
    projected = sample["meta"]["K_crop"] @ palm
    uv[0], valid_uv[0] = 0.0, False
    if palm_valid and np.isfinite(projected).all() and projected[2] > 1e-8:
        uv[0] = projected[:2] / projected[2]
        height, width = sample["input"].shape[-2:]
        valid_uv[0] = 0 <= uv[0, 0] <= width - 1 and 0 <= uv[0, 1] <= height - 1
    scale = np.linalg.norm(xyz[8] - palm)
    scale_valid = bool(palm_valid and valid_xyz[8] and np.isfinite(scale) and scale > 1e-8)
    valid_z = valid_xyz & scale_valid
    z = np.zeros(21, dtype=np.float32)
    if scale_valid:
        z[valid_z] = (xyz[valid_z, 2] - palm[2]) / scale
    valid_uv &= np.isfinite(uv).all(axis=1)
    uv[~valid_uv] = 0
    return {"input": sample["input"], "label": {"uv": uv.astype(np.float32), "z": z},
            "valid": {"uv": valid_uv.astype(bool), "z": valid_z.astype(bool)}}


class RHDDataset(Dataset):
    def __init__(self, root):
        self.root = Path(root) / "training"
        with (self.root / "anno_training.pickle").open("rb") as f:
            self.annotations = pickle.load(f, encoding="latin1")
        self.sample_ids = []
        for sample_id in sorted(self.annotations):
            with Image.open(self.root / "mask" / f"{sample_id:05d}.png") as img:
                mask = np.asarray(img)
            if mask.ndim != 2:
                raise ValueError(f"클래스 ID 마스크가 아닙니다: {sample_id}")
            if ((mask >= 18) & (mask <= 33)).any():
                self.sample_ids.append(int(sample_id))
        if len(self.sample_ids) < 2:
            raise ValueError("학습·검증 분할에 필요한 RHD 샘플이 부족합니다.")

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, index):
        sample_id = self.sample_ids[index]
        name = f"{sample_id:05d}.png"
        with Image.open(self.root / "color" / name) as img:
            rgb = np.asarray(img.convert("RGB"))
        with Image.open(self.root / "mask" / name) as img:
            mask = np.asarray(img)
        sample, = crop_hands(rgb, mask, self.annotations[sample_id], hand="right",
                             occupancy=0.70, canonical_right=True, training_output=True)
        return make_rhd_target(sample)


