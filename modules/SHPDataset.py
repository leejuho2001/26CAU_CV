"""SHP 프레임별 학습 데이터와 전처리.

SHP의 이미지와 .mat 레이블은 읽기만 합니다. 기본 학습 분할은 B2~B6,
테스트 분할은 B1이며, 원하는 시퀀스를 명시적으로 전달할 수 있습니다.
반환하는 학습 샘플은 model.ipynb의 makeTarget 출력과 같은 구조입니다.
"""
from pathlib import Path
import warnings

import numpy as np
from PIL import Image
from scipy.io import loadmat
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset


TRAIN_SEQUENCES = tuple(f"B{n}{kind}" for n in range(2, 7) for kind in ("Counting", "Random"))
TEST_SEQUENCES = ("B1Counting", "B1Random")

# SHP: palm, little/ring/middle/index/thumb 각 MCP→tip.
# RHD 모델: palm, thumb/index/middle/ring/little 각 tip→MCP.
SHP_TO_RHD = np.array([0, 20, 19, 18, 17, 16, 15, 14, 13,
                       12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1])

CAMERAS = {
    "BB_left": ("BB", np.array([[822.79041, 0, 318.47345],
                                [0, 822.79041, 250.31296], [0, 0, 1]], dtype=np.float64)),
    "SK_color": ("SK", np.array([[607.92271, 0, 314.78337],
                                 [0, 607.88192, 236.42484], [0, 0, 1]], dtype=np.float64)),
}


def load_shp_labels(path):
    """.mat의 handPara를 (프레임, 21, 3) 배열로 반환합니다. 단위는 mm입니다."""
    path = Path(path)
    data = loadmat(path)
    if "handPara" not in data:
        raise ValueError(f"handPara가 없는 레이블: {path}")
    xyz = np.asarray(data["handPara"], dtype=np.float64)
    if xyz.ndim != 3 or xyz.shape[:2] != (3, 21):
        raise ValueError(f"예상과 다른 handPara 크기: {path}: {xyz.shape}")
    return np.ascontiguousarray(xyz.transpose(2, 1, 0))


def preprocess_shp(rgb, xyz, camera="BB_left", size=128, occupancy=0.70,
                   canonical_right=True):
    """RGB와 SHP 3D 레이블을 crop하고 RHD 모델 순서의 원자료를 반환합니다.

    BB_left는 *_BB.mat, SK_color는 *_SK.mat 레이블을 사용합니다.
    SHP는 왼손이므로 canonical_right=True이면 crop을 수평 반전합니다.
    xyz는 선택한 RGB 카메라 좌표계이며, 투영 행렬에 수평 반전을 포함합니다.
    """
    if camera not in CAMERAS:
        raise ValueError(f"지원 카메라: {tuple(CAMERAS)}, 입력: {camera}")
    if not isinstance(size, int) or size < 2 or not 0 < occupancy <= 1:
        raise ValueError("size는 2 이상의 정수, occupancy는 0보다 크고 1 이하여야 합니다.")
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("rgb는 uint8 H×W×3 RGB 영상이어야 합니다.")
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.shape != (21, 3):
        raise ValueError(f"xyz의 shape은 (21, 3)이어야 합니다: {xyz.shape}")
    xyz = xyz[SHP_TO_RHD].copy()
    if camera == "SK_color":
        # *_SK 레이블은 depth 카메라 좌표입니다. 데이터셋 제공 변환의 역변환으로
        # color 카메라 좌표를 구한 뒤 color 내부 파라미터로 투영합니다.
        rotation = Rotation.from_rotvec([0.00531, -0.01196, 0.00301]).as_matrix()
        translation = np.array([-24.0381, -0.4563, -1.2326])
        xyz = (xyz - translation) @ rotation
    K = CAMERAS[camera][1]
    valid_xyz = np.isfinite(xyz).all(axis=1) & (xyz[:, 2] > 1e-8)
    uv = np.full((21, 2), np.nan, dtype=np.float64)
    projected = xyz[valid_xyz] @ K.T
    uv[valid_xyz] = projected[:, :2] / projected[:, 2:3]
    valid_projection = valid_xyz & np.isfinite(uv).all(axis=1)
    if not valid_projection.any():
        raise ValueError("crop에 사용할 유효한 관절 투영 좌표가 없습니다.")

    # 관절 bbox를 정사각형으로 확장하고 crop을 128×128으로 변환합니다.
    points = uv[valid_projection]
    lo, hi = points.min(axis=0), points.max(axis=0)
    cx, cy = (lo + hi) / 2.0
    side = max(float(np.max(hi - lo)), 1.0) / occupancy
    scale = size / side
    A = np.array([[scale, 0, (size - 1) / 2 - scale * cx],
                  [0, scale, (size - 1) / 2 - scale * cy],
                  [0, 0, 1]], dtype=np.float64)
    if canonical_right:
        A = np.array([[-1, 0, size - 1], [0, 1, 0], [0, 0, 1]], dtype=np.float64) @ A

    # PIL은 픽셀 중심을 0.5로 취급하므로 역행렬의 이동량을 보정합니다.
    A_inv = np.linalg.inv(A)
    offset = A_inv[:2, 2] + 0.5 - A_inv[:2, :2] @ np.array([0.5, 0.5])
    inverse = (A_inv[0, 0], A_inv[0, 1], offset[0],
               A_inv[1, 0], A_inv[1, 1], offset[1])
    crop = Image.fromarray(rgb).transform(
        (size, size), Image.Transform.AFFINE, inverse,
        resample=Image.Resampling.BILINEAR, fillcolor=(0, 0, 0),
    )
    uv_crop = np.full_like(uv, np.nan)
    uv_crop[valid_projection] = (
        np.column_stack((uv[valid_projection], np.ones(valid_projection.sum()))) @ A.T
    )[:, :2]
    in_crop = (valid_projection & np.isfinite(uv_crop).all(axis=1)
               & (uv_crop[:, 0] >= 0) & (uv_crop[:, 0] <= size - 1)
               & (uv_crop[:, 1] >= 0) & (uv_crop[:, 1] <= size - 1))
    return {
        "rgb": np.asarray(crop), "uv": uv_crop, "xyz": xyz,
        "valid_uv": in_crop, "valid_xyz": valid_xyz,
        "meta": {"camera": camera, "flipped": bool(canonical_right),
                 "A": A, "A_inv": A_inv, "K_original": K.copy(),
                 "K_crop": A @ K, "uv_original": uv, "bbox_xyxy": np.r_[lo, hi]},
    }


def make_shp_target(crop):
    """SHP palm을 그대로 사용해 현재 모델의 2.5D 학습 정답을 만듭니다."""
    xyz = np.asarray(crop["xyz"], dtype=np.float64)
    valid_xyz = np.asarray(crop["valid_xyz"], dtype=bool)
    uv = np.asarray(crop["uv"], dtype=np.float32).copy()
    valid_uv = np.asarray(crop["valid_uv"], dtype=bool).copy()
    # RHD 모델 순서에서 8번은 index MCP, 0번은 SHP의 palm입니다.
    scale = np.linalg.norm(xyz[8] - xyz[0])
    valid_scale = bool(valid_xyz[0] and valid_xyz[8] and np.isfinite(scale) and scale > 1e-8)
    valid_z = valid_xyz & valid_scale
    z = np.zeros(21, dtype=np.float32)
    if valid_scale:
        z[valid_z] = ((xyz[valid_z, 2] - xyz[0, 2]) / scale).astype(np.float32)
    valid_uv &= np.isfinite(uv).all(axis=1)
    uv[~valid_uv] = 0.0
    image = np.ascontiguousarray(crop["rgb"].transpose(2, 0, 1), dtype=np.float32) / np.float32(255.0)
    return {"input": image, "label": {"uv": uv, "z": z},
            "valid": {"uv": valid_uv, "z": valid_z.astype(bool)}}


class SHPDataset(Dataset):
    """SHP 이미지를 레이블 기반 개별 프레임으로 읽는 PyTorch Dataset.

    split='train': B2~B6, split='test': B1. sequences를 지정하면 분할 대신
    명시된 시퀀스를 사용합니다. 누락 프레임은 missing='skip'일 때 경고와
    missing_counts로 보고하고, missing='error'일 때 예외를 발생시킵니다.
    이미지를 재생성하거나 캐시하지 않습니다.
    """
    def __init__(self, root, split="train", sequences=None, camera="BB_left",
                 occupancy=0.70, size=128, canonical_right=True, missing="skip", progress=False):
        self.root = Path(root)
        if camera not in CAMERAS:
            raise ValueError(f"지원 카메라: {tuple(CAMERAS)}, 입력: {camera}")
        if split not in {"train", "test"}:
            raise ValueError("split은 'train' 또는 'test'여야 합니다.")
        if missing not in {"skip", "error"}:
            raise ValueError("missing은 'skip' 또는 'error'여야 합니다.")
        if not isinstance(size, int) or size < 2 or not 0 < occupancy <= 1:
            raise ValueError("size는 2 이상의 정수, occupancy는 0보다 크고 1 이하여야 합니다.")
        if isinstance(sequences, str):
            raise TypeError("sequences에는 문자열 하나가 아닌 시퀀스 이름의 목록을 전달하세요.")
        self.sequences = tuple(sequences) if sequences is not None else (TRAIN_SEQUENCES if split == "train" else TEST_SEQUENCES)
        if not self.sequences or len(set(self.sequences)) != len(self.sequences):
            raise ValueError("시퀀스 목록은 비어 있거나 중복될 수 없습니다.")
        if any(name not in TRAIN_SEQUENCES + TEST_SEQUENCES for name in self.sequences):
            raise ValueError("알 수 없는 SHP 시퀀스 이름이 있습니다.")
        self.camera, self.occupancy, self.size = camera, occupancy, size
        self.canonical_right = canonical_right
        self.annotations, self.samples, self.missing_counts = {}, [], {}
        suffix = CAMERAS[camera][0]
        if progress:
            print(f"SHP 라벨 읽기: {len(self.sequences)}개 시퀀스", flush=True)
        for seq in self.sequences:
            label_path = self.root / "labels" / f"{seq}_{suffix}.mat"
            image_dir = self.root / "images" / seq
            if not label_path.is_file():
                raise FileNotFoundError(f"레이블 파일이 없습니다: {label_path}")
            if not image_dir.is_dir():
                raise FileNotFoundError(f"시퀀스 폴더가 없습니다: {image_dir}")
            labels = load_shp_labels(label_path)
            self.annotations[seq] = labels
        total = sum(len(labels) for labels in self.annotations.values())
        processed, next_percent = 0, 10
        if progress:
            print(f"SHP 파일 확인 시작: 총 {total}개", flush=True)
        for seq in self.sequences:
            image_dir = self.root / "images" / seq
            labels = self.annotations[seq]
            missing_count = 0
            for frame in range(len(labels)):
                path = image_dir / f"{camera}_{frame}.png"
                if path.is_file():
                    self.samples.append((seq, frame, path))
                else:
                    missing_count += 1
                processed += 1
                if progress and processed * 100 >= next_percent * total:
                    print(f"SHP 파일 확인 {next_percent}% ({processed}/{total})", flush=True)
                    while next_percent <= 100 and processed * 100 >= next_percent * total:
                        next_percent += 10
            self.missing_counts[seq] = missing_count
        missing_total = sum(self.missing_counts.values())
        if missing_total:
            details = ", ".join(f"{name}: {count}" for name, count in self.missing_counts.items() if count)
            message = f"{camera} 누락 이미지 {missing_total}개 ({details})"
            if missing == "error":
                raise FileNotFoundError(message)
            warnings.warn(message + "; 누락 프레임은 제외합니다.", UserWarning, stacklevel=2)
        if not self.samples:
            raise ValueError("사용 가능한 SHP 프레임이 없습니다.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        seq, frame, path = self.samples[index]
        try:
            with Image.open(path) as img:
                rgb = np.asarray(img.convert("RGB"))
            crop = preprocess_shp(rgb, self.annotations[seq][frame], camera=self.camera,
                                  size=self.size, occupancy=self.occupancy,
                                  canonical_right=self.canonical_right)
            return make_shp_target(crop)
        except (OSError, ValueError) as exc:
            raise type(exc)(f"{seq} frame {frame} ({path}): {exc}") from exc
