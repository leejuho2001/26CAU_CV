"""SHP 학습용 crop과 타깃을 원본과 분리해 저장한다."""
import hashlib
import json
import os
import tempfile
from zipfile import BadZipFile
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset


class CachedSHPDataset(Dataset):
    def __init__(self, dataset, cache_root):
        self.dataset = dataset
        code_hash = hashlib.sha256(Path(__file__).with_name("SHPDataset.py").read_bytes()).hexdigest()
        settings = {"version": 1, "root": str(dataset.root.resolve()), "camera": dataset.camera,
                    "size": dataset.size, "occupancy": dataset.occupancy,
                    "canonical_right": dataset.canonical_right, "preprocess_sha256": code_hash}
        key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:20]
        self.cache_dir = Path(cache_root) / key
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.label_stamps = {}
        suffix = "BB" if dataset.camera == "BB_left" else "SK"
        for seq in dataset.sequences:
            stat = (dataset.root / "labels" / f"{seq}_{suffix}.mat").stat()
            self.label_stamps[seq] = (stat.st_size, stat.st_mtime_ns)

    def __len__(self):
        return len(self.dataset)

    def _read_or_create(self, index):
        seq, frame, image_path = self.dataset.samples[index]
        stat = image_path.stat()
        stamp = np.array([stat.st_size, stat.st_mtime_ns, *self.label_stamps[seq]], dtype=np.int64)
        path = self.cache_dir / seq / f"{frame:05d}.npz"
        if path.is_file():
            try:
                with np.load(path, allow_pickle=False) as cached:
                    if np.array_equal(cached["stamp"], stamp):
                        image = cached["image"]
                        uv, z = cached["uv"], cached["z"]
                        valid_uv, valid_z = cached["valid_uv"], cached["valid_z"]
                        if (image.shape == (3, self.dataset.size, self.dataset.size)
                                and image.dtype == np.uint8 and uv.shape == (21, 2)
                                and z.shape == (21,) and valid_uv.shape == (21,)
                                and valid_z.shape == (21,) and np.isfinite(uv).all()
                                and np.isfinite(z).all()):
                            return {"input": image.astype(np.float32) / np.float32(255),
                                    "label": {"uv": uv.astype(np.float32), "z": z.astype(np.float32)},
                                    "valid": {"uv": valid_uv.astype(bool), "z": valid_z.astype(bool)}}, True
            except (OSError, ValueError, KeyError, EOFError, BadZipFile):
                pass
        sample = self.dataset[index]
        path.parent.mkdir(parents=True, exist_ok=True)
        image = np.rint(sample["input"] * 255).astype(np.uint8)
        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".shp-", suffix=".tmp", delete=False) as f:
                temp_path = Path(f.name)
                np.savez_compressed(f, image=image, uv=sample["label"]["uv"], z=sample["label"]["z"],
                                    valid_uv=sample["valid"]["uv"], valid_z=sample["valid"]["z"], stamp=stamp)
            os.replace(temp_path, path)
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)
        return sample, False

    def __getitem__(self, index):
        return self._read_or_create(index)[0]

    def prepare(self):
        total = len(self)
        hits = 0
        next_percent = 10
        print(f"SHP 캐시 준비 시작: 총 {total}개, 위치: {self.cache_dir}", flush=True)
        for index in range(total):
            _, hit = self._read_or_create(index)
            hits += int(hit)
            done = index + 1
            if done * 100 >= next_percent * total:
                print(f"SHP 캐시 준비 {next_percent}% ({done}/{total}) | 재사용 {hits}, 생성 {done - hits}", flush=True)
                while next_percent <= 100 and done * 100 >= next_percent * total:
                    next_percent += 10
        print(f"SHP 캐시 준비 완료: 재사용 {hits}, 생성 {total - hits}", flush=True)
