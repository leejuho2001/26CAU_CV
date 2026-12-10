"""데이터셋별 전처리와 분할을 전략으로 위임하는 학습 데이터 계층."""
from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch
from torch.utils.data import ConcatDataset, Dataset, random_split


@dataclass
class DataSplit:
    train: Dataset
    val: Dataset
    train_ids: list
    val_ids: list


class DataStrategy(ABC):
    """각 전략은 공통 모델 입력 형식의 학습·검증 데이터셋을 제공한다."""

    @abstractmethod
    def build(self, seed: int) -> DataSplit:
        """전처리 데이터셋과 재현 가능한 분할을 생성한다."""


class RHDStrategy(DataStrategy):
    def __init__(self, root):
        self.root = root

    def build(self, seed):
        from RHDData import RHDDataset
        dataset = RHDDataset(self.root)
        val_count = max(1, len(dataset) // 10)
        train, val = random_split(dataset, [len(dataset) - val_count, val_count],
                                  generator=torch.Generator().manual_seed(seed))
        return DataSplit(train, val,
                         [dataset.sample_ids[i] for i in train.indices],
                         [dataset.sample_ids[i] for i in val.indices])


class SHPStrategy(DataStrategy):
    def __init__(self, root, camera="BB_left", cache_dir="models/cache/shp", use_cache=True,
                 val_fraction=0.1):
        if not 0 < val_fraction < 1:
            raise ValueError("SHP 검증 비율은 0보다 크고 1보다 작아야 합니다.")
        self.root = root
        self.camera = camera
        self.cache_dir = cache_dir
        self.use_cache = use_cache
        self.val_fraction = val_fraction

    def build(self, seed):
        from SHPDataset import SHPDataset
        # B1은 최종 테스트로 남기고, B2~B6의 프레임을 무작위로 나눕니다.
        dataset = SHPDataset(self.root, camera=self.camera, progress=True,
                             sequences=[f"B{n}{kind}" for n in range(2, 7)
                                        for kind in ("Counting", "Random")])
        if len(dataset) < 2:
            raise ValueError("SHP 학습·검증 분할에는 최소 2개 프레임이 필요합니다.")
        if self.use_cache:
            from SHP_cache import CachedSHPDataset
            source = CachedSHPDataset(dataset, self.cache_dir)
            source.prepare()
        else:
            print("SHP 캐시 비활성화: 매 에포크마다 전처리합니다.", flush=True)
            source = dataset
        val_count = min(len(dataset) - 1, max(1, int(len(dataset) * self.val_fraction)))
        train, val = random_split(
            source, [len(dataset) - val_count, val_count],
            generator=torch.Generator().manual_seed(seed),
        )
        ids = lambda indices: [[dataset.samples[i][0], dataset.samples[i][1]] for i in indices]
        return DataSplit(train, val, ids(train.indices), ids(val.indices))


class TrainData(Dataset):
    """선택한 전략들의 학습 샘플을 제공하고 출처별 검증 분할을 보존한다.

    데이터셋 혼합은 여러 전략을 전달해 선택한다. 배치 순서의 shuffle과는 별개다.
    혼합 시 각 샘플이 한 에포크에 한 번씩 사용되므로 비율은 데이터 크기에 따른다.
    """

    def __init__(self, strategies: dict[str, DataStrategy], seed=42):
        if not strategies:
            raise ValueError("최소 한 개의 데이터 전략이 필요합니다.")
        self.splits = {name: strategy.build(seed) for name, strategy in strategies.items()}
        self._train = ConcatDataset([split.train for split in self.splits.values()])

    def __len__(self):
        return len(self._train)

    def __getitem__(self, index):
        return self._train[index]

    @property
    def validation_sets(self):
        return {name: split.val for name, split in self.splits.items()}

    @property
    def sample_ids(self):
        return {f"{name}_{phase}": ids
                for name, split in self.splits.items()
                for phase, ids in (("train", split.train_ids), ("val", split.val_ids))}
