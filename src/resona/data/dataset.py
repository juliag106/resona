"""谱图数据集。

给定清单，逐条读音频、过统一前端得到谱图。为了不强依赖 torch，这里实现成普通的可索引
序列（``__len__`` / ``__getitem__``），既能配合 torch ``DataLoader``，也能直接迭代。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from resona.config import FeatureConfig
from resona.data.manifest import ManifestEntry, read_manifest
from resona.domains import Domain
from resona.features.frontend import UnifiedFrontend
from resona.utils.io import read_wav


class SpectrogramDataset:
    """把清单里的音频转成统一谱图表示。"""

    def __init__(
        self,
        entries: list[ManifestEntry],
        config: FeatureConfig | None = None,
        *,
        domain: Domain | str = Domain.SPEECH,
        root: str | Path | None = None,
    ) -> None:
        self.entries = list(entries)
        self.config = config or FeatureConfig()
        self.frontend = UnifiedFrontend(self.config, domain=domain)
        self.root = Path(root) if root is not None else None

    @classmethod
    def from_manifest(
        cls,
        manifest_path: str | Path,
        config: FeatureConfig | None = None,
        *,
        domain: Domain | str = Domain.SPEECH,
        root: str | Path | None = None,
    ) -> "SpectrogramDataset":
        return cls(list(read_manifest(manifest_path)), config, domain=domain, root=root)

    def _resolve(self, path: str) -> Path:
        p = Path(path)
        return self.root / p if self.root is not None and not p.is_absolute() else p

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, index: int) -> NDArray[np.float64]:
        entry = self.entries[index]
        wave, _ = read_wav(self._resolve(entry.path))
        if entry.num_channels == 1 and wave.ndim == 2:
            wave = wave[0]
        return self.frontend(wave)
