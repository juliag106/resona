"""配置对象。

全部用标准库 ``dataclasses`` 表达，可无损转成 JSON，方便存盘、通过 CLI 传递、
以及在实验记录里回溯。不引入 pydantic / omegaconf 之类的重依赖。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from typing import Any

from resona.domains import Domain, preset_for


@dataclass
class FeatureConfig:
    """对数梅尔前端参数。"""

    sample_rate: int = 16000
    n_fft: int = 400
    hop_length: int = 160
    win_length: int | None = None
    n_mels: int = 64
    f_min: float = 50.0
    f_max: float = 8000.0
    log_offset: float = 1e-6
    center: bool = True
    multichannel: bool = False

    def __post_init__(self) -> None:
        if self.win_length is None:
            self.win_length = self.n_fft
        if self.n_fft <= 0 or self.hop_length <= 0:
            raise ValueError("n_fft 与 hop_length 必须为正")
        if self.f_max > self.sample_rate / 2:
            raise ValueError("f_max 不能超过奈奎斯特频率")

    @classmethod
    def for_domain(cls, domain: Domain | str, **overrides: Any) -> "FeatureConfig":
        """按信号域取默认参数，再叠加用户覆盖项。"""
        params = preset_for(domain)
        params.update(overrides)
        return cls(**params)


@dataclass
class MaskConfig:
    """掩码声学建模的遮挡参数。"""

    strategy: str = "random"  # random | block | time | freq | timefreq
    mask_ratio: float = 0.6
    patch_freq: int = 16
    patch_time: int = 16
    min_block: int = 1
    seed: int | None = None


@dataclass
class ModelConfig:
    """编码器 / 解码器结构参数（torch 后端使用）。"""

    embed_dim: int = 192
    depth: int = 4
    num_heads: int = 3
    decoder_dim: int = 96
    decoder_depth: int = 2
    mlp_ratio: float = 4.0
    proj_dim: int = 128
    dropout: float = 0.0


@dataclass
class PretrainConfig:
    """预训练循环的超参数。"""

    objective: str = "mam"  # mam | contrastive
    epochs: int = 10
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 100
    temperature: float = 0.2
    seed: int = 0


@dataclass
class ResonaConfig:
    """聚合配置：一次实验的完整描述。"""

    domain: str = Domain.SPEECH.value
    feature: FeatureConfig = field(default_factory=FeatureConfig)
    mask: MaskConfig = field(default_factory=MaskConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    pretrain: PretrainConfig = field(default_factory=PretrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResonaConfig":
        sub = {
            "feature": FeatureConfig,
            "mask": MaskConfig,
            "model": ModelConfig,
            "pretrain": PretrainConfig,
        }
        kwargs: dict[str, Any] = {}
        known = {f.name for f in fields(cls)}
        for key, value in data.items():
            if key not in known:
                continue
            if key in sub and isinstance(value, dict):
                kwargs[key] = sub[key](**value)
            else:
                kwargs[key] = value
        return cls(**kwargs)

    @classmethod
    def from_json(cls, text: str) -> "ResonaConfig":
        return cls.from_dict(json.loads(text))
