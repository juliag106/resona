"""计算多通道信号空间线索的示例。

用两个通道 + 一个人为时延，展示 ILD 与 IPD 的计算与形状。
运行：``python examples/spatial_features.py``
"""

import numpy as np

from resona import FeatureConfig
from resona.features.spatial import (
    channel_stfts,
    interchannel_level_difference,
    interchannel_phase_difference,
)


def main() -> None:
    sr = 24000
    t = np.arange(sr) / sr
    tone = np.sin(2 * np.pi * 1000 * t)

    ref = tone
    delayed = np.roll(tone, 6) * 0.7  # 右通道更弱且有时延

    cfg = FeatureConfig(sample_rate=sr, n_fft=1024, hop_length=256)
    specs = channel_stfts(np.stack([ref, delayed]), cfg)

    ild = interchannel_level_difference(specs[0], specs[1])
    ipd = interchannel_phase_difference(specs[0], specs[1])

    print(f"STFT: {specs.shape}  (channels, freqs, frames)")
    print(f"ILD 中位数: {np.median(ild):.2f} dB  (右通道更弱 -> 应为负)")
    print(f"IPD 范围: [{ipd.min():.2f}, {ipd.max():.2f}] rad")


if __name__ == "__main__":
    main()
