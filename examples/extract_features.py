"""抽取统一声学特征的最小示例。

生成一段合成语音样信号，过统一前端得到对数梅尔特征并打印形状。
运行：``python examples/extract_features.py``
"""

import numpy as np

from resona import Domain, FeatureConfig, UnifiedFrontend


def main() -> None:
    sr = 16000
    t = np.arange(sr) / sr
    # 叠加几个谐波，模拟带基频的语音段
    wave = sum(np.sin(2 * np.pi * f * t) for f in (220, 440, 660)) / 3.0

    cfg = FeatureConfig.for_domain(Domain.SPEECH, sample_rate=sr)
    frontend = UnifiedFrontend(cfg, domain=Domain.SPEECH)
    feat = frontend(wave)

    print(f"输入波形: {wave.shape}, 采样率: {sr}")
    print(f"输出特征: {feat.shape}  (planes, n_mels, frames)")
    print(f"特征范围: [{feat.min():.2f}, {feat.max():.2f}]")


if __name__ == "__main__":
    main()
