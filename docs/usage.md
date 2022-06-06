# 使用指南

本文覆盖 resona 的三条主线：抽取统一声学特征、生成掩码、以及跑一次小规模自监督预训练。

## 安装

```bash
# 仅需特征 / 掩码 / 损失参考实现（纯 numpy）
pip install resona

# 需要神经网络编码器与预训练（引入 PyTorch）
pip install "resona[torch]"
```

resona 遵循「离线优先、依赖精简」的原则：核心的信号处理只依赖 numpy，torch 是可选项。

## 抽取统一特征

统一前端会根据信号域自动选择参数，并把输出规整成 `(n_planes, n_mels, n_frames)`：

```python
import numpy as np
from resona import FeatureConfig, UnifiedFrontend, Domain

# 语音：单通道，输出单个对数梅尔平面
cfg = FeatureConfig.for_domain(Domain.SPEECH)
frontend = UnifiedFrontend(cfg, domain=Domain.SPEECH)
feat = frontend(np.random.randn(16000))
print(feat.shape)  # (1, 64, T)

# 声场：多通道，额外拼接 ILD / IPD 空间平面
field_cfg = FeatureConfig.for_domain(Domain.FIELD)
field_fe = UnifiedFrontend(field_cfg, domain=Domain.FIELD)
field_feat = field_fe(np.random.randn(4, 24000))
print(field_feat.shape)  # (7, 96, T) = 1 + 2*(4-1)
```

命令行等价写法：

```bash
resona features input.wav feat.npy --domain speech
```

## 生成掩码

```python
from resona.config import MaskConfig
from resona.masking import build_masker

masker = build_masker(MaskConfig(strategy="timefreq", mask_ratio=0.6))
result = masker((64, 96))
print(result.mask_ratio, result.num_masked)
```

`resona mask-demo --strategy block --ratio 0.5` 可以快速查看不同策略的遮挡效果。

## 自监督预训练

需要安装 torch 可选依赖。下面在随机数据上跑几步，作为冒烟验证：

```python
import torch
from resona.registry import build_model
from resona.train import pretrain_mam

batches = [torch.randn(8, 1, 64, 96) for _ in range(5)]
model = build_model("mam")
history = pretrain_mam(model, batches, epochs=1)
print("末步损失:", history[-1])
```

对比预训练把 `build_model("mam")` 换成 `build_model("contrastive")`、
`pretrain_mam` 换成 `pretrain_contrastive` 即可。

更完整的参数说明见 [`docs/api-reference.md`](api-reference.md)，设计取舍见
[`docs/design-notes.md`](design-notes.md)。
