# 架构

resona 分成「与后端无关的核心」和「torch 后端」两层。核心只依赖 numpy，负责信号处理、
掩码、损失参考实现与配置；torch 后端在核心之上提供神经网络编码器与训练循环。

## 数据流

```
波形 (1D 或多通道)
      │
      ▼
UnifiedFrontend ── 语音/环境声 ─▶ 对数梅尔谱  (1, n_mels, T)
      │
      └────────── 声场 ─▶ 对数梅尔 + ILD/IPD 空间平面  (1+2(C-1), n_mels, T)
      │
      ▼
  掩码 (masking) ─▶ 可见块索引 / 重建掩码
      │
      ▼
AcousticTransformer 编码器
      │
      ├─▶ MaskedAcousticModel  解码器重建被遮块  ─▶ 掩码重建损失
      └─▶ ContrastiveAcousticModel  池化+投影   ─▶ InfoNCE 损失
```

## 模块划分

| 模块 | 职责 | 依赖 |
| --- | --- | --- |
| `resona.features` | STFT、对数梅尔、声场空间线索、统一前端 | numpy |
| `resona.masking` | 时频块划分与多种掩码策略 | numpy |
| `resona.augment` | 谱图增强（SpecAugment、增益、噪声、mixup） | numpy |
| `resona.losses` | InfoNCE 与掩码重建损失的参考实现 | numpy |
| `resona.schedule` | 预热 + 余弦学习率 | 标准库 |
| `resona.config` | 数据类配置，可无损转 JSON | 标准库 |
| `resona.data` | JSONL 清单与谱图数据集 | numpy |
| `resona.models` | 编码器 / MAM / 对比模型（惰性加载） | torch（可选） |
| `resona.train` | 预训练循环与检查点 | torch（可选） |
| `resona.cli` | 命令行入口 | numpy（预训练子命令需 torch） |

## 为什么核心不绑定 torch

声学研究里经常需要在没有 GPU、甚至没装深度学习框架的机器上做特征抽取与数据检查。
把信号处理与损失参考实现放在纯 numpy 层，既能在这些环境直接用，也让 torch 版本有一份
可对拍的「真值」，降低数值实现出错的概率。相关取舍见 [`design-notes.md`](design-notes.md)。
