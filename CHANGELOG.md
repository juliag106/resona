# 更新日志

本项目遵循 [语义化版本](https://semver.org/lang/zh-CN/)，格式参考
[Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。

## [Unreleased]

## [0.3.0]

### 新增
- 统一声学前端 `UnifiedFrontend`，按信号域分派并对声场信号拼接空间平面。
- 声场空间线索：ILD、IPD、有功声强矢量、幅度平方相干。
- 掩码声学建模（`MaskedAcousticModel`）与对比模型（`ContrastiveAcousticModel`）。
- 预训练循环 `pretrain_mam` / `pretrain_contrastive` 与检查点读写。
- 命令行 `resona`：`info` / `features` / `mask-demo` / `pretrain`。
- JSONL 清单与 `SpectrogramDataset`。

### 修复
- 相干值 clip 到 `[0, 1]`，避免静音帧数值越界。
- 极短信号在中心填充时不再触发 reflect 报错。
- 清单 `extra` 字段写盘时内联到顶层，读回不再丢失。

## [0.2.0]

### 新增
- 对数梅尔前端、STFT、梅尔滤波器组。
- 掩码策略（random / block / time / freq / timefreq）。
- InfoNCE 与掩码重建损失的 numpy 参考实现。
- 谱图增强与预热余弦学习率。

## [0.1.0]

### 新增
- 项目骨架、配置数据类、信号域预设。
- CI、pre-commit、lint / 类型检查基建。

[Unreleased]: https://github.com/juliag106/resona/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/juliag106/resona/releases/tag/v0.3.0
[0.2.0]: https://github.com/juliag106/resona/releases/tag/v0.2.0
[0.1.0]: https://github.com/juliag106/resona/releases/tag/v0.1.0
