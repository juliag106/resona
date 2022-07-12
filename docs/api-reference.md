# API 参考

只列公开、稳定的接口。带 `torch` 标记的需要安装可选依赖。

## 顶层导出 `resona`

| 名称 | 说明 |
| --- | --- |
| `__version__` | 版本号字符串 |
| `Domain` | 信号域枚举：`SPEECH` / `AMBIENT` / `FIELD` |
| `FeatureConfig` | 前端参数数据类，`FeatureConfig.for_domain(domain, **overrides)` |
| `MaskConfig` / `ModelConfig` / `PretrainConfig` / `ResonaConfig` | 各层配置数据类 |
| `LogMelSpectrogram` | 单通道对数梅尔提取器 |
| `UnifiedFrontend` | 按域分派的统一前端 |

## `resona.features`

| 函数 / 类 | 签名要点 | 返回 |
| --- | --- | --- |
| `stft(signal, *, n_fft, hop_length, ...)` | 单通道复数 STFT | `(n_freqs, n_frames)` |
| `magnitude_spectrogram(...)` | `power=1` 幅度 / `power=2` 功率 | `(n_freqs, n_frames)` |
| `mel_filterbank(*, n_mels, n_fft, sample_rate, ...)` | slaney 归一化三角滤波器组 | `(n_mels, n_freqs)` |
| `hz_to_mel` / `mel_to_hz` | HTK 梅尔刻度互转 | 同形状数组 |
| `LogMelSpectrogram(config)(waveform)` | 可调用对象 | `(n_mels, n_frames)` |
| `UnifiedFrontend(config, domain=...)(waveform)` | 统一前端 | `(planes, n_mels, n_frames)` |

## `resona.features.spatial`

| 函数 | 说明 |
| --- | --- |
| `channel_stfts(waveform, config)` | 多通道逐通道 STFT，`(C, freqs, frames)` |
| `interchannel_level_difference(ref, other)` | ILD（dB） |
| `interchannel_phase_difference(ref, other)` | IPD（弧度，`[-pi, pi]`） |
| `active_intensity(pressure, gradients)` | 有功声强矢量 |
| `magnitude_squared_coherence(ref, other)` | MSC，`[0, 1]` |

## `resona.masking`

| 名称 | 说明 |
| --- | --- |
| `patch_grid(shape, patch_freq, patch_time)` | 构造块网格 |
| `build_masker(MaskConfig)` | 返回 `masker(shape) -> MaskResult` |
| `MaskResult` | `.mask_ratio` / `.num_masked` / `.masked_indices` / `.bin_mask()` |

策略：`random` / `block` / `time` / `freq` / `timefreq`。

## `resona.losses`

| 函数 | 说明 |
| --- | --- |
| `info_nce(z_a, z_b, *, temperature=0.2)` | 对称 InfoNCE，返回标量 |
| `masked_reconstruction_loss(pred, target, mask, *, norm_pix=False)` | 仅遮挡位置的 MSE |

## `resona.models` (torch)

| 名称 | 说明 |
| --- | --- |
| `AcousticTransformer` | 谱图 -> token 序列编码器 |
| `MaskedAcousticModel` | 掩码建模（编码器 + 轻量解码器） |
| `ContrastiveAcousticModel` | 对比模型（编码器 + 池化 + 投影头） |
| `ProjectionHead` / `LinearProbe` | 投影头与下游探针 |
| `torch_available()` | 是否检测到 torch |

`resona.registry.build_model(name, config)`：`name ∈ {"mam", "contrastive", "encoder"}`。

## `resona.train` (torch)

| 函数 | 说明 |
| --- | --- |
| `pretrain_mam(model, batches, *, epochs, mask_ratio, ...)` | 掩码建模训练，返回每步损失 |
| `pretrain_contrastive(model, batches, *, epochs, temperature)` | 对比训练，返回每步损失 |
| `make_mask_indices(batch, n_patches, mask_ratio)` | 生成可见 / 还原索引与掩码 |
| `save_checkpoint` / `load_checkpoint` | 检查点读写 |

## `resona.data`

| 名称 | 说明 |
| --- | --- |
| `ManifestEntry` | 单条清单记录 |
| `read_manifest` / `write_manifest` | JSONL 清单读写 |
| `SpectrogramDataset` | 可索引的谱图数据集，`from_manifest(...)` |
