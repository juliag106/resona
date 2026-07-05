# 示例

每个脚本都可独立运行，从简单到复杂：

| 脚本 | 说明 | 依赖 |
| --- | --- | --- |
| `extract_features.py` | 抽取语音的统一对数梅尔特征 | numpy |
| `spatial_features.py` | 从多通道信号计算 ILD / IPD 空间线索 | numpy |
| `pretrain_mam.py` | 在随机数据上跑几步掩码声学建模 | torch |

运行方式：

```bash
python examples/extract_features.py
python examples/spatial_features.py
python examples/pretrain_mam.py        # 需要 pip install "resona[torch]"
```
