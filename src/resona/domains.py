"""信号域定义。

resona 想把三类声学信号放到同一套前端下处理：

- ``SPEECH``  语音，通常单通道、窄带、采样率 16 kHz；
- ``AMBIENT`` 环境声 / 声学事件，频带更宽、采样率更高；
- ``FIELD``   声场信号，多通道录制，除谱特征外还关心通道间的空间线索。

每个域给出一组默认的前端参数，:class:`resona.config.FeatureConfig` 会读取它。
"""

from __future__ import annotations

from enum import Enum
from typing import Any


class Domain(str, Enum):
    """支持的信号域。继承 ``str`` 便于直接和字符串比较、序列化。"""

    SPEECH = "speech"
    AMBIENT = "ambient"
    FIELD = "field"

    @classmethod
    def coerce(cls, value: "Domain | str") -> "Domain":
        """把字符串或枚举统一成 :class:`Domain`。"""
        if isinstance(value, Domain):
            return value
        try:
            return cls(str(value).lower())
        except ValueError as exc:  # pragma: no cover - 仅用于给出更友好的报错
            allowed = ", ".join(d.value for d in cls)
            raise ValueError(f"未知信号域 {value!r}，可选：{allowed}") from exc


# 各域的前端默认参数。故意用普通 dict，避免和 config 模块产生循环依赖。
DOMAIN_PRESETS: dict[Domain, dict[str, Any]] = {
    Domain.SPEECH: {
        "sample_rate": 16000,
        "n_fft": 400,
        "hop_length": 160,
        "n_mels": 64,
        "f_min": 50.0,
        "f_max": 8000.0,
        "multichannel": False,
    },
    Domain.AMBIENT: {
        "sample_rate": 32000,
        "n_fft": 1024,
        "hop_length": 320,
        "n_mels": 128,
        "f_min": 20.0,
        "f_max": 16000.0,
        "multichannel": False,
    },
    Domain.FIELD: {
        "sample_rate": 24000,
        "n_fft": 1024,
        "hop_length": 256,
        "n_mels": 96,
        "f_min": 20.0,
        "f_max": 12000.0,
        "multichannel": True,
    },
}


def preset_for(domain: "Domain | str") -> dict[str, Any]:
    """返回某个域的前端默认参数副本。"""
    return dict(DOMAIN_PRESETS[Domain.coerce(domain)])
