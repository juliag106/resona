"""JSONL 清单读写。

每行一个 JSON 对象描述一条音频：路径、采样率、通道数、可选的时长与标签。用 JSONL 而非
一个大 JSON，方便增量追加与流式读取大规模数据集。
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ManifestEntry:
    """清单中的一条记录。"""

    path: str
    sample_rate: int
    num_channels: int = 1
    duration: float | None = None
    label: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        data: dict[str, Any] = {
            "path": self.path,
            "sample_rate": self.sample_rate,
            "num_channels": self.num_channels,
        }
        if self.duration is not None:
            data["duration"] = self.duration
        if self.label is not None:
            data["label"] = self.label
        data.update(self.extra)  # 额外字段直接内联到顶层
        return json.dumps(data, ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ManifestEntry:
        known = {"path", "sample_rate", "num_channels", "duration", "label"}
        extra = {k: v for k, v in data.items() if k not in known}
        return cls(
            path=data["path"],
            sample_rate=int(data["sample_rate"]),
            num_channels=int(data.get("num_channels", 1)),
            duration=data.get("duration"),
            label=data.get("label"),
            extra=extra,
        )


def write_manifest(entries: Iterable[ManifestEntry], path: str | Path) -> int:
    """把记录写成 JSONL，返回写入的行数。"""
    count = 0
    with Path(path).open("w", encoding="utf-8") as fh:
        for entry in entries:
            fh.write(entry.to_json() + "\n")
            count += 1
    return count


def read_manifest(path: str | Path) -> Iterator[ManifestEntry]:
    """逐行读取 JSONL 清单（跳过空行）。"""
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield ManifestEntry.from_dict(json.loads(line))
