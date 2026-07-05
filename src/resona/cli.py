"""resona 命令行入口。

子命令：

- ``info``      打印版本、可用模型与是否检测到 torch；
- ``features``  对一个 WAV 抽取统一前端特征并保存为 ``.npy``；
- ``mask-demo`` 打印某种掩码策略在给定谱图尺寸上的遮挡比例；
- ``pretrain``  在随机数据上跑几步预训练做冒烟验证（需要 torch）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from resona import __version__
from resona.config import FeatureConfig, MaskConfig
from resona.domains import Domain
from resona.features.frontend import UnifiedFrontend
from resona.masking import build_masker
from resona.registry import available_models


def _cmd_info(args: argparse.Namespace) -> int:
    from resona.models import torch_available

    print(f"resona {__version__}")
    print(f"可用模型: {', '.join(available_models())}")
    print(f"信号域: {', '.join(d.value for d in Domain)}")
    print(f"检测到 torch: {'是' if torch_available() else '否'}")
    return 0


def _cmd_features(args: argparse.Namespace) -> int:
    from resona.utils.io import read_wav

    wave, sr = read_wav(args.input)
    cfg = FeatureConfig.for_domain(args.domain, sample_rate=sr)
    frontend = UnifiedFrontend(cfg, domain=args.domain)
    feat = frontend(wave)
    np.save(args.output, feat)
    print(f"写出特征 {feat.shape} -> {args.output}")
    return 0


def _cmd_mask_demo(args: argparse.Namespace) -> int:
    cfg = MaskConfig(strategy=args.strategy, mask_ratio=args.ratio, seed=args.seed)
    masker = build_masker(cfg)
    result = masker((args.n_mels, args.n_frames))
    summary = {
        "strategy": args.strategy,
        "grid": [result.grid.n_freq, result.grid.n_time],
        "num_masked": result.num_masked,
        "mask_ratio": round(result.mask_ratio, 4),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0


def _cmd_pretrain(args: argparse.Namespace) -> int:
    from resona.models import torch_available

    if not torch_available():
        print("未检测到 torch，请先安装：pip install 'resona[torch]'")
        return 1

    import torch

    from resona.registry import build_model
    from resona.train import pretrain_contrastive, pretrain_mam

    batches = [torch.randn(args.batch_size, 1, 64, 96) for _ in range(args.steps)]
    if args.objective == "mam":
        model = build_model("mam")
        history = pretrain_mam(model, batches, epochs=1)
    else:
        model = build_model("contrastive")
        history = pretrain_contrastive(model, batches, epochs=1)
    print(f"目标={args.objective} 步数={len(history)} 末步损失={history[-1]:.4f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="resona", description="声学自监督表示学习工具包")
    parser.add_argument("--version", action="version", version=f"resona {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("info", help="打印环境信息").set_defaults(func=_cmd_info)

    p_feat = sub.add_parser("features", help="抽取统一前端特征")
    p_feat.add_argument("input", type=Path, help="输入 WAV 路径")
    p_feat.add_argument("output", type=Path, help="输出 .npy 路径")
    p_feat.add_argument("--domain", default="speech", choices=[d.value for d in Domain])
    p_feat.set_defaults(func=_cmd_features)

    p_mask = sub.add_parser("mask-demo", help="展示掩码策略")
    p_mask.add_argument("--strategy", default="random")
    p_mask.add_argument("--ratio", type=float, default=0.6)
    p_mask.add_argument("--n-mels", type=int, default=64)
    p_mask.add_argument("--n-frames", type=int, default=96)
    p_mask.add_argument("--seed", type=int, default=0)
    p_mask.set_defaults(func=_cmd_mask_demo)

    p_pre = sub.add_parser("pretrain", help="在随机数据上冒烟预训练")
    p_pre.add_argument("--objective", default="mam", choices=["mam", "contrastive"])
    p_pre.add_argument("--steps", type=int, default=3)
    p_pre.add_argument("--batch-size", type=int, default=4)
    p_pre.set_defaults(func=_cmd_pretrain)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
