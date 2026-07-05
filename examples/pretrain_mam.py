"""掩码声学建模的最小预训练示例。

在随机谱图上跑几步，观察损失是否下降。需要安装 torch 可选依赖。
运行：``python examples/pretrain_mam.py``
"""

from resona.models.backend import torch_available


def main() -> None:
    if not torch_available():
        print("未检测到 torch，请先安装：pip install 'resona[torch]'")
        return

    import torch

    from resona.registry import build_model
    from resona.train import pretrain_mam
    from resona.utils.seed import seed_everything

    seed_everything(0)
    model = build_model("mam")
    batches = [torch.randn(8, 1, 64, 96) for _ in range(8)]
    history = pretrain_mam(model, batches, epochs=2, mask_ratio=0.6)

    print(f"共 {len(history)} 步")
    print(f"首步损失: {history[0]:.4f}")
    print(f"末步损失: {history[-1]:.4f}")


if __name__ == "__main__":
    main()
