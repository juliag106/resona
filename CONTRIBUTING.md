# 贡献指南

感谢你对 resona 感兴趣。项目还在早期，任何 issue、讨论、PR 都欢迎。

## 开发环境

推荐用 [uv](https://github.com/astral-sh/uv) 或 venv：

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
# 若要跑 torch 后端的测试
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

安装 pre-commit 钩子：

```bash
pip install pre-commit
pre-commit install
```

## 提交前自查

CI 会跑这几项，本地先过一遍能省来回：

```bash
ruff check .
ruff format --check .
mypy
pytest -q
```

## 约定

- 代码风格由 ruff 统一，行宽 100，不要手动调格式。
- 公开函数写类型注解与简短 docstring；注释解释「为什么」，而非复述代码。
- 新功能请配套测试。信号处理相关的改动尽量给一个能对拍的数值用例。
- 提交信息不强制某种格式，但请让每个 commit 只做一件事，便于回溯。

## 提 PR

1. 从 `main` 切分支。
2. 保持改动聚焦，必要时更新文档与 `CHANGELOG.md`。
3. 描述清楚动机与做法，关联相关 issue。

## 行为准则

参与本项目即表示你同意遵守 [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)。
