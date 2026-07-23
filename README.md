# cuda-lab

本地 CUDA 实验台：用编号目录做最小可跑训练冒烟测试。

## 结构

```
main.py          # 入口，调度到 001 / 002 / ...
001/             # TinyGPT 字符级语言模型
002/             # MNIST CNN
```

## 环境

- Windows / Python 3.12+
- NVIDIA GPU（本机验证：CUDA 12.8，torch cu128）
- [uv](https://github.com/astral-sh/uv) 管理各实验依赖

## 用法

```bash
# 001 TinyGPT
python main.py 001 env
python main.py 001 train --steps 3000
python main.py 001 gen --prompt "ROMEO:"

# 002 CNN (MNIST)
python main.py 002 env
python main.py 002 train --epochs 3
python main.py 002 predict -n 20
```

首次进入某实验目录可执行 `uv sync` 安装依赖。

## 约定

- 每个实验自包含：`run.py` + `pyproject.toml` + 可选 `.venv`
- 数据与权重默认不入库，本地训练后生成于 `data/`、`checkpoints/`
