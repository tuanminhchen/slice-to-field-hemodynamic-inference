#!/usr/bin/env bash
# 为 RTX 4070 安装带 CUDA 的 PyTorch（必须卸掉 +cpu 轮子后再装 cu124/cu121）。
# 前提：nvidia-smi 正常。

set -euo pipefail
cd "$(dirname "$0")"

echo "=== 1) 检查驱动 ==="
if ! command -v nvidia-smi &>/dev/null; then
  echo "未找到 nvidia-smi，请先安装 NVIDIA 驱动。"
  exit 1
fi
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

echo ""
echo "=== 2) 当前 torch（安装前）==="
python3 -c "import torch; print(torch.__version__, 'cuda?', torch.cuda.is_available())" 2>/dev/null || echo "(尚未安装 torch)"

PIP=(python3 -m pip)
EXTRA=(--user --break-system-packages)

echo ""
echo "=== 3) 强制卸载旧 torch（含 CPU 版）==="
# PEP 668 环境需加 --break-system-packages，否则卸载可能失败并留下 +cpu 轮子
python3 -m pip uninstall -y torch torchvision torchaudio --break-system-packages || true

echo ""
echo "=== 4) 从 PyTorch CUDA 索引重装（无缓存，避免沿用旧 wheel）==="
if "${PIP[@]}" install "${EXTRA[@]}" --no-cache-dir --force-reinstall torch \
  --index-url https://download.pytorch.org/whl/cu124; then
  echo "已使用 cu124 安装。"
else
  echo "cu124 失败，尝试 cu121 ..."
  "${PIP[@]}" install "${EXTRA[@]}" --no-cache-dir --force-reinstall torch \
    --index-url https://download.pytorch.org/whl/cu121
fi

echo ""
echo "=== 5) 验证 ==="
python3 << 'PY'
import torch
v = torch.__version__
ok = torch.cuda.is_available()
print("torch.__version__ =", v)
print("torch.cuda.is_available() =", ok)
if ok:
    print("GPU 0 =", torch.cuda.get_device_name(0))
else:
    print()
    print("仍为 CPU 或无 CUDA。常见原因：")
    print("  • Python 3.13 可能没有官方 cu124/cu121 轮子 → 请用 Python 3.12 建 venv 再执行本脚本")
    print("  • 或改用 conda: conda install pytorch pytorch-cuda=12.4 -c pytorch -c nvidia")
PY
