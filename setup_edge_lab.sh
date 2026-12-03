#!/usr/bin/env bash
set -e

PROJECT_DIR="edge-ai-lab"
if [ "$(basename "$PWD")" != "$PROJECT_DIR" ]; then
  mkdir -p "$PROJECT_DIR"
  cd "$PROJECT_DIR"
fi

echo "正在创建端侧 AI 实验项目，目录: $(pwd)"

# 1. 依赖文件
cat << 'EOF_REQ' > requirements.txt
torch
onnx
onnxscript
onnxruntime
numpy
openai
python-dotenv
EOF_REQ

# 2. 实验一：PyTorch -> ONNX -> INT8 量化加速对比脚本
cat << 'EOF_ONNX' > onnx_bench.py
import inspect
import os
import time

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import QuantType, quantize_dynamic


class TinyEdgeNet(nn.Module):
    """模拟端侧部署的轻量级神经网络（含线性层、激活层、归一化层）"""
    def __init__(self, dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, 16),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def bench_torch(model: nn.Module, x: torch.Tensor, runs: int = 100) -> tuple[float, np.ndarray]:
    with torch.no_grad():
        for _ in range(15):  # Warmup 预热，避免冷启动影响测试
            _ = model(x)
        t0 = time.perf_counter()
        out = None
        for _ in range(runs):
            out = model(x)
        avg_ms = (time.perf_counter() - t0) / runs * 1000
    return avg_ms, out.numpy()


def bench_ort(onnx_path: str, x_np: np.ndarray, runs: int = 100) -> tuple[float, np.ndarray]:
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    for _ in range(15):  # Warmup 预热
        _ = sess.run(None, {input_name: x_np})
    t0 = time.perf_counter()
    out = None
    for _ in range(runs):
        out = sess.run(None, {input_name: x_np})[0]
    avg_ms = (time.perf_counter() - t0) / runs * 1000
    return avg_ms, out


def main():
    torch.manual_seed(42)
    model = TinyEdgeNet(dim=512).eval()
    dummy_input = torch.randn(1, 128, 512)
    x_np = dummy_input.numpy()

    fp32_path = "edge_model_fp32.onnx"
    int8_path = "edge_model_int8.onnx"

    print("1. 正在将 PyTorch 模型导出为 ONNX (FP32)...")
    export_kwargs = dict(
        input_names=["input"],
        output_names=["output"],
        opset_version=14,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model, dummy_input, fp32_path, **export_kwargs)

    print("2. 正在使用 ONNX Runtime 对模型进行 INT8 动态量化...")
    quantize_dynamic(
        model_input=fp32_path,
        model_output=int8_path,
        weight_type=QuantType.QUInt8,
    )

    fp32_mb = os.path.getsize(fp32_path) / (1024 * 1024)
    int8_mb = os.path.getsize(int8_path) / (1024 * 1024)

    print("3. 正在进行端侧 CPU 推理压测 (各跑 100 次取平均耗时)...")
    t_torch, out_torch = bench_torch(model, dummy_input)
    t_ort_fp32, out_fp32 = bench_ort(fp32_path, x_np)
    t_ort_int8, out_int8 = bench_ort(int8_path, x_np)

    err_fp32 = float(np.max(np.abs(out_torch - out_fp32)))
    err_int8 = float(np.max(np.abs(out_torch - out_int8)))

    print("\n================ 端侧推理性能对比报告 ================")
    print(f"模型体积对比 | FP32: {fp32_mb:.2f} MB  -->  INT8 量化后: {int8_mb:.2f} MB (压缩率: {fp32_mb/int8_mb:.2f}x)")
    print(f"PyTorch 原生 | 平均耗时: {t_torch:.3f} ms")
    print(f"ORT (FP32)   | 平均耗时: {t_ort_fp32:.3f} ms  | 相对 PyTorch 加速: {t_torch/t_ort_fp32:.2f}x | 最大误差: {err_fp32:.6f}")
    print(f"ORT (INT8)   | 平均耗时: {t_ort_int8:.3f} ms  | 相对 PyTorch 加速: {t_torch/t_ort_int8:.2f}x | 最大误差: {err_int8:.4f}")
    print("======================================================")


if __name__ == "__main__":
    main()
EOF_ONNX

# 3. 实验二：端云协同路由演示脚本 (本地 llama.cpp + 云端 DeepSeek)
cat << 'EOF_ROUTER' > edge_cloud_router.py
import os
import re
import time
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

# 端侧本地 llama.cpp 服务地址（OpenAI 兼容接口）
EDGE_CLIENT = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="local-llama-cpp")
# 云端大模型地址（可选，填了 Key 就能走云端）
CLOUD_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
CLOUD_CLIENT = OpenAI(base_url="https://api.deepseek.com", api_key=CLOUD_KEY or "placeholder")


def should_route_to_edge(query: str) -> tuple[bool, str]:
    """端边云协同路由策略：含敏感隐私或短平快日常问答走端侧，复杂深度推理走云端"""
    # 1. 隐私保护：检测手机号/身份证等敏感字段，数据不出端
    if re.search(r"1[3-9]\d{9}", query) or any(k in query for k in ["密码", "身份证", "隐私", "本地"]):
        return True, "命中隐私保护策略（数据不出本地）"
    # 2. 低延迟/降本：短问题直接端侧本地秒回，零 API 成本
    if len(query) <= 20 and not any(k in query for k in ["架构", "对比", "详细分析", "方案"]):
        return True, "命中轻量级短问答策略（低延迟、零成本）"
    return False, "复杂推理任务（调度云端大模型）"


def chat(query: str):
    use_edge, reason = should_route_to_edge(query)
    print(f"\n用户提问: {query}")
    print(f"路由决策: {'[端侧 llama.cpp]' if use_edge else '[云端 DeepSeek]'} -> 原因: {reason}")

    t0 = time.perf_counter()
    if use_edge:
        try:
            resp = EDGE_CLIENT.chat.completions.create(
                model="local-qwen",
                messages=[{"role": "user", "content": query}],
                max_tokens=150,
                temperature=0.3,
            )
            ms = (time.perf_counter() - t0) * 1000
            print(f"端侧回复 ({ms:.0f} ms): {resp.choices[0].message.content.strip()}")
        except Exception as e:
            print(f"❌ 端侧连接失败（请确认已启动 llama-server 8088 端口）: {e}")
    else:
        if not CLOUD_KEY:
            print("ℹ️ 未配置 DEEPSEEK_API_KEY，此处演示路由到云端分支（可在 .env 中配置后实测）")
            return
        resp = CLOUD_CLIENT.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": query}],
            max_tokens=300,
        )
        ms = (time.perf_counter() - t0) * 1000
        print(f"云端回复 ({ms:.0f} ms): {resp.choices[0].message.content.strip()}")


if __name__ == "__main__":
    print("=== 端边云协同 AI 路由演示 ===")
    chat("你好，介绍一下你自己")
    chat("我的手机号是13800138000，帮我查下隐私保护说明")
    chat("请详细分析并对比端侧大模型量化部署和云端推理架构的优缺点")
EOF_ROUTER

# 4. 创建虚拟环境并安装依赖（优先用 Python 3.12 保证框架兼容性）
PY_BIN=$(command -v python3.12 || command -v python3)
echo "使用 Python: $($PY_BIN --version)"

if [ ! -d ".venv" ]; then
  "$PY_BIN" -m venv .venv
fi

.venv/bin/python -m pip install --upgrade pip -q
.venv/bin/python -m pip install -r requirements.txt

echo ""
echo "✅ edge-ai-lab 搭建完成！"
echo "现在可直接运行实验一："
echo "  cd edge-ai-lab && .venv/bin/python onnx_bench.py"
