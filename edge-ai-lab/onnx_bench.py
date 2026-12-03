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
