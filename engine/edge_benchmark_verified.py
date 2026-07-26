#!/usr/bin/env python3
"""ONNX CPU benchmark for edge deployment verification."""
import os, sys, time, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cfg

def benchmark_onnx_cpu():
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed. pip install onnxruntime")
        return None
    onnx_path = os.path.join(cfg.WEIGHT_SAVE_DIR, "baseline.onnx")
    if not os.path.exists(onnx_path):
        print("No ONNX model. Run: python engine/export_onnx.py")
        return None
    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    dummy = np.random.randn(1, 3, 640, 640).astype(np.float32)
    for _ in range(20):
        session.run(None, {input_name: dummy})
    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        session.run(None, {input_name: dummy})
        times.append((time.perf_counter() - t0) * 1000)
    times = np.array(times)
    result = {
        "framework": "ONNX Runtime CPU",
        "model_size_mb": round(os.path.getsize(onnx_path) / 1024 / 1024, 2),
        "avg_ms": round(np.mean(times), 1),
        "p95_ms": round(np.percentile(times, 95), 1),
        "min_ms": round(np.min(times), 1),
        "max_ms": round(np.max(times), 1),
        "fps": round(1000 / np.mean(times), 0),
        "requirement_ms": cfg.MAX_ALLOW_INFER_MS,
        "verdict": "PASS" if np.mean(times) < cfg.MAX_ALLOW_INFER_MS else "FAIL",
    }
    return result

if __name__ == "__main__":
    result = benchmark_onnx_cpu()
    if result:
        save_path = os.path.join(cfg.PROJECT_ROOT, "output", "edge_deployment_verified.json")
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2)
        print(f"ONNX CPU: {result['avg_ms']}ms avg, {result['p95_ms']}ms P95, {result['fps']} FPS")
        print(f"Verdict: {result['verdict']} -> {save_path}")
