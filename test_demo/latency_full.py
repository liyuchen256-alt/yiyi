#!/usr/bin/env python3
"""Stage P: Full-chain latency benchmark (GPU FP16 + CPU ONNX)."""
import os, sys, time, json, argparse
import numpy as np

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT)
import cfg

OUTPUT = "output/latency_full.json"

def benchmark_gpu(num_runs=1000):
    """Benchmark GPU inference chain."""
    import torch
    from engine.inference_engine import DefectInferEngine
    import cv2

    engine = DefectInferEngine(weight_path=os.path.join(cfg.WEIGHT_SAVE_DIR, cfg.ORIGIN_WEIGHT_NAME))
    img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

    # Warm-up
    for _ in range(10):
        engine.infer(img, "warmup")

    times = []
    for i in range(num_runs):
        t0 = time.perf_counter()
        result = engine.infer(img, f"bench_{i}")
        elapsed_ms = (time.perf_counter() - t0) * 1000
        times.append(elapsed_ms)

    times = np.array(times)
    return {
        "device": "GPU (FP16 AMP)",
        "runs": num_runs,
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "p99_ms": round(float(np.percentile(times, 99)), 2),
        "mean_ms": round(float(times.mean()), 2),
        "std_ms": round(float(times.std()), 2),
        "fps": round(1000.0 / times.mean(), 1),
    }


def benchmark_cpu_onnx(num_runs=100):
    """Benchmark CPU ONNX inference."""
    # Try to use ONNX model
    onnx_path = os.path.join(cfg.WEIGHT_SAVE_DIR, cfg.QUANT_WEIGHT_NAME)
    if not os.path.exists(onnx_path):
        return {"status": "SKIPPED", "reason": f"ONNX model not found: {onnx_path}"}

    import onnxruntime as ort
    import cv2, torch

    session = ort.InferenceSession(onnx_path)
    img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)

    # Preprocess (consistent with YOLO)
    def preprocess(img):
        img = cv2.resize(img, (640, 640))
        img = img.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
        return img

    input_tensor = preprocess(img)
    input_name = session.get_inputs()[0].name

    # Warm-up
    for _ in range(5):
        session.run(None, {input_name: input_tensor})

    times = []
    for i in range(num_runs):
        t0 = time.perf_counter()
        session.run(None, {input_name: input_tensor})
        elapsed_ms = (time.perf_counter() - t0) * 1000
        times.append(elapsed_ms)

    times = np.array(times)
    return {
        "device": "CPU (ONNX)",
        "runs": num_runs,
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "p99_ms": round(float(np.percentile(times, 99)), 2),
        "mean_ms": round(float(times.mean()), 2),
        "std_ms": round(float(times.std()), 2),
        "fps": round(1000.0 / times.mean(), 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=200, help="Number of runs (default 200)")
    args = parser.parse_args()

    print("=" * 60)
    print("  Full-Chain Latency Benchmark")
    print("=" * 60)

    results = {}

    # GPU
    print("\n[GPU Benchmark]...")
    try:
        results["gpu"] = benchmark_gpu(args.runs)
        print(f"  P50={results['gpu']['p50_ms']}ms, P95={results['gpu']['p95_ms']}ms, FPS={results['gpu']['fps']}")
    except Exception as e:
        results["gpu"] = {"status": "FAILED", "error": str(e)}
        print(f"  FAILED: {e}")

    # CPU ONNX
    print("\n[CPU ONNX Benchmark]...")
    try:
        results["cpu_onnx"] = benchmark_cpu_onnx(args.runs)
        if "status" in results["cpu_onnx"]:
            print(f"  SKIPPED: {results['cpu_onnx']['reason']}")
        else:
            print(f"  P50={results['cpu_onnx']['p50_ms']}ms, FPS={results['cpu_onnx']['fps']}")
    except Exception as e:
        results["cpu_onnx"] = {"status": "FAILED", "error": str(e)}
        print(f"  FAILED: {e}")

    os.makedirs("output", exist_ok=True)
    json.dump(results, open(OUTPUT, "w"), indent=2)
    print(f"\nSaved: {OUTPUT}")


if __name__ == "__main__":
    main()
