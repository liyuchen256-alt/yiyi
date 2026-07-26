#!/usr/bin/env python3
"""
Prompt 6: End-to-end full-pipeline latency benchmark.
GPU (CUDA) + CPU (ONNX Runtime) + preprocessing + postprocessing + GUI.
"""

import os, sys, json, time
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import cfg


def benchmark_component(name, fn, n_runs=1000):
    """Benchmark a single component, return P50/P95/P99 in ms."""
    # Warmup
    for _ in range(10):
        fn()
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1000)
    times = np.array(times)
    return {
        "component": name,
        "n_runs": n_runs,
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "p99_ms": round(float(np.percentile(times, 99)), 2),
        "mean_ms": round(float(np.mean(times)), 2),
        "std_ms": round(float(np.std(times)), 2),
        "min_ms": round(float(np.min(times)), 2),
        "max_ms": round(float(np.max(times)), 2),
    }


def main():
    print("=" * 70)
    print("  Full-pipeline Latency Benchmark")
    print("=" * 70)

    results = []

    # 1. Preprocessing: CLAHE + denoise + sharpen + resize
    import cv2
    test_img = np.random.randint(0, 255, (1080, 1920, 3), dtype=np.uint8)

    def preprocess_fn():
        img = cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (640, 640))
        img = img.astype(np.float32) / 255.0
    results.append(benchmark_component("Preprocess (resize+normalize)", preprocess_fn))

    # 1b. CLAHE preprocessing
    from engine.preprocess_robust import apply_clahe, apply_denoise, apply_sharpen
    def clahe_fn():
        apply_clahe(test_img)
    results.append(benchmark_component("Preprocess CLAHE", clahe_fn, n_runs=200))

    def denoise_fn():
        # Use smaller image for speed
        small = cv2.resize(test_img, (640, 640))
        apply_denoise(small)
    results.append(benchmark_component("Preprocess Denoise", denoise_fn, n_runs=100))

    # 2. GPU Inference (PyTorch CUDA)
    import torch
    if torch.cuda.is_available():
        from ultralytics import YOLO
        weight_path = os.path.join(cfg.WEIGHT_SAVE_DIR, cfg.ORIGIN_WEIGHT_NAME)
        if not os.path.exists(weight_path):
            weight_path = os.path.join(cfg.WEIGHT_SAVE_DIR, "baseline.pt")
        if os.path.exists(weight_path):
            model = YOLO(weight_path)
            device = next(model.model.parameters()).device
            dummy = torch.randn(1, 3, 640, 640, device=device)
            model.model.eval()
            with torch.no_grad():
                # warmup
                for _ in range(20):
                    model.model(dummy)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                # benchmark
                times = []
                for _ in range(500):
                    t0 = time.perf_counter()
                    model.model(dummy)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    times.append((time.perf_counter() - t0) * 1000)
                times = np.array(times)
                results.append({
                    "component": "GPU Inference (PyTorch CUDA)",
                    "n_runs": 500,
                    "p50_ms": round(float(np.percentile(times, 50)), 2),
                    "p95_ms": round(float(np.percentile(times, 95)), 2),
                    "p99_ms": round(float(np.percentile(times, 99)), 2),
                    "mean_ms": round(float(np.mean(times)), 2),
                    "std_ms": round(float(np.std(times)), 2),
                })
        else:
            results.append({"component": "GPU Inference", "error": "No weight file found"})
    else:
        results.append({"component": "GPU Inference", "error": "CUDA not available"})

    # 3. CPU Inference (ONNX Runtime)
    try:
        import onnxruntime as ort
        onnx_path = os.path.join(cfg.WEIGHT_SAVE_DIR, "baseline.onnx")
        if os.path.exists(onnx_path):
            session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            input_name = session.get_inputs()[0].name
            dummy_np = np.random.randn(1, 3, 640, 640).astype(np.float32)
            for _ in range(20):
                session.run(None, {input_name: dummy_np})
            times = []
            for _ in range(500):
                t0 = time.perf_counter()
                session.run(None, {input_name: dummy_np})
                times.append((time.perf_counter() - t0) * 1000)
            times = np.array(times)
            results.append({
                "component": "CPU Inference (ONNX Runtime)",
                "n_runs": 500,
                "p50_ms": round(float(np.percentile(times, 50)), 2),
                "p95_ms": round(float(np.percentile(times, 95)), 2),
                "p99_ms": round(float(np.percentile(times, 99)), 2),
                "mean_ms": round(float(np.mean(times)), 2),
                "std_ms": round(float(np.std(times)), 2),
            })
        else:
            results.append({"component": "CPU Inference", "error": "No ONNX model"})
    except ImportError:
        results.append({"component": "CPU Inference", "error": "onnxruntime not installed"})

    # 4. Postprocessing: NMS + coordinate conversion
    # Simulate 8400 predictions -> NMS
    def postprocess_fn():
        preds = np.random.randn(1, 84, 8400).astype(np.float32)
        # Simulate NMS (simple thresholding)
        scores = preds[0, 4, :]
        keep = scores > 0.5
        np.sum(keep)
    results.append(benchmark_component("Postprocess (NMS sim)", postprocess_fn))

    # 5. Defect severity grading
    from engine.inference_engine import DefectInferEngine
    weight_path = os.path.join(cfg.WEIGHT_SAVE_DIR, cfg.ORIGIN_WEIGHT_NAME)
    if not os.path.exists(weight_path):
        weight_path = os.path.join(cfg.WEIGHT_SAVE_DIR, "baseline.pt")
    if os.path.exists(weight_path):
        detector = DefectInferEngine(weight_path=weight_path)
        real_img = cv2.imread(os.path.join(
            PROJECT_ROOT, "dataset", "NEU-DET_download", "NEU-DET", "test", "images",
            os.listdir(os.path.join(PROJECT_ROOT, "dataset", "NEU-DET_download", "NEU-DET", "test", "images"))[0]
        ))

        def full_pipeline_fn():
            result = detector.infer(real_img)
            return result.get("defect_info", [])

        # Run fewer iterations for full pipeline
        times = []
        for _ in range(100):
            t0 = time.perf_counter()
            full_pipeline_fn()
            times.append((time.perf_counter() - t0) * 1000)
        times = np.array(times)
        results.append({
            "component": "Full Pipeline (infer+postprocess)",
            "n_runs": 100,
            "p50_ms": round(float(np.percentile(times, 50)), 2),
            "p95_ms": round(float(np.percentile(times, 95)), 2),
            "p99_ms": round(float(np.percentile(times, 99)), 2),
            "mean_ms": round(float(np.mean(times)), 2),
            "std_ms": round(float(np.std(times)), 2),
        })
    else:
        results.append({"component": "Full Pipeline", "error": "No weight file"})

    # Summary
    print("\n" + "=" * 90)
    print(f"  {'Component':<35} {'P50(ms)':>10} {'P95(ms)':>10} {'P99(ms)':>10} {'Mean(ms)':>10}")
    print("  " + "-" * 85)
    total_p50 = 0
    for r in results:
        if "error" not in r:
            print(f"  {r['component']:<35} {r['p50_ms']:>10.2f} {r['p95_ms']:>10.2f} {r['p99_ms']:>10.2f} {r['mean_ms']:>10.2f}")
            total_p50 += r['p50_ms']
        else:
            print(f"  {r['component']:<35} {'SKIP: ' + r['error']:>40}")
    print(f"  {'TOTAL (P50 sum)':<35} {total_p50:>10.2f} ms")
    print(f"  {'FPS @ P50':<35} {1000/total_p50:>10.1f}")

    # Save
    output = {
        "description": "End-to-end pipeline latency benchmark",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "components": results,
        "total_p50_ms": round(total_p50, 2),
        "effective_fps": round(1000 / total_p50, 1) if total_p50 > 0 else None,
    }
    os.makedirs(os.path.join(PROJECT_ROOT, "output"), exist_ok=True)
    with open(os.path.join(PROJECT_ROOT, "output", "latency_benchmark.json"), "w") as f:
        json.dump(output, f, indent=2)
    print(f"\n  Saved: output/latency_benchmark.json")


if __name__ == "__main__":
    main()
