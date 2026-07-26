"""钢盾智检消融实验 — 通过train_v2.py命令行调用P2/SmallObj"""
import os, sys, subprocess, json

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJ = os.path.join(ROOT, 'runs', 'ablation')
os.makedirs(PROJ, exist_ok=True)

GROUPS = [
    ('baseline',     ['--baseline']),
    ('p2',           ['--improved', '--p2']),
    ('smallobj',     ['--improved', '--smallobj']),
    ('p2_smallobj',  ['--improved', '--p2', '--smallobj']),
]

results = {}
for name, flags in GROUPS:
    print(f'\n{"="*50}')
    print(f'  ABLATION: {name}  flags={flags}')
    print(f'{"="*50}')

    cmd = [
        sys.executable, os.path.join(ROOT, 'train_v2.py'),
        '--model', 'yolo26x.pt',
        '--data', os.path.join(ROOT, 'dataset', 'steel_clean', 'data.yaml'),
        '--epochs', '80', '--imgsz', '1280', '--batch', '1',
        '--name', f'ablation_{name}',
    ] + flags

    ret = subprocess.run(cmd, cwd=ROOT)

    # Find best mAP from results.csv
    results_csv = os.path.join(ROOT, 'runs', 'train_v2', f'ablation_{name}', 'results.csv')
    best_mAP = 0
    if os.path.exists(results_csv):
        with open(results_csv) as f:
            for line in f:
                parts = line.strip().split(',')
                if len(parts) >= 9 and parts[0].isdigit():
                    mAP = float(parts[8]) if len(parts) > 8 else float(parts[7])
                    best_mAP = max(best_mAP, mAP)

    results[name] = best_mAP
    print(f'  {name}: best mAP50={best_mAP:.4f}')

    # Save incrementally
    with open(os.path.join(PROJ, 'ablation_results.json'), 'w') as f:
        json.dump(results, f, indent=2)

print('\n=== 消融实验完成 ===')
for k, v in results.items():
    print(f'  {k}: {v:.4f}')
