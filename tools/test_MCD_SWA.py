import os
import sys
from copy import deepcopy

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import torch
import torch.nn.functional as F
import numpy as np
import time
from argparse import ArgumentParser
from torch.utils.data import DataLoader
from tqdm import tqdm
from thop import profile, clever_format  # 需要 pip install thop

# 引入你的基础库
import dataset_MCD as myDataLoader
import Transforms_MCD as myTransforms
from metric_tool import ConfuseMatrixMeter

# 引入 SOTA Refined 模型
from models.model import BasisCD
from tools.SWP import strip_thop_buffers

CANONICAL_DOMAINS = ('LEVIR', 'WHU', 'HT-CD', 'NIR', 'XiongAn')
DOMAIN_TO_ID = {name: idx for idx, name in enumerate(CANONICAL_DOMAINS)}


# ==========================================
# FLOPs & Params 计算函数 (新增)
# ==========================================
@torch.no_grad()
def measure_complexity(model, input_size=(1, 3, 256, 256), device='cuda'):
    """Count all model parameters and profile one image pair with THOP."""
    total_params = sum(p.numel() for p in model.parameters())
    t1 = torch.randn(input_size, device=device)
    t2 = torch.randn(input_size, device=device)
    d_id = torch.tensor(0, device=device)

    print("\n⚡ Measuring Complexity (FLOPs & Params)...")
    print(f"   Input Shape: {input_size}")
    print(f"   Total Params: {total_params:,} ({total_params / 1e6:.2f}M)")

    try:
        flops, _ = profile(deepcopy(model).eval(), inputs=(t1, t2, d_id), verbose=False)
        flops_str = clever_format(flops, "%.2f")
        print(f"   FLOPs (THOP): {flops_str}")
        return flops, total_params

    except Exception as e:
        print(f"⚠️ Failed to measure complexity: {e}")
        print("Tip: Ensure inputs match model forward signature.")
        return 0, total_params


# ==========================================
# FPS 测试函数
# ==========================================
@torch.no_grad()
def measure_fps(model, input_size=(1, 3, 256, 256), device='cuda', warm_up=50, loops=200):
    model.eval()
    dummy_t1 = torch.randn(input_size).to(device)
    dummy_t2 = torch.randn(input_size).to(device)
    # 使用 tensor 形式的 id，有些模型内部可能做了 .item()，这里兼容一下
    dummy_id = torch.tensor(0).to(device)

    print(f"\n⚡ Starting FPS Benchmark...")

    # Warm-up
    for _ in range(warm_up):
        _ = model(dummy_t1, dummy_t2, dummy_id)
    torch.cuda.synchronize()

    # Timing
    start_time = time.time()
    for _ in range(loops):
        _ = model(dummy_t1, dummy_t2, dummy_id)
    torch.cuda.synchronize()
    end_time = time.time()

    total_time = end_time - start_time
    fps = (input_size[0] * loops) / total_time

    print(f"✅ Benchmark Done!")
    print(f"   Batch Size: {input_size[0]}")
    print(f"   FPS: {fps:.2f} frames/sec")
    return fps

@torch.no_grad()
def measure_latency_ms(
    model,
    input_size=(1, 3, 256, 256),
    device="cuda",
    warm_up=50,
    loops=300,
    use_amp=False,
    percentiles=(50, 90, 95, 99),
):
    """
    Measure single-image inference latency (ms) for batch=1.
    Reports mean latency and percentile latencies.

    Notes:
    - Uses torch.cuda.Event for accurate GPU timing.
    - Synchronizes CUDA to ensure correct measurements.
    """
    assert input_size[0] == 1, "Latency measurement is intended for batch size = 1."

    model.eval()
    t1 = torch.randn(input_size).to(device)
    t2 = torch.randn(input_size).to(device)
    d_id = torch.tensor(0).to(device)

    # Warm-up (to stabilize kernels, caches, autotune)
    for _ in range(warm_up):
        if use_amp:
            with torch.cuda.amp.autocast():
                _ = model(t1, t2, d_id)
        else:
            _ = model(t1, t2, d_id)
    torch.cuda.synchronize()

    # Timing with CUDA events
    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)

    times_ms = np.zeros((loops,), dtype=np.float32)

    for i in range(loops):
        starter.record()
        if use_amp:
            with torch.cuda.amp.autocast():
                _ = model(t1, t2, d_id)
        else:
            _ = model(t1, t2, d_id)
        ender.record()
        torch.cuda.synchronize()
        times_ms[i] = starter.elapsed_time(ender)

    mean_ms = float(times_ms.mean())
    std_ms = float(times_ms.std())
    pcts = {p: float(np.percentile(times_ms, p)) for p in percentiles}

    print(f"\n⚡ Latency Benchmark (batch=1)")
    print(f"   Warm-up: {warm_up} iters | Measured: {loops} iters | AMP: {use_amp}")
    print(f"✅ Mean Latency: {mean_ms:.3f} ms  (std: {std_ms:.3f} ms)")
    for p in percentiles:
        print(f"   p{p}: {pcts[p]:.3f} ms")

    # Return dict for logging if you want
    out = {"mean_ms": mean_ms, "std_ms": std_ms}
    out.update({f"p{p}_ms": pcts[p] for p in percentiles})
    return out

# ==========================================
# 精度测试函数
# ==========================================
def test_dataset(model, loader, ds_name, ds_id):
    evaluator = ConfuseMatrixMeter(n_class=2)
    model.eval()

    pbar = tqdm(loader, desc=f"Testing {ds_name}", unit="batch")
    for batch in pbar:
        img, target = batch[:2]
        pre = img[:, 0:3].cuda()
        post = img[:, 3:6].cuda()

        with torch.no_grad():
            out, _, _ = model(pre, post, ds_id)
            prob = torch.sigmoid(out)

        pred = (prob > 0.5).long().cpu().numpy()
        gt = target.numpy()
        evaluator.update_cm(pr=pred, gt=gt)

    return evaluator.get_scores()


# ==========================================
# Main
# ==========================================
def main(args):
    if len(args.datasets) != len(args.dataset_roots):
        raise ValueError("--datasets and --dataset_roots must have the same length.")
    if len(set(args.datasets)) != len(args.datasets):
        raise ValueError(f"Duplicate dataset names in --datasets: {args.datasets}")
    unknown_domains = [name for name in args.datasets if name not in DOMAIN_TO_ID]
    if unknown_domains:
        raise ValueError(
            f"Unknown dataset name(s): {unknown_domains}. "
            f"Supported canonical domains: {CANONICAL_DOMAINS}"
        )

    if not args.speed_only:
        if not os.path.isfile(args.checkpoint):
            raise FileNotFoundError(
                f"Checkpoint not found: {args.checkpoint}. "
                "Provide a valid --checkpoint path (or pass --speed_only for FLOPs/FPS benchmarking)."
            )
        if not args.allow_partial:
            missing_domains = [name for name in CANONICAL_DOMAINS if name not in args.datasets]
            if missing_domains:
                raise ValueError(
                    f"Accuracy evaluation requires all five canonical domains {CANONICAL_DOMAINS}; "
                    f"missing: {missing_domains}. Pass --allow_partial to evaluate a subset."
                )
        for ds_name, ds_root in zip(args.datasets, args.dataset_roots):
            test_list = os.path.join(ds_root, "test", "list", "test.txt")
            if not os.path.isfile(test_list):
                raise FileNotFoundError(
                    f"Missing test split list for {ds_name}: {test_list}"
                )

    print(f"🚀 Loading Checkpoint: {args.checkpoint}")

    # 初始化模型（固定 5 域以匹配训练好的 DSBN / 概念偏置 / GRP 路由）
    model = BasisCD(num_datasets=len(CANONICAL_DOMAINS)).cuda()

    # 加载权重
    if os.path.isfile(args.checkpoint):
        checkpoint = torch.load(args.checkpoint, map_location='cpu')
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        model.load_state_dict(strip_thop_buffers(state_dict), strict=True)
        print("✅ Model loaded successfully.")
    else:
        print("⚠️ Checkpoint not found, using random init (--speed_only mode).")

    # ------------------------------------------
    # 1. 测试 FLOPs 和 Params
    # ------------------------------------------
    if args.test_complexity:
        measure_complexity(model, input_size=(1, 3, args.inHeight, args.inWidth))

    # ------------------------------------------
    # 2. 测试 FPS
    # ------------------------------------------
    if args.test_fps:
        measure_fps(model, input_size=(1, 3, args.inHeight, args.inWidth))  # Batch=1 Latency
        # measure_fps(model, input_size=(args.batch_size, 3, args.inHeight, args.inWidth)) # High Throughput
    # ------------------------------------------
    # 2.5 测试 Latency (ms)
    # ------------------------------------------
    if args.test_latency:
        # Batch=1 latency (ms); uses CUDA events for accurate GPU timing
        measure_latency_ms(
            model,
            input_size=(1, 3, args.inHeight, args.inWidth),
            device='cuda',
            warm_up=50,
            loops=300,
            use_amp=False  # 改 True 可以测 AMP 下的 latency
        )

    # 如果只测性能，可以退出
    if args.speed_only:
        return

    # ------------------------------------------
    # 3. 测试精度 (Accuracy)
    # ------------------------------------------
    mean = [0.485, 0.456, 0.406, 0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225, 0.229, 0.224, 0.225]
    test_transform = myTransforms.Compose([
        myTransforms.Normalize(mean=mean, std=std),
        myTransforms.Scale(args.inWidth, args.inHeight),
        myTransforms.ToTensor()
    ])

    print("\n" + "=" * 75)
    print(f"{'Dataset':<15} | {'Route':<5} | {'F1':<10} | {'IoU':<10} | {'Pre':<10} | {'Rec':<10}")
    print("-" * 75)

    f1_list = []
    for ds_name, ds_root in zip(args.datasets, args.dataset_roots):
        route_id = DOMAIN_TO_ID[ds_name]
        test_data = myDataLoader.Dataset("test", file_root=ds_root, transform=test_transform)
        if len(test_data) == 0:
            raise ValueError(f"Empty test dataset for {ds_name} at {ds_root}")
        loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=4)

        scores = test_dataset(model, loader, ds_name, route_id)
        f1 = float(scores['F1'])
        f1_list.append(f1)
        print(
            f"{ds_name:<15} | {route_id:<5} | {f1:.4f}     | {scores['IoU']:.4f}     | "
            f"{scores.get('precision', 0):.4f}     | {scores.get('recall', 0):.4f}"
        )

    avg_f1 = float(np.mean(f1_list))
    h_f1 = float(len(f1_list) / np.sum([1.0 / max(v, 1e-12) for v in f1_list]))
    min_f1 = float(np.min(f1_list))
    print("-" * 75)
    print(f"{'Avg. F1':<15} | {'-':<5} | {avg_f1:.4f}")
    print(f"{'H-F1':<15} | {'-':<5} | {h_f1:.4f}")
    print(f"{'Min. F1':<15} | {'-':<5} | {min_f1:.4f}")
    print("=" * 75)


if __name__ == '__main__':
    parser = ArgumentParser()
    parser.add_argument('--checkpoint', type=str,
                        default='./checkpoints/basiscd_main/finetune/swa_best_model.pth')

    # 开关
    parser.add_argument('--test_fps', action='store_true', default=True, help='Measure FPS')
    parser.add_argument('--test_complexity', action='store_true', default=True, help='Measure FLOPs/Params')
    parser.add_argument('--speed_only', action='store_true', default=False, help='Skip accuracy test')
    parser.add_argument('--allow_partial', action='store_true', default=False,
                        help='Allow evaluating a subset of the five canonical domains')
    parser.add_argument('--test_latency', action='store_true', default=True,
                        help='Measure Latency (ms) with CUDA events')

    # 数据集
    parser.add_argument('--datasets', nargs='+', default=["LEVIR", "WHU", "HT-CD", "NIR", "XiongAn"])
    parser.add_argument('--dataset_roots', nargs='+',
                        default=[
        './data/LEVIR-CD',
        './data/WHU-CD',
        './data/HTCD',
        './data/VisNIR-HCD',
        './data/XiongAn',
    ])

    parser.add_argument('--inWidth', type=int, default=256)
    parser.add_argument('--inHeight', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=32)
    args = parser.parse_args()
    main(args)
