import argparse
from copy import copy
import glob
import json
import os
import torch


def strip_thop_buffers(state_dict):
    """Remove legacy profiler counters without discarding model buffers."""
    cleaned = copy(state_dict)
    for key in state_dict:
        if key.rsplit('.', 1)[-1] in ('total_ops', 'total_params'):
            del cleaned[key]
    return cleaned


def average_checkpoints(ckpt_paths, output_path):
    if not ckpt_paths:
        raise ValueError("No checkpoint paths provided for averaging.")

    print(f"Averaging {len(ckpt_paths)} checkpoints...")

    avg_state_dict = {}

    base_ckpt = torch.load(ckpt_paths[0], map_location='cpu')
    base_state_dict = base_ckpt['model_state_dict'] if isinstance(base_ckpt, dict) and 'model_state_dict' in base_ckpt else base_ckpt
    base_state_dict = strip_thop_buffers(base_state_dict)
    keys = list(base_state_dict.keys())

    for k in keys:
        if base_state_dict[k].is_floating_point():
            avg_state_dict[k] = base_state_dict[k].clone()
        else:
            avg_state_dict[k] = base_state_dict[k]

    for path in ckpt_paths[1:]:
        print(f"Adding {os.path.basename(path)}")
        ckpt = torch.load(path, map_location='cpu')
        state = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
        state = strip_thop_buffers(state)

        for k in keys:
            if avg_state_dict[k].is_floating_point():
                avg_state_dict[k] += state[k]

    for k in keys:
        if avg_state_dict[k].is_floating_point():
            avg_state_dict[k] /= len(ckpt_paths)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    print(f"Saving averaged model to {output_path}")
    torch.save(avg_state_dict, output_path)


def resolve_top_k_checkpoints(result_dir, manifest_path=None, expected_num=5):
    if not os.path.isdir(result_dir):
        raise FileNotFoundError(f"Result directory not found: {result_dir}")

    default_manifest = os.path.join(result_dir, "top5_checkpoints.json")
    manifest_to_use = manifest_path if manifest_path else (default_manifest if os.path.isfile(default_manifest) else None)

    if manifest_to_use:
        if not os.path.isfile(manifest_to_use):
            raise FileNotFoundError(f"Top-K manifest not found: {manifest_to_use}")
        with open(manifest_to_use, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        entries = manifest.get("checkpoints", [])
        ckpts = [os.path.join(result_dir, item["filename"]) for item in entries]
        missing = [p for p in ckpts if not os.path.isfile(p)]
        if missing:
            raise FileNotFoundError(f"Checkpoint(s) listed in {manifest_to_use} not found: {missing}")
        if expected_num > 0 and len(ckpts) != expected_num:
            raise ValueError(
                f"Expected {expected_num} checkpoints in {manifest_to_use}, found {len(ckpts)}: "
                f"{[os.path.basename(p) for p in ckpts]}"
            )
        print(f"Loaded {len(ckpts)} Top-K checkpoints from manifest: {manifest_to_use}")
        return ckpts

    pattern = os.path.join(result_dir, "epoch_*_avg_*.pth")
    ckpts = sorted(glob.glob(pattern))
    if expected_num > 0 and len(ckpts) != expected_num:
        raise ValueError(
            f"Expected exactly {expected_num} checkpoints matching {pattern}, "
            f"but found {len(ckpts)}: {[os.path.basename(p) for p in ckpts]}. "
            "Clean stale checkpoints from the directory or provide --manifest top5_checkpoints.json."
        )
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints matching {pattern}")
    return ckpts


def main():
    parser = argparse.ArgumentParser(description="Average Top-K BasisCD checkpoints (SWA).")
    parser.add_argument(
        "--result-dir",
        type=str,
        default="./checkpoints/basiscd_main",
        help="Directory containing Stage-1 Top-5 checkpoints (and optional top5_checkpoints.json).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for averaged checkpoint (default: <result-dir>/swa_best_model.pth).",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Optional explicit path to top5_checkpoints.json.",
    )
    parser.add_argument(
        "--expected-num",
        type=int,
        default=5,
        help="Expected number of checkpoints to average (default: 5; set <=0 to skip count check).",
    )
    args = parser.parse_args()

    output_path = args.output or os.path.join(args.result_dir, "swa_best_model.pth")
    ckpts = resolve_top_k_checkpoints(
        result_dir=args.result_dir,
        manifest_path=args.manifest,
        expected_num=args.expected_num,
    )
    average_checkpoints(ckpts, output_path)


if __name__ == '__main__':
    main()
