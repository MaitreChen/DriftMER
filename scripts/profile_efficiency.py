import argparse
import csv
import importlib.util
import sys
import time
import subprocess
import psutil
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from driftmer.v1 import HyperDriftMER


def count_params(module):
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable


def mb(value):
    return value / (1024.0 * 1024.0)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_memory(device):
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def peak_memory(device):
    if device.type != "cuda":
        return ""
    return mb(torch.cuda.max_memory_allocated(device))


def measure(fn, device, warmup, iters):
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        sync(device)
        reset_memory(device)
        start = time.perf_counter()
        for _ in range(iters):
            fn()
        sync(device)
        elapsed = (time.perf_counter() - start) * 1000.0 / iters
    return elapsed, peak_memory(device)


def profile_flops(fn, device):
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    try:
        with torch.no_grad(), torch.profiler.profile(activities=activities, with_flops=True) as prof:
            fn()
        return sum(evt.flops for evt in prof.key_averages() if evt.flops is not None)
    except Exception:
        return None


def load_unet(hyperdiff_root, filename):
    root = Path(hyperdiff_root)
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "trains" / "singleTask" / "model"))
    module_path = root / "trains" / "singleTask" / "model" / filename
    spec = importlib.util.spec_from_file_location(module_path.stem, module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.UNetModel


def make_hyperdrift_inputs(batch, seq, device):
    return {
        "text": torch.randn(batch, seq, 1024, device=device),
        "audio": torch.randn(batch, seq, 512, device=device),
        "video": torch.randn(batch, seq, 1024, device=device),
        "speaker": torch.randint(0, 2, (batch, seq), device=device),
        "lengths": torch.full((batch,), seq, dtype=torch.long, device=device),
        "mask": torch.ones(batch, seq, 3, device=device),
    }


def profile_hyperdrift(args, device, task, num_classes, proj_dim, hidden_dim):
    model = HyperDriftMER(num_classes, proj_dim=proj_dim, hidden_dim=hidden_dim, dropout=0.0).to(device).eval()
    inputs = make_hyperdrift_inputs(args.batch_size, args.seq_len, device)
    missing_mask = inputs["mask"].clone()
    if args.missing_rate > 0:
        missing_mask[:, :, 0] = 0.0
    inputs["mask"] = missing_mask

    def forward():
        return model(
            inputs["text"],
            inputs["audio"],
            inputs["video"],
            inputs["speaker"],
            inputs["lengths"],
            inputs["mask"],
            args.theta_alpha,
        )["hybrid"]

    params, trainable = count_params(model)
    ms, mem = measure(forward, device, args.warmup, args.iters)
    flops = profile_flops(forward, device)
    return {
        "method": f"Ours-HyperDrift-{task}",
        "device": str(device),
        "batch_size": args.batch_size,
        "kind": "one_step_full_model",
        "num_classes": num_classes,
        "single_module_params": params,
        "params_total": params,
        "params_trainable": trainable,
        "forward_calls_per_sample": 1,
        "inference_ms_per_batch": ms,
        "inference_ms_per_sample": ms / args.batch_size,
        "estimated_sampling_ms_per_batch": ms,
        "estimated_sampling_ms_per_sample": ms / args.batch_size,
        "samples_per_second": 1000.0 * args.batch_size / ms,
        "peak_memory_mb": mem,
        "profiled_flops_per_batch": flops if flops is not None else "",
        "effective_flops_per_sample": (flops / args.batch_size) if flops is not None else "",
        "relative_latency_vs_hyperdrift": "",
        "notes": "One forward pass includes condition block, latent drift, pattern/evidence heads, and confidence gate.",
    }


def profile_diffusion_unet(args, device, label_num, condition_dim, filename, name, steps):
    UNetModel = load_unet(args.hyperdiff_root, filename)
    model = UNetModel(label_num=label_num).to(device).eval()
    x = torch.randn(args.batch_size, args.diffusion_channels, args.diffusion_len, device=device)
    t = torch.randint(0, 300, (args.batch_size,), device=device).long()
    y = torch.randn(args.batch_size, condition_dim, device=device)

    def forward():
        return model(x, t, y)

    params, trainable = count_params(model)
    ms, mem = measure(forward, device, args.warmup, args.diffusion_iters)
    flops = profile_flops(forward, device)
    return {
        "method": name,
        "device": str(device),
        "batch_size": args.batch_size,
        "kind": "single_unet_score_model",
        "num_classes": label_num,
        "single_module_params": params,
        "params_total": params * 3,
        "params_trainable": trainable * 3,
        "forward_calls_per_sample": steps * 3,
        "inference_ms_per_batch": ms,
        "inference_ms_per_sample": ms / args.batch_size,
        "estimated_sampling_ms_per_batch": ms * steps * 3,
        "estimated_sampling_ms_per_sample": ms * steps * 3 / args.batch_size,
        "samples_per_second": 1000.0 * args.batch_size / (ms * steps * 3),
        "peak_memory_mb": mem,
        "profiled_flops_per_batch": flops if flops is not None else "",
        "effective_flops_per_sample": (flops * steps * 3 / args.batch_size) if flops is not None else "",
        "relative_latency_vs_hyperdrift": "",
        "notes": f"HyperDiff-style generation uses 3 score models; estimate assumes {steps} denoising steps per missing-modality generator.",
    }


def fmt_num(value):
    if value == "":
        return ""
    if isinstance(value, int):
        return str(value)
    return f"{value:.4f}"


def write_outputs(rows, args, device):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "hyperdrift_vs_diffusion_efficiency.csv"
    md_path = out_dir / "hyperdrift_vs_diffusion_efficiency.md"
    base_ms = {
        row["batch_size"]: row["estimated_sampling_ms_per_sample"]
        for row in rows if row["method"].startswith("Ours-HyperDrift-4way")
    }
    for row in rows:
        if row["relative_latency_vs_hyperdrift"] == "":
            row["relative_latency_vs_hyperdrift"] = row["estimated_sampling_ms_per_sample"] / base_ms[row["batch_size"]]
    keys = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# HyperDrift vs Diffusion Efficiency",
        "",
        f"Device: `{device}`",
        f"Batch sizes: `{args.batch_sizes}` dialogues, sequence length: `{args.seq_len}` utterances",
        "",
        "The diffusion estimates use the local HyperDiff UNet code. DDPM uses 300 denoising steps from HyperDiff; DDIM uses 20 steps from the local sampler default. Each full missing-modality recovery uses three score models, so effective forward calls are `steps x 3`.",
        "",
        "| Method | Device | Batch | Single module params | Effective params | Calls/sample | ms/batch | est. sampling ms/batch | ms/sample | Samples/s | Peak MB | effective GFLOPs/sample | Rel. latency | Notes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {method} | {device} | {batch} | {single_params} | {params_total} | {calls} | {infer_ms} | {sample_ms} | {sample_s} | {throughput} | {mem} | {eff_gflops} | {rel}x | {notes} |".format(
                method=row["method"],
                device=row["device"],
                batch=row["batch_size"],
                single_params=row["single_module_params"],
                params_total=row["params_total"],
                calls=row["forward_calls_per_sample"],
                infer_ms=fmt_num(row["inference_ms_per_batch"]),
                sample_ms=fmt_num(row["estimated_sampling_ms_per_batch"]),
                sample_s=fmt_num(row["estimated_sampling_ms_per_sample"]),
                throughput=fmt_num(row["samples_per_second"]),
                mem=fmt_num(row["peak_memory_mb"]),
                eff_gflops=fmt_num(row["effective_flops_per_sample"] / 1e9 if row["effective_flops_per_sample"] != "" else ""),
                rel=fmt_num(row["relative_latency_vs_hyperdrift"]),
                notes=row["notes"],
            )
        )
    lines.extend([
        "",
        "## Relative Sampling Latency",
        "",
        "| Method | Batch | Relative to HyperDrift-4way |",
        "|---|---:|---:|",
    ])
    for row in rows:
        lines.append(f"| {row['method']} | {row['batch_size']} | {row['relative_latency_vs_hyperdrift']:.2f}x |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"saved_csv={csv_path}")
    print(f"saved_md={md_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--missing-rate", type=float, default=0.7)
    parser.add_argument("--theta-alpha", type=float, default=0.5)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--diffusion-iters", type=int, default=20)
    parser.add_argument("--diffusion-channels", type=int, default=32)
    parser.add_argument("--diffusion-len", type=int, default=48)
    parser.add_argument("--hyperdiff-root", default=None, help="Optional path to a separately obtained HyperDiff checkout")
    parser.add_argument("--skip-diffusion", action="store_true")
    parser.add_argument("--wait-pid", type=int, default=0)
    parser.add_argument("--output-dir", default="outputs/efficiency")
    args = parser.parse_args()
    if not args.skip_diffusion and not args.hyperdiff_root:
        parser.error("--hyperdiff-root is required unless --skip-diffusion is set")

    while args.wait_pid:
        if not psutil.pid_exists(args.wait_pid):
            break
        print(f"waiting_for_pid={args.wait_pid}", flush=True)
        time.sleep(30)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    rows = []
    for batch_size in args.batch_sizes:
        args.batch_size = batch_size
        batch_rows = [
            profile_hyperdrift(args, device, "4way", 4, 256, 512),
            profile_hyperdrift(args, device, "6way", 6, 384, 768),
        ]
        if not args.skip_diffusion:
            batch_rows.extend([
                profile_diffusion_unet(args, device, 4, 1536, "conditional_ddim.py", "HyperDiff-DDIM-20step-4way", 20),
                profile_diffusion_unet(args, device, 4, 1536, "conditional_ddim.py", "HyperDiff-DDPM-300step-4way", 300),
                profile_diffusion_unet(args, device, 6, 1536, "conditional_ddim.py", "HyperDiff-DDIM-20step-6way", 20),
                profile_diffusion_unet(args, device, 6, 1536, "conditional_ddim.py", "HyperDiff-DDPM-300step-6way", 300),
            ])
        rows.extend(batch_rows)
    write_outputs(rows, args, device)


if __name__ == "__main__":
    main()
