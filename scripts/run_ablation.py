"""Generate or execute the locked DriftMER ablation matrix."""

import argparse
import subprocess
import time
from pathlib import Path

import psutil


ABLATIONS = {
    "full": [],
    "no_condition": ["--ablate-condition"],
    "no_drift": ["--ablate-drift"],
    "no_pattern": ["--ablate-pattern"],
    "no_evidence": ["--ablate-evidence"],
    "no_kd": ["--ablate-kd"],
    "no_gate": ["--ablate-gate"],
}

COMPLETION_BASELINES = {
    "observed_only": ["--output", "base", "--completion-prior", "zero", "--ablate-drift", "--ablate-pattern", "--ablate-evidence", "--ablate-gate", "--ablate-kd"],
    "zero_filling": ["--output", "completed_logits", "--completion-prior", "zero", "--ablate-drift"],
    "mean_filling": ["--output", "completed_logits", "--completion-prior", "observed_mean", "--ablate-drift"],
    "learned_token": ["--output", "completed_logits", "--completion-prior", "learned_token", "--ablate-drift"],
    "direct_mlp": ["--output", "completed_logits", "--completion-prior", "learned_token"],
}


def build_command(args, name, flags):
    task_args = ["--task", args.task]
    if args.task == "4way":
        task_args += ["--epochs", "80", "--proj-dim", "256", "--hidden-dim", "512"]
    else:
        task_args += ["--epochs", "100", "--proj-dim", "384", "--hidden-dim", "768"]
    folds = ["1"] if args.stage == "smoke" else ["1", "2", "3", "4", "5"]
    if args.stage == "smoke":
        task_args[task_args.index("--epochs") + 1] = "1"
        task_args[task_args.index("--proj-dim") + 1] = "32"
        task_args[task_args.index("--hidden-dim") + 1] = "64"
    return [
        str(args.python), "-B", "-u", str(args.train_script),
        *task_args, "--folds", *folds,
        "--seed", str(args.seed),
        "--gpu", str(args.gpu),
        "--selection-repeats", "1" if args.stage == "smoke" else "2",
        "--random-eval-repeats", "1" if args.stage == "smoke" else "3",
        "--output-dir", str(args.output_root / args.task / name),
        *flags,
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--train-script", type=Path, default=Path("scripts/train_iemocap.py"))
    parser.add_argument("--task", choices=["4way", "6way"], required=True)
    parser.add_argument("--stage", choices=["smoke", "full"], default="smoke")
    parser.add_argument("--seed", type=int, default=1111)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output-root", type=Path, default=Path("results/driftmer_ablation"))
    choices = list(ABLATIONS) + list(COMPLETION_BASELINES)
    parser.add_argument("--only", choices=choices, nargs="*")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--wait-pid", type=int, default=0)
    args = parser.parse_args()

    while args.wait_pid:
        if not psutil.pid_exists(args.wait_pid):
            break
        print(f"waiting_for_pid={args.wait_pid}", flush=True)
        time.sleep(30)

    matrix = {**ABLATIONS, **COMPLETION_BASELINES}
    selected = args.only or list(ABLATIONS)
    for name in selected:
        flags = matrix[name]
        if "--output" not in flags:
            flags = ["--output", "learned", *flags]
        command = build_command(args, name, flags)
        print(" ".join(f'"{part}"' if " " in part else part for part in command), flush=True)
        if args.execute:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
