"""
run_all.py — Orchestrator for the complete ablation study.

Runs all three training stages (if not already done) then evaluates.

Usage:
    uv run python -m joint_embedding_voice2traj.training.ablation_study.run_all
    uv run python -m joint_embedding_voice2traj.training.ablation_study.run_all --eval-only
    uv run python -m joint_embedding_voice2traj.training.ablation_study.run_all --arch 1
    uv run python -m joint_embedding_voice2traj.training.ablation_study.run_all --arch 2
"""
from __future__ import annotations

import argparse
import time

from joint_embedding_voice2traj.training.ablation_study import config_ablation as cfg
from joint_embedding_voice2traj.training.ablation_study.evaluate import evaluate


def _hms(seconds: float) -> str:
    h, r = divmod(int(seconds), 3600)
    m, s = divmod(r, 60)
    return f"{h:02d}h{m:02d}m{s:02d}s"


def run_arch1() -> None:
    from joint_embedding_voice2traj.training.ablation_study.training_arch1 import train
    print("\n" + "=" * 60)
    print("ARCH 1 — RealNVP Contrastive (InfoNCE)")
    print("=" * 60)
    t0 = time.time()
    train()
    print(f"\nArch 1 finished in {_hms(time.time() - t0)}")


def run_arch2() -> None:
    from joint_embedding_voice2traj.training.ablation_study.training_arch2 import train
    print("\n" + "=" * 60)
    print("ARCH 2 — Single RealNVP (direct traj ↔ voice)")
    print("=" * 60)
    t0 = time.time()
    train()
    print(f"\nArch 2 finished in {_hms(time.time() - t0)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation study orchestrator")
    parser.add_argument(
        "--arch", type=int, choices=[1, 2], default=None,
        help="Train only a specific architecture (1 or 2). Default: train both.",
    )
    parser.add_argument(
        "--eval-only", action="store_true",
        help="Skip training, run evaluation only.",
    )
    parser.add_argument(
        "--figure-only", action="store_true",
        help="Alias for --eval-only: skip training, regenerate all plots from saved checkpoints.",
    )
    parser.add_argument(
        "--no-eval", action="store_true",
        help="Skip final evaluation.",
    )
    args = parser.parse_args()
    if args.figure_only:
        args.eval_only = True

    t_start = time.time()

    if not args.eval_only:
        if args.arch is None or args.arch == 1:
            # Skip if already trained
            if (cfg.ARCH1_CKPT_DIR / "best.pt").exists():
                print("\n[Arch 1] best.pt found — skipping training (use --arch 1 to retrain).")
            else:
                run_arch1()

        if args.arch is None or args.arch == 2:
            if (cfg.ARCH2_CKPT_DIR / "best.pt").exists():
                print("\n[Arch 2] best.pt found — skipping training (use --arch 2 to retrain).")
            else:
                run_arch2()

    if not args.no_eval:
        print("\n" + "=" * 60)
        print("EVALUATION — Explained variance + collapse detection")
        print("=" * 60)
        evaluate()

    print(f"\nTotal wall time: {_hms(time.time() - t_start)}")


if __name__ == "__main__":
    main()
