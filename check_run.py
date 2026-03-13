#!/usr/bin/env python3
"""
Quick health check for a running GRPO training run.
Reads the reward CSV and prints collapse indicators, reward trajectory, and GPU status.

Usage:
  python check_run.py                          # auto-finds latest run
  python check_run.py /path/to/reward_log.csv  # explicit path
"""

import csv
import glob
import statistics
import subprocess
import sys
from pathlib import Path


def find_latest_csv():
    """Find the most recent reward_log.csv in outputs/."""
    candidates = sorted(
        glob.glob("outputs/*/reward_log.csv"),
        key=lambda p: Path(p).stat().st_mtime,
    )
    if not candidates:
        print("ERROR: No reward_log.csv found in outputs/")
        sys.exit(1)
    return candidates[-1]


def load_rewards(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print(f"ERROR: {path} is empty")
        sys.exit(1)
    return rows


def print_header(title):
    print(f"\n{'=' * 60}")
    print(f"  {title}")
    print(f"{'=' * 60}")


def analyze(rows):
    rewards = [float(r["total_reward"]) for r in rows]
    n = len(rewards)

    if n < 10:
        print(f"Only {n} episodes — too early to analyze.")
        return

    # ---- Summary ----
    print_header(f"RUN HEALTH CHECK  ({n} episodes)")
    resolved = sum(1 for r in rewards if r > 0)
    print(f"  Resolution rate:  {resolved}/{n} ({100*resolved/n:.1f}%)")
    print(f"  Mean reward:      {sum(rewards)/n:+.2f}")
    print(f"  Best reward:      {max(rewards):+.2f}")
    print(f"  Worst reward:     {min(rewards):+.2f}")

    last20 = rewards[-20:] if n >= 20 else rewards
    res20 = sum(1 for r in last20 if r > 0)
    print(f"  Last 20:          {res20}/{len(last20)} resolved ({100*res20/len(last20):.0f}%), mean={sum(last20)/len(last20):+.2f}")

    # ---- Collapse Indicators ----
    print_header("COLLAPSE INDICATORS")

    # 1. Reward variance
    if n >= 100:
        first50 = rewards[:50]
        last50 = rewards[-50:]
        std_first = statistics.stdev(first50)
        std_last = statistics.stdev(last50)
        ratio = std_last / std_first if std_first > 0 else float("inf")
        status = "OK" if ratio > 0.5 else "WARNING" if ratio > 0.2 else "COLLAPSED"
        print(f"  Reward stdev:     {std_first:.2f} (first 50) -> {std_last:.2f} (last 50)  [{status}]")
    elif n >= 20:
        std = statistics.stdev(rewards[-20:])
        status = "OK" if std > 1.0 else "WARNING" if std > 0.3 else "COLLAPSED"
        print(f"  Reward stdev (last 20): {std:.2f}  [{status}]")

    # 2. Consecutive failures
    max_streak = 0
    streak = 0
    for r in rewards:
        if r <= 0:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0
    current_streak = streak
    status = "OK" if current_streak < 15 else "WARNING" if current_streak < 30 else "COLLAPSED"
    print(f"  Longest fail streak:  {max_streak}")
    print(f"  Current fail streak:  {current_streak}  [{status}]")

    # 3. Reward diversity (mode collapse check)
    window = min(100, n)
    recent = rewards[-window:]
    unique_pos = len(set(round(r, 1) for r in recent if r > 0))
    n_pos = sum(1 for r in recent if r > 0)
    if n_pos == 0:
        status = "COLLAPSED" if window >= 50 else "WARNING"
        print(f"  Positive rewards (last {window}): NONE  [{status}]")
    else:
        status = "OK" if unique_pos > 5 else "WARNING" if unique_pos > 2 else "COLLAPSED"
        print(f"  Unique positive rewards (last {window}): {unique_pos} distinct values from {n_pos} solves  [{status}]")

    # 4. Timeout rate
    recent50 = rewards[-min(50, n):]
    timeouts = sum(1 for r in recent50 if abs(r - (-2.0)) < 0.01)
    pct = 100 * timeouts / len(recent50)
    status = "OK" if pct < 60 else "WARNING" if pct < 80 else "COLLAPSED"
    print(f"  Timeouts (last {len(recent50)}):  {timeouts}/{len(recent50)} ({pct:.0f}%)  [{status}]")

    # 5. Resolution rate trend
    if n >= 60:
        mid_start = n // 3
        mid_end = 2 * n // 3
        early_rate = sum(1 for r in rewards[:mid_start] if r > 0) / mid_start
        mid_rate = sum(1 for r in rewards[mid_start:mid_end] if r > 0) / (mid_end - mid_start)
        late_rate = sum(1 for r in rewards[mid_end:] if r > 0) / (n - mid_end)
        trend = late_rate - early_rate
        status = "OK" if trend > -0.1 else "WARNING" if trend > -0.25 else "COLLAPSED"
        print(f"  Resolution trend: {100*early_rate:.0f}% -> {100*mid_rate:.0f}% -> {100*late_rate:.0f}%  (delta={trend:+.2f})  [{status}]")

    # ---- Overall verdict ----
    # Count warnings and collapses
    # (Re-derive from the status strings we printed would be fragile,
    #  so just give a simple heuristic)
    last50_rewards = rewards[-min(50, n):]
    last50_res = sum(1 for r in last50_rewards if r > 0) / len(last50_rewards)
    last50_std = statistics.stdev(last50_rewards) if len(last50_rewards) > 1 else 0

    print_header("VERDICT")
    if last50_res == 0 and n >= 50:
        print("  ** COLLAPSED ** — zero solves in last 50 episodes. Consider stopping.")
    elif current_streak >= 30:
        print("  ** LIKELY COLLAPSED ** — 30+ consecutive failures. Monitor closely.")
    elif last50_std < 0.5 and n >= 50:
        print("  ** MODE COLLAPSE ** — reward variance near zero. Agent outputs are uniform.")
    elif last50_res < 0.15 and n >= 80:
        print("  ** STRUGGLING ** — under 15% resolution. May recover or may need intervention.")
    elif last50_res < 0.30 and n >= 80:
        print("  ** LEARNING ** — low resolution rate but not collapsed. Likely hitting new fault types.")
    else:
        print("  ** HEALTHY ** — agent is learning. Reward variance and resolution rate look good.")

    # ---- Trajectory ----
    print_header("REWARD TRAJECTORY (windows of 20)")
    for i in range(0, n, 20):
        chunk = rewards[i:i+20]
        res = sum(1 for r in chunk if r > 0)
        mean = sum(chunk) / len(chunk)
        best = max(chunk)
        bar = "#" * res + "." * (len(chunk) - res)
        print(f"  Ep {i+1:3d}-{i+len(chunk):3d}: {bar}  {res:2d}/{len(chunk):2d} ({100*res/len(chunk):3.0f}%)  mean={mean:+5.2f}  best={best:+.2f}")

    # ---- Best per window ----
    print_header("PEAK CAPABILITY (best reward per 50 episodes)")
    for i in range(0, n, 50):
        chunk = rewards[i:i+50]
        print(f"  Ep {i+1:3d}-{i+len(chunk):3d}: best={max(chunk):+.2f}")


def gpu_status():
    """Try to get GPU status via nvidia-smi."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total,memory.free",
             "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            print_header("GPU STATUS")
            print(f"  {'GPU':>3s}  {'Util':>5s}  {'Used':>8s}  {'Total':>8s}  {'Free':>8s}")
            for line in result.stdout.strip().split("\n"):
                parts = [p.strip() for p in line.split(",")]
                if len(parts) == 5:
                    free_mb = int(parts[4].replace(" MiB", ""))
                    warn = " !! LOW" if free_mb < 2000 else ""
                    print(f"  {parts[0]:>3s}  {parts[1]:>5s}  {parts[2]:>8s}  {parts[3]:>8s}  {parts[4]:>8s}{warn}")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass  # not on GPU machine


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else find_latest_csv()
    print(f"Reading: {path}")
    rows = load_rewards(path)
    analyze(rows)
    gpu_status()
    print()
