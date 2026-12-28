#!/usr/bin/env python3
"""Evaluate the pre-registered RotLoop bounded-angle Arm B gate.

Official Step 5b gate:
  (1) each of seeds 1,2,3 first has a logged training loss < 1.0 by step 60,000;
  (2) mean A5 / n=8 / T=32 / last-token accuracy is >= 0.585.

This intentionally reports paired differences but does not silently add a new
per-seed-positive requirement that was not in the specific Step 5b rule.
"""

import argparse
import json
import math
import statistics
from pathlib import Path

GROUP = "a5"
N = 8
STEPS = 120000
SEEDS = (1, 2, 3)
ARM_LABEL = "rot_cap_pi8"
THETA_MAX = math.pi / 8
TARGET_MEAN = 0.585
MAX_ESCAPE_STEP = 60000
METRIC_KEY = "T32_len8"


def load_rows(path):
    rows = {}
    with open(path, "r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
            if (row.get("group") != GROUP or row.get("n") != N
                    or row.get("steps") != STEPS):
                continue
            seed = row.get("seed")
            cell = row.get("cell")
            if seed not in SEEDS:
                continue
            if cell == "diag":
                rows[("diag", seed)] = row
            elif cell == "static_rot" and row.get("label") == ARM_LABEL:
                args = row.get("args", {})
                if abs(float(args.get("theta_max", -1.0)) - THETA_MAX) < 1e-8:
                    rows[("arm", seed)] = row
    return rows


def plateau_escape(row):
    hits = [int(item[0]) for item in row.get("curve", [])
            if len(item) >= 2 and float(item[1]) < 1.0]
    return min(hits) if hits else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", default="results_armB_bounded.jsonl")
    args = parser.parse_args()
    path = Path(args.file)
    if not path.exists():
        raise SystemExit(f"Results file not found: {path}")

    rows = load_rows(path)
    missing = []
    accuracies = []
    escapes = []
    baseline = []
    print("RotLoop Arm B: bounded effective angle (theta_max = pi/8)")
    print(f"Gate: all seeds escape by {MAX_ESCAPE_STEP:,}; mean {METRIC_KEY} last >= {TARGET_MEAN:.3f}\n")
    print(f"{'seed':>4} {'diag':>9} {'Arm B':>9} {'delta':>9} {'escape':>10} {'seed gate':>11}")

    for seed in SEEDS:
        d = rows.get(("diag", seed))
        b = rows.get(("arm", seed))
        if d is None or b is None:
            missing.append(seed)
            print(f"{seed:>4} {'MISSING':>9} {'MISSING':>9} {'-':>9} {'-':>10} {'INCOMPLETE':>11}")
            continue
        d_acc = d.get("eval", {}).get(METRIC_KEY, {}).get("last")
        b_acc = b.get("eval", {}).get(METRIC_KEY, {}).get("last")
        if d_acc is None or b_acc is None:
            missing.append(seed)
            print(f"{seed:>4} {'NO METRIC':>9} {'NO METRIC':>9} {'-':>9} {'-':>10} {'INCOMPLETE':>11}")
            continue
        escape = plateau_escape(b)
        escaped = escape is not None and escape <= MAX_ESCAPE_STEP
        accuracies.append(float(b_acc))
        baseline.append(float(d_acc))
        escapes.append(escaped)
        delta = float(b_acc) - float(d_acc)
        print(f"{seed:>4} {float(d_acc):>9.3f} {float(b_acc):>9.3f} {delta:>+9.3f} "
              f"{str(escape) if escape is not None else '-':>10} {('PASS' if escaped else 'FAIL'):>11}")

    if missing:
        print(f"\nINCOMPLETE: missing/invalid paired results for seeds {missing}.")
        raise SystemExit(2)

    mean_arm = statistics.mean(accuracies)
    mean_diag = statistics.mean(baseline)
    all_escape = all(escapes)
    accuracy_pass = mean_arm >= TARGET_MEAN
    passed = all_escape and accuracy_pass
    print("\nSummary")
    print(f"  Arm B mean T=32 last-token accuracy: {mean_arm:.4f}")
    print(f"  Diagonal baseline mean:              {mean_diag:.4f}")
    print(f"  Mean paired improvement:             {mean_arm - mean_diag:+.4f}")
    print(f"  All seeds escape by 60k:              {all_escape}")
    print(f"  Arm B mean >= 0.585:                 {accuracy_pass}")
    print(f"\nOFFICIAL STEP 5b RESULT: {'PASS' if passed else 'FAIL'}")
    if passed:
        print("Interpretation: worth a larger confirmation experiment; not a confirmed research result.")
    else:
        print("Interpretation: stop this pre-registered RotLoop retry; do not extend or retune this gate.")


if __name__ == "__main__":
    main()
