"""
Reproducible CLI Benchmark Runner across NAB Streams & All Drift × Threshold Combinations.
Usage: python scripts/run_benchmark.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import load_config
from src.detector import (
    DRIFT_METHODS,
    THRESHOLD_METHODS,
    StaticBaselineDetector,
    evaluate_combination_matrix,
    evaluate_predictions,
)

STREAMS = [
    ("NAB Ambient Temperature", "ambient_temperature_system_failure.csv", 200, 2.75, 0.002),
    ("NAB Machine Temperature", "machine_temperature_system_failure.csv", 200, 3.5, 0.002),
    ("NAB CPU Utilization", "cpu_utilization_asg_misconfiguration.csv", 200, 3.5, 0.001),
]


def main() -> None:
    cfg = load_config()
    nab_dir = ROOT_DIR / "data" / "nab"

    for title, fname, warmup, k_sigma, delta in STREAMS:
        df = pd.read_csv(nab_dir / fname)
        values = df["value"].astype(float).to_numpy()
        y_true = df["label"].astype(int).to_numpy()

        print(f"\n{'=' * 96}")
        print(f"Stream: {title} ({fname}) | N = {len(values):,} | Warm-up = {warmup} | k = {k_sigma} | delta = {delta}")
        print(f"{'=' * 96}")

        matrix_rows = evaluate_combination_matrix(
            values=values,
            y_true=y_true,
            warmup=warmup,
            k_sigma=k_sigma,
            adwin_delta=delta,
            cfg=cfg,
            parallel=True,
        )
        matrix_df = pd.DataFrame(matrix_rows)

        baseline_rows = []
        for name, method in [
            ("Static Isolation Forest", "iforest"),
            ("Static One-Class SVM", "ocsvm"),
        ]:
            sb = StaticBaselineDetector(method=method, warmup=warmup, cfg=cfg)
            preds, lat = sb.run_stream(values)
            m = evaluate_predictions(preds, y_true, lat, sb)
            baseline_rows.append(
                {
                    "Drift Monitor": "Offline Static",
                    "Threshold Technique": name,
                    **m,
                }
            )

        cols = [
            "Drift Monitor",
            "Threshold Technique",
            "Faults Caught",
            "False Alarms",
            "FA / 1k pts",
            "Precision",
            "Recall",
            "F1 Score",
            "NAB Score",
            "Mean Delay (steps)",
            "Latency (ms)",
            "Memory (KB)",
        ]
        res_table = pd.concat([matrix_df[cols], pd.DataFrame(baseline_rows)[cols]], ignore_index=True)
        print(res_table.to_string(index=False))

        # Compact 4 x 4 Drift x Threshold pivot (F1 / NAB / FP)
        pivot = matrix_df.copy()
        pivot["Cell"] = pivot.apply(
            lambda r: f"F1={r['F1 Score']:.3f} | NAB={r['NAB Score']:4.1f} ({int(r['False Alarms'])} FP)",
            axis=1,
        )
        grid = pivot.pivot(index="Drift Monitor", columns="Threshold Technique", values="Cell")
        grid = grid.reindex(
            index=[DRIFT_METHODS[k] for k in DRIFT_METHODS],
            columns=[THRESHOLD_METHODS[k] for k in THRESHOLD_METHODS],
        )
        print("\n--- 4 x 4 Drift × Threshold Summary Grid ---")
        print(grid.to_string())


if __name__ == "__main__":
    main()
