"""
Analyze experiment results.

Usage:
    python scripts/analyze_results.py --name experiment_001
    python scripts/analyze_results.py --name experiment_001 --top 20
"""

import argparse
import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.logger import ExperimentLogger


def print_section(title: str):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}\n")


def main():
    parser = argparse.ArgumentParser(description="Analyze experiment results")
    parser.add_argument("--name", type=str, required=True, help="Experiment name")
    parser.add_argument("--top", type=int, default=10, help="Number of top trials")
    parser.add_argument("--corr-threshold", type=float, default=0.2,
                        help="Correlation threshold for reporting")
    args = parser.parse_args()

    project_root = os.path.join(os.path.dirname(__file__), "..")
    log_dir = os.path.join(project_root, "logs")

    logger = ExperimentLogger(log_dir=log_dir, experiment_name=args.name)
    df = logger.get_history()

    if df.empty:
        print(f"No data found for experiment '{args.name}'")
        sys.exit(1)

    # Summary
    print_section("Experiment Summary")
    summary = logger.get_summary()
    for k, v in summary.items():
        print(f"  {k}: {v}")

    # Score distribution
    print_section("Score Distribution")
    print(f"  Min:    {df['overall_total'].min():.2f}")
    print(f"  25th:   {df['overall_total'].quantile(0.25):.2f}")
    print(f"  Median: {df['overall_total'].median():.2f}")
    print(f"  75th:   {df['overall_total'].quantile(0.75):.2f}")
    print(f"  Max:    {df['overall_total'].max():.2f}")
    print(f"  Std:    {df['overall_total'].std():.2f}")

    # Parameter correlations
    print_section("Parameter-Score Correlations")
    correlations = logger.analyze_correlations()
    if correlations:
        print(f"  {'Parameter':<30} {'Correlation':>12}  {'Significance'}")
        print(f"  {'-'*30} {'-'*12}  {'-'*15}")
        for param, corr in correlations.items():
            sig = "***" if abs(corr) > 0.3 else "**" if abs(corr) > 0.2 else "*" if abs(corr) > 0.1 else ""
            if abs(corr) >= args.corr_threshold:
                print(f"  {param:<30} {corr:>+12.4f}  {sig}")
    else:
        print("  Not enough data for correlation analysis")

    # Category analysis
    print_section("Category Scores (Latest 20% of trials)")
    cat_cols = [c for c in df.columns if c.startswith("cat_")]
    if cat_cols:
        recent = df.tail(max(1, len(df) // 5))
        for col in sorted(cat_cols):
            cat_name = col.replace("cat_", "")
            mean = recent[col].mean()
            std = recent[col].std()
            print(f"  {cat_name:<25} mean={mean:.2f}  std={std:.2f}")

    # Top trials
    print_section(f"Top {args.top} Trials")
    best = logger.find_best_trials(args.top)
    for i, trial in enumerate(best):
        tid = trial.get("trial_id", "?")
        score = trial.get("overall_total", 0)
        print(f"\n  #{i+1} Trial {tid}: score={score:.2f}")
        params = {
            k.replace("param_", ""): round(v, 4) if isinstance(v, float) else v
            for k, v in trial.items()
            if k.startswith("param_")
        }
        # Show non-default params
        from src.tunable_llm import DEFAULT_PARAMS
        changed = {
            k: v for k, v in params.items()
            if k in DEFAULT_PARAMS and abs(v - DEFAULT_PARAMS[k]) > 0.001
        }
        if changed:
            for k, v in sorted(changed.items()):
                default = DEFAULT_PARAMS.get(k, "?")
                diff = v - default if isinstance(default, (int, float)) else "?"
                print(f"    {k}: {v} (default={default}, diff={diff:+.4f})")

    # Parameter interaction analysis
    print_section("Parameter Interactions (High Correlation Pairs)")
    param_cols = [c for c in df.columns if c.startswith("param_")]
    if len(param_cols) > 1 and len(df) >= 30:
        interactions = []
        for i, col1 in enumerate(param_cols):
            for col2 in param_cols[i+1:]:
                if df[col1].std() > 1e-9 and df[col2].std() > 1e-9:
                    # Check if the product correlates with score
                    product = df[col1] * df[col2]
                    corr_product = product.corr(df["overall_total"])
                    corr_1 = df[col1].corr(df["overall_total"])
                    corr_2 = df[col2].corr(df["overall_total"])
                    # Interaction = product correlation minus individual contributions
                    interaction = abs(corr_product) - max(abs(corr_1), abs(corr_2))
                    if interaction > 0.05:
                        interactions.append((
                            col1.replace("param_", ""),
                            col2.replace("param_", ""),
                            corr_product,
                            interaction,
                        ))
        interactions.sort(key=lambda x: x[3], reverse=True)
        if interactions:
            for p1, p2, corr, inter in interactions[:10]:
                print(f"  {p1} x {p2}: interaction={inter:+.4f}, product_corr={corr:+.4f}")
        else:
            print("  No significant interactions found")
    else:
        print("  Not enough data for interaction analysis")

    # Export report
    results_dir = os.path.join(project_root, "results")
    os.makedirs(results_dir, exist_ok=True)
    report_path = os.path.join(results_dir, f"{args.name}_analysis.md")
    logger.export_report(report_path)
    print(f"\nFull report saved to: {report_path}")


if __name__ == "__main__":
    main()
