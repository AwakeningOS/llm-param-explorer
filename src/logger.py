import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd


class ExperimentLogger:
    """
    Experiment log manager for parameter search trials.

    Stores trial results as JSONL for streaming writes,
    with analysis methods that convert to DataFrame.
    """

    def __init__(self, log_dir: str, experiment_name: str):
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.trials_path = self.log_dir / f"{experiment_name}_trials.jsonl"
        self.milestones_path = self.log_dir / f"{experiment_name}_milestones.jsonl"
        self.responses_dir = self.log_dir / f"{experiment_name}_responses"

        self._trial_count = 0
        self._best_score = 0.0
        self._start_time = time.time()

    def log_trial(
        self,
        trial_id: int,
        params: dict,
        scores: dict,
        responses: Optional[list] = None,
        save_responses: bool = False,
    ) -> None:
        """Log a single trial result."""
        record = {
            "trial_id": trial_id,
            "timestamp": datetime.now().isoformat(),
            "elapsed_seconds": round(time.time() - self._start_time, 1),
            "params": params,
            "overall_total": scores.get("overall_total", 0.0),
            "category_scores": scores.get("category_scores", {}),
            "api_calls": scores.get("api_calls", 0),
        }

        # Write per-question scores if available
        if "per_question" in scores:
            record["per_question_totals"] = {
                q["question_id"]: q["total"]
                for q in scores["per_question"]
            }

        with open(self.trials_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # Track best
        total = scores.get("overall_total", 0.0)
        if total > self._best_score:
            self._best_score = total
            self.log_milestone(
                trial_id, f"New best score: {total:.2f} (prev: {self._best_score:.2f})"
            )

        # Save responses periodically
        if save_responses and responses:
            self.responses_dir.mkdir(parents=True, exist_ok=True)
            resp_path = self.responses_dir / f"trial_{trial_id:06d}.json"
            with open(resp_path, "w", encoding="utf-8") as f:
                json.dump(responses, f, ensure_ascii=False, indent=2)

        self._trial_count += 1

    def log_milestone(self, trial_id: int, message: str) -> None:
        """Log a milestone event."""
        record = {
            "trial_id": trial_id,
            "timestamp": datetime.now().isoformat(),
            "elapsed_seconds": round(time.time() - self._start_time, 1),
            "message": message,
        }
        with open(self.milestones_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[Milestone] Trial {trial_id}: {message}")

    def get_history(self) -> pd.DataFrame:
        """Load all trial records as a DataFrame."""
        if not self.trials_path.exists():
            return pd.DataFrame()

        records = []
        with open(self.trials_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

        if not records:
            return pd.DataFrame()

        # Flatten params into columns
        rows = []
        for r in records:
            row = {
                "trial_id": r["trial_id"],
                "timestamp": r["timestamp"],
                "elapsed_seconds": r["elapsed_seconds"],
                "overall_total": r["overall_total"],
            }
            # Add params as columns
            for k, v in r.get("params", {}).items():
                row[f"param_{k}"] = v
            # Add category scores
            for k, v in r.get("category_scores", {}).items():
                row[f"cat_{k}"] = v
            rows.append(row)

        return pd.DataFrame(rows)

    def analyze_correlations(self) -> dict:
        """Compute correlations between parameters and overall score."""
        df = self.get_history()
        if df.empty or len(df) < 10:
            return {}

        param_cols = [c for c in df.columns if c.startswith("param_")]
        correlations = {}
        for col in param_cols:
            if df[col].std() > 1e-9:  # skip constant columns
                corr = df[col].corr(df["overall_total"])
                param_name = col.replace("param_", "")
                correlations[param_name] = round(corr, 4)

        # Sort by absolute correlation
        correlations = dict(
            sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
        )
        return correlations

    def find_best_trials(self, n: int = 10) -> list:
        """Return top n trials by overall score."""
        df = self.get_history()
        if df.empty:
            return []
        top = df.nlargest(n, "overall_total")
        return top.to_dict("records")

    def get_summary(self) -> dict:
        """Return a summary of the experiment so far."""
        df = self.get_history()
        if df.empty:
            return {"total_trials": 0}

        return {
            "total_trials": len(df),
            "best_score": df["overall_total"].max(),
            "worst_score": df["overall_total"].min(),
            "mean_score": round(df["overall_total"].mean(), 2),
            "std_score": round(df["overall_total"].std(), 2),
            "elapsed_minutes": round(
                (time.time() - self._start_time) / 60, 1
            ),
        }

    def export_report(self, output_path: str) -> None:
        """Export analysis report as Markdown."""
        summary = self.get_summary()
        correlations = self.analyze_correlations()
        best = self.find_best_trials(5)

        lines = []
        lines.append(f"# Experiment Report: {self.experiment_name}\n")
        lines.append(f"Generated: {datetime.now().isoformat()}\n")

        lines.append("## Summary\n")
        for k, v in summary.items():
            lines.append(f"- **{k}**: {v}")
        lines.append("")

        lines.append("## Parameter-Score Correlations\n")
        lines.append("| Parameter | Correlation |")
        lines.append("|-----------|-------------|")
        for param, corr in correlations.items():
            marker = " ***" if abs(corr) > 0.3 else ""
            lines.append(f"| {param} | {corr:+.4f}{marker} |")
        lines.append("")

        lines.append("## Top 5 Trials\n")
        for i, trial in enumerate(best):
            lines.append(f"### #{i+1} (Trial {trial.get('trial_id', '?')})")
            lines.append(f"- Score: {trial.get('overall_total', 0):.2f}")
            params = {
                k.replace("param_", ""): v
                for k, v in trial.items()
                if k.startswith("param_")
            }
            lines.append(f"- Params: `{json.dumps(params, indent=2)}`")
            lines.append("")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        print(f"Report saved to {output_path}")
