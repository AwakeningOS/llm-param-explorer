"""
Main experiment runner.

Usage:
    python scripts/run_experiment.py --trials 100 --name experiment_001
    python scripts/run_experiment.py --trials 1000 --name experiment_001 --resume
    python scripts/run_experiment.py --trials 50 --questions 10 --name quick_test
"""

import argparse
import json
import os
import sys
import random

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.tunable_llm import TunableLLM
from src.evaluator import Evaluator
from src.optimizer import ParamOptimizer
from src.logger import ExperimentLogger


def set_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(config_path: str) -> dict:
    """Load YAML config if available, else return defaults."""
    try:
        import yaml
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        return {}


def main():
    parser = argparse.ArgumentParser(description="LLM Parameter Explorer")
    parser.add_argument("--name", type=str, default="experiment_001",
                        help="Experiment name")
    parser.add_argument("--trials", type=int, default=100,
                        help="Number of optimization trials")
    parser.add_argument("--timeout", type=int, default=None,
                        help="Timeout in seconds")
    parser.add_argument("--questions", type=int, default=None,
                        help="Number of questions per trial (None=all)")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-8B",
                        help="Model name")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    parser.add_argument("--provider", type=str, default="gemini-openai",
                        help="Eval provider: anthropic, openai, gemini, gemini-openai, moonshot, deepseek, custom")
    parser.add_argument("--eval-model", type=str, default=None,
                        help="Eval model name (default: provider default)")
    parser.add_argument("--base-url", type=str, default=None,
                        help="Base URL for custom OpenAI-compatible provider")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Config file path")
    parser.add_argument("--resume", action="store_true",
                        help="Resume previous experiment")
    args = parser.parse_args()

    set_seeds(args.seed)

    # Load config
    project_root = os.path.join(os.path.dirname(__file__), "..")
    config = load_config(os.path.join(project_root, args.config))

    print("=" * 60)
    print(f"LLM Parameter Explorer: {args.name}")
    print(f"Trials: {args.trials}, Seed: {args.seed}")
    print("=" * 60)

    # Provider info
    print(f"Eval provider: {args.provider}")
    if args.eval_model:
        print(f"Eval model: {args.eval_model}")

    # Load questions
    questions_path = os.path.join(project_root, "data", "questions.json")
    with open(questions_path, "r", encoding="utf-8") as f:
        questions_data = json.load(f)
    questions = questions_data["questions"]
    print(f"Loaded {len(questions)} questions")

    # Load param ranges
    ranges_path = os.path.join(project_root, "data", "param_ranges.json")
    with open(ranges_path, "r", encoding="utf-8") as f:
        param_ranges = json.load(f)
    print(f"Loaded {len(param_ranges)} parameter ranges")

    # Initialize components
    print("\n[1/4] Loading model...")
    llm = TunableLLM(model_name=args.model, device="cuda", dtype=torch.float16)

    print("\n[2/4] Initializing evaluator...")
    evaluator = Evaluator(
        provider_name=args.provider,
        model=args.eval_model,
        base_url=args.base_url,
    )

    print("\n[3/4] Initializing logger...")
    log_dir = os.path.join(project_root, "logs")
    logger = ExperimentLogger(log_dir=log_dir, experiment_name=args.name)

    print("\n[4/4] Initializing optimizer...")
    optimizer = ParamOptimizer(
        llm=llm,
        evaluator=evaluator,
        questions=questions,
        param_ranges=param_ranges,
        logger=logger,
        seed=args.seed,
    )

    # Optionally limit questions per trial
    if args.questions:
        optimizer.set_question_subset(args.questions)
        print(f"Using {args.questions} questions per trial")

    # Create/resume study
    db_path = os.path.join(log_dir, f"{args.name}.db")
    storage = f"sqlite:///{db_path}"
    optimizer.create_study(study_name=args.name, storage=storage)

    if args.resume:
        existing = len(optimizer.study.trials)
        print(f"Resuming from {existing} existing trials")

    # Run optimization
    print("\nStarting optimization...\n")
    try:
        result = optimizer.run(n_trials=args.trials, timeout=args.timeout)
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Saving current results...")
        result = optimizer.get_best_params()

    # Print results
    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    if result:
        print(f"Best score: {result.get('score', 'N/A')}")
        print(f"Best trial: {result.get('trial_number', 'N/A')}")
        print(f"Best params:")
        for k, v in sorted(result.get("params", {}).items()):
            print(f"  {k}: {v}")

    # Param importance
    importance = optimizer.get_param_importance()
    if importance:
        print("\nParameter Importance:")
        for k, v in sorted(importance.items(), key=lambda x: x[1], reverse=True):
            print(f"  {k}: {v:.4f}")

    # Export report
    summary = logger.get_summary()
    print(f"\nSummary: {summary}")

    report_path = os.path.join(project_root, "results", f"{args.name}_report.md")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    logger.export_report(report_path)

    print(f"\nDone. Report saved to {report_path}")


if __name__ == "__main__":
    main()
