import json
import time
from pathlib import Path
from typing import Optional

import optuna
from optuna.samplers import TPESampler, RandomSampler

from .tunable_llm import TunableLLM, DEFAULT_PARAMS
from .evaluator import Evaluator
from .logger import ExperimentLogger


class ParamOptimizer:
    """
    Optuna-based parameter search optimizer.

    Exploration strategy:
    - Phase 1 (0-30% of trials): Random sampling for broad coverage
    - Phase 2 (30-100% of trials): TPE for focused optimization
    """

    def __init__(
        self,
        llm: TunableLLM,
        evaluator: Evaluator,
        questions: list,
        param_ranges: dict,
        logger: ExperimentLogger,
        seed: int = 42,
    ):
        self.llm = llm
        self.evaluator = evaluator
        self.questions = questions
        self.param_ranges = param_ranges
        self.logger = logger
        self.seed = seed
        self.study: Optional[optuna.Study] = None

        # Subset questions for faster evaluation
        # Use all questions by default, can be limited via config
        self._eval_questions = questions

    def set_question_subset(self, n: int) -> None:
        """Use a random subset of n questions per trial for speed."""
        import random
        random.seed(self.seed)
        if n < len(self.questions):
            self._eval_questions = random.sample(self.questions, n)
        else:
            self._eval_questions = self.questions

    def create_study(self, study_name: str, storage: Optional[str] = None) -> optuna.Study:
        """Create an Optuna study with TPE sampler."""
        sampler = TPESampler(seed=self.seed, n_startup_trials=50)

        self.study = optuna.create_study(
            study_name=study_name,
            direction="maximize",
            sampler=sampler,
            storage=storage,
            load_if_exists=True,
        )
        return self.study

    def objective(self, trial: optuna.Trial) -> float:
        """
        Single trial objective function.

        1. Sample parameters from Optuna
        2. Apply to LLM
        3. Generate responses for all questions
        4. Evaluate with Claude
        5. Log results
        6. Return overall score
        """
        # Sample parameters
        params = {}
        for name, spec in self.param_ranges.items():
            if spec["type"] == "float":
                params[name] = trial.suggest_float(
                    name, spec["low"], spec["high"]
                )
            elif spec["type"] == "int":
                step = spec.get("step", 1) or 1
                params[name] = trial.suggest_int(
                    name, spec["low"], spec["high"], step=step
                )

        # Fill in defaults for params not being searched
        full_params = dict(DEFAULT_PARAMS)
        full_params.update(params)

        # Apply params to LLM
        self.llm.update_params(full_params)

        # Generate responses
        responses = []
        for q in self._eval_questions:
            try:
                resp = self.llm.generate(q["prompt"], max_new_tokens=256)
                responses.append(resp)
            except Exception as e:
                print(f"Generation error for {q['id']}: {e}")
                responses.append(f"[ERROR: {e}]")

        # Evaluate
        scores = self.evaluator.evaluate_batch(self._eval_questions, responses)

        # Log
        save_responses = (trial.number % 100 == 0)  # save every 100th
        self.logger.log_trial(
            trial_id=trial.number,
            params=params,
            scores=scores,
            responses=responses if save_responses else None,
            save_responses=save_responses,
        )

        # Milestone logging
        if trial.number > 0 and trial.number % 100 == 0:
            summary = self.logger.get_summary()
            self.logger.log_milestone(
                trial.number,
                f"Trials: {summary['total_trials']}, "
                f"Best: {summary['best_score']:.2f}, "
                f"Mean: {summary['mean_score']:.2f}",
            )

        # Print progress
        overall = scores.get("overall_total", 0.0)
        if trial.number % 10 == 0:
            print(
                f"Trial {trial.number}: score={overall:.2f}, "
                f"API calls={scores.get('api_calls', 0)}"
            )

        return overall

    def run(
        self,
        n_trials: int = 1000,
        timeout: Optional[int] = None,
        n_jobs: int = 1,
    ) -> dict:
        """
        Run the optimization loop.

        Args:
            n_trials: number of trials to run
            timeout: timeout in seconds (None for no limit)
            n_jobs: number of parallel jobs (1 for sequential)

        Returns:
            dict with best params and score
        """
        if self.study is None:
            self.create_study("default_study")

        self.logger.log_milestone(0, f"Starting optimization: {n_trials} trials")

        # Run baseline first
        print("Running baseline (default params)...")
        self.llm.reset_params()
        baseline_responses = []
        for q in self._eval_questions:
            resp = self.llm.generate(q["prompt"], max_new_tokens=256)
            baseline_responses.append(resp)
        baseline_scores = self.evaluator.evaluate_batch(
            self._eval_questions, baseline_responses
        )
        self.logger.log_milestone(
            -1,
            f"Baseline score: {baseline_scores.get('overall_total', 0):.2f}",
        )

        # Run Optuna
        self.study.optimize(
            self.objective,
            n_trials=n_trials,
            timeout=timeout,
            n_jobs=n_jobs,
            show_progress_bar=True,
        )

        best = self.get_best_params()
        self.logger.log_milestone(
            self.study.best_trial.number,
            f"Optimization complete. Best score: {self.study.best_value:.2f}",
        )

        return best

    def get_best_params(self) -> dict:
        """Return the best parameters found."""
        if self.study is None or len(self.study.trials) == 0:
            return {}
        return {
            "params": self.study.best_params,
            "score": self.study.best_value,
            "trial_number": self.study.best_trial.number,
        }

    def get_param_importance(self) -> dict:
        """Compute parameter importance using Optuna's fANOVA."""
        if self.study is None or len(self.study.trials) < 20:
            return {}
        try:
            importance = optuna.importance.get_param_importances(self.study)
            return dict(importance)
        except Exception as e:
            print(f"Could not compute importance: {e}")
            return {}
