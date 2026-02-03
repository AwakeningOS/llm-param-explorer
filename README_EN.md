# LLM Param Explorer

Automatically explore LLM inference-time parameters (Attention/MLP gain, scale, clamp, etc.)
to discover **which parameters affect which aspects of output quality**.

## Concept

- LoRA distills tens of thousands of data points into millions of parameters -- effective but slow
- Inference-time parameters (~20 knobs) can be explored directly with much shorter feedback loops
- Let Optuna run hundreds to thousands of trials and automatically discover parameter interactions

```
┌──────────┐     ┌──────────┐     ┌──────────┐
│  Optuna  │────▶│ TunableLLM│────▶│  50 Q&A  │
│ (search) │     │ (w/ hooks)│     │(generate)│
└──────────┘     └──────────┘     └────┬─────┘
      ▲                                │
      │          ┌──────────┐          │
      └──────────│Evaluator │◀─────────┘
    return score │(LLM API) │  judge answers
                 └──────────┘
```

## How It Works

1. **TunableLLM** loads a model (e.g. Qwen3-8B) and registers forward hooks on every Attention and MLP layer
2. **Optuna** samples a set of parameter values (output scale, layer gain, temperature, etc.)
3. The model generates answers to 50 benchmark questions with those parameters applied
4. An **Evaluator** (powered by any LLM API you choose) scores each answer on accuracy, logic, style, creativity, and instruction-following
5. Optuna uses the scores to guide the next round of exploration
6. After hundreds of trials, **analyze** which parameters matter and how they interact

## Features

- **TunableLLM**: Dynamic Attention/MLP output scaling via Transformers forward hooks -- no model reloading needed
- **Multi-provider Evaluator**: Use whichever LLM API you prefer for judging
- **Optuna integration**: TPE-based search with interrupt/resume support and SQLite persistence
- **Analysis tools**: Parameter importance ranking, correlation analysis, interaction detection

## Supported Evaluation Providers

Use any of these to judge response quality. You only need **one**.

| Provider | Env Variable | Default Model | Est. Cost (1K trials) |
|----------|-------------|---------------|----------------------|
| `gemini-openai` | `GEMINI_API_KEY` | gemini-2.5-flash | ~$10 |
| `deepseek` | `DEEPSEEK_API_KEY` | deepseek-chat | ~$15 |
| `openai` | `OPENAI_API_KEY` | gpt-4o-mini | ~$30 |
| `moonshot` | `MOONSHOT_API_KEY` | kimi-k2 | ~$40 |
| `anthropic` | `ANTHROPIC_API_KEY` | claude-sonnet | ~$225 |
| `custom` | `LLM_API_KEY` | (specify) | varies |

Cost estimates assume 50 questions per trial, ~500 input tokens and ~200 output tokens per evaluation call.

## Requirements

- Python 3.10+
- CUDA GPU with 16GB+ VRAM (tested on RTX 3090, 24GB)
- One LLM API key (any provider above)

## Quick Start

```bash
git clone https://github.com/AwakeningOS/llm-param-explorer.git
cd llm-param-explorer
pip install -r requirements.txt
```

Set your API key:

```bash
# Pick ONE provider. Gemini Flash is recommended for cost efficiency.
export GEMINI_API_KEY=your_key_here
```

### 1. Check VRAM

```bash
python scripts/check_vram.py
```

Loads the model, registers hooks, runs a test generation, and reports VRAM usage.

### 2. Run an Experiment

```bash
# Cost-effective: Gemini Flash, 100 trials
python scripts/run_experiment.py \
  --trials 100 \
  --provider gemini-openai \
  --name my_experiment

# Fewer questions for a quick smoke test
python scripts/run_experiment.py \
  --trials 30 \
  --questions 10 \
  --provider gemini-openai \
  --name quick_test

# Use a different provider
export ANTHROPIC_API_KEY=your_key
python scripts/run_experiment.py \
  --trials 50 \
  --provider anthropic \
  --name claude_experiment

# Resume an interrupted experiment
python scripts/run_experiment.py \
  --trials 500 \
  --name my_experiment \
  --resume
```

### 3. Analyze Results

```bash
python scripts/analyze_results.py --name my_experiment --top 20
```

Outputs:
- Parameter importance ranking
- Parameter-score correlations
- Per-category score breakdown
- Parameter interaction pairs
- Markdown report (saved to `results/`)

## Tunable Parameters

### Attention Layer

| Parameter | Default | Search Range | What it does |
|-----------|---------|-------------|--------------|
| `attn_q_scale` | 1.0 | 0.8 - 1.2 | Scale Query projections |
| `attn_k_scale` | 1.0 | 0.8 - 1.2 | Scale Key projections |
| `attn_v_scale` | 1.0 | 0.8 - 1.2 | Scale Value projections |
| `attn_output_scale` | 1.0 | 0.8 - 1.2 | Scale attention output |
| `attn_softmax_temp` | 1.0 | 0.5 - 2.0 | Softmax temperature |
| `attn_smooth_beta` | 0.0 | 0.0 - 0.1 | EMA smoothing coefficient |

### MLP Layer

| Parameter | Default | Search Range | What it does |
|-----------|---------|-------------|--------------|
| `mlp_gate_scale` | 1.0 | 0.8 - 1.2 | Scale gate projection |
| `mlp_up_scale` | 1.0 | 0.8 - 1.2 | Scale up projection |
| `mlp_down_scale` | 1.0 | 0.8 - 1.2 | Scale down projection |

### Layer Depth

| Parameter | Default | Search Range | What it does |
|-----------|---------|-------------|--------------|
| `shallow_layer_gain` | 1.0 | 0.9 - 1.1 | Gain for layers 0-33% |
| `middle_layer_gain` | 1.0 | 0.9 - 1.1 | Gain for layers 33-66% |
| `deep_layer_gain` | 1.0 | 0.9 - 1.1 | Gain for layers 66-100% |

### Generation

| Parameter | Default | Search Range | What it does |
|-----------|---------|-------------|--------------|
| `temperature` | 0.7 | 0.3 - 1.5 | Sampling temperature |
| `top_p` | 0.9 | 0.7 - 1.0 | Nucleus sampling threshold |
| `repetition_penalty` | 1.0 | 1.0 - 1.3 | Repetition penalty |

## Evaluation Questions

50 questions across 10 categories designed to test different capabilities:

| Category | # | Tests |
|----------|---|-------|
| logic_basic | 5 | Syllogisms, transitivity, contrapositive |
| logic_paradox | 5 | Self-reference, Russell's paradox, omnipotence |
| language_ambiguity | 5 | Pronoun resolution, structural ambiguity |
| keigo (honorifics) | 5 | Japanese honorific/humble speech |
| math | 5 | Arithmetic, combinatorics |
| creative | 5 | Hypothetical scenarios, poetry, invention |
| instruction_following | 5 | Format constraints, JSON output |
| translation_jp_en | 5 | Japanese to English (idioms, business, technical) |
| translation_en_jp | 5 | English to Japanese (proverbs, casual, technical) |
| common_sense | 5 | World knowledge, physical reasoning |

## Project Structure

```
llm-param-explorer/
├── src/
│   ├── tunable_llm.py          # Hook-based tunable LLM wrapper
│   ├── evaluator.py            # Multi-provider evaluation
│   ├── optimizer.py            # Optuna parameter search
│   ├── logger.py               # JSONL logging & analysis
│   └── hooks/
│       ├── attention_hooks.py  # Attention forward hooks
│       └── mlp_hooks.py        # MLP forward hooks
├── data/
│   ├── questions.json          # 50 evaluation questions (JP + EN)
│   └── param_ranges.json       # Search range definitions
├── scripts/
│   ├── check_vram.py           # VRAM check & smoke test
│   ├── run_experiment.py       # Main experiment runner
│   └── analyze_results.py      # Post-experiment analysis
├── config.yaml                 # Default configuration
├── .env.example                # API key template
└── requirements.txt
```

## Adding a Custom Provider

Any OpenAI-compatible endpoint works out of the box:

```bash
export LLM_API_KEY=your_key
python scripts/run_experiment.py \
  --provider custom \
  --base-url http://localhost:8000/v1 \
  --eval-model my-local-model \
  --trials 100 \
  --name local_test
```

This works with vLLM, Ollama (with OpenAI compat), LM Studio, and similar tools.

## License

MIT
