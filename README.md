# LLM Param Explorer

LLM の推論時パラメータ（Attention 層・MLP 層の gain / scale / clamp 等）を **自動探索** し、
「どのパラメータが出力品質のどの側面に影響するか」を発見するシステム。

## Concept

- LoRA は数万データ×数百万パラメータを蒸留するが、時間がかかる
- 推論時パラメータ（~20 個）を直接探索すれば、短いループで効果を検証できる
- Optuna で数百〜数千回試行し、パラメータ間の相互作用を自動発見する

```
┌──────────┐     ┌──────────┐     ┌──────────┐
│  Optuna  │────▶│ TunableLLM│────▶│  50 Q&A  │
│ (探索)    │     │ (hook付き) │     │  (生成)   │
└──────────┘     └──────────┘     └────┬─────┘
      ▲                                │
      │          ┌──────────┐          │
      └──────────│Evaluator │◀─────────┘
     スコア返却   │(LLM API) │  回答を評価
                 └──────────┘
```

## Features

- **TunableLLM**: Transformers の forward hook で Attention/MLP 出力を動的スケーリング
- **Multi-provider Evaluator**: 評価用 LLM は好きなサービスを選択可能
- **Optuna 統合**: TPE ベースの自動パラメータ探索、中断・再開対応
- **分析ツール**: パラメータ重要度、相関分析、相互作用検出

## Supported Evaluation Providers

| Provider | Env Variable | Default Model | Cost (per 1K trials, 50 questions) |
|----------|-------------|---------------|-------------------------------------|
| `gemini-openai` | `GEMINI_API_KEY` | gemini-2.5-flash | ~$10 |
| `moonshot` | `MOONSHOT_API_KEY` | kimi-k2 | ~$40 |
| `openai` | `OPENAI_API_KEY` | gpt-4o-mini | ~$30 |
| `anthropic` | `ANTHROPIC_API_KEY` | claude-sonnet | ~$225 |
| `deepseek` | `DEEPSEEK_API_KEY` | deepseek-chat | ~$15 |
| `custom` | `LLM_API_KEY` | (指定) | - |

## Requirements

- Python 3.10+
- CUDA GPU (16GB+ VRAM recommended)
- LLM API key (いずれか 1 つ)

## Setup

```bash
git clone https://github.com/YOUR_USER/llm-param-explorer.git
cd llm-param-explorer

pip install -r requirements.txt

# API キーを設定 (使いたいプロバイダのものだけでOK)
cp .env.example .env
# .env を編集して API キーを記入
```

## Usage

### 1. VRAM Check

```bash
python scripts/check_vram.py
```

モデルのロード、hook 登録、テスト生成を行い VRAM 使用量をレポート。

### 2. Run Experiment

```bash
# Gemini Flash で 100 試行 (コスパ推奨)
export GEMINI_API_KEY=your_key
python scripts/run_experiment.py \
  --trials 100 \
  --provider gemini-openai \
  --name my_experiment

# Claude で 50 試行
export ANTHROPIC_API_KEY=your_key
python scripts/run_experiment.py \
  --trials 50 \
  --provider anthropic \
  --name claude_experiment

# 質問数を絞って高速テスト
python scripts/run_experiment.py \
  --trials 30 \
  --questions 10 \
  --provider gemini-openai \
  --name quick_test

# 中断後に再開
python scripts/run_experiment.py \
  --trials 500 \
  --name my_experiment \
  --resume
```

### 3. Analyze Results

```bash
python scripts/analyze_results.py --name my_experiment --top 20
```

Output:
- パラメータ重要度ランキング
- パラメータ-スコア相関
- カテゴリ別スコア
- パラメータ相互作用
- Markdown レポート (`results/` に出力)

## Tunable Parameters

| Category | Parameter | Default | Search Range |
|----------|----------|---------|-------------|
| Attention | `attn_q_scale` | 1.0 | 0.8 - 1.2 |
| Attention | `attn_k_scale` | 1.0 | 0.8 - 1.2 |
| Attention | `attn_v_scale` | 1.0 | 0.8 - 1.2 |
| Attention | `attn_output_scale` | 1.0 | 0.8 - 1.2 |
| Attention | `attn_softmax_temp` | 1.0 | 0.5 - 2.0 |
| Attention | `attn_smooth_beta` | 0.0 | 0.0 - 0.1 |
| MLP | `mlp_gate_scale` | 1.0 | 0.8 - 1.2 |
| MLP | `mlp_up_scale` | 1.0 | 0.8 - 1.2 |
| MLP | `mlp_down_scale` | 1.0 | 0.8 - 1.2 |
| Layer depth | `shallow_layer_gain` | 1.0 | 0.9 - 1.1 |
| Layer depth | `middle_layer_gain` | 1.0 | 0.9 - 1.1 |
| Layer depth | `deep_layer_gain` | 1.0 | 0.9 - 1.1 |
| Generation | `temperature` | 0.7 | 0.3 - 1.5 |
| Generation | `top_p` | 0.9 | 0.7 - 1.0 |
| Generation | `repetition_penalty` | 1.0 | 1.0 - 1.3 |

## Project Structure

```
llm-param-explorer/
├── src/
│   ├── tunable_llm.py        # Hook-based tunable LLM wrapper
│   ├── evaluator.py          # Multi-provider evaluation (Claude/Gemini/Kimi/...)
│   ├── optimizer.py          # Optuna parameter search
│   ├── logger.py             # JSONL logging & analysis
│   └── hooks/
│       ├── attention_hooks.py
│       └── mlp_hooks.py
├── data/
│   ├── questions.json        # 50 evaluation questions (JP + EN)
│   └── param_ranges.json     # Parameter search ranges
├── scripts/
│   ├── check_vram.py         # VRAM check
│   ├── run_experiment.py     # Main runner
│   └── analyze_results.py    # Result analysis
├── config.yaml
├── .env.example
└── requirements.txt
```

## Evaluation Questions

50 questions across 10 categories:

| Category | Questions | What it tests |
|----------|-----------|---------------|
| logic_basic | 5 | Syllogisms, transitivity |
| logic_paradox | 5 | Self-reference, Russell's paradox |
| language_ambiguity | 5 | Pronoun resolution, structural ambiguity |
| keigo | 5 | Japanese honorifics |
| math | 5 | Arithmetic, probability |
| creative | 5 | Hypothetical scenarios, poetry |
| instruction_following | 5 | Format constraints, JSON output |
| translation_jp_en | 5 | Japanese to English |
| translation_en_jp | 5 | English to Japanese |
| common_sense | 5 | World knowledge |

## License

MIT
