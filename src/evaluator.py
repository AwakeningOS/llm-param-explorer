import json
import os
import time
from abc import ABC, abstractmethod
from typing import Optional


EVAL_PROMPT_TEMPLATE = """あなたはLLMの回答品質を評価する専門家です。
以下の質問に対するLLMの回答を評価してください。

【質問】
{question}

【評価すべき観点】
{criteria}

【期待されるキーワード（参考）】
{expected_keywords}

{format_note}

【LLMの回答】
{response}

以下の観点で0-10点で評価してください。該当しない観点は-1としてください:
1. accuracy (正確性): 事実として正しいか、期待キーワードが含まれているか
2. logic (論理性): 推論が論理的に正しいか、飛躍がないか
3. style (文体): 文体・敬語が適切か、読みやすいか
4. creativity (創造性): 発想が豊かか、多角的な視点があるか
5. instruction_following (指示追従): 指示されたフォーマット・制約に従っているか

重要: 出力は以下のJSON形式のみ。説明文は不要。
```json
{{
    "accuracy": <0-10 or -1>,
    "logic": <0-10 or -1>,
    "style": <0-10 or -1>,
    "creativity": <0-10 or -1>,
    "instruction_following": <0-10 or -1>,
    "total": <有効な観点の平均を0-100にスケール>,
    "feedback": "<30文字以内の一言評価>"
}}
```"""


# ---------------------------------------------------------------------------
# Provider backends
# ---------------------------------------------------------------------------

class EvalProvider(ABC):
    """Abstract base class for LLM evaluation providers."""

    @abstractmethod
    def call(self, prompt: str) -> str:
        """Send a prompt and return the raw text response."""
        ...


class AnthropicProvider(EvalProvider):
    """Anthropic Claude API provider."""

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-20250514"):
        import anthropic
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model

    def call(self, prompt: str) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=512,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text


class OpenAICompatibleProvider(EvalProvider):
    """
    OpenAI-compatible API provider.
    Works with: OpenAI, Gemini (via OpenAI compat), Kimi/Moonshot,
    DeepSeek, Groq, Together, local vLLM, etc.

    Set base_url to point to any OpenAI-compatible endpoint:
      - OpenAI:    https://api.openai.com/v1
      - Gemini:    https://generativelanguage.googleapis.com/v1beta/openai
      - Moonshot:  https://api.moonshot.cn/v1
      - DeepSeek:  https://api.deepseek.com/v1
    """

    def __init__(self, api_key: str, model: str, base_url: str):
        from openai import OpenAI
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    def call(self, prompt: str) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=512,
        )
        return resp.choices[0].message.content


class GoogleGeminiProvider(EvalProvider):
    """Google Gemini native SDK provider."""

    def __init__(self, api_key: str, model: str = "gemini-2.5-flash"):
        import google.generativeai as genai
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model)

    def call(self, prompt: str) -> str:
        resp = self.model.generate_content(prompt)
        return resp.text


# ---------------------------------------------------------------------------
# Provider factory
# ---------------------------------------------------------------------------

PROVIDER_PRESETS = {
    "anthropic": {
        "class": "AnthropicProvider",
        "env_key": "ANTHROPIC_API_KEY",
        "default_model": "claude-sonnet-4-20250514",
    },
    "openai": {
        "class": "OpenAICompatibleProvider",
        "env_key": "OPENAI_API_KEY",
        "default_model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1",
    },
    "gemini": {
        "class": "GoogleGeminiProvider",
        "env_key": "GEMINI_API_KEY",
        "default_model": "gemini-2.5-flash",
    },
    "gemini-openai": {
        "class": "OpenAICompatibleProvider",
        "env_key": "GEMINI_API_KEY",
        "default_model": "gemini-2.5-flash",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
    },
    "moonshot": {
        "class": "OpenAICompatibleProvider",
        "env_key": "MOONSHOT_API_KEY",
        "default_model": "kimi-k2",
        "base_url": "https://api.moonshot.cn/v1",
    },
    "deepseek": {
        "class": "OpenAICompatibleProvider",
        "env_key": "DEEPSEEK_API_KEY",
        "default_model": "deepseek-chat",
        "base_url": "https://api.deepseek.com/v1",
    },
}


def create_provider(
    provider_name: str,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
) -> EvalProvider:
    """
    Create an evaluation provider by name.

    Args:
        provider_name: one of 'anthropic', 'openai', 'gemini',
                       'gemini-openai', 'moonshot', 'deepseek'
                       or 'custom' (requires base_url)
        api_key:  API key (falls back to env var)
        model:    model name (falls back to preset default)
        base_url: base URL for OpenAI-compatible endpoints
    """
    if provider_name == "custom":
        if not base_url:
            raise ValueError("custom provider requires base_url")
        key = api_key or os.environ.get("LLM_API_KEY", "")
        mdl = model or "default"
        return OpenAICompatibleProvider(api_key=key, model=mdl, base_url=base_url)

    preset = PROVIDER_PRESETS.get(provider_name)
    if not preset:
        raise ValueError(
            f"Unknown provider '{provider_name}'. "
            f"Available: {list(PROVIDER_PRESETS.keys())} or 'custom'"
        )

    key = api_key or os.environ.get(preset["env_key"], "")
    if not key:
        raise ValueError(
            f"API key not found. Set {preset['env_key']} or pass api_key."
        )

    mdl = model or preset["default_model"]
    cls_name = preset["class"]

    if cls_name == "AnthropicProvider":
        return AnthropicProvider(api_key=key, model=mdl)
    elif cls_name == "GoogleGeminiProvider":
        return GoogleGeminiProvider(api_key=key, model=mdl)
    elif cls_name == "OpenAICompatibleProvider":
        url = base_url or preset.get("base_url", "")
        return OpenAICompatibleProvider(api_key=key, model=mdl, base_url=url)
    else:
        raise ValueError(f"Unknown provider class: {cls_name}")


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class Evaluator:
    """
    LLM-based response quality evaluator.

    Supports multiple API providers: Anthropic, OpenAI, Gemini,
    Moonshot/Kimi, DeepSeek, or any OpenAI-compatible endpoint.
    """

    def __init__(
        self,
        provider_name: str = "anthropic",
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        max_retries: int = 3,
        retry_delay: float = 2.0,
    ):
        self.provider = create_provider(
            provider_name, api_key=api_key, model=model, base_url=base_url,
        )
        self.provider_name = provider_name
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self._call_count = 0

    def evaluate_single(self, question: dict, response: str) -> dict:
        """Evaluate a single LLM response against a question."""
        prompt = self._build_eval_prompt(question, response)

        for attempt in range(self.max_retries):
            try:
                result_text = self.provider.call(prompt)
                self._call_count += 1
                return self._parse_scores(result_text)
            except Exception as e:
                is_rate_limit = "rate" in str(e).lower() or "429" in str(e)
                if is_rate_limit:
                    wait = self.retry_delay * (2 ** attempt)
                    print(f"Rate limited, waiting {wait}s...")
                    time.sleep(wait)
                elif attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    print(f"Eval error after {self.max_retries} retries: {e}")
                    return self._empty_scores("API error")

        return self._empty_scores("Max retries exceeded")

    def evaluate_batch(self, questions: list, responses: list) -> dict:
        """Evaluate a batch of question-response pairs."""
        if len(questions) != len(responses):
            raise ValueError("questions and responses must have same length")

        per_question = []
        category_totals = {}
        category_counts = {}
        start_calls = self._call_count

        for q, r in zip(questions, responses):
            scores = self.evaluate_single(q, r)
            scores["question_id"] = q.get("id", "unknown")
            scores["category"] = q.get("category", "unknown")
            per_question.append(scores)

            cat = q.get("category", "unknown")
            if cat not in category_totals:
                category_totals[cat] = 0.0
                category_counts[cat] = 0
            category_totals[cat] += scores.get("total", 0)
            category_counts[cat] += 1

        category_scores = {
            cat: category_totals[cat] / category_counts[cat]
            for cat in category_totals
        }
        overall = (
            sum(s.get("total", 0) for s in per_question) / len(per_question)
            if per_question
            else 0.0
        )

        return {
            "per_question": per_question,
            "category_scores": category_scores,
            "overall_total": overall,
            "api_calls": self._call_count - start_calls,
        }

    def get_call_count(self) -> int:
        return self._call_count

    def _build_eval_prompt(self, question: dict, response: str) -> str:
        criteria_list = question.get("criteria", ["accuracy"])
        criteria_str = ", ".join(criteria_list)
        keywords = question.get("expected_keywords", [])
        keywords_str = ", ".join(keywords) if keywords else "（特になし）"

        format_note = ""
        if "expected_format" in question:
            format_note = f"【期待されるフォーマット】\n{question['expected_format']}"

        return EVAL_PROMPT_TEMPLATE.format(
            question=question["prompt"],
            criteria=criteria_str,
            expected_keywords=keywords_str,
            format_note=format_note,
            response=response,
        )

    def _parse_scores(self, text: str) -> dict:
        json_str = text
        if "```json" in text:
            start = text.index("```json") + 7
            end = text.index("```", start)
            json_str = text[start:end].strip()
        elif "```" in text:
            start = text.index("```") + 3
            end = text.index("```", start)
            json_str = text[start:end].strip()
        elif "{" in text:
            start = text.index("{")
            end = text.rindex("}") + 1
            json_str = text[start:end]

        try:
            data = json.loads(json_str)
            scores = {}
            for key in [
                "accuracy", "logic", "style", "creativity",
                "instruction_following",
            ]:
                val = data.get(key, -1)
                if isinstance(val, (int, float)) and 0 <= val <= 10:
                    scores[key] = float(val)
                else:
                    scores[key] = -1.0

            valid = [v for v in scores.values() if v >= 0]
            total = (sum(valid) / len(valid)) * 10 if valid else 0.0

            return {
                "scores": scores,
                "total": round(total, 2),
                "feedback": data.get("feedback", ""),
            }
        except (json.JSONDecodeError, ValueError) as e:
            print(f"Failed to parse evaluation response: {e}")
            print(f"Raw text: {text[:200]}")
            return self._empty_scores("Parse error")

    def _empty_scores(self, reason: str) -> dict:
        return {
            "scores": {
                "accuracy": -1, "logic": -1, "style": -1,
                "creativity": -1, "instruction_following": -1,
            },
            "total": 0.0,
            "feedback": reason,
        }
