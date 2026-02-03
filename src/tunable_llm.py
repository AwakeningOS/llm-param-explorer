import copy
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Optional

from .hooks.attention_hooks import (
    create_attention_hook,
    create_q_proj_hook,
    create_k_proj_hook,
    create_v_proj_hook,
)
from .hooks.mlp_hooks import (
    create_mlp_hook,
    create_gate_proj_hook,
    create_up_proj_hook,
    create_activation_hook,
)


DEFAULT_PARAMS = {
    # === Attention layer params ===
    "attn_q_scale": 1.0,
    "attn_k_scale": 1.0,
    "attn_v_scale": 1.0,
    "attn_output_scale": 1.0,
    "attn_softmax_temp": 1.0,
    "attn_clamp_min": -100.0,
    "attn_clamp_max": 100.0,
    "attn_smooth_beta": 0.0,
    # === MLP layer params ===
    "mlp_gate_scale": 1.0,
    "mlp_up_scale": 1.0,
    "mlp_down_scale": 1.0,
    "mlp_activation_scale": 1.0,
    # === Layer-depth params ===
    "shallow_layer_gain": 1.0,
    "middle_layer_gain": 1.0,
    "deep_layer_gain": 1.0,
    # === Generation params ===
    "temperature": 0.7,
    "top_p": 0.9,
    "top_k": 50,
    "repetition_penalty": 1.0,
    # === Normalization params ===
    "layernorm_eps_scale": 1.0,
    "rms_norm_scale": 1.0,
}


class TunableLLM:
    """
    Inference-time tunable LLM wrapper using forward hooks.

    Hooks are registered on each transformer layer's attention and MLP submodules.
    Parameters can be updated at any time without reloading the model.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-8B",
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.model_name = model_name
        self.device = device
        self.dtype = dtype
        self.params: dict = copy.deepcopy(DEFAULT_PARAMS)
        self._hook_handles: list = []

        print(f"Loading tokenizer: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True
        )

        print(f"Loading model: {model_name} (dtype={dtype})")
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=dtype,
            device_map=device,
            trust_remote_code=True,
        )
        self.model.eval()

        self.total_layers = self.model.config.num_hidden_layers
        print(f"Model loaded: {self.total_layers} layers")

        self._register_hooks()
        print(f"Hooks registered. VRAM usage: {self.get_vram_usage():.2f} GB")

    def get_default_params(self) -> dict:
        """Return a copy of the default parameters."""
        return copy.deepcopy(DEFAULT_PARAMS)

    def update_params(self, new_params: dict) -> None:
        """
        Update tunable parameters in-place.
        Hooks reference self.params directly, so no re-registration needed.
        """
        for key, value in new_params.items():
            if key in self.params:
                self.params[key] = value
            else:
                print(f"Warning: unknown param '{key}', ignoring")

    def get_current_params(self) -> dict:
        return copy.deepcopy(self.params)

    def reset_params(self) -> None:
        """Reset all parameters to defaults."""
        self.params = copy.deepcopy(DEFAULT_PARAMS)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        system_prompt: Optional[str] = None,
    ) -> str:
        """Generate text with current parameters applied via hooks."""
        # Build messages for chat template
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)

        # Clear smoothing state
        self._clear_smooth_state()

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=max(self.params["temperature"], 0.01),
                top_p=self.params["top_p"],
                top_k=int(self.params["top_k"]),
                repetition_penalty=self.params["repetition_penalty"],
                do_sample=self.params["temperature"] > 0.01,
            )

        # Decode only new tokens
        input_len = inputs["input_ids"].shape[1]
        response_ids = outputs[0][input_len:]
        response = self.tokenizer.decode(response_ids, skip_special_tokens=True)

        # Strip Qwen3's <think>...</think> reasoning block if present
        response = re.sub(
            r"<think>.*?</think>\s*", "", response, flags=re.DOTALL
        )
        return response.strip()

    def _register_hooks(self) -> None:
        """Register forward hooks on all layers."""
        self._remove_hooks()

        for layer_idx in range(self.total_layers):
            layer = self.model.model.layers[layer_idx]

            # Attention submodule hooks
            h = layer.self_attn.register_forward_hook(
                create_attention_hook(self.params, layer_idx, self.total_layers)
            )
            self._hook_handles.append(h)

            # Q/K/V projection hooks
            h = layer.self_attn.q_proj.register_forward_hook(
                create_q_proj_hook(self.params)
            )
            self._hook_handles.append(h)

            h = layer.self_attn.k_proj.register_forward_hook(
                create_k_proj_hook(self.params)
            )
            self._hook_handles.append(h)

            h = layer.self_attn.v_proj.register_forward_hook(
                create_v_proj_hook(self.params)
            )
            self._hook_handles.append(h)

            # MLP submodule hooks
            h = layer.mlp.register_forward_hook(
                create_mlp_hook(self.params, layer_idx, self.total_layers)
            )
            self._hook_handles.append(h)

            # MLP gate/up projection hooks
            h = layer.mlp.gate_proj.register_forward_hook(
                create_gate_proj_hook(self.params)
            )
            self._hook_handles.append(h)

            h = layer.mlp.up_proj.register_forward_hook(
                create_up_proj_hook(self.params)
            )
            self._hook_handles.append(h)

        print(f"Registered {len(self._hook_handles)} hooks across {self.total_layers} layers")

    def _remove_hooks(self) -> None:
        """Remove all registered hooks."""
        for h in self._hook_handles:
            h.remove()
        self._hook_handles.clear()

    def _clear_smooth_state(self) -> None:
        """Clear smoothing state on attention modules."""
        for layer_idx in range(self.total_layers):
            layer = self.model.model.layers[layer_idx]
            if hasattr(layer.self_attn, "_prev_output"):
                layer.self_attn._prev_output = None

    def get_vram_usage(self) -> float:
        """Return current VRAM usage in GB."""
        if torch.cuda.is_available():
            return torch.cuda.memory_allocated() / (1024**3)
        return 0.0

    def get_vram_reserved(self) -> float:
        """Return reserved VRAM in GB."""
        if torch.cuda.is_available():
            return torch.cuda.memory_reserved() / (1024**3)
        return 0.0

    def __del__(self):
        self._remove_hooks()
