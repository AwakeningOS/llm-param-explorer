import torch
from typing import Any


def create_attention_hook(params: dict, layer_idx: int, total_layers: int):
    """
    Attention層の出力を動的に調整するforward hookを生成する。

    対象モジュール: model.layers[i].self_attn
    hookはself_attnモジュール全体の出力に対して適用される。
    Qwen3のself_attnの出力は (attn_output, attn_weights, past_key_value) のタプル。
    """

    def hook_fn(module: torch.nn.Module, input: Any, output: Any):
        # output is a tuple: (attn_output, attn_weights, past_key_value)
        # attn_output: (batch, seq_len, hidden_size)
        attn_output = output[0]

        # Layer depth category
        depth_ratio = layer_idx / total_layers
        if depth_ratio < 0.33:
            gain = params.get("shallow_layer_gain", 1.0)
        elif depth_ratio < 0.66:
            gain = params.get("middle_layer_gain", 1.0)
        else:
            gain = params.get("deep_layer_gain", 1.0)

        # Apply attention output scale and layer gain
        attn_scale = params.get("attn_output_scale", 1.0)
        modified = attn_output * (attn_scale * gain)

        # Clamping
        clamp_min = params.get("attn_clamp_min", -100.0)
        clamp_max = params.get("attn_clamp_max", 100.0)
        if clamp_min > -100.0 or clamp_max < 100.0:
            modified = modified.clamp(min=clamp_min, max=clamp_max)

        # Smoothing (exponential moving average with previous output)
        smooth_beta = params.get("attn_smooth_beta", 0.0)
        if smooth_beta > 0.0:
            if hasattr(module, "_prev_output") and module._prev_output is not None:
                prev = module._prev_output
                if prev.shape == modified.shape:
                    modified = (1 - smooth_beta) * modified + smooth_beta * prev
            module._prev_output = modified.detach()

        # Return modified tuple
        return (modified,) + output[1:]

    return hook_fn


def create_q_proj_hook(params: dict):
    """Query projection スケーリング hook"""

    def hook_fn(module, input, output):
        scale = params.get("attn_q_scale", 1.0)
        if scale != 1.0:
            return output * scale
        return output

    return hook_fn


def create_k_proj_hook(params: dict):
    """Key projection スケーリング hook"""

    def hook_fn(module, input, output):
        scale = params.get("attn_k_scale", 1.0)
        if scale != 1.0:
            return output * scale
        return output

    return hook_fn


def create_v_proj_hook(params: dict):
    """Value projection スケーリング hook"""

    def hook_fn(module, input, output):
        scale = params.get("attn_v_scale", 1.0)
        if scale != 1.0:
            return output * scale
        return output

    return hook_fn
