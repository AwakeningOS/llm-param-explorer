import torch
from typing import Any


def create_mlp_hook(params: dict, layer_idx: int, total_layers: int):
    """
    MLP層全体の出力を動的に調整するforward hook。

    対象モジュール: model.layers[i].mlp
    Qwen3のMLPはgate_proj, up_proj, down_projで構成され、
    SiLU活性化を使用。出力は (batch, seq_len, hidden_size) のテンソル。
    """

    def hook_fn(module: torch.nn.Module, input: Any, output: torch.Tensor):
        # Layer depth category
        depth_ratio = layer_idx / total_layers
        if depth_ratio < 0.33:
            gain = params.get("shallow_layer_gain", 1.0)
        elif depth_ratio < 0.66:
            gain = params.get("middle_layer_gain", 1.0)
        else:
            gain = params.get("deep_layer_gain", 1.0)

        # Apply MLP down_scale and layer gain
        down_scale = params.get("mlp_down_scale", 1.0)
        modified = output * (down_scale * gain)

        return modified

    return hook_fn


def create_gate_proj_hook(params: dict):
    """Gate projection スケーリング hook"""

    def hook_fn(module, input, output):
        scale = params.get("mlp_gate_scale", 1.0)
        if scale != 1.0:
            return output * scale
        return output

    return hook_fn


def create_up_proj_hook(params: dict):
    """Up projection スケーリング hook"""

    def hook_fn(module, input, output):
        scale = params.get("mlp_up_scale", 1.0)
        if scale != 1.0:
            return output * scale
        return output

    return hook_fn


def create_activation_hook(params: dict):
    """
    活性化関数(SiLU)の後にスケーリングを適用するhook。
    Qwen3ではMLPのact_fn出力に対して適用。

    注意: Qwen3のMLPは gate * act(up) の形式なので、
    このhookはmlp.act_fnに登録するが、
    Qwen3MLP内部ではact_fnは属性として存在しないため、
    代わりにgate_proj出力に対してactivation_scaleを適用する。
    """

    def hook_fn(module, input, output):
        scale = params.get("mlp_activation_scale", 1.0)
        if scale != 1.0:
            return output * scale
        return output

    return hook_fn
