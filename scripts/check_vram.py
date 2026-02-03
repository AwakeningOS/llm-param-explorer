"""
VRAM check script for Qwen3-8B.
Loads the model in fp16, registers hooks, runs a test generation,
and reports VRAM usage at each stage.
"""

import sys
import os
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.tunable_llm import TunableLLM


def format_gb(bytes_val):
    return f"{bytes_val / (1024**3):.2f} GB"


def main():
    print("=" * 60)
    print("VRAM Check for LLM Param Explorer")
    print("=" * 60)

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available.")
        sys.exit(1)

    gpu_name = torch.cuda.get_device_name(0)
    total_vram = torch.cuda.get_device_properties(0).total_memory
    print(f"GPU: {gpu_name}")
    print(f"Total VRAM: {format_gb(total_vram)}")
    print(f"Currently allocated: {format_gb(torch.cuda.memory_allocated())}")
    print()

    # Stage 1: Load model
    print("[Stage 1] Loading Qwen3-8B in float16...")
    try:
        llm = TunableLLM(
            model_name="Qwen/Qwen3-8B",
            device="cuda",
            dtype=torch.float16,
        )
    except Exception as e:
        print(f"ERROR loading model: {e}")
        print()
        print("Trying fallback: Qwen/Qwen3-4B")
        try:
            llm = TunableLLM(
                model_name="Qwen/Qwen3-4B",
                device="cuda",
                dtype=torch.float16,
            )
        except Exception as e2:
            print(f"ERROR loading fallback model: {e2}")
            sys.exit(1)

    allocated_after_load = torch.cuda.memory_allocated()
    reserved_after_load = torch.cuda.memory_reserved()
    print(f"VRAM allocated after model load: {format_gb(allocated_after_load)}")
    print(f"VRAM reserved after model load:  {format_gb(reserved_after_load)}")
    print()

    # Stage 2: Test generation
    print("[Stage 2] Running test generation...")
    test_prompt = "Hello, please introduce yourself briefly."
    response = llm.generate(test_prompt, max_new_tokens=64)
    print(f"Prompt: {test_prompt}")
    print(f"Response: {response[:200]}")
    print()

    allocated_after_gen = torch.cuda.memory_allocated()
    reserved_after_gen = torch.cuda.memory_reserved()
    print(f"VRAM allocated after generation: {format_gb(allocated_after_gen)}")
    print(f"VRAM reserved after generation:  {format_gb(reserved_after_gen)}")
    print()

    # Stage 3: Test with modified params
    print("[Stage 3] Testing parameter modification...")
    llm.update_params({
        "attn_output_scale": 0.95,
        "deep_layer_gain": 1.05,
        "temperature": 0.5,
    })
    response2 = llm.generate(test_prompt, max_new_tokens=64)
    print(f"Response (modified params): {response2[:200]}")
    print()

    allocated_after_mod = torch.cuda.memory_allocated()
    print(f"VRAM allocated after modified gen: {format_gb(allocated_after_mod)}")
    print()

    # Summary
    remaining_vram = total_vram - torch.cuda.memory_reserved()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Model: {llm.model_name}")
    print(f"Total layers: {llm.total_layers}")
    print(f"Hooks registered: {len(llm._hook_handles)}")
    print(f"VRAM for model: {format_gb(allocated_after_load)}")
    print(f"Peak VRAM (reserved): {format_gb(reserved_after_gen)}")
    print(f"Remaining VRAM: {format_gb(remaining_vram)}")
    print()

    if remaining_vram / (1024**3) > 4.0:
        print("STATUS: OK - Sufficient VRAM headroom for batch generation")
    elif remaining_vram / (1024**3) > 1.0:
        print("STATUS: WARNING - Limited VRAM, may need shorter max_new_tokens")
    else:
        print("STATUS: CRITICAL - Very low VRAM, consider using a smaller model")

    # Cleanup
    del llm
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
