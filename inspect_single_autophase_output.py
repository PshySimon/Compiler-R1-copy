#!/usr/bin/env python3

import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from agent_r1.tool.tools.comiler_autotuning.raw_tool.get_autophase import get_autophase_obs


def main():
    parser = argparse.ArgumentParser(description="Inspect raw model output for one LLVM IR file.")
    parser.add_argument(
        "--model-path",
        default="/home/featurize/app/Compiler-R1/models/Qwen2.5-1.5B-Instruct",
        help="Local Hugging Face model directory",
    )
    parser.add_argument(
        "--ll-file",
        required=True,
        help="Path to a single .ll file",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=350,
        help="Maximum new tokens to generate",
    )
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Torch device",
    )
    args = parser.parse_args()

    with open(args.ll_file, "r", encoding="utf-8") as f:
        ll_code = f.read()

    features = get_autophase_obs(ll_code)
    initial_inst_count = features.get("TotalInsts", "N/A")
    instruction = f"""Act as a compiler optimization expert finding an optimal pass sequence for LLVM IR, aiming to reduce the total instruction count.
The LLVM IR code is represented by autophase features, the initial autophase features are:
```json
{json.dumps(features, indent=2)}
```
Initial instruction count: {initial_inst_count}
"""

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map=args.device,
    ).eval()

    if getattr(tokenizer, "chat_template", None):
        prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": instruction},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        prompt = f"<question>\n{instruction}\n</question>\n<answer>"

    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(args.device)

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = output[0][inputs["input_ids"].shape[1] :]
    generated_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)

    print(generated_text)
    print("\n===== stats =====")
    print(f"generated_tokens: {generated_tokens.shape[0]}")
    print(f"has_<answer>: {'<answer>' in generated_text}")
    print(f"has_</answer>: {'</answer>' in generated_text}")


if __name__ == "__main__":
    main()
