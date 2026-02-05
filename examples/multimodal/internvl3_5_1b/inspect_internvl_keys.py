#!/usr/bin/env python3
import argparse
import os
from collections import Counter

from safetensors import safe_open


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--max-samples", type=int, default=30)
    args = ap.parse_args()

    model_path = os.path.join(args.model_dir, "model.safetensors")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"model.safetensors not found: {model_path}")

    with safe_open(model_path, framework="pt") as f:
        keys = list(f.keys())

    print(f"total keys: {len(keys)}")
    print("\nfirst 10 keys:")
    for k in sorted(keys)[:10]:
        print("  ", k)

    def prefix(k, n=2):
        parts = k.split(".")
        return ".".join(parts[:n])

    c2 = Counter(prefix(k, 2) for k in keys)
    print("\nTop-level prefixes (2 segments):")
    for p, cnt in c2.most_common(20):
        print(f"  {p}: {cnt}")

    # show any vision / projector / mm related keys
    focus = [k for k in keys if any(x in k for x in ["vision", "visual", "image", "projector", "mm", "vit"])]
    print("\nVision-related sample keys:")
    for k in sorted(focus)[:args.max_samples]:
        print("  ", k)

    # show text/llm related sample keys
    llm = [k for k in keys if k.startswith("model.") or k.startswith("language")]
    print("\nLLM-related sample keys:")
    for k in sorted(llm)[:args.max_samples]:
        print("  ", k)

    # check biases presence
    has_q_bias = any("q_proj.bias" in k for k in keys)
    has_k_bias = any("k_proj.bias" in k for k in keys)
    has_v_bias = any("v_proj.bias" in k for k in keys)
    has_o_bias = any("o_proj.bias" in k for k in keys)
    print("\nBias checks:")
    print({
        "q_proj.bias": has_q_bias,
        "k_proj.bias": has_k_bias,
        "v_proj.bias": has_v_bias,
        "o_proj.bias": has_o_bias,
    })


if __name__ == "__main__":
    main()
