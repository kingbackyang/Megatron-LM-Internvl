#!/usr/bin/env python3
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="Path to InternVL3_5-1B HF directory")
    args = ap.parse_args()

    config_path = os.path.join(args.model_dir, "config.json")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"config.json not found: {config_path}")

    with open(config_path, "r") as f:
        cfg = json.load(f)

    print("=== top-level keys ===")
    print(sorted(cfg.keys()))

    text_cfg = cfg.get("text_config") or cfg.get("llm_config") or cfg.get("language_config")
    vision_cfg = cfg.get("vision_config") or cfg.get("vision_encoder_config")

    print("\n=== text_config ===")
    if isinstance(text_cfg, dict):
        print({
            "hidden_size": text_cfg.get("hidden_size"),
            "num_hidden_layers": text_cfg.get("num_hidden_layers"),
            "num_attention_heads": text_cfg.get("num_attention_heads"),
            "vocab_size": text_cfg.get("vocab_size"),
            "max_position_embeddings": text_cfg.get("max_position_embeddings"),
            "rope_theta": text_cfg.get("rope_theta"),
            "model_type": text_cfg.get("model_type"),
            "architectures": text_cfg.get("architectures"),
        })
    else:
        print("(text_config not found)")

    print("\n=== vision_config ===")
    if isinstance(vision_cfg, dict):
        print({
            "image_size": vision_cfg.get("image_size"),
            "patch_size": vision_cfg.get("patch_size"),
            "hidden_size": vision_cfg.get("hidden_size"),
            "num_hidden_layers": vision_cfg.get("num_hidden_layers"),
            "num_attention_heads": vision_cfg.get("num_attention_heads"),
            "model_type": vision_cfg.get("model_type"),
            "architectures": vision_cfg.get("architectures"),
        })
    else:
        print("(vision_config not found)")

    print("\n=== tokenizer ===")
    print({
        "tokenizer_class": cfg.get("tokenizer_class"),
        "tokenizer_model_max_length": cfg.get("model_max_length"),
    })


if __name__ == "__main__":
    main()
