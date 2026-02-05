#!/usr/bin/env python3
import argparse
import json
import os

import numpy as np
import torch
from PIL import Image


def _extract_logits(outputs):
    if outputs is None:
        return None
    if hasattr(outputs, "logits") and outputs.logits is not None:
        return outputs.logits
    if isinstance(outputs, dict):
        for key in ("logits", "lm_logits", "text_logits", "language_logits"):
            if key in outputs and outputs[key] is not None:
                return outputs[key]
    for attr in ("language_model_outputs", "text_model_output", "lm_output"):
        if hasattr(outputs, attr):
            lm_out = getattr(outputs, attr)
            if hasattr(lm_out, "logits") and lm_out.logits is not None:
                return lm_out.logits
            if isinstance(lm_out, dict) and "logits" in lm_out and lm_out["logits"] is not None:
                return lm_out["logits"]
    if isinstance(outputs, (tuple, list)) and len(outputs) > 0:
        if torch.is_tensor(outputs[0]):
            return outputs[0]
    return None


def _extract_hidden(outputs):
    if outputs is None:
        return None
    if hasattr(outputs, "hidden_states") and outputs.hidden_states:
        return outputs.hidden_states[-1]
    if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
        return outputs.last_hidden_state
    if isinstance(outputs, dict):
        if "hidden_states" in outputs and outputs["hidden_states"]:
            return outputs["hidden_states"][-1]
        if "last_hidden_state" in outputs and outputs["last_hidden_state"] is not None:
            return outputs["last_hidden_state"]
    if isinstance(outputs, (tuple, list)) and len(outputs) > 0:
        if torch.is_tensor(outputs[0]):
            return outputs[0]
    return None


def _get_lm_head(model):
    if hasattr(model, "get_output_embeddings"):
        lm_head = model.get_output_embeddings()
        if lm_head is not None:
            return lm_head
    if hasattr(model, "language_model"):
        lm = model.language_model
        if hasattr(lm, "get_output_embeddings"):
            lm_head = lm.get_output_embeddings()
            if lm_head is not None:
                return lm_head
        if hasattr(lm, "lm_head"):
            return lm.lm_head
    return None


def _get_skip_token_ids(tokenizer, model):
    skip_tokens = ["<IMG_CONTEXT>", "<img>", "</img>", "<image>"]
    skip_ids = set()

    if tokenizer is not None:
        unk_id = getattr(tokenizer, "unk_token_id", None)
        for tok in skip_tokens:
            try:
                tid = tokenizer.convert_tokens_to_ids(tok)
            except Exception:
                tid = None
            if tid is not None and tid != unk_id:
                skip_ids.add(int(tid))

    image_token_id = getattr(getattr(model, "config", None), "image_token_id", None)
    if image_token_id is not None:
        if isinstance(image_token_id, (list, tuple)):
            skip_ids.update(int(x) for x in image_token_id)
        else:
            skip_ids.add(int(image_token_id))

    return skip_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, help="HF InternVL model directory")
    ap.add_argument("--image", required=True, help="image path")
    ap.add_argument("--prompt", required=True, help="prompt text (include <image> if needed)")
    ap.add_argument("--out", required=True, help="output .npy for prompt logprobs")
    ap.add_argument("--out-meta", default=None, help="optional json metadata")
    ap.add_argument("--out-vision", default=None, help="optional .npy for vision features")
    ap.add_argument(
        "--out-vision-pre",
        default=None,
        help="optional .npy for vision features before projection (after pixel shuffle)",
    )
    ap.add_argument("--device", default="cuda", help="cuda or cpu")
    ap.add_argument("--text-only", action="store_true", default=False, help="text-only test")
    args = ap.parse_args()

    try:
        from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor
    except Exception as e:
        raise RuntimeError("transformers is required for HF consistency test") from e

    device = torch.device(args.device)

    # NOTE: InternVL requires trust_remote_code and may need model code present.
    model = None
    try:
        model = AutoModelForImageTextToText.from_pretrained(
            args.model_dir,
            dtype=torch.bfloat16,
            trust_remote_code=True,
        )
    except Exception:
        model = AutoModel.from_pretrained(
            args.model_dir,
            dtype=torch.bfloat16,
            trust_remote_code=True,
        )
    model = model.eval().to(device)
    processor = AutoProcessor.from_pretrained(args.model_dir, trust_remote_code=True)
    tokenizer = getattr(processor, "tokenizer", None)

    prompt = args.prompt
    if "<IMG_CONTEXT>" not in prompt and "<image>" in prompt:
        prompt = prompt.replace("<image>", "<IMG_CONTEXT>")
    if "<img>" in prompt or "</img>" in prompt:
        prompt = prompt.replace("<img>", "").replace("</img>", "")
        if "<IMG_CONTEXT>" not in prompt and "<image>" in prompt:
            prompt = prompt.replace("<image>", "<IMG_CONTEXT>")

    if args.text_only:
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is None:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}
    else:
        image = Image.open(args.image).convert("RGB")
        inputs = processor(images=image, text=prompt, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

    target_model = model
    if args.text_only and hasattr(model, "language_model"):
        target_model = model.language_model

    with torch.no_grad():
        try:
            outputs = target_model(**inputs, return_dict=True, output_hidden_states=True)
        except TypeError:
            outputs = target_model(**inputs)

    if (args.out_vision or args.out_vision_pre) and not args.text_only:
        try:
            pixel_values = inputs.get("pixel_values", None)
            if pixel_values is not None and hasattr(model, "get_image_features"):
                vision_model = getattr(model, "model", model)
                vision_feature_layer = getattr(
                    vision_model.config, "vision_feature_layer", -1
                )
                vision_feature_select_strategy = getattr(
                    vision_model.config, "vision_feature_select_strategy", "default"
                )
                pixel_values = pixel_values.to(dtype=vision_model.dtype)
                if vision_feature_layer == -1:
                    vision_feats = vision_model.vision_tower(pixel_values=pixel_values).last_hidden_state
                else:
                    vision_feats = vision_model.vision_model(
                        pixel_values=pixel_values
                    ).hidden_states[vision_feature_layer]
                if vision_feature_select_strategy == "default":
                    vision_feats = vision_feats[:, 1:, :]

                channels = vision_feats.shape[1]
                feature_size = int(channels**0.5)
                batch_size = vision_feats.shape[0]
                vision_feats = vision_feats.reshape(batch_size, feature_size, feature_size, -1)
                vision_feats = vision_model.pixel_shuffle(
                    vision_feats, scale_factor=vision_model.config.downsample_ratio
                )
                vision_feats = vision_feats.reshape(batch_size, -1, vision_feats.shape[-1])
                if args.out_vision_pre:
                    np.save(args.out_vision_pre, vision_feats.detach().cpu().float().numpy())

                if args.out_vision:
                    vision_feats = vision_model.multi_modal_projector(vision_feats)
                    np.save(args.out_vision, vision_feats.detach().cpu().float().numpy())
        except Exception as e:
            raise RuntimeError(f"failed to dump vision features: {e}") from e

    # Try to find logits in common locations.
    logits = _extract_logits(outputs)
    logits_source = "output"
    if logits is None:
        hidden = _extract_hidden(outputs)
        lm_head = _get_lm_head(model)
        if hidden is not None and lm_head is not None:
            try:
                logits = lm_head(hidden)
                logits_source = "lm_head(hidden)"
            except Exception:
                logits = None

    if logits is None:
        raise RuntimeError(
            "HF output does not contain logits, and lm_head fallback failed. "
            "Check model forward output."
        )

    logits = logits[0]  # [seq, vocab]
    input_ids = inputs["input_ids"][0]
    tokenizer = getattr(processor, "tokenizer", None)
    skip_ids = _get_skip_token_ids(tokenizer, model) if not args.text_only else set()

    logprobs = torch.log_softmax(logits, dim=-1)
    # logprob of each prompt token (except first)
    lp = []
    kept_ids = []
    for i in range(1, input_ids.shape[0]):
        tok_id = int(input_ids[i].item())
        if tok_id in skip_ids:
            continue
        lp.append(logprobs[i - 1, tok_id].item())
        kept_ids.append(tok_id)

    np.save(args.out, np.array(lp, dtype=np.float32))

    if args.out_meta:
        meta = {
            "prompt": args.prompt,
            "input_ids": input_ids.detach().cpu().tolist(),
            "kept_input_ids": kept_ids,
            "num_prompt_logprobs": len(lp),
            "logits_source": logits_source,
            "skip_token_ids": sorted(skip_ids),
        }
        with open(args.out_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
