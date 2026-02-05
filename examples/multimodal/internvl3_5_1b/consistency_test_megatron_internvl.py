#!/usr/bin/env python3
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image

# Add repo root (Megatron-LM) and examples/multimodal to the path.
REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.path.pardir, os.path.pardir, os.path.pardir)
)
sys.path.append(REPO_ROOT)
sys.path.append(os.path.join(REPO_ROOT, "examples", "multimodal"))

from examples.multimodal.image_processing import ImageTransform
from examples.multimodal.model import model_provider
from examples.multimodal.multimodal_args import add_multimodal_extra_args
from megatron.core.enums import ModelType
from megatron.core.inference.engines import StaticInferenceEngine
from megatron.core.inference.inference_request import InferenceRequest
from megatron.core.inference.inference_request import VLMInferenceRequest
from megatron.core.inference.model_inference_wrappers.gpt.gpt_inference_wrapper import (
    GPTInferenceWrapper,
)
from megatron.core.inference.model_inference_wrappers.inference_wrapper_config import (
    InferenceWrapperConfig,
)
from megatron.core.inference.model_inference_wrappers.multimodal.vlm_inference_wrapper import (
    VLMInferenceWrapper,
)
from megatron.core.inference.sampling_params import SamplingParams
from megatron.core.inference.text_generation_controllers.text_generation_controller import (
    TextGenerationController,
)
from megatron.core.inference.text_generation_controllers.vlm_text_generation_controller import (
    VLMTextGenerationController,
)
from megatron.core.models.vision.clip_vit_model import get_num_image_embeddings
from megatron.core.models.multimodal.llava_model import IMAGE_TOKEN, pixel_shuffle
from megatron.core.utils import get_model_config
from megatron.training import get_args, get_model, get_tokenizer, print_rank_0
from megatron.training.checkpointing import load_checkpoint
from megatron.training.initialize import initialize_megatron


def add_consistency_args(parser):
    parser = add_multimodal_extra_args(parser)
    group = parser.add_argument_group(title="consistency-test")
    group.add_argument("--image", required=True, help="image path")
    group.add_argument("--prompt", required=True, help="prompt text (include <image> if needed)")
    group.add_argument("--out", required=True, help="output .npy for prompt logprobs")
    group.add_argument("--out-meta", default=None, help="optional json metadata")
    group.add_argument("--out-vision", default=None, help="optional .npy for vision features")
    group.add_argument(
        "--out-vision-pre",
        default=None,
        help="optional .npy for vision features before projection (after pixel shuffle)",
    )
    group.add_argument(
        "--out-proj",
        default=None,
        help="optional .npz dump of vision projection weights",
    )
    group.add_argument("--max-new-tokens", type=int, default=0, help="0 for prompt logprobs only")
    group.add_argument(
        "--use-hf-processor",
        action="store_true",
        default=False,
        help="Use HF AutoProcessor for image preprocessing (tiling/normalize) to match HF",
    )
    group.add_argument(
        "--text-only",
        action="store_true",
        default=False,
        help="Text-only test (no image tokens, no image processing)",
    )
    return parser


def _get_skip_token_ids(tokenizer):
    skip_tokens = ["<IMG_CONTEXT>", "<img>", "</img>", IMAGE_TOKEN]
    skip_ids = set()
    # MultimodalTokenizer wraps _HuggingFaceTokenizer as _tokenizer
    inner = getattr(tokenizer, "_tokenizer", None)
    vocab = getattr(inner, "vocab", None)
    if vocab is not None:
        for tok in skip_tokens:
            tid = vocab.get(tok)
            if tid is not None:
                skip_ids.add(int(tid))
    return skip_ids


def main():
    initialize_megatron(extra_args_provider=add_consistency_args)
    args = get_args()
    if hasattr(args, "no_load_rng"):
        args.no_load_rng = True

    model_list = get_model(model_provider, ModelType.encoder_or_decoder, wrap_with_ddp=False)
    if args.load is not None:
        load_checkpoint(model_list, None, None)
    if isinstance(model_list, list):
        if len(model_list) != 1:
            raise RuntimeError(
                "interleaving schedule is not supported for inference (model list > 1). "
                "Disable virtual pipeline parallelism."
            )
        model = model_list[0]
    else:
        model = model_list

    # Debug config and key module types to verify TE/qk_layernorm/rope settings.
    base_model = model.module if hasattr(model, "module") else model
    lm = None
    if hasattr(base_model, "language_model"):
        lm = base_model.language_model
    elif hasattr(base_model, "decoder"):
        lm = base_model
    cfg_source = lm if lm is not None else base_model
    try:
        cfg = get_model_config(cfg_source)
    except Exception:
        cfg = None

    print_rank_0("[Debug] transformer_impl(arg): {}".format(getattr(args, "transformer_impl", None)))
    print_rank_0("[Debug] args.rotary_base={}".format(getattr(args, "rotary_base", None)))
    if cfg is not None:
        print_rank_0(
            "[Debug] cfg: normalization={}, qk_layernorm={}, kv_channels={}, num_query_groups={}, "
            "num_attention_heads={}, hidden_size={}, rotary_base={}, rotary_interleaved={}, "
            "attention_backend={}".format(
                getattr(cfg, "normalization", None),
                getattr(cfg, "qk_layernorm", None),
                getattr(cfg, "kv_channels", None),
                getattr(cfg, "num_query_groups", None),
                getattr(cfg, "num_attention_heads", None),
                getattr(cfg, "hidden_size", None),
                getattr(cfg, "rotary_base", None),
                getattr(cfg, "rotary_interleaved", None),
                getattr(cfg, "attention_backend", None),
            )
        )
    if lm is not None and hasattr(lm, "rotary_base"):
        print_rank_0("[Debug] model.rotary_base={}".format(getattr(lm, "rotary_base", None)))

    try:
        decoder = lm.decoder if lm is not None and hasattr(lm, "decoder") else None
        if decoder is not None and hasattr(decoder, "layers") and len(decoder.layers) > 0:
            sa = decoder.layers[0].self_attention
            qln = getattr(sa, "q_layernorm", None)
            kln = getattr(sa, "k_layernorm", None)
            print_rank_0(
                "[Debug] q_layernorm={} k_layernorm={}".format(
                    type(qln).__name__ if qln is not None else None,
                    type(kln).__name__ if kln is not None else None,
                )
            )
            if qln is not None and hasattr(qln, "weight"):
                print_rank_0("[Debug] q_layernorm.weight.shape={}".format(tuple(qln.weight.shape)))
            if kln is not None and hasattr(kln, "weight"):
                print_rank_0("[Debug] k_layernorm.weight.shape={}".format(tuple(kln.weight.shape)))
    except Exception as e:
        print_rank_0(f"[Debug] failed to inspect qk_layernorm modules: {e}")

    tokenizer = get_tokenizer()

    if args.out_proj:
        try:
            base_model = model.module if hasattr(model, "module") else model
            proj_sd = base_model.vision_projection.state_dict()
            proj_out = {}
            for k, v in proj_sd.items():
                if v is None:
                    continue
                proj_out[k] = v.detach().cpu().float().numpy()
            np.savez(args.out_proj, **proj_out)
            print_rank_0(f"saved vision projection weights to {args.out_proj}")
        except Exception as e:
            raise RuntimeError(f"failed to dump vision projection weights: {e}") from e

    # Image preprocessing
    hf_input_ids = None
    if args.text_only:
        imgs = torch.empty(
            (0, 3, args.img_h, args.img_w),
            dtype=torch.float32,
            device=torch.cuda.current_device(),
        )
        num_tiles = torch.tensor([], dtype=torch.int, device=imgs.device)
    else:
        image = Image.open(args.image).convert("RGB")
        if args.use_hf_processor:
            try:
                from transformers import AutoProcessor
            except Exception as e:
                raise RuntimeError("transformers is required for --use-hf-processor") from e

            processor = AutoProcessor.from_pretrained(args.tokenizer_model, trust_remote_code=True)
            hf_prompt = args.prompt
            if "<IMG_CONTEXT>" not in hf_prompt and "<image>" in hf_prompt:
                hf_prompt = hf_prompt.replace("<image>", "<IMG_CONTEXT>")
            if "<img>" in hf_prompt or "</img>" in hf_prompt:
                hf_prompt = hf_prompt.replace("<img>", "").replace("</img>", "")
                if "<IMG_CONTEXT>" not in hf_prompt and "<image>" in hf_prompt:
                    hf_prompt = hf_prompt.replace("<image>", "<IMG_CONTEXT>")
            inputs = processor(images=image, text=hf_prompt, return_tensors="pt")
            hf_input_ids = inputs.get("input_ids", None)
            pixel_values = inputs.get("pixel_values", None)
            if pixel_values is None:
                raise RuntimeError("HF processor did not return pixel_values")
            if pixel_values.dim() == 5:
                # [B, T, C, H, W] -> [T, C, H, W]
                pixel_values = pixel_values[0]
            imgs = pixel_values.to(torch.cuda.current_device())
            num_tiles = torch.tensor([imgs.shape[0]], dtype=torch.int, device=imgs.device)
        else:
            transform = ImageTransform(args.img_h, args.vision_model_type)
            imgs = transform(
                image,
                args.img_h,
                args.img_w,
                args.use_tiling,
                args.max_num_tiles,
                args.use_thumbnail,
                augment=False,
            )
            if len(imgs) == 0:
                raise RuntimeError("no image tiles produced")

            imgs = torch.stack(imgs).to(torch.cuda.current_device())
            num_tiles = torch.tensor([len(imgs)], dtype=torch.int, device=imgs.device)

    num_img_embeddings_per_tile = get_num_image_embeddings(
        args.img_h,
        args.img_w,
        args.patch_dim,
        args.vision_model_type,
        args.disable_vision_class_token,
        1,
        args.pixel_shuffle,
        args.use_tile_tags,
        args.max_num_tiles,
        args.tokenizer_prompt_format,
    )

    if (args.out_vision or args.out_vision_pre) and not args.text_only:
        try:
            base_model = model.module if hasattr(model, "module") else model
            vision_dtype = None
            try:
                vision_dtype = next(base_model.vision_model.parameters()).dtype
            except StopIteration:
                vision_dtype = None
            with torch.no_grad():
                vision_input = imgs
                if vision_dtype is not None and vision_input.dtype != vision_dtype:
                    vision_input = vision_input.to(vision_dtype)
                vision_feats = base_model.vision_model(vision_input)  # [num_tiles, img_seq_len, h]
                if base_model._drop_vision_class_token:
                    vision_feats = vision_feats[:, base_model.vision_model.class_token_len :, :]
                if base_model._pixel_shuffle:
                    vision_feats = pixel_shuffle(vision_feats)
                if args.out_vision_pre:
                    np.save(
                        args.out_vision_pre,
                        vision_feats.detach().cpu().float().numpy(),
                    )
                vision_feats = vision_feats.permute(1, 0, 2).contiguous()
                vision_feats = base_model.vision_projection(vision_feats)
                if base_model._tile_tags is not None:
                    vision_feats = base_model._apply_tile_tagging(vision_feats, num_tiles)
                vision_feats = vision_feats.permute(1, 0, 2).contiguous()
            if args.out_vision:
                np.save(args.out_vision, vision_feats.detach().cpu().float().numpy())
        except Exception as e:
            raise RuntimeError(f"failed to dump vision features: {e}") from e

    inference_wrapper_config = InferenceWrapperConfig(
        hidden_size=args.hidden_size,
        inference_batch_times_seqlen_threshold=args.inference_batch_times_seqlen_threshold,
        params_dtype=args.params_dtype,
        padded_vocab_size=args.padded_vocab_size,
        inference_max_requests=1,
        inference_max_seq_length=args.inference_max_seq_length,
        fp32_residual_connection=args.fp32_residual_connection,
    )

    sampling_params = SamplingParams(
        temperature=1.0,
        top_k=0,
        top_p=0.0,
        num_tokens_to_generate=args.max_new_tokens,
        return_log_probs=True,
    )

    prompt_text = args.prompt
    if args.text_only:
        prompt_text = (
            prompt_text.replace("<image>", "")
            .replace("<IMG_CONTEXT>", "")
            .replace("<img>", "")
            .replace("</img>", "")
        )

        base_model = model.module if hasattr(model, "module") else model
        if hasattr(base_model, "language_model"):
            lm = base_model.language_model
        elif hasattr(model, "language_model"):
            lm = model.language_model
        else:
            raise RuntimeError("text-only mode requires a language_model on the LLaVAModel")
        inference_wrapped_model = GPTInferenceWrapper(lm, inference_wrapper_config)
        controller = TextGenerationController(
            inference_wrapped_model=inference_wrapped_model, tokenizer=tokenizer
        )
        engine = StaticInferenceEngine(controller, max_batch_size=1, random_seed=args.seed)
        prompt_tokens = controller.tokenize_prompt(prompt_text)
        request = InferenceRequest(
            request_id=engine.get_new_request_id(),
            prompt=prompt_text,
            prompt_tokens=prompt_tokens,
            sampling_params=sampling_params,
        )
        results = engine.generate(inference_requests=[request])
        result = results[0]
    else:
        inference_wrapped_model = VLMInferenceWrapper(model, inference_wrapper_config)
        controller = VLMTextGenerationController(
            inference_wrapped_model=inference_wrapped_model, tokenizer=tokenizer
        )
        engine = StaticInferenceEngine(controller, max_batch_size=1, random_seed=args.seed)
        if hf_input_ids is not None:
            prompt_tokens = hf_input_ids[0].detach().cpu().tolist()
        else:
            prompt_tokens = controller.tokenize_prompt(prompt_text)
        request = VLMInferenceRequest(
            request_id=engine.get_new_request_id(),
            prompt=prompt_text,
            prompt_tokens=prompt_tokens,
            sampling_params=sampling_params,
            num_img_embeddings_per_tile=num_img_embeddings_per_tile,
            imgs=imgs,
            num_tiles=num_tiles,
            decoder_seq_length=args.decoder_seq_length,
        )
        results = engine.generate(inference_requests=[request])
        result = results[0]

    prompt_logprobs = result.prompt_log_probs or []
    prompt_tokens = result.prompt_tokens or []

    skip_ids = _get_skip_token_ids(tokenizer) if not args.text_only else set()
    filtered_lp = []
    filtered_tokens = []
    for i in range(1, len(prompt_tokens)):
        tok_id = int(prompt_tokens[i])
        if tok_id in skip_ids:
            continue
        if i - 1 < len(prompt_logprobs):
            filtered_lp.append(prompt_logprobs[i - 1])
            filtered_tokens.append(tok_id)

    np.save(args.out, np.array(filtered_lp, dtype=np.float32))

    if args.out_meta and result is not None:
        meta = {
            "prompt": args.prompt,
            "prompt_tokens": prompt_tokens,
            "kept_prompt_tokens": filtered_tokens,
            "generated_text": result.generated_text,
            "num_prompt_logprobs": len(filtered_lp),
            "skip_token_ids": sorted(skip_ids),
        }
        with open(args.out_meta, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)

    print_rank_0(f"saved megatron prompt logprobs to {args.out}")


if __name__ == "__main__":
    main()
