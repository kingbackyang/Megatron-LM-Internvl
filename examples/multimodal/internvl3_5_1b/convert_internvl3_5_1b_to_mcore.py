#!/usr/bin/env python3
# Convert InternVL3_5-1B HF checkpoint to Megatron core (multimodal) checkpoint.

import argparse
import json
import os

import torch
from safetensors import safe_open


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_qkv_weight(q, k, v, num_heads, num_query_groups, head_dim):
    """Pack Q/K/V weights into Megatron QKV layout.

    For GQA: group by query groups to get [Q_g, K_g, V_g] blocks.
    """
    queries_per_group = num_heads // num_query_groups
    q = q.reshape(num_query_groups, queries_per_group * head_dim, -1)
    k = k.reshape(num_query_groups, head_dim, -1)
    v = v.reshape(num_query_groups, head_dim, -1)
    return torch.cat([q, k, v], dim=1).reshape(-1, q.shape[-1])


def build_qkv_bias(q, k, v, num_heads, num_query_groups, head_dim):
    queries_per_group = num_heads // num_query_groups
    q = q.reshape(num_query_groups, queries_per_group * head_dim)
    k = k.reshape(num_query_groups, head_dim)
    v = v.reshape(num_query_groups, head_dim)
    return torch.cat([q, k, v], dim=1).reshape(-1)


def add_extra_state(state_dicts, name, tp_size):
    extra_state_name = name[: name.rfind(".") + 1] + "_extra_state"
    for i in range(tp_size):
        state_dicts[i]["model"][extra_state_name] = None


def add_sharded(state_dicts, name, tensor, tp_size, chunk_dim=None):
    if chunk_dim is None:
        chunks = [tensor for _ in range(tp_size)]
    else:
        chunks = torch.chunk(tensor, tp_size, dim=chunk_dim)
    for i in range(tp_size):
        state_dicts[i]["model"][name] = chunks[i].clone()


def convert(model_dir, output_dir, tensor_parallel_size):
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_path):
        raise FileNotFoundError(f"missing config.json: {config_path}")

    cfg = load_json(config_path)
    text_cfg = cfg["text_config"]
    vision_cfg = cfg["vision_config"]

    num_layers = text_cfg["num_hidden_layers"]
    num_heads = text_cfg["num_attention_heads"]
    num_kv_heads = text_cfg["num_key_value_heads"]
    head_dim = text_cfg.get("head_dim", text_cfg["hidden_size"] // num_heads)

    vision_layers = vision_cfg["num_hidden_layers"]
    vision_heads = vision_cfg["num_attention_heads"]
    vision_hidden = vision_cfg["hidden_size"]
    vision_head_dim = vision_hidden // vision_heads

    model_path = os.path.join(model_dir, "model.safetensors")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"missing model.safetensors: {model_path}")

    state_dicts = [{"model": dict()} for _ in range(tensor_parallel_size)]

    with safe_open(model_path, framework="pt") as f:
        keys = set(f.keys())
        # ---- Language model: embeddings + final norm + output layer ----
        add_sharded(
            state_dicts,
            "language_model.embedding.word_embeddings.weight",
            f.get_tensor("language_model.model.embed_tokens.weight"),
            tensor_parallel_size,
            chunk_dim=0,
        )
        add_sharded(
            state_dicts,
            "language_model.decoder.final_layernorm.weight",
            f.get_tensor("language_model.model.norm.weight"),
            tensor_parallel_size,
            chunk_dim=None,
        )
        add_sharded(
            state_dicts,
            "language_model.output_layer.weight",
            f.get_tensor("language_model.lm_head.weight"),
            tensor_parallel_size,
            chunk_dim=0,
        )

        # ---- Language model: transformer layers ----
        for layer_idx in range(num_layers):
            hf_base = f"language_model.model.layers.{layer_idx}"
            tgt_base = f"language_model.decoder.layers.{layer_idx}"

            add_sharded(
                state_dicts,
                f"{tgt_base}.input_layernorm.weight",
                f.get_tensor(f"{hf_base}.input_layernorm.weight"),
                tensor_parallel_size,
            )
            add_sharded(
                state_dicts,
                f"{tgt_base}.pre_mlp_layernorm.weight",
                f.get_tensor(f"{hf_base}.post_attention_layernorm.weight"),
                tensor_parallel_size,
            )

            # QKV
            q_w = f.get_tensor(f"{hf_base}.self_attn.q_proj.weight")
            k_w = f.get_tensor(f"{hf_base}.self_attn.k_proj.weight")
            v_w = f.get_tensor(f"{hf_base}.self_attn.v_proj.weight")
            qkv_w = build_qkv_weight(q_w, k_w, v_w, num_heads, num_kv_heads, head_dim)
            add_sharded(
                state_dicts,
                f"{tgt_base}.self_attention.linear_qkv.weight",
                qkv_w,
                tensor_parallel_size,
                chunk_dim=0,
            )

            q_bias_key = f"{hf_base}.self_attn.q_proj.bias"
            if q_bias_key in keys:
                q_b = f.get_tensor(q_bias_key)
                k_b = f.get_tensor(f"{hf_base}.self_attn.k_proj.bias")
                v_b = f.get_tensor(f"{hf_base}.self_attn.v_proj.bias")
                qkv_b = build_qkv_bias(q_b, k_b, v_b, num_heads, num_kv_heads, head_dim)
                add_sharded(
                    state_dicts,
                    f"{tgt_base}.self_attention.linear_qkv.bias",
                    qkv_b,
                    tensor_parallel_size,
                    chunk_dim=0,
                )

            add_sharded(
                state_dicts,
                f"{tgt_base}.self_attention.linear_proj.weight",
                f.get_tensor(f"{hf_base}.self_attn.o_proj.weight"),
                tensor_parallel_size,
                chunk_dim=1,
            )

            # Q/K layernorm (Qwen-style)
            add_sharded(
                state_dicts,
                f"{tgt_base}.self_attention.q_layernorm.weight",
                f.get_tensor(f"{hf_base}.self_attn.q_norm.weight"),
                tensor_parallel_size,
            )
            add_sharded(
                state_dicts,
                f"{tgt_base}.self_attention.k_layernorm.weight",
                f.get_tensor(f"{hf_base}.self_attn.k_norm.weight"),
                tensor_parallel_size,
            )

            # MLP (SwiGLU)
            gate_w = f.get_tensor(f"{hf_base}.mlp.gate_proj.weight")
            up_w = f.get_tensor(f"{hf_base}.mlp.up_proj.weight")
            fc1_w = torch.cat([gate_w, up_w], dim=0)
            add_sharded(
                state_dicts,
                f"{tgt_base}.mlp.linear_fc1.weight",
                fc1_w,
                tensor_parallel_size,
                chunk_dim=0,
            )
            add_sharded(
                state_dicts,
                f"{tgt_base}.mlp.linear_fc2.weight",
                f.get_tensor(f"{hf_base}.mlp.down_proj.weight"),
                tensor_parallel_size,
                chunk_dim=1,
            )

        # ---- Vision model: embeddings ----
        add_sharded(
            state_dicts,
            "vision_model.class_token",
            f.get_tensor("vision_tower.embeddings.cls_token"),
            tensor_parallel_size,
        )
        add_sharded(
            state_dicts,
            "vision_model.conv1.weight",
            f.get_tensor("vision_tower.embeddings.patch_embeddings.projection.weight"),
            tensor_parallel_size,
        )
        add_sharded(
            state_dicts,
            "vision_model.conv1.bias",
            f.get_tensor("vision_tower.embeddings.patch_embeddings.projection.bias"),
            tensor_parallel_size,
        )
        pos = f.get_tensor("vision_tower.embeddings.position_embeddings").squeeze(0)
        add_sharded(
            state_dicts,
            "vision_model.position_embeddings.weight",
            pos,
            tensor_parallel_size,
        )

        # ---- Vision model: transformer layers ----
        for layer_idx in range(vision_layers):
            hf_base = f"vision_tower.encoder.layer.{layer_idx}"
            tgt_base = f"vision_model.decoder.layers.{layer_idx}"

            # Layer norms
            add_sharded(
                state_dicts,
                f"{tgt_base}.input_layernorm.weight",
                f.get_tensor(f"{hf_base}.layernorm_before.weight"),
                tensor_parallel_size,
            )
            add_sharded(
                state_dicts,
                f"{tgt_base}.input_layernorm.bias",
                f.get_tensor(f"{hf_base}.layernorm_before.bias"),
                tensor_parallel_size,
            )
            add_sharded(
                state_dicts,
                f"{tgt_base}.pre_mlp_layernorm.weight",
                f.get_tensor(f"{hf_base}.layernorm_after.weight"),
                tensor_parallel_size,
            )
            add_sharded(
                state_dicts,
                f"{tgt_base}.pre_mlp_layernorm.bias",
                f.get_tensor(f"{hf_base}.layernorm_after.bias"),
                tensor_parallel_size,
            )

            # QKV
            q_w = f.get_tensor(f"{hf_base}.attention.q_proj.weight")
            k_w = f.get_tensor(f"{hf_base}.attention.k_proj.weight")
            v_w = f.get_tensor(f"{hf_base}.attention.v_proj.weight")
            qkv_w = build_qkv_weight(q_w, k_w, v_w, vision_heads, vision_heads, vision_head_dim)
            add_sharded(
                state_dicts,
                f"{tgt_base}.self_attention.linear_qkv.weight",
                qkv_w,
                tensor_parallel_size,
                chunk_dim=0,
            )
            q_b = f.get_tensor(f"{hf_base}.attention.q_proj.bias")
            k_b = f.get_tensor(f"{hf_base}.attention.k_proj.bias")
            v_b = f.get_tensor(f"{hf_base}.attention.v_proj.bias")
            qkv_b = build_qkv_bias(q_b, k_b, v_b, vision_heads, vision_heads, vision_head_dim)
            add_sharded(
                state_dicts,
                f"{tgt_base}.self_attention.linear_qkv.bias",
                qkv_b,
                tensor_parallel_size,
                chunk_dim=0,
            )

            add_sharded(
                state_dicts,
                f"{tgt_base}.self_attention.linear_proj.weight",
                f.get_tensor(f"{hf_base}.attention.projection_layer.weight"),
                tensor_parallel_size,
                chunk_dim=1,
            )
            add_sharded(
                state_dicts,
                f"{tgt_base}.self_attention.linear_proj.bias",
                f.get_tensor(f"{hf_base}.attention.projection_layer.bias"),
                tensor_parallel_size,
                chunk_dim=None,
            )

            # MLP
            add_sharded(
                state_dicts,
                f"{tgt_base}.mlp.linear_fc1.weight",
                f.get_tensor(f"{hf_base}.mlp.fc1.weight"),
                tensor_parallel_size,
                chunk_dim=0,
            )
            add_sharded(
                state_dicts,
                f"{tgt_base}.mlp.linear_fc1.bias",
                f.get_tensor(f"{hf_base}.mlp.fc1.bias"),
                tensor_parallel_size,
                chunk_dim=0,
            )
            add_sharded(
                state_dicts,
                f"{tgt_base}.mlp.linear_fc2.weight",
                f.get_tensor(f"{hf_base}.mlp.fc2.weight"),
                tensor_parallel_size,
                chunk_dim=1,
            )
            add_sharded(
                state_dicts,
                f"{tgt_base}.mlp.linear_fc2.bias",
                f.get_tensor(f"{hf_base}.mlp.fc2.bias"),
                tensor_parallel_size,
                chunk_dim=None,
            )

            # Layer scaling
            add_sharded(
                state_dicts,
                f"{tgt_base}.ls1",
                f.get_tensor(f"{hf_base}.lambda_1"),
                tensor_parallel_size,
            )
            add_sharded(
                state_dicts,
                f"{tgt_base}.ls2",
                f.get_tensor(f"{hf_base}.lambda_2"),
                tensor_parallel_size,
            )

        # ---- Vision projection (MLP with LN) ----
        # MultimodalProjector uses an MLP encoder directly (no TransformerBlock wrapper).
        # State dict keys are under vision_projection.encoder.* (not encoder.layers.0.mlp.*).
        proj_base = "vision_projection.encoder"
        add_sharded(
            state_dicts,
            f"{proj_base}.linear_fc1.layer_norm_weight",
            f.get_tensor("multi_modal_projector.layer_norm.weight"),
            tensor_parallel_size,
        )
        add_sharded(
            state_dicts,
            f"{proj_base}.linear_fc1.layer_norm_bias",
            f.get_tensor("multi_modal_projector.layer_norm.bias"),
            tensor_parallel_size,
        )
        add_sharded(
            state_dicts,
            f"{proj_base}.linear_fc1.weight",
            f.get_tensor("multi_modal_projector.linear_1.weight"),
            tensor_parallel_size,
            chunk_dim=0,
        )
        add_sharded(
            state_dicts,
            f"{proj_base}.linear_fc1.bias",
            f.get_tensor("multi_modal_projector.linear_1.bias"),
            tensor_parallel_size,
            chunk_dim=0,
        )
        add_sharded(
            state_dicts,
            f"{proj_base}.linear_fc2.weight",
            f.get_tensor("multi_modal_projector.linear_2.weight"),
            tensor_parallel_size,
            chunk_dim=1,
        )
        add_sharded(
            state_dicts,
            f"{proj_base}.linear_fc2.bias",
            f.get_tensor("multi_modal_projector.linear_2.bias"),
            tensor_parallel_size,
            chunk_dim=None,
        )

        # TE extra_state placeholders for vision projection
        add_extra_state(state_dicts, f"{proj_base}.linear_fc1.weight", tensor_parallel_size)
        add_extra_state(state_dicts, f"{proj_base}.linear_fc2.weight", tensor_parallel_size)

    # ---- Save ----
    os.makedirs(output_dir, exist_ok=True)
    iter_dir = os.path.join(output_dir, "iter_0000001")
    os.makedirs(iter_dir, exist_ok=True)
    for i in range(tensor_parallel_size):
        tp_dir = os.path.join(iter_dir, f"mp_rank_0{i}")
        os.makedirs(tp_dir, exist_ok=True)
        ckpt_path = os.path.join(tp_dir, "model_optim_rng.pt")
        torch.save(
            {
                "model": state_dicts[i]["model"],
                "iteration": 1,
                "num_floating_point_operations_so_far": 0,
            },
            ckpt_path,
        )
        print(f"saved: {ckpt_path}")

    with open(os.path.join(output_dir, "latest_checkpointed_iteration.txt"), "w", encoding="utf-8") as f:
        f.write("1")


def main():
    ap = argparse.ArgumentParser(
        description="Convert InternVL3_5-1B HF checkpoint to Megatron core (multimodal) format."
    )
    ap.add_argument("--model-dir", required=True, help="HF model directory (has model.safetensors)")
    ap.add_argument("--output-dir", required=True, help="Output mcore checkpoint directory")
    ap.add_argument("--tensor-parallel-size", type=int, default=1)
    args = ap.parse_args()

    convert(args.model_dir, args.output_dir, args.tensor_parallel_size)


if __name__ == "__main__":
    main()
