#!/usr/bin/env python3
import argparse
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="first .npy (HF)")
    ap.add_argument("--b", required=True, help="second .npy (Megatron)")
    args = ap.parse_args()

    a = np.load(args.a).astype(np.float32)
    b = np.load(args.b).astype(np.float32)

    n = min(len(a), len(b))
    if n == 0:
        raise RuntimeError("empty logprob arrays")

    a = a[:n]
    b = b[:n]

    max_abs = float(np.max(np.abs(a - b)))
    mse = float(np.mean((a - b) ** 2))
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

    print(f"len: {n}")
    print(f"max_abs_diff: {max_abs:.6f}")
    print(f"mse: {mse:.6f}")
    print(f"cosine_similarity: {cos:.6f}")


if __name__ == "__main__":
    main()
