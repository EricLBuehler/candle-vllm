"""Offline Metal smoke test using a local Qwen3 tokenizer and tiny random weights.

Run after cargo build --release --features metal
    python3 tests/probes/metal_qwen4.py /path/to/Qwen3-0.6B

Requires NumPy, requests and safetensors. Checks execution and determinism.
"""

import json
import os
import concurrent.futures
import socket
import time
import requests
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from safetensors.numpy import save_file


def fixture(root, tokenizer, moe):
    for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        shutil.copyfile(tokenizer / name, root / name)
    config = json.loads((tokenizer / "config.json").read_text())
    config.update(
        architectures=["Qwen4ExpForCausalLM"], model_type="qwen4_exp",
        num_attention_heads=2, num_key_value_heads=1, head_dim=128,
        num_hidden_layers=2, hidden_size=128, intermediate_size=256,
        max_position_embeddings=2048, tie_word_embeddings=False,
        layer_types=["linear_attention", "qwen_sparse_attention"],
        hc_count=2, hc_lowrank=32, indexer_budget=8, indexer_compress_ratio=4,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=128,
        partial_rotary_factor=0.25, attn_output_gate=True, output_gate_type="sigmoid",
        linear_num_key_heads=1, linear_num_value_heads=2, linear_key_head_dim=128,
        linear_value_head_dim=128, linear_conv_kernel_dim=4,
        ple_layer_ids=[1], ngram_size=3, heads_per_ngram=1, ngram_vocab_size_base=100,
        split_ngram_parts=1, ple_embed_dim=128, ple_conv_kernel_size=4,
    )
    if moe:
        config.update(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=256)
    (root / "config.json").write_text(json.dumps(config))

    rng = np.random.default_rng(32)
    tensors = {}

    def add(name, *shape):
        values = rng.standard_normal(shape, dtype=np.float32) * 0.04
        tensors[f"model.{name}.weight"] = values.astype(np.float16)

    def hc(prefix, inject=True):
        add(prefix + ".hc_norm", 256)
        add(prefix + ".input_mix_weight_down", 32, 256)
        add(prefix + ".input_mix_weight_up", 256, 32)
        if inject:
            add(prefix + ".block_inject_weight", 2, 256)

    add("embed_tokens", config["vocab_size"], 128)
    hc("hyper_connection_mixer", False)
    for layer in range(2):
        p = f"layers.{layer}."
        for part in ("attn", "mlp"):
            hc(p + part + "_hyper_connection")
        if moe:
            add(p + "mlp.gate", 4, 128)
        for expert in range(4 if moe else 1):
            prefix = p + "mlp." + (f"experts.{expert}." if moe else "")
            add(prefix + "up_proj", 256, 128)
            add(prefix + "gate_proj", 256, 128)
            add(prefix + "down_proj", 128, 256)

    p = "layers.1.self_attn."
    for part, dim in (("q", 512), ("k", 128), ("v", 128)):
        add(p + part + "_proj", dim, 128)
    add(p + "o_proj", 128, 256)
    for part in ("q", "k"):
        add(p + part + "_norm", 128)
        add(p + "indexer." + part + "_layernorm", 128)
    add(p + "indexer.index_qk_proj", 384, 128)
    p = "layers.0.linear_attn."
    add(p + "in_proj_qkv", 512, 128)
    add(p + "in_proj_z", 256, 128)
    for part in ("a", "b"):
        add(p + "in_proj_" + part, 2, 128)
    for part in ("A_log", "dt_bias"):
        tensors["model." + p + part] = np.zeros((2,), dtype=np.float32)
    add(p + "conv1d", 512, 1, 4)
    add(p + "norm", 128)
    add(p + "out_proj", 128, 256)
    tensors["lm_head.weight"] = rng.standard_normal(
        (config["vocab_size"], 128), dtype=np.float32
    ).astype(np.float16)
    p = "layers.0.ple."
    add(p + "key_proj", 256, 128)
    add(p + "value_proj", 128, 128)
    for part in ("key", "query", "conv"):
        add(p + "norm_" + part, 256)
    add(p + "conv1d", 256, 1, 4)
    add(p + "ple_embedding.ngram_embedding.shard_0", 256, 64)
    save_file(tensors, str(root / "model.safetensors"))


def run(root, dtype, cache):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{sock.getsockname()[1]}"
    url = f"http://{address}/v1"
    cmd = [
        "target/release/candle-vllm", "--m", str(root), "--h", address,
        "--max-num-seqs", "2", "--holding-time", "30", "--disable-prefix-cache",
        "--kv-fraction", "0.05", "--dtype", dtype, "--kvcache-dtype", cache,
    ]
    prompts = ["What is the capital of France?", "How much is 2 + 2?"]
    with tempfile.TemporaryFile(mode="w+") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, HF_HUB_OFFLINE="1"))
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read()[-2000:])
                try:
                    models = requests.get(f"{url}/models", timeout=1)
                    if models.ok:
                        break
                except requests.ConnectionError:
                    pass
                time.sleep(0.2)
            else:
                raise TimeoutError("Server startup timed out")
            model = models.json()["data"][0]["id"]

            def generate(prompt):
                response = requests.post(f"{url}/chat/completions", timeout=90, json=dict(
                    model=model, messages=[dict(role="user", content=prompt)],
                    temperature=0, max_tokens=12, thinking=False,
                ))
                response.raise_for_status()
                result = response.json()
                assert result["usage"]["completion_tokens"] == 12, result
                return result["choices"][0]["message"]["content"]

            with concurrent.futures.ThreadPoolExecutor(2) as pool:
                first = list(pool.map(generate, prompts))
                assert first[0] != first[1], first
                assert list(pool.map(generate, prompts)) == first
        finally:
            proc.terminate()
            proc.wait(timeout=10)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for routed in (False, True):
            fixture(path, Path(sys.argv[1]), routed)
            for precision, kv in (("f16", "auto"), ("bf16", "auto"), ("f16", "q8_0")):
                run(path, precision, kv)
                print(f"Qwen4 moe={routed} dtype={precision} cache={kv} passed")
