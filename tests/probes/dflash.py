"""Offline DFlash2 regression probe using a local Qwen3 tokenizer.

    cargo build --release --features metal
    python3 tests/probes/dflash.py /path/to/Qwen3-0.6B

For CUDA, build with cuda,nccl,cutlass and pass --cuda for Qwen4 BF16 tests.

Requires NumPy and safetensors. Tiny synthetic weights exercise the hybrid
text backbones and Qwen4 PLE/QSA. This is not an acceptance rate benchmark.
"""

import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import time
from urllib.request import ProxyHandler, Request, build_opener
import sys
import tempfile

import numpy as np
from safetensors.numpy import load_file, save_file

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


def target(root, tokenizer, family, moe, case):
    fixture(root, tokenizer, moe)
    config = json.loads((root / "config.json").read_text())
    path = str(root / "model.safetensors")
    weights = load_file(path)
    if family != "4":
        # Dense Qwen3.8 uses the Qwen3.5 text decoder inside the multimodal
        # wrapper. Also test the standalone causal LM and MoE entry points.
        arch = "Qwen3_5Moe" if moe else "Qwen3_5"
        wrapped = family == "3.8"
        arch += "ForConditionalGeneration" if wrapped else "ForCausalLM"
        config.update(
            architectures=[arch], model_type="qwen3_5_moe" if moe else "qwen3_5",
            layer_types=["linear_attention", "full_attention"], output_gate_type="silu",
        )
        config = {k: v for k, v in config.items() if not k.startswith(("hc_", "ple_", "indexer_"))}
        (root / "config.json").write_text(json.dumps(config))
        weights = {k: v for k, v in weights.items()
                   if not any(x in k for x in ("hyper_connection", "indexer", ".ple."))}
        weights["model.norm.weight"] = np.zeros(128, np.float16)
        for layer in range(2):
            for norm in ("input", "post_attention"):
                weights[f"model.layers.{layer}.{norm}_layernorm.weight"] = np.zeros(128, np.float16)
        if wrapped:
            weights = {k.replace("model.", "model.language_model.", 1): v
                       for k, v in weights.items()}
    if case == "full":
        # Both greedy target and draft top-k break ties by lowest token ID.
        weights["lm_head.weight"].fill(0)
    elif case == "partial":
        # Limit the active vocabulary so some predictions match before
        # a rejection. The next step must resume from the retained prefix.
        active = 5 if family == "4" else 4
        weights["lm_head.weight"][active:].fill(0)
    save_file(weights, path)
    return config["vocab_size"]


def draft(root, vocab, causal, ties):
    config = dict(
        architectures=["DFlash2DraftModel"], hidden_size=128, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=64, intermediate_size=256,
        rms_norm_eps=1e-6, vocab_size=vocab, max_position_embeddings=1024, block_size=8,
        is_causal=causal, sliding_window=32 if causal else None,
        dflash_config=dict(target_layer_ids=[0, 1], mask_token_id=10, conv_group_size=32,
                           conv_kernel_size=3, selector_rank=16, selector_top_k=16),
    )
    (root / "config.json").write_text(json.dumps(config))
    rng = np.random.default_rng(42)
    weights = {}

    def add(name, *shape):
        weights[name] = (rng.standard_normal(shape, dtype=np.float32) * 0.02).astype(np.float16)

    add("fc.weight", 128, 256)
    for name in ("norm", "hidden_norm", "layers.0.input_layernorm", "layers.0.post_attention_layernorm"):
        weights[name + ".weight"] = np.ones(128, np.float16)
    for name in ("q", "k"):
        weights[f"layers.0.self_attn.{name}_norm.weight"] = np.ones(64, np.float16)
    for name, n in (("q", 128), ("k", 64), ("v", 64)):
        add(f"layers.0.self_attn.{name}_proj.weight", n, 128)
    add("layers.0.self_attn.o_proj.weight", 128, 128)
    for name in ("up", "gate"):
        add(f"layers.0.mlp.{name}_proj.weight", 256, 128)
    add("layers.0.mlp.down_proj.weight", 128, 256)
    for name in ("attention", "mlp"):
        add(f"layers.0.{name}_conv.base_kernel", 2, 3, 128)
        add(f"layers.0.{name}_conv.kernel_projection.weight", 24, 128)
    for name in ("predecessor", "successor"):
        add(f"candidate_selector.{name}_codebook", vocab, 16)
    if ties:
        weights["candidate_selector.predecessor_codebook"].fill(0)
    add("candidate_selector.hidden_projection.weight", 16, 128)
    save_file(weights, str(root / "model.safetensors"))


def run(model, dtype, drafter=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = "127.0.0.1:" + str(sock.getsockname()[1])
    api = "http://" + address + "/v1/"
    http = build_opener(ProxyHandler({}))
    cmd = ["target/release/candle-vllm", "--h", address, "--m", str(model),
           "--dtype", dtype, "--holding-time", "0", "--max-num-seqs", "1",
           # Leave room for the fixed workspace reserve on unified memory.
           "--kv-fraction", "0.12" if sys.platform == "darwin" else "0.02",
           "--disable-prefix-cache"]
    if drafter:
        cmd.extend(["--draft-model", str(drafter)])
    env = dict(os.environ, HF_HUB_OFFLINE="1", CANDLE_VLLM_DFLASH_PROFILE="trace",
               CANDLE_VLLM_DFLASH_ADAPTIVE="0", RUST_LOG="info")
    with tempfile.TemporaryFile() as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            for _ in range(450):
                if proc.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read().decode(errors="replace")[-2000:])
                try:
                    with http.open(api + "models", timeout=1) as resp:
                        name = json.load(resp)["data"][0]["id"]
                    break
                except OSError:
                    time.sleep(.2)
            else:
                raise TimeoutError("Server failed to start")
            body = dict(model=name, temperature=0, thinking=False, max_tokens=24,
                        messages=[dict(role="user", content="What is the capital of France?")])
            request = Request(api + "chat/completions", json.dumps(body).encode(),
                              {"Content-Type": "application/json"})
            with http.open(request, timeout=90) as resp:
                data = json.load(resp)
            assert data["usage"]["completion_tokens"] == 24, data
            response = data["choices"][0]["message"]["content"]
        finally:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        log.seek(0)
        steps = re.findall(rb"DFlash2 seq=\d+ proposed=(\d+) accepted=(\d+)", log.read())
        return response, [(int(width), int(accepted)) for width, accepted in steps]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        model, drafter = Path(tmp) / "target", Path(tmp) / "draft"
        model.mkdir()
        drafter.mkdir()
        cuda = "--cuda" in sys.argv[2:]
        families = [("4", False), ("4", True)]
        if not cuda:
            families.extend([("3.5", False), ("3.5", True), ("3.8", False)])
        for family, moe in families:
            cases = ["reject", "full"]
            if not moe and family != "3.8":
                cases.append("partial")
            for case in cases:
                vocab = target(model, Path(sys.argv[1]), family, moe, case)
                draft(drafter, vocab, family == "4", case == "full")
                dtype = "bf16" if cuda or case == "reject" else "f16"
                expected, _ = run(model, dtype)
                actual, steps = run(model, dtype, drafter)
                assert actual == expected, (family, moe, dtype, actual, expected)
                if case == "partial":
                    assert any(0 < n < width for width, n in steps), steps
                else:
                    assert steps and all(n == (width if case == "full" else 0) for width, n in steps), steps
                print(f"Qwen{family} moe={moe} dtype={dtype} {case} passed", flush=True)
