# Speculative decoding

Some Qwen3.5, Qwen3.6 and Qwen3.8 checkpoints include MTP prediction heads (`mtp.*`). Add `--mtp 3` at startup to propose up to three tokens per step.

Qwen4 uses an external DFlash2 draft. Match the draft to the target model. Both Qwen4-35B-A3B FP8 and Unsloth GGUF use the same safetensors draft. See the [README](../README.md#speculative-decoding-mtp-and-dflash2) for both launch commands.

- `--draft-model` accepts a local directory or a Hugging Face repository ID. It selects DFlash2 over built-in MTP and disables prefix caching.
- `--num-speculative-tokens` caps the number of proposals per step. It defaults to `block_size - 1` from the draft config. With the Qwen4 draft's default limit of seven, CUDA graphs verify two, four or seven proposals based on confidence.
- For single-request tests, leave frequency and presence penalties at zero. Qwen4 skips the single-request DFlash2 optimization when decoding multiple requests together or applying these penalties.

## Check the API

With the server running, try this in a second terminal. The expected answer is 126.

```bash
base=http://127.0.0.1:2000/v1
model=$(curl -fsS "$base/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
curl -fsS "$base/chat/completions" -H 'Content-Type: application/json' -d @- <<EOF
{"model":"$model","messages":[{"role":"user","content":"What is 14 times 9? Reply with digits only."}],"temperature":0,"thinking":false,"max_tokens":32}
EOF
```

## Measure decode speed

Stop the server to free GPU memory. Run this from the repository root. The script starts one server at a time, warms it up and runs the same prompts with ordinary decoding and DFlash2.

```bash
python3 bench/bench_dflash.py --model /data/Qwen4-35B-A3B-FP8 \
  --draft-model /data/Qwen4-35B-A3B-Dflash2 --tokens 256 --repeats 2
```

Compare decode tokens per second and draft acceptance by task. The `identical` column counts exact output matches. Small numerical differences can change later token choices even at temperature zero. To inspect proposed and accepted tokens per step, set `CANDLE_VLLM_DFLASH_PROFILE=trace` before starting the server.
