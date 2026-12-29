# 投机解码

Qwen3.5、Qwen3.6 和 Qwen3.8 的部分权重内置 MTP 预测头（`mtp.*`）。启动时添加 `--mtp 3`，每步最多预测 3 个 token。

Qwen4 使用外部 DFlash2 草稿模型。请根据目标模型选择配套的草稿权重。Qwen4-35B-A3B 的 FP8 和 Unsloth GGUF 版本可以共用同一份 safetensors 草稿权重，启动命令见 [README](../README-CN.md#投机解码mtp-与-dflash2)。

- `--draft-model` 接受本地目录或 Hugging Face 仓库 ID。指定后优先使用 DFlash2，并自动关闭前缀缓存。
- `--num-speculative-tokens` 设置每步候选数上限，默认为草稿配置中的 `block_size - 1`。对于默认上限为 7 的 Qwen4 草稿，CUDA Graph 会根据置信度选择验证 2、4 或 7 个候选。
- 测试单请求时，请将频率惩罚和存在惩罚设为 0。多个请求同时解码或启用这些惩罚时，Qwen4 会跳过 DFlash2 的单请求优化。

## 验证 API

启动服务后，在另一个终端运行以下命令。预期答案是 126。

```bash
base=http://127.0.0.1:2000/v1
model=$(curl -fsS "$base/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
curl -fsS "$base/chat/completions" -H 'Content-Type: application/json' -d @- <<EOF
{"model":"$model","messages":[{"role":"user","content":"What is 14 times 9? Reply with digits only."}],"temperature":0,"thinking":false,"max_tokens":32}
EOF
```

## 测量解码速度

先停止服务，释放显存。在项目根目录运行以下命令。脚本依次启动普通解码和 DFlash2 服务，预热后分别测试相同的提示词。

```bash
python3 bench/bench_dflash.py --model /data/Qwen4-35B-A3B-FP8 \
  --draft-model /data/Qwen4-35B-A3B-Dflash2 --tokens 256 --repeats 2
```

比较各任务的解码速度（token/s）和候选接受率。`identical` 统计两种模式输出完全相同的次数。即使温度为 0，浮点计算的细微差异也可能影响后续选词。启动服务前可设置 `CANDLE_VLLM_DFLASH_PROFILE=trace` 查看每步验证和接受的候选数。
