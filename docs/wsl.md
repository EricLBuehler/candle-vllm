# Running candle-vllm in WSL2

Use the Linux binary inside your WSL2 distribution. For a native Windows executable, follow the [MSVC instructions](windows.md).

## GPU and runtime checks

Install the [NVIDIA Windows driver for WSL](https://docs.nvidia.com/cuda/wsl-user-guide/index.html) on the host. In the Linux shell run

```bash
nvidia-smi
ls -l /usr/lib/wsl/lib/libcuda.so.1
ldconfig -p | grep -E 'libnccl|libcurand'
```

- If the GPU is missing in WSL, check the host driver and WSL installation first. Avoid installing a Linux display driver in WSL. A toolkit stub or a Linux compatibility driver ahead of the projected driver can cause `CUDA_ERROR_NO_DEVICE`.
- For the Linux release builds with NCCL, install the [NCCL runtime](https://docs.nvidia.com/deeplearning/nccl/install-guide/index.html) for your distribution and CUDA version. The Debian/Ubuntu package is `libnccl2`. The runtime name is `libnccl.so.2` even with CUDA 12 or 13. Building with `nccl` also requires the development package.
- The CUDA loader checks the WSL driver path first. To diagnose a conflicting library path, try the following in your WSL shell.

```bash
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
candle-vllm --m /data/Qwen3-1.7B --d 0 --h 127.0.0.1:8000
```

Set `HF_ENDPOINT` inside WSL if you use a Hugging Face mirror. Credentials saved for huggingface.co are excluded from requests to other endpoints. To authenticate with the mirror, pass the name of an environment variable using `--hf-token` or a file path using `--hf-token-path`.
