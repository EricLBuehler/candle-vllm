# Native Windows x64 with one NVIDIA GPU

Use the x64 MSVC Rust toolchain with a single GeForce GPU. candle-vllm builds Candle and attention.rs together, including CUDA graphs and native attention kernels. Native Windows tensor parallelism is unavailable because candle-vllm requires NCCL for multi-rank communication. [FlashInfer officially supports Linux only](https://docs.flashinfer.ai/installation.html). For Linux packages on Windows, see the [WSL2 guide](wsl.md).

## Install from a release

Install an NVIDIA driver compatible with CUDA 13 and the [x64 Visual C++ Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist). The Windows CLI packages include the CUDA runtime libraries. You can run them without installing the CUDA Toolkit, Visual Studio or Python.

Run the [installer](../.github/scripts/install.ps1) in x64 PowerShell.

```powershell
irm https://github.com/EricLBuehler/candle-vllm/releases/latest/download/install.ps1 | iex
candle-vllm --version
```

The installer queries GPU 0 with `nvidia-smi`, verifies the ZIP against the release's `SHA256SUMS`, tests the executable and adds `%LOCALAPPDATA%\candle-vllm\bin` to your user PATH. Stop running candle-vllm processes before updating. To override detection, set `$env:CANDLE_VLLM_PLATFORM = 'sm89'` for an RTX 4090, for example. Valid values are `sm75`, `sm86`, `sm89` and `sm120`. Use the matching device index with `--d`.

For a portable install, download `candle-vllm-<version>-windows-x64-sm<capability>.zip` from [Releases](https://github.com/EricLBuehler/candle-vllm/releases), compare `Get-FileHash <file.zip> -Algorithm SHA256` with `SHA256SUMS` and extract the whole ZIP. Keep the DLLs next to `candle-vllm.exe`.

## Choose a GeForce target

These are the native Windows x64 build targets for CUDA 13. Check your model in [NVIDIA’s compute capability table](https://developer.nvidia.com/cuda/gpus). The feature selection controls what gets compiled. Individual kernels still depend on the GPU and model format.

| GeForce family | Architecture | `CUDA_COMPUTE_CAP` | Cargo features |
| --- | --- | --- | --- |
| GTX 16 and RTX 20 | Turing | `75` | `cuda` |
| RTX 30 | Ampere | `86` | `cuda,cutlass` |
| RTX 40 | Ada Lovelace | `89` | `cuda,cutlass` |
| RTX 50 | Blackwell | `120` | `cuda,cutlass` |

## Build in GitHub Actions

Open [Windows CUDA](https://github.com/EricLBuehler/candle-vllm/actions/workflows/windows.yml), select **Run workflow**, then choose a branch and one capability or **all**. Each Actions artifact contains a release ZIP. Manual Windows builds leave GitHub Releases unchanged. The release workflow runs all four targets before publishing packages and the PowerShell installer.

## Build from source

Install Git, Rust via rustup, Visual Studio 2022 with **Desktop development with C++** and the Windows SDK, and the [NVIDIA CUDA Toolkit](https://docs.nvidia.com/cuda/archive/13.0.2/cuda-installation-guide-microsoft-windows/index.html). The example uses CUDA 13.0.2 and SM 89. Choose a toolkit that supports your GPU and install a compatible NVIDIA driver.

Open **Developer PowerShell for VS 2022** with x64 tools. Run these commands from the repository root. Keep the checkout path short, for example `C:\src\candle-vllm`.

```powershell
rustup toolchain install stable-x86_64-pc-windows-msvc
$env:Path = "$env:CUDA_PATH\bin;$env:CUDA_PATH\bin\x64;$env:Path"
Get-Command cl.exe, nvcc.exe
nvcc --version
nvidia-smi --query-gpu=index,name,compute_cap --format=csv
```

Set `CUDA_COMPUTE_CAP` to the target GPU's compute capability without the decimal point. For example, use `89` for 8.9. Set it explicitly when compiling on a machine without a GPU.

```powershell
$env:CUDA_COMPUTE_CAP = '89'
$features = switch ($env:CUDA_COMPUTE_CAP) {
    '75'  { 'cuda' }
    '86'  { 'cuda,cutlass' }
    '89'  { 'cuda,cutlass' }
    '120' { 'cuda,cutlass' }
    default { throw 'Choose a GeForce target from the table.' }
}
cargo +stable-x86_64-pc-windows-msvc build --locked --release --bin candle-vllm --features $features
.\target\release\candle-vllm.exe --version
.\target\release\candle-vllm.exe --help
```

## Start the API server

Use a local checkpoint or a Hugging Face model ID. To use a mirror, set `$env:HF_ENDPOINT` to its base URL before starting the server.

```powershell
candle-vllm --m 'C:\models\Qwen3-1.7B' --d 0 --h 127.0.0.1:8000
```

Check the server from a second PowerShell window with `Invoke-RestMethod http://127.0.0.1:8000/v1/models`.

## Troubleshooting

- If the linker cannot find `cuda.lib`, `cudart.lib` or `cublas.lib`, verify that `$env:CUDA_PATH` points to the toolkit root containing `include\cuda.h` and `lib\x64`. Use a matching x64 compiler.
- For missing runtime DLLs, use `dumpbin /dependents .\target\release\candle-vllm.exe` to check the exact filenames. CUDA 13 puts runtime DLLs in `bin\x64` on Windows. The NVIDIA driver supplies `nvcuda.dll`. Keep the toolkit and driver versions compatible.
- If compilation runs out of memory, set `$env:CUDAFORGE_THREADS = '2'` and `$env:CARGO_BUILD_JOBS = '2'` before building again.
