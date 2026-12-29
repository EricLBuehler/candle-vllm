#!/usr/bin/env bash
# Run in the matching NVIDIA devel container after Rust installation.
set -euo pipefail
sm="${CUDA_COMPUTE_CAP:?}"
arch=x64
case "$sm" in
  70|75) features=cuda,nccl ;;
  80|89|90|100|120|121) features=cuda,nccl,flashinfer,cutlass ;;
  *) echo "Unsupported CUDA target sm$sm" >&2; exit 1 ;;
esac
if [[ "$sm" == 121 ]]; then arch=arm64; fi
target="linux-$arch-sm$sm"
mkdir -p dist
cargo install cargo-deb --locked
cargo build --locked --release --bin candle-vllm --features "$features"
bash .github/scripts/bundle-binary-libs.sh target/release/candle-vllm target/release/lib
cargo deb --no-build --output "dist/candle-vllm-$target.deb"
tar -czf "dist/candle-vllm-${VERSION:?}-$target.tar.gz" -C target/release candle-vllm lib
