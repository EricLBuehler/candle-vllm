#!/usr/bin/env bash
# Verify the separate main and SM121 artifact sets before creating checksums.
set -euo pipefail
: "${VERSION:?}"
cd "${1:-dist}"
shopt -s nullglob
case "${2:-main}" in
  main) targets=(70 75 80 89 90 100 120); arch=x64; deb_arch=amd64 ;;
  sm121) targets=(121); arch=arm64; deb_arch=arm64 ;;
  *) echo "Unknown release set $2" >&2; exit 1 ;;
esac

verify_tarball() {
  local archive="candle-vllm-$VERSION-$1.tar.gz"
  [[ -s "$archive" ]] || { echo "Missing $archive" >&2; exit 1; }
  tar -tzf "$archive" candle-vllm "${@:2}" >/dev/null
}

expected=0
for sm in "${targets[@]}"; do
  target="linux-$arch-sm$sm"
  verify_tarball "$target" lib
  deb="candle-vllm-$target.deb"
  version=$(dpkg-deb -f "$deb" Version)
  if [[ "${version%%-*}" != "$VERSION" || $(dpkg-deb -f "$deb" Architecture) != "$deb_arch" ]]; then
    echo "Expected $deb for $VERSION ($deb_arch)" >&2
    exit 1
  fi
  expected=$((expected + 2))
done
if [[ "$arch" == x64 ]]; then
  verify_tarball darwin-arm64-metal
  expected=$((expected + 1))
  for sm in 75 86 89 120; do
    zip="candle-vllm-$VERSION-windows-x64-sm$sm.zip"
    [[ -s "$zip" ]] || { echo "Missing $zip" >&2; exit 1; }
    unzip -tq "$zip"
    for file in candle-vllm.exe LICENSE.txt CUDA-LICENSE.txt cudart64_13.dll cublas64_13.dll \
                cublasLt64_13.dll curand64_10.dll nvJitLink_130_0.dll nvrtc64_130_0.dll nvrtc-builtins64_130.dll; do
      unzip -Z1 "$zip" "$file" >/dev/null
    done
    unzip -p "$zip" build.txt | grep -Fq "SM $sm,"
    expected=$((expected + 1))
  done
fi
packages=(*.tar.gz *.deb *.zip)
if (( ${#packages[@]} != expected )); then
  echo "Unexpected release files: ${packages[*]}" >&2
  exit 1
fi
