#!/usr/bin/env bash
# Builds Kraftwerk on Linux or macOS: the Studio frontend, LLVM/MLIR (once),
# SiMBA++ and the tools; optionally a release package.
#
#   scripts/build.sh [options]
#
#   --llvm DIR      an existing LLVM/MLIR install (contains lib/cmake/mlir);
#                   default: deps/llvm-install, built from source if missing
#   --z3 DIR        an existing Z3 install (contains lib/cmake/z3);
#                   default: system Z3 if it has Z3Config.cmake, else
#                   deps/z3-install (built from source if missing)
#   --simba DIR     SiMBA++ checkout; default: deps/simba, cloned if missing
#   --no-simba      build without SiMBA++ (no MBA simplification)
#   --unicorn       build the emulation features (needs Unicorn 2,
#                   GPL-2.0-only; off in releases)
#   --build DIR     build directory (default: build-release)
#   --package       install and package into kraftwerk-VERSION-<os>-<arch>.tar.gz
#   --version V     version in the package name (default: the CMake version)
#   --jobs N        parallel jobs (default: all cores)
#
# Needs: cmake (3.20+), ninja, git, clang/clang++ (or set CC/CXX), lld
# (Linux, optional), node + npm, python3 (if building Z3), zlib and sqlite3
# development packages. On Ubuntu:
#   apt install cmake ninja-build git clang lld nodejs npm zlib1g-dev
#               libsqlite3-dev pkg-config
# On macOS (Xcode Command Line Tools + Homebrew):
#   brew install cmake ninja node
set -euo pipefail

LLVM_TAG=llvmorg-23.1.6
Z3_TAG=z3-4.15.4
SIMBA_REPO=https://github.com/pgarba/SiMBA-.git
SIMBA_REF=main

abspath() {
  if realpath -m / >/dev/null 2>&1; then realpath -m "$1"
  else python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"; fi
}

root=$(cd "$(dirname "$0")/.." && pwd)
os=$(uname -s)
llvm=""
z3=""
simba=""
use_simba=1
unicorn=OFF
build="$root/build-release"
package=0
version=""
jobs=$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)

while [ $# -gt 0 ]; do
  case $1 in
  --llvm) llvm=$(abspath "$2"); shift ;;
  --z3) z3=$(abspath "$2"); shift ;;
  --simba) simba=$(abspath "$2"); shift ;;
  --no-simba) use_simba=0 ;;
  --unicorn) unicorn=ON ;;
  --build) build=$(abspath "$2"); shift ;;
  --package) package=1 ;;
  --version) version=$2; shift ;;
  --jobs) jobs=$2; shift ;;
  -h | --help) sed -n '2,27p' "$0"; exit 0 ;;
  *) echo "unknown option $1 (--help)" >&2; exit 2 ;;
  esac
  shift
done

step() { printf '\n==> %s\n' "$*"; }
need() { command -v "$1" > /dev/null || { echo "missing: $1" >&2; exit 1; }; }
for t in cmake ninja git node npm; do need "$t"; done
CC=${CC:-clang}
CXX=${CXX:-clang++}
need "$CC"
need "$CXX"
linker=()
if [ "$os" != Darwin ] && command -v ld.lld > /dev/null; then linker=(-DLLVM_USE_LINKER=lld); fi

step "Studio frontend"
(cd "$root/web" && { [ -d node_modules ] || npm ci; } && npm run build)

llvm=${llvm:-$root/deps/llvm-install}
if [ ! -f "$llvm/lib/cmake/mlir/MLIRConfig.cmake" ]; then
  step "LLVM/MLIR $LLVM_TAG -> $llvm (once; this takes a while)"
  src="$root/deps/llvm-project"
  [ -d "$src" ] || git clone --depth 1 --branch "$LLVM_TAG" https://github.com/llvm/llvm-project.git "$src"
  cmake -G Ninja -S "$src/llvm" -B "$root/deps/llvm-build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" ${linker[@]+"${linker[@]}"} \
    -DCMAKE_INSTALL_PREFIX="$llvm" \
    -DLLVM_ENABLE_PROJECTS=mlir \
    -DLLVM_TARGETS_TO_BUILD="X86;AArch64;ARM" \
    -DLLVM_ENABLE_ASSERTIONS=ON -DLLVM_ENABLE_RTTI=ON \
    -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF \
    -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF \
    -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_DOCS=OFF \
    -DMLIR_INCLUDE_TESTS=OFF -DLLVM_INSTALL_UTILS=ON \
    -DLLVM_PARALLEL_LINK_JOBS=2
  cmake --build "$root/deps/llvm-build" -j "$jobs"
  cmake --install "$root/deps/llvm-build"
  rm -rf "$root/deps/llvm-build"
fi

simba_args=()
if [ $use_simba = 1 ]; then
  simba=${simba:-$root/deps/simba}
  if [ ! -d "$simba" ]; then
    step "SiMBA++ -> $simba"
    git clone --depth 1 --branch "$SIMBA_REF" "$SIMBA_REPO" "$simba"
  fi
  simba_args=(-DKRAFTWERK_SIMBA_DIR="$simba")
  # Z3 with its CMake package (Z3Config.cmake). Use --z3 if given, else a
  # system Z3Config.cmake if present, else build Z3 from source into
  # deps/z3-install (static library, so nothing extra to bundle).
  if [ -z "$z3" ]; then
    for d in /usr/lib/cmake/z3 /usr/lib/x86_64-linux-gnu/cmake/z3 /usr/lib64/cmake/z3 /usr/local/lib/cmake/z3; do
      if [ -f "$d/Z3Config.cmake" ]; then z3=system; break; fi
    done
  fi
  if [ "$z3" != system ]; then
    z3=${z3:-$root/deps/z3-install}
    if [ ! -f "$z3/lib/cmake/z3/Z3Config.cmake" ]; then
      step "Z3 $Z3_TAG -> $z3 (once)"
      z3_src="$root/deps/z3"
      [ -d "$z3_src" ] || git clone --depth 1 --branch "$Z3_TAG" https://github.com/Z3Prover/z3.git "$z3_src"
      cmake -G Ninja -S "$z3_src" -B "$root/deps/z3-build" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" \
        -DCMAKE_INSTALL_PREFIX="$z3" -DCMAKE_INSTALL_LIBDIR=lib \
        -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
        -DZ3_BUILD_LIBZ3_SHARED=OFF -DZ3_BUILD_EXECUTABLE=OFF \
        -DZ3_ENABLE_EXAMPLE_TARGETS=OFF -DZ3_BUILD_DOCUMENTATION=OFF \
        -DZ3_INCLUDE_GIT_HASH=OFF -DZ3_INCLUDE_GIT_DESCRIBE=OFF
      cmake --build "$root/deps/z3-build" -j "$jobs"
      cmake --install "$root/deps/z3-build"
      rm -rf "$root/deps/z3-build"
    fi
    simba_args+=(-DZ3_DIR="$z3/lib/cmake/z3")
  fi
fi

step "Kraftwerk -> $build"
cmake -G Ninja -S "$root" -B "$build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" ${linker[@]+"${linker[@]}"} \
  -DMLIR_DIR="$llvm/lib/cmake/mlir" \
  -DKRAFTWERK_WITH_UNICORN=$unicorn \
  ${simba_args[@]+"${simba_args[@]}"}
cmake --build "$build" -j "$jobs" --target kraftwerk-server kraftwerk-lift kraftwerk-dex kraftwerk-js kraftwerk-wasm
"$build/bin/kraftwerk-lift" --version
"$build/bin/kraftwerk-js" --version
"$build/bin/kraftwerk-wasm" --version

if [ $package = 1 ]; then
  version=${version:-$(sed -n 's/^project(kraftwerk VERSION \([0-9.]*\).*/\1/p' "$root/CMakeLists.txt")}
  case "$os" in
    Linux) plat_os=linux ;;
    Darwin) plat_os=macos ;;
    *) plat_os=$(printf '%s' "$os" | tr '[:upper:]' '[:lower:]') ;;
  esac
  case "$(uname -m)" in
    x86_64|amd64) plat_arch=x64 ;;
    arm64|aarch64) plat_arch=arm64 ;;
    *) plat_arch=$(uname -m) ;;
  esac
  name=kraftwerk-$version-$plat_os-$plat_arch
  step "Package $name"
  stage="$build/stage/$name"
  rm -rf "$build/stage"
  cmake --install "$build" --prefix "$stage" --component kraftwerk
  (cd "$root" && packaging/package.sh "$stage" "$name")
  echo "$root/$name.tar.gz"
fi
