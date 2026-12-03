#!/usr/bin/env bash
# Builds Kraftwerk on Linux: the Studio frontend, LLVM/MLIR (once), SiMBA++
# and the tools; optionally a release package.
#
#   scripts/build.sh [options]
#
#   --llvm DIR      an existing LLVM/MLIR install (contains lib/cmake/mlir);
#                   default: deps/llvm-install, built from source if missing
#   --simba DIR     SiMBA++ checkout; default: deps/simba, cloned if missing
#   --no-simba      build without SiMBA++ (no MBA simplification)
#   --unicorn       build the emulation features (needs Unicorn 2,
#                   GPL-2.0-only; off in releases)
#   --build DIR     build directory (default: build-release)
#   --package       install and package into kraftwerk-VERSION-linux-x64.tar.gz
#   --version V     version in the package name (default: the CMake version)
#   --jobs N        parallel jobs (default: all cores)
#
# Needs: cmake (3.20+), ninja, git, clang/clang++ (or set CC/CXX), lld
# (optional), node + npm, zlib, sqlite3 and z3 development packages (z3 with
# Z3Config.cmake, else set VCPKG_ROOT to build it with vcpkg). On
# Ubuntu: apt install cmake ninja-build git clang lld nodejs npm
#         zlib1g-dev libsqlite3-dev libz3-dev pkg-config
set -euo pipefail

LLVM_TAG=llvmorg-23.1.6
SIMBA_REPO=https://github.com/pgarba/SiMBA-.git
SIMBA_REF=main

root=$(cd "$(dirname "$0")/.." && pwd)
llvm=""
simba=""
use_simba=1
unicorn=OFF
build="$root/build-release"
package=0
version=""
jobs=$(nproc)

while [ $# -gt 0 ]; do
  case $1 in
  --llvm) llvm=$(realpath -m "$2"); shift ;;
  --simba) simba=$(realpath -m "$2"); shift ;;
  --no-simba) use_simba=0 ;;
  --unicorn) unicorn=ON ;;
  --build) build=$(realpath -m "$2"); shift ;;
  --package) package=1 ;;
  --version) version=$2; shift ;;
  --jobs) jobs=$2; shift ;;
  -h | --help) sed -n '2,24p' "$0"; exit 0 ;;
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
if command -v ld.lld > /dev/null; then linker=(-DLLVM_USE_LINKER=lld); fi

step "Studio frontend"
(cd "$root/web" && { [ -d node_modules ] || npm ci; } && npm run build)

llvm=${llvm:-$root/deps/llvm-install}
if [ ! -f "$llvm/lib/cmake/mlir/MLIRConfig.cmake" ]; then
  step "LLVM/MLIR $LLVM_TAG -> $llvm (once; this takes a while)"
  src="$root/deps/llvm-project"
  [ -d "$src" ] || git clone --depth 1 --branch "$LLVM_TAG" https://github.com/llvm/llvm-project.git "$src"
  cmake -G Ninja -S "$src/llvm" -B "$root/deps/llvm-build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" "${linker[@]}" \
    -DCMAKE_INSTALL_PREFIX="$llvm" \
    -DLLVM_ENABLE_PROJECTS=mlir \
    -DLLVM_TARGETS_TO_BUILD="X86;AArch64;ARM" \
    -DLLVM_ENABLE_ASSERTIONS=ON -DLLVM_ENABLE_RTTI=ON \
    -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF \
    -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_BENCHMARKS=OFF \
    -DLLVM_INCLUDE_EXAMPLES=OFF -DLLVM_INCLUDE_DOCS=OFF \
    -DMLIR_INCLUDE_TESTS=OFF -DLLVM_INSTALL_UTILS=ON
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
  # Z3 with its CMake package (Z3Config.cmake). Distribution packages without
  # it (Ubuntu 22.04's libz3-dev): set VCPKG_ROOT to take Z3 from vcpkg (a
  # static library, so nothing to bundle).
  if [ -n "${VCPKG_ROOT:-}" ]; then
    step "Z3 (vcpkg: $VCPKG_ROOT)"
    "$VCPKG_ROOT/vcpkg" install --triplet x64-linux z3
    simba_args+=(-DZ3_DIR="$VCPKG_ROOT/installed/x64-linux/share/z3")
  fi
fi

step "Kraftwerk -> $build"
cmake -G Ninja -S "$root" -B "$build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" "${linker[@]}" \
  -DMLIR_DIR="$llvm/lib/cmake/mlir" \
  -DKRAFTWERK_WITH_UNICORN=$unicorn \
  "${simba_args[@]}"
cmake --build "$build" -j "$jobs" --target kraftwerk-server kraftwerk-lift kraftwerk-dex
"$build/bin/kraftwerk-lift" --version

if [ $package = 1 ]; then
  version=${version:-$(sed -n 's/^project(kraftwerk VERSION \([0-9.]*\).*/\1/p' "$root/CMakeLists.txt")}
  name=kraftwerk-$version-linux-x64
  step "Package $name"
  stage="$build/stage"
  rm -rf "$stage"
  cmake --install "$build" --prefix "$stage" --component kraftwerk
  (cd "$root" && packaging/package.sh "$stage" "$name")
  echo "$root/$name.tar.gz"
fi
