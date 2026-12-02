<p align="center"><img src="docs/images/logo.svg" width="96" alt="Kraftwerk"></p>

# Kraftwerk™

An MLIR-based binary lifter for x86-64 and AArch64, built for obfuscated code:
mixed boolean-arithmetic (MBA) expressions and virtualization-based protection.

Registers, flags and memory are SSA values in Kraftwerk's own dialects from the
first lift. MBA simplification and VM devirtualization are core passes, not
cleanup on LLVM IR; LLVM IR is only an export format.

Status: milestone 1 (skeleton) done: x86-64 functions lift to `mach`, export to
LLVM IR and match Unicorn emulation. 347 mnemonics (integer, string, SSE up to
SSE4.1, scalar/packed FP, cpuid/rdtsc as environment queries); ELF and PE
images. 99.99% of the functions in the LLVM tools and 99.84% in a set of
Windows DLLs/EXEs lift without gaps (`kraftwerk-lift --survey`). Under a calling
convention (`--abi=sysv|win64`: stack promotion and state pruning) compiled
functions reduce to their computation, and lane-wise SSE code becomes vector
code. `--resolve` recovers jump tables, constant computed jumps and constant
branches (milestone 2, started). See [docs/design.md](docs/design.md)
and [docs/HANDOVER.md](docs/HANDOVER.md).

## Building

Requires LLVM/MLIR 23.1.6 built with `-DLLVM_ENABLE_PROJECTS=mlir`, Zydis 4.1
(fetched if not installed), Unicorn 2 and pkg-config.

```sh
cmake -G Ninja -S . -B build \
  -DMLIR_DIR=<llvm-install>/lib/cmake/mlir \
  -DLLVM_EXTERNAL_LIT=<llvm-build>/bin/llvm-lit
ninja -C build check-kraftwerk
```

## Usage

```sh
build/bin/kraftwerk-lift ./a.out --func=main -O            # mach IR
build/bin/kraftwerk-lift ./a.out --func=0x401000 --emit=llvm
build/bin/kraftwerk-lift --hex="48 01 d8 c3" -O             # raw bytes
build/bin/kraftwerk-difftest ./a.out --func=foo:ptr,small    # vs. Unicorn
```

---

Kraftwerk™ © 2026 Peter Garba
