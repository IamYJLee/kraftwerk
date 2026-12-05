# -*- Python -*-
import os
import sys

import lit.formats
from lit.llvm import llvm_config

config.name = "KRAFTWERK"
config.test_format = lit.formats.ShTest()
config.suffixes = [".mlir", ".test"]
config.test_source_root = os.path.dirname(__file__)
config.test_exec_root = os.path.join(config.kraftwerk_obj_root, "test")
config.excludes = ["Inputs", "CMakeLists.txt", "lit.cfg.py", "lit.site.cfg.py"]

llvm_config.with_system_environment(["HOME", "TMP", "TEMP"])
llvm_config.use_default_substitutions()

tool_dirs = [os.path.join(config.kraftwerk_obj_root, "bin"), config.llvm_tools_dir]
llvm_config.with_environment("PATH", config.llvm_tools_dir, append_path=True)
llvm_config.add_tool_substitutions(["kraftwerk-opt", "kraftwerk-flagcheck", "kraftwerk-lift", "kraftwerk-difftest", "kraftwerk-server", "kraftwerk-dex", "kraftwerk-js", "kraftwerk-wasm"], tool_dirs)

# Android/JVM tools for the DEX tests: javac, d8 and dexdump from the SDK
# build tools ($ANDROID_HOME or ~/Android/Sdk), java and the JNI headers.
import glob, shutil
def find_build_tool(name):
    roots = [os.environ.get("ANDROID_HOME"), os.environ.get("ANDROID_SDK_ROOT"),
             os.path.join(os.environ.get("HOME", ""), "Android", "Sdk")]
    for r in roots:
        if not r:
            continue
        hits = sorted(glob.glob(os.path.join(r, "build-tools", "*", name)))
        if hits:
            return hits[-1]
    return shutil.which(name)
d8 = find_build_tool("d8")
dexdump = find_build_tool("dexdump")
if d8 and dexdump and shutil.which("javac"):
    config.available_features.add("dex-tools")
    config.substitutions.append(("%d8", d8))
    config.substitutions.append(("%dexdump", dexdump))
config.substitutions.append(("%python", sys.executable))
# The JavaScript parser is checked against Babel (node and the Studio's
# web/node_modules/@babel/parser).
repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
babel_parser = os.path.join(repo_root, "web", "node_modules", "@babel", "parser")
if shutil.which("node"):
    config.available_features.add("node")
if shutil.which("node") and os.path.isdir(babel_parser):
    config.available_features.add("babel")
    config.substitutions.append(("%js-oracle", "node " + os.path.join(repo_root, "utils", "js-oracle.mjs")))
# Mach-O tests build their inputs with clang and ld64.lld (no Apple SDK).
if shutil.which("clang") and shutil.which("ld64.lld"):
    config.available_features.add("macho-tools")
# WebAssembly tests compile C inputs with clang --target=wasm32 + wasm-ld.
if shutil.which("clang") and shutil.which("wasm-ld"):
    config.available_features.add("wasm-tools")
    config.substitutions.append(
        ("%clang-wasm", "clang --target=wasm32 -O2 -nostdlib -Wl,--no-entry -Wl,--export-all"))
config.substitutions.append(("%wasm-difftest", os.path.join(repo_root, "utils", "kraftwerk-wasm-difftest")))
if shutil.which("java") and shutil.which("javac") and shutil.which("clang"):
    config.available_features.add("jvm")
android_jars = sorted(glob.glob(os.path.join(os.environ.get("HOME", ""), "Android", "Sdk", "platforms", "android-*", "android.jar")))
if android_jars:
    config.available_features.add("android-jar")
    config.substitutions.append(("%android_jar", android_jars[-1]))
config.substitutions.append(("%jvm-difftest", os.path.join(os.path.dirname(__file__), "..", "utils", "kraftwerk-jvm-difftest")))
llvm_config.with_system_environment(["ANDROID_HOME", "ANDROID_SDK_ROOT"])
# Tests do not read or write the user's proof cache (~/.cache/kraftwerk);
# test/Lift/proof-cache.test sets its own file.
config.environment["KRAFTWERK_PROOF_CACHE"] = "off"
# No network from tests (CVE matching fetches advisories, patches, headers).
config.environment["KRAFTWERK_OFFLINE"] = "1"

# Most tests check lifts against Unicorn (kraftwerk-difftest,
# kraftwerk-flagcheck); a build without it (-DKRAFTWERK_WITH_UNICORN=OFF, the
# release configuration) does not run the suite.
if not getattr(config, "kraftwerk_have_unicorn", True):
    lit_config.note("built without Unicorn: the regression tests need it")
    config.unsupported = True

if getattr(config, "kraftwerk_have_simba", False):
    config.available_features.add("simba")
# ARMv7 front end (an LLVM with the ARM target).
if getattr(config, "kraftwerk_have_arm", False):
    config.available_features.add("arm")

# The difftest runs VEX code on this CPU (Unicorn cannot execute it).
def host_cpu_flags():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("flags"):
                    return set(line.split(":", 1)[1].split())
    except OSError:
        pass
    return set()

if {"avx2", "fma"} <= host_cpu_flags():
    config.available_features.add("host-avx2")

# AArch64 test programs: clang cross-compiles them without a sysroot
# (-nostdlib -static, linked with lld).
def can_cross_aarch64():
    import subprocess, tempfile
    if not shutil.which("clang") or not shutil.which("ld.lld"):
        return False
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "t.c")
        with open(src, "w") as f:
            f.write("long f(long x){return x+1;}\n")
        r = subprocess.run(["clang", "--target=aarch64-linux-gnu", "-O2",
                            "-nostdlib", "-static", "-fuse-ld=lld",
                            "-Wl,-e,0", src, "-o", os.path.join(d, "t")],
                           capture_output=True)
        return r.returncode == 0

if can_cross_aarch64():
    config.available_features.add("aarch64-cross")
    config.substitutions.append(
        ("%clang-a64", "clang --target=aarch64-linux-gnu -O2 -fno-vectorize "
         "-fno-slp-vectorize -fno-stack-protector -nostdlib -static "
         "-fuse-ld=lld -Wl,-e,0 -fno-asynchronous-unwind-tables"))
    config.substitutions.append(
        ("%clang-neon", "clang --target=aarch64-linux-gnu -O3 -ffreestanding "
         "-fno-stack-protector -nostdlib -static -fuse-ld=lld -Wl,-e,0 "
         "-fno-asynchronous-unwind-tables"))

# Android NDK (Bionic, dynamic executables with PLT stubs).
ndk_clangs = sorted(glob.glob(os.path.join(os.environ.get("HOME", ""), "Android", "Sdk", "ndk", "*", "toolchains", "llvm", "prebuilt", "linux-x86_64", "bin", "aarch64-linux-android3[0-9]-clang")))
if ndk_clangs:
    config.available_features.add("ndk")
    config.substitutions.append(("%ndk-clang", ndk_clangs[-1]))
    config.substitutions.append(("%ndk-strip", os.path.join(os.path.dirname(ndk_clangs[-1]), "llvm-strip")))

# qemu-aarch64 (user mode): a second reference where Unicorn's QEMU 5 is
# wrong.
if shutil.which("qemu-aarch64"):
    config.available_features.add("qemu-aarch64")
