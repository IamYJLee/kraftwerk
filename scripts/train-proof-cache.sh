#!/usr/bin/env bash
# Trains the proof cache shipped with releases (data/proofs-v1.tsv, installed
# as share/kraftwerk/proofs-v1.tsv): lifts every function of the given
# binaries with --resolve --mba and KRAFTWERK_PROOF_TRAIN=1, which records
# every proof verdict (exact entries) and generalizes proven opaque
# predicates over their constants (see "Proof cache" in
# lib/MBA/ProveCondition.cpp), then merges the result into OUT.
#
#   scripts/train-proof-cache.sh [-o OUT] [-j JOBS] [-t SECONDS] BINARY[:ABI]...
#
#   -o OUT      output (default data/proofs-v1.tsv; merged with its contents)
#   -j JOBS     parallel lifts (default: half the cores)
#   -t SECONDS  time limit per function (default 900)
#   ABI         sysv, win64, aapcs64, ... (default: sysv for ELF x86-64,
#               win64 for PE, aapcs64 for AArch64; as kraftwerk-lift picks)
#
# Train on binaries protected by the obfuscators you care about: the same
# obfuscator reuses its predicate templates across programs.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
out=$root/data/proofs-v1.tsv
jobs=$(( $(nproc) / 2 ))
limit=900
while getopts "o:j:t:" opt; do
  case $opt in
  o) out=$(realpath -m "$OPTARG") ;;
  j) jobs=$OPTARG ;;
  t) limit=$OPTARG ;;
  *) sed -n '2,18p' "$0"; exit 2 ;;
  esac
done
shift $((OPTIND - 1))
[ $# -gt 0 ] || { sed -n '2,18p' "$0"; exit 2; }
lift=${KRAFTWERK_LIFT:-$root/build/bin/kraftwerk-lift}
[ -x "$lift" ] || { echo "kraftwerk-lift not found (build first, or set KRAFTWERK_LIFT)" >&2; exit 1; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
: > "$work/jobs"
for spec in "$@"; do
  bin=${spec%%:*}
  abi=${spec#"$bin"}; abi=${abi#:}
  if [ -z "$abi" ]; then
    case $(file -b "$bin") in
    *PE32+*) abi=win64 ;;
    *aarch64* | *ARM\ aarch64*) abi=aapcs64 ;;
    *) abi=sysv ;;
    esac
  fi
  "$lift" "$bin" --list-functions | awk -v b="$bin" -v a="$abi" '{print b, a, $1}' >> "$work/jobs"
done
echo "training on $(wc -l < "$work/jobs") functions, $jobs at a time"

export lift limit work
xargs -P "$jobs" -L 1 bash -c '
  KRAFTWERK_PROOF_CACHE=$work/cache.tsv KRAFTWERK_PROOF_TRAIN=1 \
    timeout "$limit" "$lift" "$0" --func="$2" --resolve --mba --abi="$1" \
    --emit=llvm > /dev/null 2>&1 || true
  printf . >&2' < "$work/jobs"
echo >&2

mkdir -p "$(dirname "$out")"
touch "$out"
cat "$out" "$work/cache.tsv" 2>/dev/null | sort -u > "$work/merged"
mv "$work/merged" "$out"
echo "$out: $(grep -c '^E' "$out") exact, $(grep -c '^G' "$out") generalized entries"
