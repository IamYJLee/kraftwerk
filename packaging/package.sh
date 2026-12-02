#!/usr/bin/env bash
# Packages an installed Kraftwerk (cmake --install --component kraftwerk) for
# Linux: bundles the shared libraries the tools need that a Linux system does
# not provide itself into lib/ (the binaries' RUNPATH is $ORIGIN/../lib) and
# writes NAME.tar.gz in the current directory. Used by scripts/build.sh
# --package; Windows packaging is in scripts/build.ps1.
#   packaging/package.sh PREFIX NAME
set -euo pipefail
prefix=$(cd "$1" && pwd)
name=$2
here=$(cd "$(dirname "$0")" && pwd)
cp "$here/README-release.txt" "$prefix/README.txt"
mkdir -p "$prefix/lib"
# Libraries every glibc system has; everything else is bundled.
system='^(linux-vdso|ld-linux|libc\.|libm\.|libdl\.|librt\.|libpthread\.|libgcc_s\.|libstdc\+\+\.)'
for exe in "$prefix"/bin/*; do
  ldd "$exe" | awk '/=> \//{print $1, $3}' | while read -r soname path; do
    soname=$(basename "$soname")
    if ! [[ $soname =~ $system ]]; then
      cp -L -n "$path" "$prefix/lib/$soname"
    fi
  done
done
echo "bundled: $(ls "$prefix/lib" | tr '\n' ' ')"
tar -C "$(dirname "$prefix")" -czf "$name.tar.gz" \
    --transform "s,^$(basename "$prefix"),$name," "$(basename "$prefix")"
echo "packaged $name.tar.gz"
