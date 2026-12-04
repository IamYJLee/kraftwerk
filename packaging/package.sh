#!/usr/bin/env bash
# Packages an installed Kraftwerk (cmake --install --component kraftwerk) for
# Linux or macOS: bundles non-system shared libraries into lib/ (RUNPATH is
# $ORIGIN/../lib on Linux, @executable_path/../lib on macOS) and writes
# NAME.tar.gz in the current directory. Used by scripts/build.sh --package;
# Windows packaging is in scripts/build.ps1.
#   packaging/package.sh PREFIX NAME
set -euo pipefail
prefix=$(cd "$1" && pwd)
name=$2
here=$(cd "$(dirname "$0")" && pwd)
os=$(uname -s)

cp "$here/README-release.txt" "$prefix/README.txt"
mkdir -p "$prefix/lib"

if [ "$os" = Darwin ]; then
  # Bundle any non-system dylibs (e.g. Homebrew) into lib/ and rewrite their
  # install names to @executable_path/../lib / @loader_path, then ad-hoc sign.
  bundle_macho_deps() {
    local target=$1 ref_prefix=$2
    otool -L "$target" | tail -n +2 | awk '{print $1}' | while read -r dep; do
      case "$dep" in
        /usr/lib/*|/System/Library/*|@executable_path/*|@loader_path/*|@rpath/*) continue ;;
      esac
      [ -f "$dep" ] || continue
      local base
      base=$(basename "$dep")
      if [ ! -f "$prefix/lib/$base" ]; then
        cp -L "$dep" "$prefix/lib/$base"
        chmod u+w "$prefix/lib/$base"
        install_name_tool -id "@rpath/$base" "$prefix/lib/$base"
        bundle_macho_deps "$prefix/lib/$base" "@loader_path"
      fi
      install_name_tool -change "$dep" "$ref_prefix/$base" "$target"
    done
  }
  for exe in "$prefix"/bin/*; do
    chmod u+w "$exe"
    bundle_macho_deps "$exe" "@executable_path/../lib"
  done
  for dylib in "$prefix"/lib/*.dylib; do
    [ -e "$dylib" ] || continue
    codesign --force --sign - "$dylib"
  done
  for exe in "$prefix"/bin/*; do
    codesign --force --sign - "$exe"
  done
else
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
fi

echo "bundled: $(ls "$prefix/lib" | tr '\n' ' ')"
if [ "$(basename "$prefix")" = "$name" ]; then
  tar -C "$(dirname "$prefix")" -czf "$name.tar.gz" "$name"
else
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  cp -a "$prefix" "$tmp/$name"
  tar -C "$tmp" -czf "$name.tar.gz" "$name"
fi
echo "packaged $name.tar.gz"
