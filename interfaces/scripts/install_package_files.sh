#!/usr/bin/env bash
# Install the headers and the pkg-config / CMake package files into a libkrylov
# bundle produced by juliac.
#
#   <bundle>/include/krylov.h, krylov.f90
#   <bundle>/licenses/              licenses of Krylov.jl and of the bundled libraries
#   <bundle>/lib/pkgconfig/krylov.pc
#   <bundle>/lib/cmake/Krylov/KrylovConfig.cmake, KrylovConfigVersion.cmake
#
# All installed files are relocatable (paths relative to their own location).
# The library itself is in <bundle>/lib on Linux and macOS, <bundle>/bin on Windows.
#
# Usage: install_package_files.sh <bundle-dir>
set -euo pipefail

BUNDLE="${1:?usage: install_package_files.sh <bundle-dir>}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TEMPLATES="$REPO/interfaces/packaging"

VERSION="$(sed -nE 's/^version[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' "$REPO/Project.toml" | head -n 1)"
[ -n "$VERSION" ] || { echo "::error::cannot read the version from Project.toml"; exit 1; }

if [ -f "$BUNDLE/bin/libkrylov.dll" ]; then
  LIBDIR=bin
  RPATH_FLAG=""                        # no rpath on Windows: the DLL directory must be in PATH
elif [ -f "$BUNDLE/lib/libkrylov.dylib" ] || [ -f "$BUNDLE/lib/libkrylov.so" ]; then
  LIBDIR=lib
  RPATH_FLAG=' -Wl,-rpath,${libdir}'   # literal ${libdir}, expanded by pkg-config
else
  echo "::error::no libkrylov library found in $BUNDLE/lib or $BUNDLE/bin"
  exit 1
fi

fill() {  # fill <template> <output>
  mkdir -p "$(dirname "$2")"
  sed -e "s|@KRYLOV_VERSION@|$VERSION|g" \
      -e "s|@KRYLOV_LIBDIR@|$LIBDIR|g" \
      -e "s|@KRYLOV_RPATH_FLAG@|$RPATH_FLAG|g" \
      "$1" > "$2"
  if grep -q '@KRYLOV_[A-Z_]*@' "$2"; then
    echo "::error::unsubstituted placeholder in $2"
    exit 1
  fi
  echo "installed $2"
}

mkdir -p "$BUNDLE/include"
cp "$REPO/interfaces/include/krylov.h" "$REPO/interfaces/include/krylov.f90" "$BUNDLE/include/"
echo "installed $BUNDLE/include/krylov.h, krylov.f90"

mkdir -p "$BUNDLE/licenses"
cp "$TEMPLATES/licenses/"* "$BUNDLE/licenses/"
cp "$REPO/LICENSE.md" "$BUNDLE/licenses/LICENSE.md"
echo "installed $BUNDLE/licenses"

fill "$TEMPLATES/krylov.pc.in"                "$BUNDLE/lib/pkgconfig/krylov.pc"
fill "$TEMPLATES/KrylovConfig.cmake.in"        "$BUNDLE/lib/cmake/Krylov/KrylovConfig.cmake"
fill "$TEMPLATES/KrylovConfigVersion.cmake.in" "$BUNDLE/lib/cmake/Krylov/KrylovConfigVersion.cmake"
