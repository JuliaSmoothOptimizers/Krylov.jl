#!/usr/bin/env bash
# Check that every version number of libkrylov agrees with Project.toml.
#
# Usage:
#   check_versions.sh headers <include-dir>
#       krylov.h and krylov.f90 in <include-dir> (e.g. the committed interfaces/include)
#   check_versions.sh tag <tag>
#       the release tag: v<version>, optionally followed by a suffix
#       starting with - or + (e.g. v0.10.12-rc1)
#   check_versions.sh bundle <bundle-dir> <library>
#       everything shipped in a bundle: the headers, lib/pkgconfig/krylov.pc,
#       the CMake package, and the version reported at run time by
#       krylov_get_version(). <library> is relative to <bundle-dir>, e.g.
#       lib/libkrylov.so, lib/libkrylov.dylib or bin/libkrylov.dll.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VERSION="$(sed -nE 's/^version[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' "$REPO/Project.toml" | head -n 1)"
[ -n "$VERSION" ] || { echo "::error::cannot read the version from Project.toml"; exit 1; }
echo "Project.toml version: $VERSION"

errors=0
ok()  { echo "ok: $1"; }
bad() { echo "::error::$1"; errors=$((errors + 1)); }

# expect <description> <found> : compare a version string with Project.toml
expect() {
  if [ "$2" = "$VERSION" ]; then ok "$1 = $2"; else bad "$1 is '$2', Project.toml is $VERSION"; fi
}

check_headers() {  # check_headers <include-dir>
  local h="$1/krylov.h" f="$1/krylov.f90"
  [ -f "$h" ] || { bad "missing $h"; return; }
  [ -f "$f" ] || { bad "missing $f"; return; }
  local hv fv
  hv="$(sed -nE 's/^#define KRYLOV_VERSION_(MAJOR|MINOR|PATCH) +([0-9]+).*/\2/p' "$h" | paste -sd. -)"
  fv="$(sed -nE 's/.*KRYLOV_VERSION_(MAJOR|MINOR|PATCH) *= *([0-9]+).*/\2/p' "$f" | paste -sd. -)"
  expect "krylov.h KRYLOV_VERSION_*" "$hv"
  expect "krylov.f90 KRYLOV_VERSION_*" "$fv"
}

check_tag() {  # check_tag <tag>
  local tag="$1" base
  base="${tag#v}"
  base="${base%%[-+]*}"
  if [ "${tag:0:1}" != v ]; then
    bad "tag '$tag' does not start with v"
  else
    expect "tag $tag" "$base"
  fi
}

check_bundle() {  # check_bundle <bundle-dir> <library>
  local bundle lib
  bundle="$(cd "$1" && pwd)"
  lib="$bundle/$2"
  check_headers "$bundle/include"

  local pc="$bundle/lib/pkgconfig/krylov.pc"
  if [ -f "$pc" ]; then
    expect "krylov.pc Version" "$(sed -nE 's/^Version: *([^ ]+).*/\1/p' "$pc")"
  else
    bad "missing lib/pkgconfig/krylov.pc"
  fi

  local cm="$bundle/lib/cmake/Krylov"
  if [ -f "$cm/KrylovConfig.cmake" ] && [ -f "$cm/KrylovConfigVersion.cmake" ]; then
    expect "KrylovConfig.cmake Krylov_VERSION" \
      "$(sed -nE 's/^set\(Krylov_VERSION "([^"]+)"\).*/\1/p' "$cm/KrylovConfig.cmake")"
    expect "KrylovConfigVersion.cmake PACKAGE_VERSION" \
      "$(sed -nE 's/^set\(PACKAGE_VERSION "([^"]+)"\).*/\1/p' "$cm/KrylovConfigVersion.cmake" | head -n 1)"
  else
    bad "missing CMake package files in lib/cmake/Krylov"
  fi

  # Version compiled into the library, read at run time.
  [ -f "$lib" ] || { bad "missing library $2"; return; }
  local work libpath
  work="$(mktemp -d)"
  libpath="$(dirname "$lib")"
  cat > "$work/version.c" <<'EOF'
#include <stdio.h>
void krylov_get_version(int *major, int *minor, int *patch);
int main(void) {
  int major = -1, minor = -1, patch = -1;
  krylov_get_version(&major, &minor, &patch);
  printf("%d.%d.%d\n", major, minor, patch);
  return 0;
}
EOF
  local runtime=""
  if gcc -o "$work/version" "$work/version.c" "$lib"; then
    runtime="$(PATH="$libpath:$PATH" \
               LD_LIBRARY_PATH="$libpath:$libpath/julia:${LD_LIBRARY_PATH:-}" \
               DYLD_LIBRARY_PATH="$libpath:${DYLD_LIBRARY_PATH:-}" \
               "$work/version" | tr -d '\r')" || runtime="(run failed)"
  else
    runtime="(build failed)"
  fi
  rm -rf "$work"
  expect "krylov_get_version()" "$runtime"
}

case "${1:-}" in
  headers) [ $# -eq 2 ] || { echo "usage: $0 headers <include-dir>" >&2; exit 2; }; check_headers "$2" ;;
  tag)     [ $# -eq 2 ] || { echo "usage: $0 tag <tag>" >&2; exit 2; }; check_tag "$2" ;;
  bundle)  [ $# -eq 3 ] || { echo "usage: $0 bundle <bundle-dir> <library>" >&2; exit 2; }; check_bundle "$2" "$3" ;;
  *) sed -n '2,15p' "$0" >&2; exit 2 ;;
esac

if [ "$errors" -gt 0 ]; then
  echo "::error::$errors version mismatch(es)"
  exit 1
fi
echo "All versions match $VERSION"
