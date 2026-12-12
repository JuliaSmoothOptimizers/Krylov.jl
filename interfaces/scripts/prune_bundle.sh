#!/usr/bin/env bash
# Remove from a juliac bundle the files that libkrylov never loads.
#
# None of these libraries is imported by any shipped binary (ELF NEEDED,
# Mach-O load_dylib, PE imports) nor dlopen'd by name, on any platform:
#   - libdSFMT  : MersenneTwister (Random), not reachable from the C interface
#   - libgmpxx  : C++ bindings of GMP, never used by Julia
#   - libgomp   : OpenMP runtime, Julia's OpenBLAS uses pthreads
#   - libssp    : stack-protector runtime, no bundled library imports it
#   - cert.pem  : CA roots for networking, unused
# On Windows, the bundle also carries unversioned duplicates of DLLs whose
# versioned names (libgmp-10.dll, libmpfr-6.dll, libstdc++-6.dll) are the ones
# actually imported, and PCRE2 variants other than libpcre2-8.
#
# Usage: prune_bundle.sh <bundle-dir>
set -euo pipefail

BUNDLE="${1:?usage: prune_bundle.sh <bundle-dir>}"

patterns=(
  'libdSFMT*'
  'libgmpxx*'
  'libgomp*'
  'libssp*'
  # Windows-only duplicates
  'libgmp.dll'
  'libmpfr.dll'
  'libstdc++.dll'
  'libpcre2-16*'
  'libpcre2-32*'
  'libpcre2-posix*'
)

for p in "${patterns[@]}"; do
  find "$BUNDLE" \( -type f -o -type l \) -name "$p" -print -delete
done

if [ -f "$BUNDLE/share/julia/cert.pem" ]; then
  rm -v "$BUNDLE/share/julia/cert.pem"
fi
if [ -d "$BUNDLE/share" ]; then
  find "$BUNDLE/share" -depth -type d -empty -delete
fi
