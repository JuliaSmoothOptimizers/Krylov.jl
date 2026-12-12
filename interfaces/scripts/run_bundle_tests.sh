#!/usr/bin/env bash
# Build and run the C and Fortran examples and tests against a libkrylov bundle,
# then check that the bundle can be consumed through pkg-config and CMake.
# pkg-config, CMake, gcc and gfortran are required: a missing tool is a failure.
#
# Usage: run_bundle_tests.sh <bundle-dir> <library>
#   <bundle-dir>  root of the bundle (contains include/, lib/ and, on Windows, bin/)
#   <library>     path of the library relative to <bundle-dir>,
#                 e.g. lib/libkrylov.so, lib/libkrylov.dylib or bin/libkrylov.dll
#
# The headers and package files under test are the ones in the bundle
# (installed by install_package_files.sh).
#
# Used by test-libkrylov.yml (freshly built bundle) and by release-libkrylov.yml
# (the archive exactly as it is uploaded to the GitHub Release).
set -euo pipefail

if [ $# -ne 2 ]; then
  echo "usage: $0 <bundle-dir> <library>" >&2
  exit 2
fi

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUNDLE="$(cd "$1" && pwd)"
LIB="$BUNDLE/$2"
INCLUDE="$BUNDLE/include"
LIBPATH="$(dirname "$LIB")"
VERSION="$(sed -nE 's/^version[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' "$REPO/Project.toml" | head -n 1)"

for f in "$LIB" "$INCLUDE/krylov.h" "$INCLUDE/krylov.f90" \
         "$BUNDLE/licenses/LICENSE.md" "$BUNDLE/licenses/README.md" \
         "$BUNDLE/lib/pkgconfig/krylov.pc" \
         "$BUNDLE/lib/cmake/Krylov/KrylovConfig.cmake" \
         "$BUNDLE/lib/cmake/Krylov/KrylovConfigVersion.cmake"; do
  [ -f "$f" ] || { echo "::error::missing from the bundle: ${f#$BUNDLE/}"; exit 1; }
done

# Native path for tools that are not MSYS-aware (CMake on Windows).
native() {
  if command -v cygpath > /dev/null 2>&1; then cygpath -m "$1"; else printf '%s\n' "$1"; fi
}

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$WORK/include" "$WORK/bin"
# The Fortran sources do `include '../../include/krylov.f90'`: they are copied to
# $WORK/src/<name>/, next to $WORK/include which holds the shipped headers.
cp "$INCLUDE/krylov.h" "$INCLUDE/krylov.f90" "$WORK/include/"

# Let the loader find the bundle when a test program runs: PATH for Windows
# DLLs, LD_LIBRARY_PATH on Linux, DYLD_LIBRARY_PATH on macOS. These variables
# are only set for the test programs: the compilers must not load the GMP and
# MPFR of the bundle in place of their own.
RUN_PATH="$LIBPATH:$PATH"
RUN_LD_LIBRARY_PATH="$LIBPATH:$LIBPATH/julia:${LD_LIBRARY_PATH:-}"
RUN_DYLD_LIBRARY_PATH="$LIBPATH:${DYLD_LIBRARY_PATH:-}"

failures=()

pass() { echo "PASS $1"; }
fail() { echo "::error::FAIL $1"; failures+=("$1"); }
missing() { echo "::error::$1 cannot run: $2"; failures+=("$1"); }

# check_run <name> <exe> [expected-substring...]
# Runs <exe> and checks its exit status and that its output contains every
# expected substring. Returns non-zero on failure.
check_run() {
  local name="$1" exe="$2"
  shift 2
  local out status=0
  out="$(PATH="$RUN_PATH" LD_LIBRARY_PATH="$RUN_LD_LIBRARY_PATH" \
         DYLD_LIBRARY_PATH="$RUN_DYLD_LIBRARY_PATH" "$exe" 2>&1)" || status=$?
  echo "$out"
  if [ $status -ne 0 ]; then
    echo "exit status $status"
    return 1
  fi
  local expected
  for expected in "$@"; do
    if ! grep -qF -- "$expected" <<< "$out"; then
      echo "missing expected output: $expected"
      return 1
    fi
  done
}

# stage <name> <source> [rewrite-include]
# Copies <source> to $WORK/src/<name>/ and prints the path of the copy. With
# rewrite-include, `include '../../include/krylov.f90'` becomes
# `include 'krylov.f90'`, so that the include directory must come from the flags.
stage() {
  local dir="$WORK/src/$1"
  mkdir -p "$dir"
  local copy="$dir/$(basename "$2")"
  if [ "${3:-}" = rewrite-include ]; then
    sed "s|'../../include/krylov.f90'|'krylov.f90'|" "$2" > "$copy"
  else
    cp "$2" "$copy"
  fi
  printf '%s\n' "$copy"
}

# run_test <name> <gcc|gfortran> <source> [expected-substring...]
# Links directly against the library file. The .mod files of the Fortran
# sources that define a module go next to the copy of the source.
run_test() {
  local name="$1" compiler="$2" src="$3"
  shift 3
  local exe="$WORK/bin/$name" copy ok=1
  copy="$(stage "$name" "$src")"
  echo "::group::$name"
  case "$compiler" in
    gcc)
      gcc -O2 -pthread -o "$exe" "$copy" -I "$WORK/include" "$LIB" -lm || ok=0 ;;
    gfortran)
      gfortran -O2 -J "$(dirname "$copy")" -o "$exe" "$copy" "$LIB" || ok=0 ;;
  esac
  [ $ok = 1 ] && { check_run "$name" "$exe" "$@" || ok=0; }
  echo "::endgroup::"
  if [ $ok = 1 ]; then pass "$name"; else fail "$name"; fi
}

C="$REPO/interfaces/examples/C"
CT="$REPO/interfaces/test/C"
F="$REPO/interfaces/examples/Fortran"
FT="$REPO/interfaces/test/Fortran"

run_test basic_cg_c          gcc "$C/basic_cg.c"        "Solved: yes" "x = [ 1.00 1.00 1.00 1.00 1.00 ]"
run_test block_gmres_c       gcc "$C/block_gmres.c"     "Block solved: yes"
run_test preconditioning_c   gcc "$C/preconditioning.c" "Solved: yes" "x = [ 1.00 1.00 1.00 1.00 1.00 1.00 1.00 1.00 ]"
run_test least_squares_c     gcc "$C/least_squares.c"   "Solved: yes" "x = [ 1.00 2.00 3.00 ]"
run_test test_all_solvers_c  gcc "$CT/test_all_solvers.c"
run_test test_api_c          gcc "$CT/test_api.c"
run_test test_block_c        gcc "$CT/test_block.c"
run_test test_threads_c      gcc "$CT/test_threads.c"
run_test test_lbt_c          gcc "$CT/test_lbt.c"

run_test basic_cg_fortran         gfortran "$F/basic_cg.f90"        "Solved: T" "1.00"
run_test block_gmres_fortran      gfortran "$F/block_gmres.f90"     "Block solved: T"
run_test test_all_solvers_fortran gfortran "$FT/test_all_solvers.f90"
run_test test_block_fortran       gfortran "$FT/test_block.f90"

# ---------------------------------------------------------------------------
# Licenses: every library of the bundle is listed in licenses/README.md, and
# every license text that it cites is in the bundle.
# ---------------------------------------------------------------------------
echo "::group::licenses"
ok=1
for f in $(grep -oE '`[A-Za-z0-9.-]+\.txt`' "$BUNDLE/licenses/README.md" | tr -d '`' | sort -u); do
  [ -f "$BUNDLE/licenses/$f" ] || { echo "missing licenses/$f"; ok=0; }
done
# Library names cited in the README, such as libgmp or libstdc++.
listed="$(grep -oE 'lib[A-Za-z0-9_+-]+' "$BUNDLE/licenses/README.md" | sort -u)"
# Library names of the bundle: libgmp.so.10, libgmp.10.dylib, libgmp-10.dll and
# libopenblas64_.0.3.30.so give libgmp and libopenblas64_. A suffix -N can be
# part of the name (libpcre2-8.so.0) or a version (libgmp-10.dll), so the name
# is tried with and without it.
for path in $(find "$BUNDLE/lib" "$BUNDLE/bin" -maxdepth 2 \( -name 'lib*.so*' -o -name 'lib*.dylib' -o -name 'lib*.dll' \) 2> /dev/null); do
  name="$(basename "$path" | sed -E 's/\.so(\..*)?$//; s/\.dylib$//; s/\.dll$//; s/(\.[0-9]+)+$//')"
  [ "$name" = libkrylov ] && continue
  short="$(sed -E 's/-[0-9]+$//' <<< "$name")"
  if grep -qxF -- "$name" <<< "$listed" || grep -qxF -- "$short" <<< "$listed"; then
    echo "listed: $name"
  else
    echo "not listed in licenses/README.md: $name ($(basename "$path"))"; ok=0
  fi
done
echo "::endgroup::"
if [ $ok = 1 ]; then pass licenses; else fail licenses; fi

# ---------------------------------------------------------------------------
# pkg-config: build basic_cg (C and Fortran) with the flags of krylov.pc only.
# ---------------------------------------------------------------------------
# The tool can be chosen with the PKG_CONFIG environment variable.
if [ -z "${PKG_CONFIG:-}" ]; then
  for tool in pkg-config pkgconf; do
    if command -v "$tool" > /dev/null 2>&1; then PKG_CONFIG="$tool"; break; fi
  done
fi

if [ -z "$PKG_CONFIG" ]; then
  missing pkgconfig "no pkg-config or pkgconf on this runner"
else
  echo "::group::pkgconfig"
  ok=1
  # Native path: pkgconf.exe on Windows does not understand /c/... paths.
  export PKG_CONFIG_PATH="$(native "$BUNDLE/lib/pkgconfig")"
  pc_version="$("$PKG_CONFIG" --modversion krylov)" || ok=0
  echo "krylov.pc version: $pc_version ($("$PKG_CONFIG" --version) from $(command -v "$PKG_CONFIG"))"
  "$PKG_CONFIG" --validate krylov || { echo "krylov.pc is not valid"; ok=0; }
  [ "$pc_version" = "$VERSION" ] || { echo "expected version $VERSION"; ok=0; }
  # Word splitting of the flags is intended.
  # shellcheck disable=SC2207
  pc_flags=($("$PKG_CONFIG" --cflags --libs krylov)) || ok=0
  echo "flags: ${pc_flags[*]}"
  if [ $ok = 1 ]; then
    c_src="$(stage pkgconfig_c "$C/basic_cg.c")"
    f_src="$(stage pkgconfig_fortran "$F/basic_cg.f90" rewrite-include)"
    gcc -o "$WORK/bin/pkgconfig_c" "$c_src" "${pc_flags[@]}" -lm || ok=0
    gfortran -o "$WORK/bin/pkgconfig_fortran" "$f_src" "${pc_flags[@]}" || ok=0
  fi
  if [ $ok = 1 ]; then
    check_run pkgconfig_c "$WORK/bin/pkgconfig_c" "Solved: yes" || ok=0
    check_run pkgconfig_fortran "$WORK/bin/pkgconfig_fortran" "Solved: T" || ok=0
  fi
  unset PKG_CONFIG_PATH
  echo "::endgroup::"
  if [ $ok = 1 ]; then pass pkgconfig; else fail pkgconfig; fi
fi

# ---------------------------------------------------------------------------
# CMake: find_package(Krylov <version>) through CMAKE_PREFIX_PATH, then build
# basic_cg (C and Fortran) against the imported target Krylov::krylov. The C
# program is also installed with the recipes of building.md (INSTALL_RPATH, and
# the DLLs copied on Windows), and run without any variable pointing to the bundle.
# ---------------------------------------------------------------------------
if ! command -v cmake > /dev/null 2>&1; then
  missing cmake "no cmake on this runner"
else
  echo "::group::cmake"
  ok=1
  proj="$WORK/cmake_project"
  mkdir -p "$proj"
  cp "$C/basic_cg.c" "$proj/"
  sed "s|'../../include/krylov.f90'|'krylov.f90'|" "$F/basic_cg.f90" > "$proj/basic_cg.f90"
  cat > "$proj/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.12)
project(krylov_consumer C Fortran)
find_package(Krylov $VERSION REQUIRED)
message(STATUS "Found Krylov \${Krylov_VERSION}: \${Krylov_LIBRARY}")
add_executable(cmake_c basic_cg.c)
target_link_libraries(cmake_c PRIVATE Krylov::krylov)
add_executable(cmake_fortran basic_cg.f90)
target_link_libraries(cmake_fortran PRIVATE Krylov::krylov)
set_target_properties(cmake_c PROPERTIES INSTALL_RPATH "\${Krylov_RUNTIME_DIR}")
install(TARGETS cmake_c)
if(WIN32)
  add_custom_command(TARGET cmake_c POST_BUILD
    COMMAND \${CMAKE_COMMAND} -E copy_directory "\${Krylov_RUNTIME_DIR}" "\$<TARGET_FILE_DIR:cmake_c>")
  install(DIRECTORY "\${Krylov_RUNTIME_DIR}/" DESTINATION bin)
endif()
EOF
  generator=()
  case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) generator=(-G "MinGW Makefiles") ;;  # use the MinGW gcc/gfortran
  esac
  # ${a[@]+"${a[@]}"}: empty-array expansion that is safe under `set -u` in bash 3.2 (macOS)
  cmake ${generator[@]+"${generator[@]}"} -S "$(native "$proj")" -B "$(native "$proj/build")" \
        -DCMAKE_PREFIX_PATH="$(native "$BUNDLE")" -DCMAKE_BUILD_TYPE=Release || ok=0
  [ $ok = 1 ] && { cmake --build "$(native "$proj/build")" || ok=0; }
  if [ $ok = 1 ]; then
    exe_c="$(find "$proj/build" -name 'cmake_c' -o -name 'cmake_c.exe' | head -n 1)"
    exe_f="$(find "$proj/build" -name 'cmake_fortran' -o -name 'cmake_fortran.exe' | head -n 1)"
    check_run cmake_c "$exe_c" "Solved: yes" || ok=0
    check_run cmake_fortran "$exe_f" "Solved: T" || ok=0
  fi
  [ $ok = 1 ] && { cmake --install "$(native "$proj/build")" --prefix "$(native "$proj/install")" || ok=0; }
  if [ $ok = 1 ]; then
    exe_i="$(find "$proj/install/bin" -name 'cmake_c' -o -name 'cmake_c.exe' | head -n 1)"
    out="$(env -u LD_LIBRARY_PATH -u DYLD_LIBRARY_PATH PATH=/usr/bin:/bin "$exe_i" 2>&1)" || ok=0
    echo "$out"
    grep -qF "Solved: yes" <<< "$out" || { echo "the installed program does not run"; ok=0; }
  fi
  echo "::endgroup::"
  if [ $ok = 1 ]; then pass cmake; else fail cmake; fi

  # Version rules of KrylovConfigVersion.cmake: while the major version is 0,
  # the minor version must match, and version ranges are honored.
  echo "::group::cmake_versions"
  ok=1
  IFS=. read -r v_major v_minor v_patch <<< "$VERSION"
  cur_minor="$v_major.$v_minor"
  next_patch="$v_major.$v_minor.$((v_patch + 1))"
  next_minor="$v_major.$((v_minor + 1))"
  next_minor2="$v_major.$((v_minor + 2))"
  prev_minor="$v_major.$((v_minor - 1))"
  vproj="$WORK/cmake_versions"
  mkdir -p "$vproj"
  cat > "$vproj/CMakeLists.txt" <<EOF
cmake_minimum_required(VERSION 3.19)
project(krylov_versions NONE)
set(accept "$cur_minor" "$VERSION" "$prev_minor...$next_minor" "$cur_minor...<$next_minor")
set(reject "$next_patch" "$next_minor" "$prev_minor" "$next_minor...$next_minor2" "$prev_minor...<$VERSION")
foreach(kind accept reject)
  foreach(spec IN LISTS \${kind})
    unset(Krylov_DIR CACHE)
    unset(Krylov_FOUND)
    find_package(Krylov \${spec} CONFIG QUIET)
    if((kind STREQUAL "accept" AND NOT Krylov_FOUND) OR (kind STREQUAL "reject" AND Krylov_FOUND))
      message(SEND_ERROR "find_package(Krylov \${spec}) should \${kind} $VERSION")
    else()
      message(STATUS "find_package(Krylov \${spec}): \${kind} ok")
    endif()
  endforeach()
endforeach()
if(NOT CMAKE_MINIMUM_REQUIRED_VERSION VERSION_EQUAL 3.19)
  message(SEND_ERROR "KrylovConfig.cmake changed CMAKE_MINIMUM_REQUIRED_VERSION")
endif()
EOF
  cmake -S "$(native "$vproj")" -B "$(native "$vproj/build")" \
        -DCMAKE_PREFIX_PATH="$(native "$BUNDLE")" || ok=0
  echo "::endgroup::"
  if [ $ok = 1 ]; then pass cmake_versions; else fail cmake_versions; fi
fi

# ---------------------------------------------------------------------------
if [ ${#failures[@]} -gt 0 ]; then
  echo "::error::${#failures[@]} failing: ${failures[*]}"
  exit 1
fi
echo "All tests passed against $LIB"
