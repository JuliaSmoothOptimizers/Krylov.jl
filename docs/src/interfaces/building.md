# [Building libkrylov](@id building-libkrylov)

Every [release](https://github.com/JuliaSmoothOptimizers/Krylov.jl/releases) since `v0.10.7` provides pre-built bundles for Linux (x86-64, aarch64), macOS (arm64, x86-64) and Windows (x86-64).
A bundle contains `libkrylov`, the Julia runtime it needs, the headers and the licenses. No Julia installation is required to use it.
The bundles released after `v0.10.12` also contain pkg-config and CMake files, and come with a `SHA256SUMS` file.

This page explains how to compile a program against a bundle, and then how to build a bundle from source.

## Contents of a bundle

Each release provides one archive per platform:

| Platform | Archive |
|----------|---------|
| Linux x86-64 | `libkrylov-linux-x86_64.tar.gz` |
| Linux aarch64 | `libkrylov-linux-aarch64.tar.gz` |
| macOS arm64 (Apple silicon) | `libkrylov-macos-arm64.tar.gz` |
| macOS x86-64 (Intel) | `libkrylov-macos-x86_64.tar.gz` |
| Windows x86-64 | `libkrylov-windows-x86_64.zip` |

The archive has no top-level directory, so extract it into a new directory. The bundle can be moved afterwards.

```bash
mkdir libkrylov && tar -xzf libkrylov-linux-x86_64.tar.gz -C libkrylov
```

On Linux and macOS, the bundle looks like this:

```
libkrylov/
├── include/
│   ├── krylov.h
│   └── krylov.f90
├── licenses/               licenses of Krylov.jl and of the bundled libraries
└── lib/
    ├── libkrylov.so        (libkrylov.dylib on macOS)
    ├── libjulia.so*        (libjulia*.dylib on macOS)
    ├── julia/              the other libraries of the Julia runtime
    ├── pkgconfig/krylov.pc
    └── cmake/Krylov/       CMake package
```

On Windows, the archive is a `.zip`. `libkrylov.dll`, its import library `libkrylov.dll.a` and all the DLLs of the Julia runtime are in `bin/`, and `lib/` only holds `pkgconfig/` and `cmake/`.

Krylov.jl is distributed under the MPL-2.0 license. The bundled libraries have their own licenses, listed in `licenses/README.md`. Some of them, such as GMP and MPFR, are under the LGPL, so keep the `licenses/` directory when you redistribute the bundle.

On macOS, a browser marks the downloaded archive as quarantined, and macOS then refuses to load the unsigned libraries. Remove the mark after extraction:

```bash
xattr -dr com.apple.quarantine libkrylov
```

To check the downloaded archives against the `SHA256SUMS` file of the release, run one of these commands in the download directory:

```bash
sha256sum -c --ignore-missing SHA256SUMS        # Linux
shasum -a 256 -c --ignore-missing SHA256SUMS    # macOS
```

On Windows, `Get-FileHash libkrylov-windows-x86_64.zip` in PowerShell prints the hash to compare with the line of `SHA256SUMS`.

## Compiling a program

In the commands below, `$KRYLOV` is the directory where the bundle was extracted.

### With pkg-config

```bash
export PKG_CONFIG_PATH="$KRYLOV/lib/pkgconfig:$PKG_CONFIG_PATH"

gcc -O2 -o basic_cg basic_cg.c $(pkg-config --cflags --libs krylov)
gfortran -O2 -o basic_cg basic_cg.f90 $(pkg-config --cflags --libs krylov)
```

On Linux and macOS, the flags contain an rpath to the bundle, so the program runs without setting `LD_LIBRARY_PATH` or `DYLD_LIBRARY_PATH`.

### With CMake

```cmake
cmake_minimum_required(VERSION 3.12)
project(my_project C Fortran)

find_package(Krylov 0.10 REQUIRED)

add_executable(my_solver main.c)
target_link_libraries(my_solver PRIVATE Krylov::krylov)
```

Configure with `-DCMAKE_PREFIX_PATH=$KRYLOV`, or `-DKrylov_DIR=$KRYLOV/lib/cmake/Krylov`.
The target `Krylov::krylov` provides the include directory and the library, for C as well as Fortran.
The package also defines `Krylov_VERSION`, `Krylov_INCLUDE_DIR`, `Krylov_LIBRARY` and `Krylov_RUNTIME_DIR`.

As long as Krylov.jl is in version `0.x`, a minor release may change the API, so `find_package(Krylov 0.10)` only accepts a `0.10.y` bundle.
A version range, such as `find_package(Krylov 0.10...0.12)`, accepts any version in the range.

In the build tree, CMake adds `Krylov_RUNTIME_DIR` to the rpath of the executables, so they run without any environment variable.
CMake removes this rpath when it installs them. To keep it, set the `INSTALL_RPATH` property:

```cmake
set_target_properties(my_solver PROPERTIES INSTALL_RPATH "${Krylov_RUNTIME_DIR}")
install(TARGETS my_solver)
```

Windows has no rpath, and `Krylov_RUNTIME_DIR` is the `bin/` directory of the bundle, with `libkrylov.dll` and the DLLs it loads.
Copy them next to the executable after each build, and install them with it:

```cmake
if(WIN32)
  add_custom_command(TARGET my_solver POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory "${Krylov_RUNTIME_DIR}" "$<TARGET_FILE_DIR:my_solver>")
  install(DIRECTORY "${Krylov_RUNTIME_DIR}/" DESTINATION bin)
endif()
```

### By hand

```bash
gcc -O2 -o basic_cg basic_cg.c -I "$KRYLOV/include" \
    -L "$KRYLOV/lib" -lkrylov -Wl,-rpath,"$KRYLOV/lib"

gfortran -O2 -o basic_cg basic_cg.f90 -I "$KRYLOV/include" \
    -L "$KRYLOV/lib" -lkrylov -Wl,-rpath,"$KRYLOV/lib"
```

`libkrylov` finds `libjulia` and the libraries of `lib/julia/` by itself, so the rpath only needs to point to `lib/`.
Without `-Wl,-rpath`, add `$KRYLOV/lib` to `LD_LIBRARY_PATH` (Linux) or `DYLD_LIBRARY_PATH` (macOS) before running the program.

In Fortran, `include 'krylov.f90'` is searched in the directory of the source file and then in the directories given with `-I`. To put the declarations in a module, see [Fortran specifics](@ref fortran-interface).

### Windows

The bundle is built with MinGW-w64. Compile with a MinGW toolchain, for example with `-G "MinGW Makefiles"` in CMake. MSVC has not been tested.

```bash
gcc -O2 -o basic_cg.exe basic_cg.c -I "$KRYLOV/include" -L "$KRYLOV/bin" -lkrylov
```

Windows has no rpath. When running the program, `$KRYLOV/bin` must be in `PATH`, or its DLLs must be copied next to the executable.
pkg-config gives the same flags.

## Building from source

### Requirements

- Julia 1.13, the version used by the CI and the releases.
- [JuliaC.jl](https://github.com/JuliaLang/JuliaC.jl), which provides the `juliac` compiler. The version used to build the releases is given in the file `interfaces/JULIAC_VERSION` of the repository.
- A C compiler, and `bash` to run the scripts. The tests also need `gfortran`, `pkg-config` and CMake.
- About 8 GB of memory for `juliac`.

### Commands

Run the following commands from the root of the Krylov.jl repository.

```bash
# Install the pinned version of JuliaC.jl (juliac goes in ~/.julia/bin)
julia -e 'import Pkg; Pkg.Apps.add(url="https://github.com/JuliaLang/JuliaC.jl", rev=readchomp("interfaces/JULIAC_VERSION"))'
export PATH="$HOME/.julia/bin:$PATH"

# Compile the library and copy the Julia runtime next to it
juliac \
    --project . \
    --compile-ccallable \
    --trim=safe \
    --bundle interfaces/build \
    --output-lib interfaces/build/lib/libkrylov.so \
    interfaces/src/LibKrylov.jl

# Regenerate the headers, then add them, the licenses, krylov.pc and the CMake package
julia --project=. interfaces/scripts/generate_header.jl
bash interfaces/scripts/install_package_files.sh interfaces/build
```

On macOS, name the library `libkrylov.dylib`.
On Windows, use `juliac.bat` and `--output-lib interfaces/build/bin/libkrylov.dll`.

`--trim=safe` removes the code that cannot be reached from the exported functions.
On Linux x86-64, it brings `libkrylov.so` down to about 28 MB, against about 270 MB without trimming.

The release workflow ([`release-libkrylov.yml`](https://github.com/JuliaSmoothOptimizers/Krylov.jl/blob/main/.github/workflows/release-libkrylov.yml)) adds two steps.
Before compiling, `interfaces/scripts/trim_sparsearrays.jl` removes the dependency on SparseArrays, which the C interface does not use.
Be aware that this script modifies the sources of Krylov.jl.
After compiling, `interfaces/scripts/prune_bundle.sh` removes the libraries of the bundle that `libkrylov` never loads.

### Testing a bundle

```bash
bash interfaces/scripts/run_bundle_tests.sh interfaces/build lib/libkrylov.so
bash interfaces/scripts/check_versions.sh bundle interfaces/build lib/libkrylov.so
```

The first script compiles and runs the C and Fortran examples and tests, checks the licenses, and checks that the bundle works with pkg-config and CMake.
A missing tool (`gcc`, `gfortran`, `pkg-config` or CMake) makes the tests fail.
The second checks that the headers, `krylov.pc`, the CMake package and the library itself all report the version of `Project.toml`.
