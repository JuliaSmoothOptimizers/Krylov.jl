# Licenses of libkrylov and of the bundled libraries

`libkrylov` is Krylov.jl compiled with the Julia compiler. Krylov.jl is
distributed under the Mozilla Public License 2.0 (`MPL-2.0.txt`), and
`LICENSE.md` gives its copyright notice.

The bundle also contains the Julia runtime and the libraries it depends on.
Each of them is distributed under its own license, listed below. The file names
depend on the platform. For example, GMP is `libgmp.so.10` on Linux,
`libgmp.10.dylib` on macOS and `libgmp-10.dll` on Windows.

| Library | License | License text |
|---------|---------|--------------|
| libjulia, libjulia-internal (Julia runtime) | MIT | `Julia.txt` |
| libblastrampoline | MIT | `libblastrampoline.txt` |
| libopenblas64_ (OpenBLAS) | BSD-3-Clause | `OpenBLAS.txt` |
| libopenlibm (OpenLibm) | MIT, BSD and ISC | `openlibm.txt` |
| libgmp (GMP) | LGPL-3.0-or-later or GPL-2.0-or-later | `LGPL-3.0.txt`, `GPL-3.0.txt`, `GPL-2.0.txt` |
| libmpfr (MPFR) | LGPL-3.0-or-later | `LGPL-3.0.txt`, `GPL-3.0.txt` |
| libgcc_s (libgcc_s_seh on Windows), libgfortran, libstdc++, libatomic (GCC runtime) | GPL-3.0-or-later with the GCC Runtime Library Exception 3.1 | `GPL-3.0.txt`, `GCC-RUNTIME-EXCEPTION.txt` |
| libquadmath (GCC) | LGPL-2.1-or-later | `LGPL-2.1.txt` |
| libunwind (Linux and macOS) | MIT | `libunwind.txt` |
| libuv | MIT | `libuv.txt` |
| libz (zlib) | Zlib | `zlib.txt` |
| libzstd (Zstandard) | BSD-3-Clause | `zstd.txt` |
| libpcre2-8 (PCRE2) | BSD-3-Clause with the PCRE2 exception | `PCRE2.txt` |
| libwinpthread (mingw-w64, Windows) | MIT and BSD-3-Clause | `winpthreads.txt` |

These libraries are the binaries distributed with Julia. Their sources, and the
scripts used to build them, are available in the Yggdrasil repository:
https://github.com/JuliaPackaging/Yggdrasil. Each library can be replaced by
another build of the same version, as allowed by the LGPL.
