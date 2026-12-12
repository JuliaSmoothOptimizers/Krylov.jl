# [C and Fortran interfaces](@id overview-interfaces)

!!! warning "Prototype"
    This interface is still in early development. Not all Krylov.jl features are exposed yet, for example CG-Lanczos with several shifts or GPU devices. The API may change in future releases.

Krylov.jl provides `libkrylov`, a shared library that exposes its solvers to C, Fortran, and any language that can call C functions.

Pre-built bundles for Linux (x86-64, aarch64), macOS (arm64, x86-64) and Windows (x86-64) are attached to every [release](https://github.com/JuliaSmoothOptimizers/Krylov.jl/releases).
[Building libkrylov](@ref building-libkrylov) explains how to compile a program against a bundle, and how to build the library from source.

## How it works

`libkrylov` is Krylov.jl compiled ahead of time into a shared library, which ships with the Julia runtime it needs.
For the caller, it behaves like any C library. There is no Julia process to start and no Julia code to distribute.
A program only needs the bundle, which contains the library and the headers (`krylov.h` for C and `krylov.f90` for Fortran).
Since the bundle contains the Julia runtime, a process cannot load `libkrylov` inside a Julia session or next to another library compiled with `juliac` (see [One Julia runtime per process](@ref ref-errors)).

### Workspaces

`krylov_workspace_create` allocates a workspace for one solver and one precision, and returns it as an opaque `KrylovWorkspace *` handle.
The workspace holds all the vectors that the solver needs, and the code that runs the solve is compiled for this precision.
Do not dereference the handle. Pass it to the other functions of the library, and release it with `krylov_workspace_free`.
Until then, the library keeps the workspace alive and protects it from the Julia garbage collector.

### Callbacks

A Krylov method only accesses the operator through products such as `A * x`, `Aᴴ * x` or `M⁻¹ * x`.
The library therefore never receives a matrix. Instead, you provide C functions that compute these products and return `0`.
The operator can be a dense or sparse matrix, a stencil, or any matrix-free operator.

### Usage

Every solver is used in the same four steps:

1. Create a workspace with `krylov_workspace_create`.
2. Solve with `krylov_solve`, passing the callbacks.
3. Copy the solution with `krylov_get_x`, and `krylov_get_y` for the solvers that compute two solutions.
4. Release the workspace with `krylov_workspace_free`.

## [Quickstart](@id quickstart-interfaces)

The following C program solves a small symmetric positive definite system with CG.
The [Fortran interface](@ref fortran-interface) page shows the same program in Fortran, and [`examples/C/basic_cg.c`](https://github.com/JuliaSmoothOptimizers/Krylov.jl/blob/main/interfaces/examples/C/basic_cg.c) is a longer version that prints the elapsed time.

```c
#include <stdio.h>
#include "krylov.h"

/* y = A*x for A = tridiag(-1, 2, -1); userdata carries the dimension n */
static int matvec_A(const void *xv, void *yv, void *userdata)
{
  const double *x = (const double *)xv;
  double       *y = (double *)yv;
  int n = *(const int *)userdata;
  for (int i = 0; i < n; i++) {
    y[i] = 2.0 * x[i];
    if (i > 0)     y[i] -= x[i-1];
    if (i < n - 1) y[i] -= x[i+1];
  }
  return 0;
}

int main(void)
{
  int n = 5;
  double b[5] = {1, 0, 0, 0, 1}, x[5];
  KrylovWorkspace *ws = NULL;

  if (krylov_workspace_create(KRYLOV_CG, n, n, KRYLOV_FLOAT64, KRYLOV_CPU, NULL, &ws) != 0)
    return 1;

  /* NULL options: default tolerances */
  if (krylov_solve(ws, matvec_A, NULL, NULL, NULL, b, NULL, &n, NULL) != 0) {
    krylov_workspace_free(ws);
    return 1;
  }
  krylov_get_x(ws, x, n);

  printf("converged: %s   niter: %d\n",
         krylov_is_solved(ws) ? "yes" : "no", krylov_niter(ws));
  for (int i = 0; i < n; i++) printf(" %.2f", x[i]);
  printf("\n");

  krylov_workspace_free(ws);
  return 0;
}
```

## Where to go next

The [Reference](@ref reference-interfaces) page documents the whole API.
The [C interface](@ref c-interface) and [Fortran interface](@ref fortran-interface) pages contain longer programs, with preconditioners, least-squares problems and block solvers.
[Building libkrylov](@ref building-libkrylov) explains how to compile them.
