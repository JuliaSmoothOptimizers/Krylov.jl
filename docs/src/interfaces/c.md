# [C interface](@id c-interface)

A C program includes `krylov.h` and links against `libkrylov`. [Building libkrylov](@ref building-libkrylov) gives the compilation commands.
The [Quickstart](@ref quickstart-interfaces) shows a first program with CG. This page contains longer programs, and the [reference](@ref reference-interfaces) describes the API that they use.

## Block example

The program [`examples/C/block_gmres.c`](https://github.com/JuliaSmoothOptimizers/Krylov.jl/blob/main/interfaces/examples/C/block_gmres.c) solves `A X = B` for several right-hand sides at once with block GMRES. The block `B` has size `n×p`, is stored by columns, and must have full column rank (see [Block Krylov solvers](@ref ref-block)). Replace `KRYLOV_BLOCK_GMRES` with `KRYLOV_BLOCK_MINRES` to use block MINRES.

```c
#include <math.h>
#include <stdio.h>
#include <stddef.h>
#include "krylov.h"

#define N 16    /* operator dimension */
#define P 3     /* number of right-hand sides (block width) */

/* Block matvec:  Y = A * X  for a block of p columns (column-major). */
static int block_A(const void *Xv, void *Yv, int64_t p, void *userdata)
{
  const double *X = (const double *)Xv;
  double       *Y = (double *)Yv;
  int n = *(const int *)userdata;
  for (int j = 0; j < p; j++) {
    const double *x = X + (size_t)j * n;
    double       *y = Y + (size_t)j * n;
    for (int i = 0; i < n; i++) {
      y[i] = 8.0 * x[i];
      if (i > 0)     y[i] -= x[i-1];
      if (i < n - 1) y[i] -= x[i+1];
    }
  }
  return 0;
}

int main(void)
{
  int n = N, p = P;

  /* X_true with independent columns, then B = A * X_true (column-major). */
  double Xtrue[N*P], B[N*P], X[N*P];
  for (int j = 0; j < p; j++)
    for (int i = 0; i < n; i++) {
      double t = (double)(i + 1) / n;
      Xtrue[i + (size_t)j*n] = (j == 0) ? 1.0 : (j == 1 ? t : t*t);
    }
  block_A(Xtrue, B, p, &n);

  KrylovBlockWorkspace *ws = NULL;
  krylov_block_workspace_create(KRYLOV_BLOCK_GMRES, n, n, p,
                                KRYLOV_FLOAT64, KRYLOV_CPU, NULL, &ws);

  KrylovOptions opts = krylov_default_options();
  opts.atol = 1e-10;
  opts.rtol = 1e-10;
  krylov_block_solve(ws, block_A, NULL, NULL, B, &n, &opts);
  krylov_block_get_X(ws, X, n, p);

  double err = 0.0;
  for (int k = 0; k < n*p; k++) {
    double d = fabs(X[k] - Xtrue[k]);
    if (d > err) err = d;
  }
  printf("Block solved: %s   niter: %d   max error: %.1e\n",
         krylov_block_is_solved(ws) ? "yes" : "no",
         krylov_block_niter(ws), err);

  krylov_block_workspace_free(ws);
  return 0;
}
```

## Preconditioning

The program [`examples/C/preconditioning.c`](https://github.com/JuliaSmoothOptimizers/Krylov.jl/blob/main/interfaces/examples/C/preconditioning.c) solves a symmetric system with CAR and the Jacobi preconditioner `M = diag(A)`. The callback `matvec_M` applies `M⁻¹`, so it divides each `xᵢ` by `dᵢ`. See [Preconditioning](@ref ref-preconditioning) for the role of `matvec_M` and `matvec_N` in each solver.

```c
#include <stdio.h>
#include "krylov.h"

#define N 8

typedef struct { int n; double diag[N]; double off; } Tri;

static int matvec_A(const void *xv, void *yv, void *userdata)
{
  const double *x = (const double *)xv;
  double       *y = (double *)yv;
  const Tri    *A = (const Tri *)userdata;
  for (int i = 0; i < A->n; i++) {
    y[i] = A->diag[i] * x[i];
    if (i > 0)        y[i] += A->off * x[i-1];
    if (i < A->n - 1) y[i] += A->off * x[i+1];
  }
  return 0;
}

/* y = M⁻¹ x with M = diag(A), so divide by the diagonal */
static int precond_M(const void *xv, void *yv, void *userdata)
{
  const double *x = (const double *)xv;
  double       *y = (double *)yv;
  const Tri    *A = (const Tri *)userdata;
  for (int i = 0; i < A->n; i++) y[i] = x[i] / A->diag[i];
  return 0;
}

int main(void)
{
  Tri A = { .n = N, .off = -1.0 };
  for (int i = 0; i < N; i++) A.diag[i] = 2.0 + (double)i;

  double x_true[N], b[N], x[N];
  for (int i = 0; i < N; i++) x_true[i] = 1.0;
  matvec_A(x_true, b, &A);

  KrylovWorkspace *ws = NULL;
  krylov_workspace_create(KRYLOV_CAR, N, N, KRYLOV_FLOAT64, KRYLOV_CPU, NULL, &ws);

  KrylovOptions opts = krylov_default_options();
  opts.atol = 1e-10; opts.rtol = 1e-10;

  // matvec_M = centered preconditioner (symmetric solvers use a single M); matvec_N is NULL.
  // GMRES, BiCGSTAB, QMR, ... instead use matvec_M as a left and matvec_N as a right preconditioner.
  krylov_solve(ws, matvec_A, NULL, precond_M, NULL, b, NULL, &A, &opts);
  krylov_get_x(ws, x, N);

  printf("Solved: %s   niter: %d\n",
         krylov_is_solved(ws) ? "yes" : "no", krylov_niter(ws));
  krylov_workspace_free(ws);
  return 0;
}
```

## Least-squares problem

The program [`examples/C/least_squares.c`](https://github.com/JuliaSmoothOptimizers/Krylov.jl/blob/main/interfaces/examples/C/least_squares.c) solves a least-squares problem with a rectangular matrix `A` of size `m × n`. LSMR uses `A` and its adjoint, so it needs the callback `matvec_At`. See [the matvec callbacks](@ref ref-callbacks) for the vector lengths of each callback.

```c
#include <stdio.h>
#include "krylov.h"

#define M 5   /* rows */
#define N 3   /* columns */

typedef struct { int m, n; const double *A; } Mat;  /* A row-major, m x n */

/* y = A * x   (x length n, y length m) */
static int matvec_A(const void *xv, void *yv, void *ud)
{
  const double *x = (const double *)xv; double *y = (double *)yv;
  const Mat *A = (const Mat *)ud;
  for (int i = 0; i < A->m; i++) {
    double s = 0.0;
    for (int j = 0; j < A->n; j++) s += A->A[i*A->n + j] * x[j];
    y[i] = s;
  }
  return 0;
}

/* y = Aᴴ x = Aᵀ x   (x length m, y length n) */
static int matvec_At(const void *xv, void *yv, void *ud)
{
  const double *x = (const double *)xv; double *y = (double *)yv;
  const Mat *A = (const Mat *)ud;
  for (int j = 0; j < A->n; j++) {
    double s = 0.0;
    for (int i = 0; i < A->m; i++) s += A->A[i*A->n + j] * x[i];
    y[j] = s;
  }
  return 0;
}

int main(void)
{
  static const double A[M*N] = { 1,0,0,  0,1,0,  0,0,1,  1,1,0,  0,1,1 };
  Mat mat = { M, N, A };

  double x_true[N] = {1.0, 2.0, 3.0}, b[M], x[N];
  matvec_A(x_true, b, &mat);                 // consistent RHS

  KrylovWorkspace *ws = NULL;
  krylov_workspace_create(KRYLOV_LSMR, M, N, KRYLOV_FLOAT64, KRYLOV_CPU, NULL, &ws);

  KrylovOptions opts = krylov_default_options();
  opts.atol = 1e-12; opts.rtol = 1e-12;

  // LSMR needs the adjoint: pass matvec_At in the second slot.
  krylov_solve(ws, matvec_A, matvec_At, NULL, NULL, b, NULL, &mat, &opts);
  krylov_get_x(ws, x, N);                     // solution has length n

  printf("Solved: %s   niter: %d\n",
         krylov_is_solved(ws) ? "yes" : "no", krylov_niter(ws));
  krylov_workspace_free(ws);
  return 0;
}
```

## More examples

The CI also compiles and runs the following programs of the repository.

- [`test/C/test_all_solvers.c`](https://github.com/JuliaSmoothOptimizers/Krylov.jl/blob/main/interfaces/test/C/test_all_solvers.c) runs every solver on symmetric positive definite, non-symmetric and least-squares problems.
- [`test/C/test_api.c`](https://github.com/JuliaSmoothOptimizers/Krylov.jl/blob/main/interfaces/test/C/test_api.c) tests the options, preconditioners, warm starts, reuse of a workspace, error codes and messages, status and single precision.
- `interfaces/test/C/test_threads.c` creates, uses and frees workspaces from several threads at the same time.
- `interfaces/test/C/test_lbt.c` changes the BLAS and LAPACK library and its number of threads.
- [`test/C/test_block.c`](https://github.com/JuliaSmoothOptimizers/Krylov.jl/blob/main/interfaces/test/C/test_block.c) tests `block_gmres` and `block_minres`.
