/*
 * Solve a symmetric positive definite system with CAR and the Jacobi
 * preconditioner M = diag(A). The callback of a preconditioner applies the
 * inverse, here y = M^-1 x, that is y_i = x_i / d_i.
 *
 * Build with the commands of docs/src/interfaces/building.md.
 */

#include <stdio.h>

#include "krylov.h"

#define N 8

/* Tridiagonal matrix A = tridiag(-1, d_i, -1) with a varying diagonal. */
typedef struct {
  int    n;
  double diag[N];   /* main diagonal d_i */
  double off;       /* sub/super diagonal (constant -1) */
} Tri;

/* y = A * x */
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

/* y = M^-1 * x  with the Jacobi preconditioner M = diag(A): y_i = x_i / d_i */
static int precond_M(const void *xv, void *yv, void *userdata)
{
  const double *x = (const double *)xv;
  double       *y = (double *)yv;
  const Tri    *A = (const Tri *)userdata;
  for (int i = 0; i < A->n; i++)
    y[i] = x[i] / A->diag[i];
  return 0;
}

int main(void)
{
  Tri A = { .n = N, .off = -1.0 };
  for (int i = 0; i < N; i++) A.diag[i] = 2.0 + (double)i;  /* varying diagonal */

  /* Right-hand side chosen so that the exact solution is all ones. */
  double x_true[N], b[N], x[N];
  for (int i = 0; i < N; i++) x_true[i] = 1.0;
  matvec_A(x_true, b, &A);

  KrylovWorkspace *ws = NULL;
  if (krylov_workspace_create(KRYLOV_CAR, N, N, KRYLOV_FLOAT64, KRYLOV_CPU, NULL, &ws) != 0)
    return 1;

  KrylovOptions opts = krylov_default_options();
  opts.atol = 1e-10;
  opts.rtol = 1e-10;

  /* matvec_At = NULL (CAR does not use the adjoint),
     matvec_M  = precond_M (centered preconditioner, applies M^-1),
     matvec_N  = NULL (symmetric solver: a single preconditioner). */
  int ret = krylov_solve(ws, matvec_A, NULL, precond_M, NULL, b, NULL, &A, &opts);
  if (ret != 0) { krylov_workspace_free(ws); return 1; }

  krylov_get_x(ws, x, N);

  printf("Solved: %s   niter: %d\n",
         krylov_is_solved(ws) ? "yes" : "no", krylov_niter(ws));
  printf("x = [");
  for (int i = 0; i < N; i++) printf(" %.2f", x[i]);
  printf(" ]\n");

  krylov_workspace_free(ws);
  return 0;
}
