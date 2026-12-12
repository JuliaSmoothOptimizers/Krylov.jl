/*
 * Solve a 5x5 symmetric positive definite system with CG.
 * A = tridiag(-1, 2, -1) and b = [1, 0, 0, 0, 1], so the solution is all ones.
 *
 * Build with the commands of docs/src/interfaces/building.md.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "krylov.h"

#define N 5

/* Tridiagonal matrix stored as three diagonals for simplicity. */
typedef struct {
  int    n;
  double diag[N];   /* main diagonal */
  double off[N-1];  /* sub/super diagonal */
} TriDiag;

/* Matvec callback:  y = A * x  */
static int matvec_A(const void *xv, void *yv, void *userdata)
{
  const double *x  = (const double *)xv;
  double       *y  = (double *)yv;
  const TriDiag *A = (const TriDiag *)userdata;
  int n = A->n;

  for (int i = 0; i < n; i++) {
    y[i] = A->diag[i] * x[i];
    if (i > 0)   y[i] += A->off[i-1] * x[i-1];
    if (i < n-1) y[i] += A->off[i]   * x[i+1];
  }
  return 0;
}

/* Print the return code and the message of the last error. */
static void print_error(int ret)
{
  char msg[256];
  krylov_last_error(msg, sizeof msg);
  fprintf(stderr, "error %d: %s\n", ret, msg);
}

int main(void)
{
  /* Build A = tridiag(-1, 2, -1) */
  TriDiag A;
  A.n = N;
  for (int i = 0; i < N;   i++) A.diag[i] = 2.0;
  for (int i = 0; i < N-1; i++) A.off[i]  = -1.0;

  double b[N] = {1.0, 0.0, 0.0, 0.0, 1.0};
  double x[N];

  /* CG workspace in double precision */
  KrylovWorkspace *ws = NULL;
  int ret = krylov_workspace_create(KRYLOV_CG, N, N,
                                    KRYLOV_FLOAT64, KRYLOV_CPU,
                                    NULL,    /* default workspace options */
                                    &ws);
  if (ret != 0) {
    print_error(ret);
    return 1;
  }

  KrylovOptions opts = krylov_default_options();
  opts.atol = 1e-10;
  opts.rtol = 1e-10;

  ret = krylov_solve(ws,
                     matvec_A,   /* y = A x */
                     NULL,       /* y = Aᴴ x, not used by CG */
                     NULL,       /* no preconditioner */
                     NULL,       /* no right preconditioner */
                     b,          /* right-hand side */
                     NULL,       /* no second right-hand side */
                     &A,         /* userdata, given to matvec_A */
                     &opts);     /* solve options, NULL for the defaults */
  if (ret != 0) {
    print_error(ret);
    krylov_workspace_free(ws);
    return 1;
  }

  ret = krylov_get_x(ws, x, N);
  if (ret != 0) {
    print_error(ret);
    krylov_workspace_free(ws);
    return 1;
  }

  printf("Solved: %s   niter: %d   time: %.3e s\n",
         krylov_is_solved(ws) ? "yes" : "no",
         krylov_niter(ws),
         krylov_elapsed_time(ws));

  printf("x = [");
  for (int i = 0; i < N; i++)
    printf(" %.2f", x[i]);
  printf(" ]\n");

  krylov_workspace_free(ws);

  return 0;
}
