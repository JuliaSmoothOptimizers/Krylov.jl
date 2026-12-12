/*
 * Several threads create, use and free workspaces at the same time, each
 * workspace being used by a single thread. The main thread makes the first
 * call to the library, which starts the Julia runtime, before the others start.
 *
 * Build with the commands of docs/src/interfaces/building.md.
 * Exit code: 0 if all tests pass, 1 otherwise.
 */

#include <math.h>
#include <pthread.h>
#include <stdio.h>

#include "krylov.h"

#define N_THREADS 8
#define N_SOLVES  25
#define N         50

/* y = A x with A = tridiag(-1, 4, -1) */
static int matvec_A(const void *xv, void *yv, void *userdata)
{
    const double *x = (const double *)xv;
    double       *y = (double *)yv;
    (void)userdata;
    for (int i = 0; i < N; i++) {
        y[i] = 4.0 * x[i];
        if (i > 0)     y[i] -= x[i-1];
        if (i < N - 1) y[i] -= x[i+1];
    }
    return 0;
}

static void *worker(void *arg)
{
    int *failures = (int *)arg;
    KrylovSolverType solvers[3] = { KRYLOV_CG, KRYLOV_MINRES, KRYLOV_GMRES };
    double ones[N], b[N], x[N];
    for (int i = 0; i < N; i++) ones[i] = 1.0;
    matvec_A(ones, b, NULL);

    for (int k = 0; k < N_SOLVES; k++) {
        KrylovWorkspace *ws = NULL;
        int ok = krylov_workspace_create(solvers[k % 3], N, N, KRYLOV_FLOAT64,
                                         KRYLOV_CPU, NULL, &ws) == 0;
        ok = ok && krylov_solve(ws, matvec_A, NULL, NULL, NULL, b, NULL, NULL, NULL) == 0;
        ok = ok && krylov_is_solved(ws) == 1;
        ok = ok && krylov_get_x(ws, x, N) == 0;
        double err = 0.0;
        for (int i = 0; i < N; i++) err = fmax(err, fabs(x[i] - 1.0));
        ok = ok && err < 1e-6;
        ok = ok && krylov_workspace_free(ws) == 0;
        if (!ok) (*failures)++;
    }
    return NULL;
}

int main(void)
{
    pthread_t threads[N_THREADS];
    int failures[N_THREADS] = { 0 };

    /* First call: starts the Julia runtime. */
    int major, minor, patch;
    krylov_get_version(&major, &minor, &patch);

    for (int t = 0; t < N_THREADS; t++)
        if (pthread_create(&threads[t], NULL, worker, &failures[t]) != 0) {
            printf("FAIL  pthread_create\n");
            return 1;
        }
    int total = 0;
    for (int t = 0; t < N_THREADS; t++) {
        pthread_join(threads[t], NULL);
        total += failures[t];
    }

    printf("%d threads x %d solves, %d failed\n", N_THREADS, N_SOLVES, total);
    return total > 0 ? 1 : 0;
}
