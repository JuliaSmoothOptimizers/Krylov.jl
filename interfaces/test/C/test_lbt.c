/*
 * Tests the functions krylov_lbt_* that choose the BLAS and LAPACK library.
 * Optional environment variables select other libraries to try:
 *   KRYLOV_TEST_ILP64_BLAS  a BLAS with the ILP64 interface, which must be
 *                           accepted (KRYLOV_TEST_ILP64_SUFFIX: its suffix hint)
 *   KRYLOV_TEST_LP64_BLAS   a BLAS without it, which must be refused
 *   KRYLOV_TEST_OTHER_BLAS  a BLAS that may be accepted or refused, as long as
 *                           the solves work in both cases
 *                           (KRYLOV_TEST_OTHER_SUFFIX: its suffix hint)
 *
 * Build with the commands of docs/src/interfaces/building.md.
 * Exit code: 0 if all tests pass, 1 otherwise.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "krylov.h"

#define N 40
#define P 3

static int failures = 0;

#define CHECK(cond, msg)                                         \
    do {                                                         \
        if (cond) { printf("  ok    %s\n", msg); }               \
        else      { printf("  FAIL  %s\n", msg); failures++; }   \
    } while (0)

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

static int block_A(const void *Xv, void *Yv, int64_t p, void *userdata)
{
    for (int64_t j = 0; j < p; j++)
        matvec_A((const double *)Xv + j * N, (double *)Yv + j * N, userdata);
    return 0;
}

/* Solves with CG (BLAS 1) and block GMRES (BLAS 3 and LAPACK), and checks the
 * solutions. */
static int solves_work(void)
{
    double ones[N], b[N], x[N];
    for (int i = 0; i < N; i++) ones[i] = 1.0;
    matvec_A(ones, b, NULL);

    KrylovWorkspace *ws = NULL;
    int ok = krylov_workspace_create(KRYLOV_CG, N, N, KRYLOV_FLOAT64, KRYLOV_CPU,
                                     NULL, &ws) == 0;
    ok = ok && krylov_solve(ws, matvec_A, NULL, NULL, NULL, b, NULL, NULL, NULL) == 0;
    ok = ok && krylov_get_x(ws, x, N) == 0;
    for (int i = 0; ok && i < N; i++) ok = fabs(x[i] - 1.0) < 1e-6;
    if (ws) krylov_workspace_free(ws);

    double Xtrue[N * P], B[N * P], X[N * P];
    for (int j = 0; j < P; j++)
        for (int i = 0; i < N; i++)
            Xtrue[i + j * N] = pow((double)(i + 1) / N, j);
    block_A(Xtrue, B, P, NULL);

    KrylovBlockWorkspace *bws = NULL;
    ok = ok && krylov_block_workspace_create(KRYLOV_BLOCK_GMRES, N, N, P, KRYLOV_FLOAT64,
                                             KRYLOV_CPU, NULL, &bws) == 0;
    ok = ok && krylov_block_solve(bws, block_A, NULL, NULL, B, NULL, NULL) == 0;
    ok = ok && krylov_block_get_X(bws, X, N, P) == 0;
    for (int k = 0; ok && k < N * P; k++) ok = fabs(X[k] - Xtrue[k]) < 1e-6;
    if (bws) krylov_block_workspace_free(bws);
    return ok;
}

static void print_config(void)
{
    char config[1024];
    krylov_lbt_config(config, sizeof config);
    printf("  BLAS: %s\n", config);
}

static int config_contains(const char *text)
{
    char config[1024];
    int64_t len = krylov_lbt_config(config, sizeof config);
    return len > 0 && len < (int64_t)sizeof config && strstr(config, text) != NULL;
}

static int last_error_contains(const char *text)
{
    char msg[512];
    krylov_last_error(msg, sizeof msg);
    return strstr(msg, text) != NULL;
}

int main(void)
{
    printf("default library\n");
    print_config();
    CHECK(config_contains("[ILP64]"), "the bundled BLAS has the ILP64 interface");
    CHECK(solves_work(), "CG and block GMRES solve the systems");

    printf("threads\n");
    int nthreads = krylov_lbt_get_num_threads();
    CHECK(nthreads >= 1, "krylov_lbt_get_num_threads returns a positive number");
    CHECK(krylov_lbt_set_num_threads(1) == 0 && krylov_lbt_get_num_threads() == 1,
          "krylov_lbt_set_num_threads(1)");
    CHECK(krylov_lbt_set_num_threads(0) == -1 && last_error_contains("positive"),
          "krylov_lbt_set_num_threads(0) is refused");
    CHECK(krylov_lbt_set_num_threads(nthreads) == 0, "the number of threads is restored");

    printf("missing library\n");
    CHECK(krylov_lbt_forward("/nonexistent/libblas.so", NULL) == -1 &&
          last_error_contains("could not load"), "a missing library is refused");
    CHECK(config_contains("[ILP64]") && solves_work(), "the bundled BLAS is used again");

    const char *lp64 = getenv("KRYLOV_TEST_LP64_BLAS");
    if (lp64 && *lp64) {
        printf("LP64 library %s\n", lp64);
        CHECK(krylov_lbt_forward(lp64, NULL) == -1 && last_error_contains("ILP64"),
              "a library without the ILP64 interface is refused");
        CHECK(config_contains("[ILP64]") && solves_work(), "the bundled BLAS is used again");
    }

    const char *ilp64 = getenv("KRYLOV_TEST_ILP64_BLAS");
    if (ilp64 && *ilp64) {
        const char *suffix = getenv("KRYLOV_TEST_ILP64_SUFFIX");
        printf("ILP64 library %s\n", ilp64);
        int ret = krylov_lbt_forward(ilp64, suffix);
        print_config();
        if (ret != 0) {
            char msg[512];
            krylov_last_error(msg, sizeof msg);
            printf("  %s\n", msg);
        }
        CHECK(ret == 0, "krylov_lbt_forward accepts the library");
        CHECK(config_contains(ilp64), "the library is in use");
        CHECK(solves_work(), "CG and block GMRES solve the systems with this library");
    }

    const char *other = getenv("KRYLOV_TEST_OTHER_BLAS");
    if (other && *other) {
        const char *suffix = getenv("KRYLOV_TEST_OTHER_SUFFIX");
        printf("other library %s\n", other);
        int ret = krylov_lbt_forward(other, suffix);
        if (ret != 0) {
            char msg[512];
            krylov_last_error(msg, sizeof msg);
            printf("  refused: %s\n", msg);
        }
        print_config();
        CHECK(ret == 0 || ret == -1, "krylov_lbt_forward returns 0 or -1");
        CHECK(config_contains("[ILP64]"), "an ILP64 library is in use");
        CHECK(solves_work(), "CG and block GMRES solve the systems");
    }

    printf("back to the bundled library\n");
    CHECK(krylov_lbt_default() == 0, "krylov_lbt_default");
    CHECK(krylov_lbt_forward(NULL, NULL) == -1 && last_error_contains("krylov_lbt_default"),
          "krylov_lbt_forward without a path is refused");
    CHECK(krylov_lbt_forward("", NULL) == -1, "krylov_lbt_forward with an empty path is refused");
    print_config();
    CHECK(config_contains("[ILP64]") && solves_work(), "the bundled BLAS solves the systems");

    printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
