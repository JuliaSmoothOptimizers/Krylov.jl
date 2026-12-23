/* krylov.h: C interface to Krylov.jl 0.10.14.
 *
 * SPDX-License-Identifier: MPL-2.0
 * Copyright (c) 2015-present: Alexis Montoison, Dominique Orban, and other contributors
 *
 * Typical use:
 *
 *   KrylovWorkspace *ws;
 *   krylov_workspace_create(KRYLOV_CG, n, n, KRYLOV_FLOAT64, KRYLOV_CPU, NULL, &ws);
 *   krylov_solve(ws, matvec_A, NULL, NULL, NULL, b, NULL, userdata, NULL);
 *   krylov_get_x(ws, x, n);
 *   krylov_workspace_free(ws);
 *
 * All vectors are arrays of the element type selected with KrylovDataType:
 * float, double, float _Complex or double _Complex. When a function returns
 * a negative error code, krylov_last_error gives the reason.
 *
 * Documentation: https://jso.dev/Krylov.jl/dev/interfaces/overview/
 */

#ifndef KRYLOV_H
#define KRYLOV_H

#include <stdint.h>

#define KRYLOV_VERSION_MAJOR 0
#define KRYLOV_VERSION_MINOR 10
#define KRYLOV_VERSION_PATCH 14

#ifdef __cplusplus
extern "C" {
#endif

/* -----------------------------------------------------------------------
 * Enumerations
 * ----------------------------------------------------------------------- */

typedef enum {
  KRYLOV_FLOAT32   = 0,
  KRYLOV_FLOAT64   = 1,
  KRYLOV_COMPLEX32 = 2,
  KRYLOV_COMPLEX64 = 3,
} KrylovDataType;

typedef enum {
  KRYLOV_CPU = 0,
} KrylovDeviceType;

typedef enum {
  KRYLOV_CG         = 0,
  KRYLOV_CR         = 1,
  KRYLOV_SYMMLQ     = 2,
  KRYLOV_MINRES     = 3,
  KRYLOV_MINRES_QLP = 4,
  KRYLOV_DIOM       = 5,
  KRYLOV_DQGMRES    = 6,
  KRYLOV_FOM        = 7,
  KRYLOV_GMRES      = 8,
  KRYLOV_FGMRES     = 9,
  KRYLOV_BICGSTAB   = 10,
  KRYLOV_CGS        = 11,
  KRYLOV_BILQ       = 12,
  KRYLOV_QMR        = 13,
  KRYLOV_USYMLQ     = 14,
  KRYLOV_USYMQR     = 15,
  KRYLOV_TRICG      = 16,
  KRYLOV_TRIMR      = 17,
  KRYLOV_TRILQR     = 18,
  KRYLOV_BILQR      = 19,
  KRYLOV_LSLQ       = 20,
  KRYLOV_LSQR       = 21,
  KRYLOV_LSMR       = 22,
  KRYLOV_USYMLQR    = 23,
  KRYLOV_CGLS       = 24,
  KRYLOV_CRLS       = 25,
  KRYLOV_CGNE       = 26,
  KRYLOV_CRMR       = 27,
  KRYLOV_CRAIG      = 28,
  KRYLOV_CRAIGMR    = 29,
  KRYLOV_LNLQ       = 30,
  KRYLOV_GPMR       = 31,
  KRYLOV_CAR        = 32,
  KRYLOV_MINARES    = 33,
} KrylovSolverType;

typedef enum {
  KRYLOV_BLOCK_GMRES  = 0,
  KRYLOV_BLOCK_MINRES = 1,
} KrylovBlockSolverType;

typedef enum {
  /* no solve yet, or a status that is not listed below */
  KRYLOV_STATUS_UNKNOWN               = 0,
  /* the tolerances are satisfied */
  KRYLOV_STATUS_CONVERGED             = 1,
  /* only one of the two solutions satisfies the tolerances (BiLQR, TriLQR) */
  KRYLOV_STATUS_PARTIALLY_CONVERGED   = 2,
  /* itmax iterations reached */
  KRYLOV_STATUS_MAX_ITERATIONS        = 3,
  /* timemax seconds reached */
  KRYLOV_STATUS_TIME_LIMIT            = 4,
  /* stopped at the request of the user */
  KRYLOV_STATUS_USER_EXIT             = 5,
  /* the solution is on the trust-region boundary (radius > 0) */
  KRYLOV_STATUS_TRUST_REGION          = 6,
  /* nonpositive curvature detected (linesearch or radius) */
  KRYLOV_STATUS_NONPOSITIVE_CURVATURE = 7,
  /* breakdown of the method */
  KRYLOV_STATUS_BREAKDOWN             = 8,
  /* the condition number is too large */
  KRYLOV_STATUS_ILL_CONDITIONED       = 9,
  /* the system seems inconsistent */
  KRYLOV_STATUS_INCONSISTENT          = 10,
  /* numerical issues */
  KRYLOV_STATUS_NUMERICAL_ISSUES      = 11,
} KrylovStatus;

/* -----------------------------------------------------------------------
 * Option structs
 * ----------------------------------------------------------------------- */

/* Options given to krylov_workspace_create. 0 means the solver default. */
typedef struct {
  int memory;  /* 0: 20, 5 for block_gmres. Krylov basis size (GMRES family, GPMR) */
  int window;  /* 0: 5. Residual-norm estimate (MINRES, SYMMLQ, LSQR, LSMR, LSLQ) */
} KrylovWorkspaceOptions;

/* Options given to krylov_solve. NaN or 0 means the solver default. */
typedef struct {
  double atol;              /* NaN: sqrt(eps) of the precision. Absolute tolerance */
  double rtol;              /* NaN: sqrt(eps) of the precision. Relative tolerance */
  int itmax;                /* 0: solver default. Maximum number of iterations */
  int verbose;              /* 0: silent. Print every `verbose` iterations */
  double lambda;            /* 0.0: none. Regularization or shift */
  double tau;               /* NaN: 1.0. Diagonal scaling of TriCG and TriMR */
  double nu;                /* NaN: -1.0. Diagonal scaling of TriCG and TriMR */
  double timemax;           /* NaN: no limit. Time limit in seconds */
  double radius;            /* 0.0: none. Trust-region radius */
  int restart;              /* 0 or 1. Restart every `memory` iterations (GMRES family) */
  int reorthogonalization;  /* 0 or 1. Reorthogonalize the Krylov basis */
  int linesearch;           /* 0 or 1. Stop on nonpositive curvature */
  int history;              /* 0 or 1. Record the residual norms */
} KrylovOptions;

/* -----------------------------------------------------------------------
 * Workspaces
 * ----------------------------------------------------------------------- */

/* Opaque workspace handles, created by krylov_workspace_create and
 * krylov_block_workspace_create. */
typedef struct KrylovWorkspace KrylovWorkspace;
typedef struct KrylovBlockWorkspace KrylovBlockWorkspace;

/* -----------------------------------------------------------------------
 * Callbacks
 * ----------------------------------------------------------------------- */

/* y = A x, y = A^H x or y = M^-1 x. x and y are owned by the library and are
 * only valid during the call. `userdata` is the pointer given to krylov_solve.
 * Return 0 on success. Any other value stops the solve, which returns -3. */
typedef int (*KrylovMatvec)(const void *x, void *y, void *userdata);

/* Y = A X or Y = M^-1 X for blocks of p columns, stored column-major.
 * Same return value as KrylovMatvec. */
typedef int (*KrylovBlockMatvec)(const void *X, void *Y, int64_t p, void *userdata);

/* -----------------------------------------------------------------------
 * Functions
 * ----------------------------------------------------------------------- */

/* Write the version of Krylov.jl compiled into the library. */
void krylov_get_version(int *major, int *minor, int *patch);

/* Return workspace options set to the solver defaults. */
KrylovWorkspaceOptions krylov_default_workspace_options(void);

/* Return solve options set to the solver defaults. */
KrylovOptions krylov_default_options(void);

/*
 * Copy the message of the last error into `buf`, a buffer of `len` bytes. The
 * message is truncated if needed and always ends with a null character.
 * Returns the length of the message, or 0 if no error occurred. With `len` = 0,
 * nothing is written and only the length is returned. Each thread has its own
 * message.
 */
int64_t krylov_last_error(char *buf, int64_t len);

/*
 * Create a workspace for `solver`, for an m-by-n operator in precision `dtype`.
 * `device` must be KRYLOV_CPU. `wopts` can be NULL to use the defaults.
 * Returns 0, -1 on error, or -2 if `solver`, `dtype` or `device` is invalid.
 */
int krylov_workspace_create(KrylovSolverType solver, int64_t m, int64_t n,
                            KrylovDataType dtype, KrylovDeviceType device,
                            const KrylovWorkspaceOptions *wopts, KrylovWorkspace **ws);

/*
 * Solve the linear system with the solver of the workspace.
 *   matvec_A  : y = A x (required)
 *   matvec_At : y = A^H x, NULL for the solvers that do not use the adjoint
 *   matvec_M  : y = M^-1 x, centered preconditioner of the symmetric solvers and
 *               left preconditioner of the others, NULL for none
 *   matvec_N  : y = N^-1 x, right preconditioner, NULL for none
 *   b         : right-hand side, length m
 *   c         : second right-hand side, length n, NULL if not needed
 *   userdata  : passed unchanged to every callback
 *   opts      : solve options, NULL to use the defaults
 * Returns 0, -1 on error, or -3 if a callback returned a nonzero value.
 */
int krylov_solve(KrylovWorkspace *ws, KrylovMatvec matvec_A, KrylovMatvec matvec_At,
                 KrylovMatvec matvec_M, KrylovMatvec matvec_N, const void *b,
                 const void *c, void *userdata, const KrylovOptions *opts);

/*
 * Copy the solution into `x`, of length `nx`. It is m for TriCG, TriMR, USYMLQR
 * and GPMR, and n for the others.
 * Returns 0, or -1 on error.
 */
int krylov_get_x(KrylovWorkspace *ws, void *x, int64_t nx);

/*
 * Copy the second solution into `y`, for TriCG, TriMR, USYMLQR, GPMR, BiLQR,
 * TriLQR, CRAIG, CRAIGMR and LNLQ. Its length `ny` is n for TriCG, TriMR, USYMLQR
 * and GPMR, and m for the others.
 * Returns 0, -1 on error, or -2 if the solver has a single solution.
 */
int krylov_get_y(KrylovWorkspace *ws, void *y, int64_t ny);

/* Return 1 if the last solve converged, 0 if it did not, or -1 on error. */
int krylov_is_solved(KrylovWorkspace *ws);

/* Return the number of iterations of the last solve, or -1 on error. */
int krylov_niter(KrylovWorkspace *ws);

/* Return the duration of the last solve in seconds, or -1.0 on error. */
double krylov_elapsed_time(KrylovWorkspace *ws);

/*
 * Return the status of the last solve, a KrylovStatus value, or -1 if the handle
 * is unknown.
 */
int krylov_status(KrylovWorkspace *ws);

/*
 * Copy the status of the last solve as text into `buf`, for example "solution
 * good enough given atol and rtol". `buf` and `len` work as in krylov_last_error.
 * The text comes from Krylov.jl and may change between versions, so test the
 * value of krylov_status instead.
 * Returns the length of the text, or -1 if the handle is unknown.
 */
int64_t krylov_status_message(KrylovWorkspace *ws, char *buf, int64_t len);

/*
 * Copy the residual norms of the last solve into `buf`, an array of `len` float
 * (KRYLOV_FLOAT32, KRYLOV_COMPLEX32) or double (KRYLOV_FLOAT64, KRYLOV_COMPLEX64).
 * The norms are only recorded when the solve option `history` is 1.
 * Returns the number of norms, which can exceed `len`, or -1 if the handle is unknown.
 */
int64_t krylov_residual_norms(KrylovWorkspace *ws, void *buf, int64_t len);

/*
 * Set the initial guess of the next solve, of length `nx` (see krylov_get_x).
 * The solvers with two solutions use krylov_warm_start2 instead.
 * Returns 0, -1 on error, or -2 if the solver does not support warm starts
 * (LSLQ, LSQR, LSMR, CGLS, CRLS, CGNE, CRMR, CRAIG, CRAIGMR and LNLQ).
 */
int krylov_warm_start(KrylovWorkspace *ws, const void *x0, int64_t nx);

/*
 * Set both initial guesses of the next solve, for TriCG, TriMR, GPMR, BiLQR,
 * TriLQR and USYMLQR. `x0` has the length of the solution (nx) and `y0` the
 * length of the second solution (ny).
 * Returns 0, -1 on error, or -2 for the other solvers.
 */
int krylov_warm_start2(KrylovWorkspace *ws, const void *x0, const void *y0, int64_t nx,
                       int64_t ny);

/*
 * Free the workspace. The handle must not be used afterwards.
 * Returns 0, or 1 if the handle is unknown.
 */
int krylov_workspace_free(KrylovWorkspace *ws);

/* -----------------------------------------------------------------------
 * Block solvers (block_gmres and block_minres)
 * ----------------------------------------------------------------------- */

/*
 * Create a workspace for the block solver `solver`, for an m-by-n operator and
 * p right-hand sides. `wopts` can be NULL to use the defaults.
 * Returns 0, -1 on error, or -2 if `solver`, `dtype` or `device` is invalid.
 */
int krylov_block_workspace_create(KrylovBlockSolverType solver, int64_t m, int64_t n,
                                  int64_t p, KrylovDataType dtype,
                                  KrylovDeviceType device,
                                  const KrylovWorkspaceOptions *wopts,
                                  KrylovBlockWorkspace **ws);

/*
 * Solve A X = B, where B is an m-by-p block.
 *   matvec_A : Y = A X (required)
 *   matvec_M : Y = M^-1 X, left preconditioner of block_gmres and centered
 *              preconditioner of block_minres, NULL for none
 *   matvec_N : Y = N^-1 X, right preconditioner of block_gmres, NULL for none
 *   B        : right-hand sides, m-by-p, column-major
 *   userdata : passed unchanged to every callback
 *   opts     : solve options, NULL to use the defaults
 * Returns 0, -1 on error, or -3 if a callback returned a nonzero value.
 */
int krylov_block_solve(KrylovBlockWorkspace *ws, KrylovBlockMatvec matvec_A,
                       KrylovBlockMatvec matvec_M, KrylovBlockMatvec matvec_N,
                       const void *B, void *userdata, const KrylovOptions *opts);

/*
 * Copy the n-by-p solution block (column-major) into `X`.
 * Returns 0, or -1 on error.
 */
int krylov_block_get_X(KrylovBlockWorkspace *ws, void *X, int64_t n, int64_t p);

/* Return 1 if the last block solve converged, 0 if it did not, or -1 on error. */
int krylov_block_is_solved(KrylovBlockWorkspace *ws);

/* Return the number of iterations of the last block solve, or -1 on error. */
int krylov_block_niter(KrylovBlockWorkspace *ws);

/* Return the duration of the last block solve in seconds, or -1.0 on error. */
double krylov_block_elapsed_time(KrylovBlockWorkspace *ws);

/*
 * Return the status of the last block solve, a KrylovStatus value, or -1 if the handle
 * is unknown.
 */
int krylov_block_status(KrylovBlockWorkspace *ws);

/*
 * Copy the status of the last block solve as text into `buf`, as
 * krylov_status_message.
 * Returns the length of the text, or -1 if the handle is unknown.
 */
int64_t krylov_block_status_message(KrylovBlockWorkspace *ws, char *buf, int64_t len);

/*
 * Copy the residual norms of the last block solve into `buf`, as
 * krylov_residual_norms.
 * Returns the number of norms, or -1 if the handle is unknown.
 */
int64_t krylov_block_residual_norms(KrylovBlockWorkspace *ws, void *buf, int64_t len);

/*
 * Set the initial guess (n-by-p block) of the next block solve.
 * Returns 0, or -1 on error.
 */
int krylov_block_warm_start(KrylovBlockWorkspace *ws, const void *X0, int64_t n,
                            int64_t p);

/* Free the block workspace. Returns 0, or 1 if the handle is unknown. */
int krylov_block_workspace_free(KrylovBlockWorkspace *ws);

/* -----------------------------------------------------------------------
 * BLAS and LAPACK backend (libblastrampoline)
 * ----------------------------------------------------------------------- */

/*
 * Forward the BLAS and LAPACK calls of Krylov.jl to the library `path`, for
 * example "libmkl_rt.so", instead of the OpenBLAS of the bundle. The library
 * must provide the ILP64 interface (64-bit integers). `suffix_hint` is the suffix
 * of its ILP64 symbols when it cannot be detected, and an empty string (or NULL
 * in C) otherwise. In Fortran, end the strings with c_null_char. The number of
 * threads is kept. Call this function before the solves, from a single thread.
 * Returns 0, or -1 if the library cannot be loaded or has no ILP64 interface,
 * in which case the OpenBLAS of the bundle is used.
 */
int krylov_lbt_forward(const char *path, const char *suffix_hint);

/*
 * Go back to the OpenBLAS of the bundle, the library used by default. The number
 * of threads is kept. Returns 0, or -1 on error.
 */
int krylov_lbt_default(void);

/*
 * Copy the list of the BLAS and LAPACK libraries in use into `buf`, one per line,
 * for example "[ILP64] /path/to/libopenblas64_.so". `buf` and `len` work as in
 * krylov_last_error. Returns the length of the text, or -1 on error.
 */
int64_t krylov_lbt_config(char *buf, int64_t len);

/* Return the number of threads used by the BLAS and LAPACK library, or -1 on error. */
int krylov_lbt_get_num_threads(void);

/*
 * Set the number of threads used by the BLAS and LAPACK library, for example 1
 * in a program that already runs in parallel. Returns 0, or -1 on error.
 */
int krylov_lbt_set_num_threads(int nthreads);

#ifdef __cplusplus
}
#endif

#endif /* KRYLOV_H */
