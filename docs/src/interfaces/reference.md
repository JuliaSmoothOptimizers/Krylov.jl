# [Reference](@id reference-interfaces)

This page documents the C and Fortran API of `libkrylov`. The [overview](@ref overview-interfaces) introduces the library with a first example, and the [C interface](@ref c-interface) and [Fortran interface](@ref fortran-interface) pages contain complete programs.

## [API overview](@id ref-api-overview)

```c
// Opaque handle of a workspace
typedef struct KrylovWorkspace KrylovWorkspace;

// Callback signature: computes y = A * x, y = Aᴴ * x or y = M⁻¹ * x, returns 0
typedef int (*KrylovMatvec)(const void *x, void *y, void *userdata);

// Library version (same values as the KRYLOV_VERSION_* macros)
void krylov_get_version(int *major, int *minor, int *patch);

// Message of the last error
int64_t krylov_last_error(char *buf, int64_t len);

// Workspace options (memory, window), see Options below
KrylovWorkspaceOptions krylov_default_workspace_options(void);

int krylov_workspace_create(KrylovSolverType solver,   // KRYLOV_CG, KRYLOV_GMRES, ...
                            int64_t m, int64_t n,
                            KrylovDataType dtype,      // KRYLOV_FLOAT64, ...
                            KrylovDeviceType device,   // KRYLOV_CPU
                            const KrylovWorkspaceOptions *wopts, // NULL = defaults
                            KrylovWorkspace **ws);

// Solve options (atol, rtol, itmax, ...), see Options below
KrylovOptions krylov_default_options(void);

int krylov_solve(KrylovWorkspace *ws,
                 KrylovMatvec matvec_A,   // required
                 KrylovMatvec matvec_At,  // NULL if not needed
                 KrylovMatvec matvec_M,   // left/centered preconditioner, NULL = none
                 KrylovMatvec matvec_N,   // right preconditioner,         NULL = none
                 const void *b,           // right-hand side
                 const void *c,           // second right-hand side, NULL if not needed
                 void *userdata,
                 const KrylovOptions *opts); // NULL = solver defaults

int     krylov_get_x(KrylovWorkspace *ws, void *x, int64_t nx);
int     krylov_get_y(KrylovWorkspace *ws, void *y, int64_t ny);
int     krylov_is_solved(KrylovWorkspace *ws);         // 1 = converged
int     krylov_niter(KrylovWorkspace *ws);
double  krylov_elapsed_time(KrylovWorkspace *ws);
int     krylov_status(KrylovWorkspace *ws);           // KrylovStatus value
int64_t krylov_status_message(KrylovWorkspace *ws, char *buf, int64_t len);
int64_t krylov_residual_norms(KrylovWorkspace *ws, void *buf, int64_t len);
int     krylov_warm_start(KrylovWorkspace *ws, const void *x0, int64_t nx);
int     krylov_warm_start2(KrylovWorkspace *ws, const void *x0, const void *y0,
                           int64_t nx, int64_t ny);
int     krylov_workspace_free(KrylovWorkspace *ws);
```

Sizes are `int64_t` (`integer(c_int64_t)` in Fortran), so the dimensions are not limited to 2³¹ - 1.

The block solvers have their own set of functions, described in [Block Krylov solvers](@ref ref-block). The functions `krylov_lbt_*` choose the BLAS and LAPACK library, see [BLAS and LAPACK](@ref ref-lbt).

## [Workspace lifetime](@id ref-lifetime)

`krylov_workspace_create` is the only function that allocates memory, and `krylov_workspace_free` the only one that releases it. In between, `krylov_solve` and the accessors can be called any number of times. For example, solve `A x = b₁` and then `A x = b₂` with the same workspace, which reuses its internal vectors. After `krylov_workspace_free`, the handle is invalid and must not be used. Free each workspace exactly once, otherwise its internal storage, which can be large, is never released.

## [The matvec callbacks](@id ref-callbacks)

A callback receives three raw pointers and returns an `int`:

```c
int matvec(const void *x, void *y, void *userdata);
```

- `x` is the input vector (read-only). `y` is the output vector you must fill. `userdata` is the opaque pointer you handed to `krylov_solve`, forwarded unchanged to every callback. Use it to carry whatever your product needs (the matrix, problem sizes, scratch buffers).
- Both vectors point to arrays of the element type you chose at creation (`double`, `float`, `double _Complex`, `float _Complex`). Cast them accordingly before use.
- The library owns `x` and `y`. Do not keep, free, or resize them. They are valid only for the duration of the call.
- The callback returns `0` on success. Any other value stops the solve, and `krylov_solve` returns `-3`. This is the way to report an error, for example a preconditioner that failed to factorize a matrix. The value returned by the callback appears in the message of `krylov_last_error`.

In Fortran, a callback is a `bind(c)` function that returns an `integer(c_int)`.

The four slots play different roles, and their vector lengths follow the operator shape (`m` rows, `n` columns):

| Slot        | Computes      | `x` length | `y` length | When to pass |
|-------------|---------------|:----------:|:----------:|--------------|
| `matvec_A`  | `y = A * x`   | `n`        | `m`        | always (required) |
| `matvec_At` | `y = Aᴴ * x`  | `m`        | `n`        | solvers that use the adjoint |
| `matvec_M`  | `y = M⁻¹ * x` | `m`        | `m`        | preconditioning (centered for symmetric solvers, left otherwise) |
| `matvec_N`  | `y = N⁻¹ * x` | `n`        | `n`        | right preconditioning (non-symmetric solvers) |

For square systems `m == n`, so all these lengths coincide. This is the common case (CG, GMRES). The distinction matters for least-squares and least-norm solvers, where `A` is rectangular.

!!! note "GPMR is special"
    For `KRYLOV_GPMR` the second callback slot is not the adjoint of `A`. It is a separate operator `B` of size `n × m`, and GPMR solves the system `[I A; B I] [x; y] = [b; c]`. Pass the product with `B` where `matvec_At` would normally go.

## [Data types and precision](@id ref-datatypes)

A workspace is created for one element type, selected with `KrylovDataType`:

| Enum               | C type            | Fortran type                | Julia type   |
|--------------------|-------------------|-----------------------------|--------------|
| `KRYLOV_FLOAT32`   | `float`           | `real(c_float)`             | `Float32`    |
| `KRYLOV_FLOAT64`   | `double`          | `real(c_double)`            | `Float64`    |
| `KRYLOV_COMPLEX32` | `float _Complex`  | `complex(c_float_complex)`  | `ComplexF32` |
| `KRYLOV_COMPLEX64` | `double _Complex` | `complex(c_double_complex)` | `ComplexF64` |

All the arrays exchanged with the library must have this element type. This applies to `b`, `c`, `x0`, `y0`, the vectors of the callbacks, and the destinations of `krylov_get_x` and `krylov_get_y`. The residual norms are the only exception, as they are real numbers (see [Residual norms](@ref ref-status)). Complex numbers are stored as interleaved real and imaginary parts, as in C99, Fortran and Julia, so no conversion is needed. The only device available is `KRYLOV_CPU`.

## [Choosing a solver](@id ref-choosing)

`KrylovSolverType` lists the available solvers (`KRYLOV_CG`, `KRYLOV_GMRES`, and so on). The arguments of `krylov_solve` depend on three properties of the solver.

### Adjoint

The solvers in the right column need `matvec_At`. Pass `NULL` for the others.

| Pass `NULL` for `matvec_At` | Provide `matvec_At` |
|-----------------------------|---------------------|
| CG, CR, CAR, MINRES, MINRES-QLP, MINARES, SYMMLQ, GMRES, FGMRES, FOM, DIOM, DQGMRES, BiCGSTAB, CGS | BiLQ, QMR, BiLQR, TriLQR, USYMLQ, USYMQR, USYMLQR, TriCG, TriMR, LSLQ, LSQR, LSMR, CGLS, CRLS, CGNE, CRMR, CRAIG, CRAIGMR, LNLQ, GPMR\* |

\* GPMR uses that slot for `B`, not `Aᴴ` (see [the matvec callbacks](@ref ref-callbacks)).

### Second right-hand side

TriCG, TriMR, BiLQR, TriLQR, USYMLQ, USYMQR, USYMLQR and GPMR require a second right-hand side `c`, and return `-1` without it. Pass `NULL` for `c` with the other solvers.

### Solutions

`krylov_get_x` copies the solution `x`. `krylov_get_y` copies the second solution `y` of the solvers that compute two, and returns `-2` for the others. Their lengths depend on the solver:

| Solvers | Length of `x` | Length of `y` |
|---------|:-------------:|:-------------:|
| TriCG, TriMR, USYMLQR, GPMR | `m` | `n` |
| CRAIG, CRAIGMR, LNLQ | `n` | `m` |
| BiLQR, TriLQR (square systems) | `n` | `n` |
| all the others | `n` | none |

The length given to `krylov_get_x`, `krylov_get_y` and `krylov_warm_start` must be the length of the corresponding solution, otherwise the function returns `-1`.

## [Options](@id ref-options)

There are two option structs, used at different times:

| Struct | Passed to | Fields |
|--------|-----------|--------|
| `KrylovWorkspaceOptions` | `krylov_workspace_create` | `memory`, `window` |
| `KrylovOptions` | `krylov_solve` | `atol`, `rtol`, `itmax`, `verbose`, `lambda`, `tau`, `nu`, `timemax`, `radius`, `restart`, `reorthogonalization`, `linesearch`, `history` |

Initialize each struct with its `krylov_default_*` function, then change only the fields you need. In the default values, `0` for an integer and `NaN` for a floating-point number mean that the solver uses its own default. A solver ignores the fields that do not apply to it. Setting `lambda` for CG, for example, has no effect.

### Workspace options

The fields of `KrylovWorkspaceOptions` determine the size of the internal storage, so they are given when the workspace is created:

- `memory`, default `20`, and `5` for `block_gmres`. Its meaning depends on the solver:
  - DIOM and DQGMRES are limited-memory methods. `memory` is the number of previous basis vectors against which a new vector is orthogonalized, so it changes the iterates.
  - GMRES, FGMRES, FOM, GPMR and `block_gmres` keep the whole basis. `memory` only sets the initial size of the storage, which grows when needed. It affects performance, not the iterates. For restarted GMRES(k), use the solve option `restart`.
- `window`, the number of past residuals used by the residual-norm estimate of MINRES, SYMMLQ, LSQR, LSMR and LSLQ, default `5`.

### Solve options

The fields of `KrylovOptions` are given to `krylov_solve`:

- `atol`, `rtol`, the absolute and relative stopping tolerances. `NaN` falls back to `√eps(T)` for the chosen precision.
- `itmax`, the iteration cap. `0` falls back to the solver default (a small multiple of the problem size).
- `timemax`, a time limit in seconds, used by every solver. The solve stops once it is exceeded. `NaN` means no limit.
- `verbose`. `0` is silent, a positive value prints convergence information every `verbose` iterations.
- `lambda`, a shift or a regularization parameter, `0.0` for none. For the least-squares and least-norm solvers (LSLQ, LSQR, LSMR, CGLS, CRLS, CGNE, CRMR, CRAIG, CRAIGMR, LNLQ) it is the regularization parameter. For the symmetric solvers (MINRES, MINRES-QLP, SYMMLQ, MINARES) it shifts the system to `(A + lambda·I) x = b`.
- `radius`, a trust-region constraint `‖x‖ ≤ radius` for CG, CR, CGLS, CRLS, LSQR and LSMR. `0.0` (default) means unconstrained. With `radius > 0`, the step stops on the trust-region boundary, as needed in trust-region methods for optimization.
- `linesearch`, set to `1` to detect nonpositive curvature and stop on it (CG, CR, MINRES, MINRES-QLP). It cannot be combined with `radius > 0`.
- `restart`, set to `1` to restart GMRES, FGMRES, FOM and `block_gmres` every `memory` iterations. This is the restarted method GMRES(k), with `k` the `memory` field of `KrylovWorkspaceOptions`.
- `reorthogonalization`, set to `1` to reorthogonalize the Krylov basis (GMRES, FGMRES, FOM, DIOM, DQGMRES, GPMR, `block_gmres`). Each iteration costs more, but the basis stays closer to orthogonal in floating-point arithmetic.
- `tau`, `nu`, the diagonal scalings of the saddle-point system solved by TriCG and TriMR. `NaN` falls back to `1.0` and `-1.0` respectively.
- `history`, set to `1` to record the residual norms of each iteration, which `krylov_residual_norms` then returns.

```c
// DQGMRES truncated to the 10 most recent Krylov basis vectors
KrylovWorkspaceOptions wopts = krylov_default_workspace_options();
wopts.memory = 10;
krylov_workspace_create(KRYLOV_DQGMRES, n, n, KRYLOV_FLOAT64, KRYLOV_CPU, &wopts, &ws);
```

## [Return codes](@id ref-return-codes)

Most functions return an `int`:

| Function | Success | Other values |
|----------|:-------:|--------------|
| `krylov_workspace_create` | `0` | `-1` error, `-2` invalid `solver`, `dtype` or `device` |
| `krylov_solve` | `0` | `-1` error during the solve, `-3` a callback returned a nonzero value |
| `krylov_get_x` | `0` | `-1` error (unknown handle or wrong size) |
| `krylov_get_y` | `0` | `-1` error, `-2` solver has a single solution |
| `krylov_warm_start` | `0` | `-1` error, `-2` solver does not support warm start |
| `krylov_warm_start2` | `0` | `-1` error, `-2` solver does not take two initial guesses |
| `krylov_workspace_free` | `0` | `1` unknown handle |
| `krylov_is_solved` | `1` converged | `0` not converged, `-1` unknown handle |
| `krylov_niter` | iteration count | `-1` unknown handle |
| `krylov_elapsed_time` | seconds (`double`) | `-1.0` unknown handle |
| `krylov_status` | `KrylovStatus` value | `-1` unknown handle |
| `krylov_status_message` | length of the text (`int64_t`) | `-1` unknown handle |
| `krylov_residual_norms` | number of norms (`int64_t`) | `-1` unknown handle |
| `krylov_last_error` | length of the message (`int64_t`) | |
| `krylov_lbt_forward` | `0` | `-1` empty path, or the library cannot be loaded or has no ILP64 interface |
| `krylov_lbt_default` | `0` | `-1` error |
| `krylov_lbt_config` | length of the text (`int64_t`) | `-1` error |
| `krylov_lbt_get_num_threads` | number of threads | `-1` error |
| `krylov_lbt_set_num_threads` | `0` | `-1` error |

The block functions (`krylov_block_*`) follow the same conventions.

Check the return codes of `krylov_workspace_create` and `krylov_solve` before reading the results. A nonzero return code from `krylov_solve` means that the solve failed. If it returned `0`, `krylov_is_solved` tells whether the solver converged. A value of `0` means that it stopped before reaching the tolerances, for example after `itmax` iterations.

## [Status of a solve](@id ref-status)

`krylov_status` tells how the last solve ended, with a value of the enumeration `KrylovStatus`:

| Value | Meaning |
|-------|---------|
| `KRYLOV_STATUS_UNKNOWN` | no solve yet |
| `KRYLOV_STATUS_CONVERGED` | the tolerances are satisfied |
| `KRYLOV_STATUS_PARTIALLY_CONVERGED` | only one of the two solutions satisfies the tolerances (BiLQR, TriLQR) |
| `KRYLOV_STATUS_MAX_ITERATIONS` | `itmax` iterations reached |
| `KRYLOV_STATUS_TIME_LIMIT` | `timemax` seconds reached |
| `KRYLOV_STATUS_USER_EXIT` | stopped at the request of the user |
| `KRYLOV_STATUS_TRUST_REGION` | the solution is on the trust-region boundary (`radius > 0`) |
| `KRYLOV_STATUS_NONPOSITIVE_CURVATURE` | nonpositive curvature detected (`linesearch` or `radius`) |
| `KRYLOV_STATUS_BREAKDOWN` | breakdown of the method |
| `KRYLOV_STATUS_ILL_CONDITIONED` | the condition number is too large |
| `KRYLOV_STATUS_INCONSISTENT` | the system seems inconsistent |
| `KRYLOV_STATUS_NUMERICAL_ISSUES` | numerical issues |

`krylov_is_solved` returns `1` for `KRYLOV_STATUS_CONVERGED`, and also for some other outcomes that Krylov.jl considers as solved, for example a step on the trust-region boundary or nonpositive curvature with `linesearch`.

`krylov_status_message` copies the status as text, for example `"solution good enough given atol and rtol"`. It works like `krylov_last_error`, described below. The text comes from Krylov.jl and is more precise than the code, but it may change between versions, so a program should test `krylov_status` and only print the text.

### Residual norms

With the solve option `history = 1`, the solver records a residual norm at each iteration, and `krylov_residual_norms(ws, buf, len)` copies them into `buf`. The norms are real numbers, so `buf` is an array of `float` for `KRYLOV_FLOAT32` and `KRYLOV_COMPLEX32`, and of `double` for the two other types. The function returns the number of norms, which can be larger than `len`, and `0` without `history`. Call it with `len = 0` to get the size of the array to allocate:

```c
KrylovOptions opts = krylov_default_options();
opts.history = 1;
krylov_solve(ws, matvec_A, NULL, NULL, NULL, b, NULL, &data, &opts);
int64_t k = krylov_residual_norms(ws, NULL, 0);
double *res = malloc(k * sizeof(double));
krylov_residual_norms(ws, res, k);  // res[0] = ‖b‖, res[k-1] = last residual norm
```

The quantity recorded is the one that Krylov.jl stores in `stats.residuals`, so it depends on the solver. It is `‖b - A x‖` for most solvers, an estimate of it for some, and the norm of the residual of the primal system for BiLQR and TriLQR. The documentation of each solver in Krylov.jl gives the details. Recording the history costs a little memory and time, so `history` is off by default.

## [Error handling and safety](@id ref-errors)

Errors are reported through the return codes. An exception raised in Julia during a call is caught and turned into a negative return code, so it never crosses the C boundary. The message of the last error is then available through `krylov_last_error`:

```c
if (krylov_solve(ws, matvec_A, NULL, NULL, NULL, b, NULL, &data, NULL) != 0) {
  char msg[256];
  krylov_last_error(msg, sizeof msg);
  fprintf(stderr, "%s\n", msg);  // for example "krylov_solve: a callback returned 2"
}
```

The message is copied into the buffer, truncated if needed, and always ends with a null character. The function returns the length of the full message, so a call with `len = 0` gives the size of the buffer to allocate. The message starts with the name of the function that failed and is kept until the next error. Each thread has its own message, so a thread never reads the error of another one.

The library checks the handles, the required pointers (`matvec_A`, `b`, the destinations of the accessors, ...), and the lengths given to `krylov_get_x`, `krylov_get_y`, `krylov_warm_start`, `krylov_warm_start2`, `krylov_block_get_X` and `krylov_block_warm_start`. It cannot detect the following errors, which are the responsibility of the caller:

- Buffers that are shorter than announced. The library assumes that `b`, `c`, the buffers of the callbacks and the buffers given to the accessors have the dimensions of the workspace. A shorter buffer leads to an out-of-bounds access, with undefined behavior.
- A crash inside a callback. The callbacks are native code of the caller, so a segmentation fault there stops the whole process, and Julia cannot catch it.

### Thread safety

The library can be called from several threads. The tables that record the workspaces are protected by a lock, so workspaces can be created, used and freed from different threads at the same time. A given workspace must only be used by one thread at a time, and the callbacks must be thread-safe if the solves run in parallel.

The first call to the library starts the Julia runtime, and this start is not thread-safe. Make a first call from a single thread, for example `krylov_get_version`, before other threads call the library.

### One Julia runtime per process

`libkrylov` contains the Julia runtime, and a process can only hold one Julia runtime. A program must therefore not load `libkrylov` together with another library compiled with `juliac`, or inside a Julia session. For example, a C or Fortran solver that links to `libkrylov` cannot be called from Julia through `ccall`: loading it would start a second runtime, and the process would most likely crash. From Julia, use Krylov.jl directly.

## [Warm start](@id ref-warm-start)

To start a solve from an initial guess `x0`, call `krylov_warm_start(ws, x0, nx)` before `krylov_solve`. The guess is copied into the workspace and used by the next solve only. The least-squares and least-norm solvers (LSLQ, LSQR, LSMR, CGLS, CRLS, CGNE, CRMR, CRAIG, CRAIGMR, LNLQ) do not support warm starts, and return `-2`.

TriCG, TriMR, GPMR, BiLQR, TriLQR and USYMLQR need an initial guess for both solutions, given with `krylov_warm_start2(ws, x0, y0, nx, ny)`. Here `x0` has the length of `x` and `y0` the length of `y` (see [Solutions](@ref ref-choosing)). `krylov_warm_start` returns `-1` for these solvers, and `krylov_warm_start2` returns `-2` for all the others. See [Warm-start](@ref warm-start) for the underlying mechanism.

## [Preconditioning](@id ref-preconditioning)

Preconditioners are passed in the `matvec_M` and `matvec_N` arguments, or `NULL` for none. A preconditioner callback applies the inverse. It computes `y = M⁻¹ x`, that is, it solves `M y = x`, and not `M x`. As for the operator, any method can be used, such as an incomplete factorization, a sparse approximate inverse or a multigrid cycle. The meaning of the two arguments depends on the solver:

- The symmetric solvers (CG, CR, CAR, MINRES, MINRES-QLP, SYMMLQ, MINARES) take one centered preconditioner in `matvec_M`. `M` must be symmetric positive definite, so that the preconditioned system remains symmetric. `matvec_N` is ignored. The vectors have length `n` (the system is square, `m = n`).
- The non-symmetric solvers (GMRES, FGMRES, FOM, DIOM, DQGMRES, BiCGSTAB, CGS, BiLQ, QMR, and `block_gmres`) take a left preconditioner in `matvec_M` and a right preconditioner in `matvec_N`, both on vectors of length `n`. Giving both results in split preconditioning.

### Least-squares and least-norm solvers

These solvers follow the convention of Krylov.jl, with two preconditioners `M = E⁻¹` (acting on the `m`-dimensional data space) and `N = F⁻¹` (the `n`-dimensional solution space):

| Solvers | `matvec_M` | `matvec_N` |
|---------|-----------|-----------|
| LSQR, LSMR, LSLQ, CRAIG, CRAIGMR, LNLQ | `E⁻¹`, length `m` | `F⁻¹`, length `n` |
| CGLS, CRLS | `E⁻¹`, length `m` | not used |
| CGNE, CRMR | not used | preconditioner of length `m` |

For LSQR, LSMR, LSLQ, CRAIG, CRAIGMR and LNLQ, `M` weights the residual norm and `N` the solution norm. CGLS and CRLS only take `M`, which weights the residual norm. CGNE and CRMR take a single preconditioner on the `m`-space, through `matvec_N`.

!!! note "Solvers with two right-hand sides"
    Preconditioning is not exposed yet for GPMR, which has its own `C`, `D`, `E` and `F` operators, and for the other solvers with two right-hand sides (TriCG, TriMR, BiLQR, TriLQR, USYMLQ, USYMQR, USYMLQR). `matvec_M` and `matvec_N` are ignored for these solvers.

See [Preconditioners](@ref preconditioners) for guidance on choosing one.

## [Block Krylov solvers](@id ref-block)

`block_gmres` and `block_minres` solve a system with several right-hand sides at once, `A X = B`, where `B` and `X` are blocks of size `m×p` and `n×p`. They have their own functions, which follow the same pattern as the others:

```c
typedef enum { KRYLOV_BLOCK_GMRES = 0, KRYLOV_BLOCK_MINRES = 1 } KrylovBlockSolverType;

// Opaque handle of a block workspace
typedef struct KrylovBlockWorkspace KrylovBlockWorkspace;

// Block matvec: computes Y = A * X or Y = M⁻¹ * X for a block of p columns, returns 0.
//   X : input  block (n*p, column-major)
//   Y : output block (m*p, column-major)
//   p : number of columns
typedef int (*KrylovBlockMatvec)(const void *X, void *Y, int64_t p, void *userdata);

int     krylov_block_workspace_create(KrylovBlockSolverType solver,
                                      int64_t m, int64_t n, int64_t p,
                                      KrylovDataType dtype, KrylovDeviceType device,
                                      const KrylovWorkspaceOptions *wopts,
                                      KrylovBlockWorkspace **ws);
int     krylov_block_solve(KrylovBlockWorkspace *ws, KrylovBlockMatvec matvec_A,
                           KrylovBlockMatvec matvec_M,  // left or centered, NULL = none
                           KrylovBlockMatvec matvec_N,  // right (block_gmres), NULL = none
                           const void *B, void *userdata, const KrylovOptions *opts);
int     krylov_block_get_X(KrylovBlockWorkspace *ws, void *X, int64_t n, int64_t p);
int     krylov_block_is_solved(KrylovBlockWorkspace *ws);
int     krylov_block_niter(KrylovBlockWorkspace *ws);
double  krylov_block_elapsed_time(KrylovBlockWorkspace *ws);
int     krylov_block_status(KrylovBlockWorkspace *ws);  // KrylovStatus value
int64_t krylov_block_status_message(KrylovBlockWorkspace *ws, char *buf, int64_t len);
int64_t krylov_block_residual_norms(KrylovBlockWorkspace *ws, void *buf, int64_t len);
int     krylov_block_warm_start(KrylovBlockWorkspace *ws, const void *X0,
                                int64_t n, int64_t p);
int     krylov_block_workspace_free(KrylovBlockWorkspace *ws);
```

The differences with the other solvers are:

- The handles have the type `KrylovBlockWorkspace *`, distinct from `KrylovWorkspace *`, so the compiler rejects a block handle given to `krylov_solve`.
- Blocks are stored by columns, like a Fortran or LAPACK matrix. Entry `(i, j)` of an `n×p` block is at offset `i + j*n`. This applies to `B`, `X`, `X0`, and to the blocks `X` and `Y` of the callbacks.
- The callback receives the number of columns `p` and applies `A` to all of them in one call.
- `B` must have full column rank. The block methods orthonormalize the right-hand sides, so linearly dependent columns, such as a repeated right-hand side, cause a breakdown.
- The workspace option `memory` only applies to `block_gmres`, with the default `5`. The solve options `atol`, `rtol`, `itmax`, `timemax`, `verbose` and `history` work as for the other solvers, and `restart` and `reorthogonalization` apply to `block_gmres`.
- Both block solvers accept a preconditioner `matvec_M`, which is a left preconditioner for `block_gmres` and a centered one for `block_minres`. Only `block_gmres` uses a right preconditioner `matvec_N`, and `block_minres` ignores it.

The [C interface](@ref c-interface) and [Fortran interface](@ref fortran-interface) pages contain complete programs with block solvers.
See [Block Krylov methods](@ref block-krylov-methods) for the underlying algorithms.

## [BLAS and LAPACK](@id ref-lbt)

Krylov.jl uses BLAS for the operations on vectors (dot products, norms, `axpy`), and BLAS and LAPACK for the dense computations of the block solvers. These calls go through [libblastrampoline](https://github.com/JuliaLinearAlgebra/libblastrampoline), which forwards them to a BLAS and LAPACK library, the OpenBLAS of the bundle by default. Five functions control it:

```c
int     krylov_lbt_forward(const char *path, const char *suffix_hint);
int     krylov_lbt_default(void);
int64_t krylov_lbt_config(char *buf, int64_t len);
int     krylov_lbt_get_num_threads(void);
int     krylov_lbt_set_num_threads(int nthreads);
```

`krylov_lbt_forward` sends the calls to another library, for example the one that the rest of the program already uses. This avoids two BLAS libraries in the same process, each with its own threads:

```c
if (krylov_lbt_forward("libmkl_rt.so", NULL) != 0) {
  char msg[256];
  krylov_last_error(msg, sizeof msg);
  fprintf(stderr, "%s\n", msg);  // the OpenBLAS of the bundle is still used
}
```

- Julia calls the ILP64 interface of BLAS and LAPACK, with 64-bit integers. The library must provide it, as MKL or an `openblas64` build do. Most system BLAS libraries, such as the OpenBLAS of Linux distributions, only provide the LP64 interface with 32-bit integers. `krylov_lbt_forward` refuses such a library, returns `-1` and keeps the OpenBLAS of the bundle. When a library cannot be loaded, libblastrampoline also prints the reason on the standard error.
- `suffix_hint` gives the suffix of the ILP64 symbols when libblastrampoline cannot detect it. Pass `NULL` in general.
- Accelerate, the BLAS and LAPACK library of macOS, is not supported yet. libblastrampoline does not detect its ILP64 interface from `libkrylov`, so `krylov_lbt_forward` refuses it and keeps OpenBLAS.
- `krylov_lbt_default` goes back to the OpenBLAS of the bundle.
- Call `krylov_lbt_forward` and `krylov_lbt_default` before the solves, from a single thread. The number of threads stays the same when the library changes.

`krylov_lbt_config` copies the libraries in use, one per line, such as `[ILP64] /path/to/libopenblas64_.so`, with the same buffer convention as `krylov_last_error`.

`krylov_lbt_set_num_threads` sets the number of threads of the BLAS library. By default, OpenBLAS uses about half of the cores. In a program that already runs in parallel, for example with OpenMP or MPI, set it to `1` to avoid oversubscribing the cores. The environment variable `OPENBLAS_NUM_THREADS` has the same effect when it is set before the first call to the library.

In Fortran, the strings end with `c_null_char`, and an empty string replaces `NULL`:

```fortran
ret = krylov_lbt_forward("libmkl_rt.so" // c_null_char, "" // c_null_char)
ret = krylov_lbt_set_num_threads(1)
```
