! krylov.f90: Fortran interface to Krylov.jl 0.10.14.
!
! SPDX-License-Identifier: MPL-2.0
! Copyright (c) 2015-present: Alexis Montoison, Dominique Orban, and other contributors
!
! Include this file after `implicit none`, in a program unit that uses iso_c_binding:
!
!   program my_program
!     use iso_c_binding
!     implicit none
!     include 'krylov.f90'
!     ...
!   end program my_program
!
! To use a module instead, put this include line in a module of your own:
!
!   module krylov
!     use iso_c_binding
!     implicit none
!     include 'krylov.f90'
!   end module krylov
!
! Arrays, option structs and user data are passed with c_loc, callbacks with c_funloc.
!
! Documentation: https://jso.dev/Krylov.jl/dev/interfaces/overview/

  integer(c_int), parameter :: KRYLOV_VERSION_MAJOR = 0
  integer(c_int), parameter :: KRYLOV_VERSION_MINOR = 10
  integer(c_int), parameter :: KRYLOV_VERSION_PATCH = 14

  ! -----------------------------------------------------------------------
  ! Enumerations
  ! -----------------------------------------------------------------------

  ! KrylovDataType
  integer(c_int), parameter :: KRYLOV_FLOAT32   = 0
  integer(c_int), parameter :: KRYLOV_FLOAT64   = 1
  integer(c_int), parameter :: KRYLOV_COMPLEX32 = 2
  integer(c_int), parameter :: KRYLOV_COMPLEX64 = 3

  ! KrylovDeviceType
  integer(c_int), parameter :: KRYLOV_CPU = 0

  ! KrylovSolverType
  integer(c_int), parameter :: KRYLOV_CG         = 0
  integer(c_int), parameter :: KRYLOV_CR         = 1
  integer(c_int), parameter :: KRYLOV_SYMMLQ     = 2
  integer(c_int), parameter :: KRYLOV_MINRES     = 3
  integer(c_int), parameter :: KRYLOV_MINRES_QLP = 4
  integer(c_int), parameter :: KRYLOV_DIOM       = 5
  integer(c_int), parameter :: KRYLOV_DQGMRES    = 6
  integer(c_int), parameter :: KRYLOV_FOM        = 7
  integer(c_int), parameter :: KRYLOV_GMRES      = 8
  integer(c_int), parameter :: KRYLOV_FGMRES     = 9
  integer(c_int), parameter :: KRYLOV_BICGSTAB   = 10
  integer(c_int), parameter :: KRYLOV_CGS        = 11
  integer(c_int), parameter :: KRYLOV_BILQ       = 12
  integer(c_int), parameter :: KRYLOV_QMR        = 13
  integer(c_int), parameter :: KRYLOV_USYMLQ     = 14
  integer(c_int), parameter :: KRYLOV_USYMQR     = 15
  integer(c_int), parameter :: KRYLOV_TRICG      = 16
  integer(c_int), parameter :: KRYLOV_TRIMR      = 17
  integer(c_int), parameter :: KRYLOV_TRILQR     = 18
  integer(c_int), parameter :: KRYLOV_BILQR      = 19
  integer(c_int), parameter :: KRYLOV_LSLQ       = 20
  integer(c_int), parameter :: KRYLOV_LSQR       = 21
  integer(c_int), parameter :: KRYLOV_LSMR       = 22
  integer(c_int), parameter :: KRYLOV_USYMLQR    = 23
  integer(c_int), parameter :: KRYLOV_CGLS       = 24
  integer(c_int), parameter :: KRYLOV_CRLS       = 25
  integer(c_int), parameter :: KRYLOV_CGNE       = 26
  integer(c_int), parameter :: KRYLOV_CRMR       = 27
  integer(c_int), parameter :: KRYLOV_CRAIG      = 28
  integer(c_int), parameter :: KRYLOV_CRAIGMR    = 29
  integer(c_int), parameter :: KRYLOV_LNLQ       = 30
  integer(c_int), parameter :: KRYLOV_GPMR       = 31
  integer(c_int), parameter :: KRYLOV_CAR        = 32
  integer(c_int), parameter :: KRYLOV_MINARES    = 33

  ! KrylovBlockSolverType
  integer(c_int), parameter :: KRYLOV_BLOCK_GMRES  = 0
  integer(c_int), parameter :: KRYLOV_BLOCK_MINRES = 1

  ! KrylovStatus
  ! no solve yet, or a status that is not listed below
  integer(c_int), parameter :: KRYLOV_STATUS_UNKNOWN               = 0
  ! the tolerances are satisfied
  integer(c_int), parameter :: KRYLOV_STATUS_CONVERGED             = 1
  ! only one of the two solutions satisfies the tolerances (BiLQR, TriLQR)
  integer(c_int), parameter :: KRYLOV_STATUS_PARTIALLY_CONVERGED   = 2
  ! itmax iterations reached
  integer(c_int), parameter :: KRYLOV_STATUS_MAX_ITERATIONS        = 3
  ! timemax seconds reached
  integer(c_int), parameter :: KRYLOV_STATUS_TIME_LIMIT            = 4
  ! stopped at the request of the user
  integer(c_int), parameter :: KRYLOV_STATUS_USER_EXIT             = 5
  ! the solution is on the trust-region boundary (radius > 0)
  integer(c_int), parameter :: KRYLOV_STATUS_TRUST_REGION          = 6
  ! nonpositive curvature detected (linesearch or radius)
  integer(c_int), parameter :: KRYLOV_STATUS_NONPOSITIVE_CURVATURE = 7
  ! breakdown of the method
  integer(c_int), parameter :: KRYLOV_STATUS_BREAKDOWN             = 8
  ! the condition number is too large
  integer(c_int), parameter :: KRYLOV_STATUS_ILL_CONDITIONED       = 9
  ! the system seems inconsistent
  integer(c_int), parameter :: KRYLOV_STATUS_INCONSISTENT          = 10
  ! numerical issues
  integer(c_int), parameter :: KRYLOV_STATUS_NUMERICAL_ISSUES      = 11

  ! -----------------------------------------------------------------------
  ! Option structs
  ! -----------------------------------------------------------------------

  ! Options given to krylov_workspace_create. 0 means the solver default.
  type, bind(c) :: KrylovWorkspaceOptions
    integer(c_int) :: memory  ! 0: 20, 5 for block_gmres. Krylov basis size (GMRES family, GPMR)
    integer(c_int) :: window  ! 0: 5. Residual-norm estimate (MINRES, SYMMLQ, LSQR, LSMR, LSLQ)
  end type KrylovWorkspaceOptions

  ! Options given to krylov_solve. NaN or 0 means the solver default.
  type, bind(c) :: KrylovOptions
    real(c_double) :: atol                 ! NaN: sqrt(eps) of the precision. Absolute tolerance
    real(c_double) :: rtol                 ! NaN: sqrt(eps) of the precision. Relative tolerance
    integer(c_int) :: itmax                ! 0: solver default. Maximum number of iterations
    integer(c_int) :: verbose              ! 0: silent. Print every `verbose` iterations
    real(c_double) :: lambda               ! 0.0: none. Regularization or shift
    real(c_double) :: tau                  ! NaN: 1.0. Diagonal scaling of TriCG and TriMR
    real(c_double) :: nu                   ! NaN: -1.0. Diagonal scaling of TriCG and TriMR
    real(c_double) :: timemax              ! NaN: no limit. Time limit in seconds
    real(c_double) :: radius               ! 0.0: none. Trust-region radius
    integer(c_int) :: restart              ! 0 or 1. Restart every `memory` iterations (GMRES family)
    integer(c_int) :: reorthogonalization  ! 0 or 1. Reorthogonalize the Krylov basis
    integer(c_int) :: linesearch           ! 0 or 1. Stop on nonpositive curvature
    integer(c_int) :: history              ! 0 or 1. Record the residual norms
  end type KrylovOptions

  ! -----------------------------------------------------------------------
  ! Callbacks
  ! -----------------------------------------------------------------------

  ! y = A x, y = A^H x or y = M^-1 x. Use c_f_pointer to access x and y.
  ! Return 0 on success. Any other value stops the solve, which returns -3.
  abstract interface
    function krylov_matvec(x, y, userdata) bind(c) result(ret)
      use iso_c_binding
      type(c_ptr), value :: x, y, userdata
      integer(c_int)     :: ret
    end function krylov_matvec
  end interface

  ! Y = A X or Y = M^-1 X for blocks of p columns. Same return value as krylov_matvec.
  abstract interface
    function krylov_block_matvec(x, y, p, userdata) bind(c) result(ret)
      use iso_c_binding
      type(c_ptr), value        :: x, y, userdata
      integer(c_int64_t), value :: p
      integer(c_int)            :: ret
    end function krylov_block_matvec
  end interface

  ! -----------------------------------------------------------------------
  ! Functions
  ! -----------------------------------------------------------------------

  interface

    ! Write the version of Krylov.jl compiled into the library.
    subroutine krylov_get_version(major, minor, patch) &
        bind(c, name='krylov_get_version')
      use iso_c_binding
      integer(c_int), intent(out) :: major
      integer(c_int), intent(out) :: minor
      integer(c_int), intent(out) :: patch
    end subroutine krylov_get_version

    ! Return workspace options set to the solver defaults.
    function krylov_default_workspace_options() &
        bind(c, name='krylov_default_workspace_options') result(ret)
      use iso_c_binding
      import :: KrylovWorkspaceOptions
      type(KrylovWorkspaceOptions) :: ret
    end function krylov_default_workspace_options

    ! Return solve options set to the solver defaults.
    function krylov_default_options() &
        bind(c, name='krylov_default_options') result(ret)
      use iso_c_binding
      import :: KrylovOptions
      type(KrylovOptions) :: ret
    end function krylov_default_options

    ! Copy the message of the last error into `buf`, a buffer of `len` bytes. The
    ! message is truncated if needed and always ends with a null character.
    ! Returns the length of the message, or 0 if no error occurred. With `len` = 0,
    ! nothing is written and only the length is returned. Each thread has its own
    ! message.
    function krylov_last_error(buf, len) &
        bind(c, name='krylov_last_error') result(ret)
      use iso_c_binding
      character(kind=c_char), dimension(*) :: buf
      integer(c_int64_t), value            :: len
      integer(c_int64_t)                   :: ret
    end function krylov_last_error

    ! Create a workspace for `solver`, for an m-by-n operator in precision `dtype`.
    ! `device` must be KRYLOV_CPU. `wopts` can be c_null_ptr to use the defaults.
    ! Returns 0, -1 on error, or -2 if `solver`, `dtype` or `device` is invalid.
    function krylov_workspace_create(solver, m, n, dtype, device, wopts, ws) &
        bind(c, name='krylov_workspace_create') result(ret)
      use iso_c_binding
      integer(c_int), value     :: solver
      integer(c_int64_t), value :: m
      integer(c_int64_t), value :: n
      integer(c_int), value     :: dtype
      integer(c_int), value     :: device
      type(c_ptr), value        :: wopts
      type(c_ptr), intent(out)  :: ws
      integer(c_int)            :: ret
    end function krylov_workspace_create

    ! Solve the linear system with the solver of the workspace.
    !   matvec_A  : y = A x (required)
    !   matvec_At : y = A^H x, c_null_funptr for the solvers that do not use the adjoint
    !   matvec_M  : y = M^-1 x, centered preconditioner of the symmetric solvers and
    !               left preconditioner of the others, c_null_funptr for none
    !   matvec_N  : y = N^-1 x, right preconditioner, c_null_funptr for none
    !   b         : right-hand side, length m
    !   c         : second right-hand side, length n, c_null_ptr if not needed
    !   userdata  : passed unchanged to every callback
    !   opts      : solve options, c_null_ptr to use the defaults
    ! Returns 0, -1 on error, or -3 if a callback returned a nonzero value.
    function krylov_solve(ws, matvec_A, matvec_At, matvec_M, matvec_N, b, c, userdata, &
                          opts) &
        bind(c, name='krylov_solve') result(ret)
      use iso_c_binding
      type(c_ptr), value    :: ws
      type(c_funptr), value :: matvec_A
      type(c_funptr), value :: matvec_At
      type(c_funptr), value :: matvec_M
      type(c_funptr), value :: matvec_N
      type(c_ptr), value    :: b
      type(c_ptr), value    :: c
      type(c_ptr), value    :: userdata
      type(c_ptr), value    :: opts
      integer(c_int)        :: ret
    end function krylov_solve

    ! Copy the solution into `x`, of length `nx`. It is m for TriCG, TriMR, USYMLQR
    ! and GPMR, and n for the others.
    ! Returns 0, or -1 on error.
    function krylov_get_x(ws, x, nx) &
        bind(c, name='krylov_get_x') result(ret)
      use iso_c_binding
      type(c_ptr), value        :: ws
      type(c_ptr), value        :: x
      integer(c_int64_t), value :: nx
      integer(c_int)            :: ret
    end function krylov_get_x

    ! Copy the second solution into `y`, for TriCG, TriMR, USYMLQR, GPMR, BiLQR,
    ! TriLQR, CRAIG, CRAIGMR and LNLQ. Its length `ny` is n for TriCG, TriMR, USYMLQR
    ! and GPMR, and m for the others.
    ! Returns 0, -1 on error, or -2 if the solver has a single solution.
    function krylov_get_y(ws, y, ny) &
        bind(c, name='krylov_get_y') result(ret)
      use iso_c_binding
      type(c_ptr), value        :: ws
      type(c_ptr), value        :: y
      integer(c_int64_t), value :: ny
      integer(c_int)            :: ret
    end function krylov_get_y

    ! Return 1 if the last solve converged, 0 if it did not, or -1 on error.
    function krylov_is_solved(ws) &
        bind(c, name='krylov_is_solved') result(ret)
      use iso_c_binding
      type(c_ptr), value :: ws
      integer(c_int)     :: ret
    end function krylov_is_solved

    ! Return the number of iterations of the last solve, or -1 on error.
    function krylov_niter(ws) &
        bind(c, name='krylov_niter') result(ret)
      use iso_c_binding
      type(c_ptr), value :: ws
      integer(c_int)     :: ret
    end function krylov_niter

    ! Return the duration of the last solve in seconds, or -1.0 on error.
    function krylov_elapsed_time(ws) &
        bind(c, name='krylov_elapsed_time') result(ret)
      use iso_c_binding
      type(c_ptr), value :: ws
      real(c_double)     :: ret
    end function krylov_elapsed_time

    ! Return the status of the last solve, a KrylovStatus value, or -1 if the handle
    ! is unknown.
    function krylov_status(ws) &
        bind(c, name='krylov_status') result(ret)
      use iso_c_binding
      type(c_ptr), value :: ws
      integer(c_int)     :: ret
    end function krylov_status

    ! Copy the status of the last solve as text into `buf`, for example "solution
    ! good enough given atol and rtol". `buf` and `len` work as in krylov_last_error.
    ! The text comes from Krylov.jl and may change between versions, so test the
    ! value of krylov_status instead.
    ! Returns the length of the text, or -1 if the handle is unknown.
    function krylov_status_message(ws, buf, len) &
        bind(c, name='krylov_status_message') result(ret)
      use iso_c_binding
      type(c_ptr), value                   :: ws
      character(kind=c_char), dimension(*) :: buf
      integer(c_int64_t), value            :: len
      integer(c_int64_t)                   :: ret
    end function krylov_status_message

    ! Copy the residual norms of the last solve into `buf`, an array of `len` float
    ! (KRYLOV_FLOAT32, KRYLOV_COMPLEX32) or double (KRYLOV_FLOAT64, KRYLOV_COMPLEX64).
    ! The norms are only recorded when the solve option `history` is 1.
    ! Returns the number of norms, which can exceed `len`, or -1 if the handle is unknown.
    function krylov_residual_norms(ws, buf, len) &
        bind(c, name='krylov_residual_norms') result(ret)
      use iso_c_binding
      type(c_ptr), value        :: ws
      type(c_ptr), value        :: buf
      integer(c_int64_t), value :: len
      integer(c_int64_t)        :: ret
    end function krylov_residual_norms

    ! Set the initial guess of the next solve, of length `nx` (see krylov_get_x).
    ! The solvers with two solutions use krylov_warm_start2 instead.
    ! Returns 0, -1 on error, or -2 if the solver does not support warm starts
    ! (LSLQ, LSQR, LSMR, CGLS, CRLS, CGNE, CRMR, CRAIG, CRAIGMR and LNLQ).
    function krylov_warm_start(ws, x0, nx) &
        bind(c, name='krylov_warm_start') result(ret)
      use iso_c_binding
      type(c_ptr), value        :: ws
      type(c_ptr), value        :: x0
      integer(c_int64_t), value :: nx
      integer(c_int)            :: ret
    end function krylov_warm_start

    ! Set both initial guesses of the next solve, for TriCG, TriMR, GPMR, BiLQR,
    ! TriLQR and USYMLQR. `x0` has the length of the solution (nx) and `y0` the
    ! length of the second solution (ny).
    ! Returns 0, -1 on error, or -2 for the other solvers.
    function krylov_warm_start2(ws, x0, y0, nx, ny) &
        bind(c, name='krylov_warm_start2') result(ret)
      use iso_c_binding
      type(c_ptr), value        :: ws
      type(c_ptr), value        :: x0
      type(c_ptr), value        :: y0
      integer(c_int64_t), value :: nx
      integer(c_int64_t), value :: ny
      integer(c_int)            :: ret
    end function krylov_warm_start2

    ! Free the workspace. The handle must not be used afterwards.
    ! Returns 0, or 1 if the handle is unknown.
    function krylov_workspace_free(ws) &
        bind(c, name='krylov_workspace_free') result(ret)
      use iso_c_binding
      type(c_ptr), value :: ws
      integer(c_int)     :: ret
    end function krylov_workspace_free

    ! Block solvers (block_gmres and block_minres)

    ! Create a workspace for the block solver `solver`, for an m-by-n operator and
    ! p right-hand sides. `wopts` can be c_null_ptr to use the defaults.
    ! Returns 0, -1 on error, or -2 if `solver`, `dtype` or `device` is invalid.
    function krylov_block_workspace_create(solver, m, n, p, dtype, device, wopts, ws) &
        bind(c, name='krylov_block_workspace_create') result(ret)
      use iso_c_binding
      integer(c_int), value     :: solver
      integer(c_int64_t), value :: m
      integer(c_int64_t), value :: n
      integer(c_int64_t), value :: p
      integer(c_int), value     :: dtype
      integer(c_int), value     :: device
      type(c_ptr), value        :: wopts
      type(c_ptr), intent(out)  :: ws
      integer(c_int)            :: ret
    end function krylov_block_workspace_create

    ! Solve A X = B, where B is an m-by-p block.
    !   matvec_A : Y = A X (required)
    !   matvec_M : Y = M^-1 X, left preconditioner of block_gmres and centered
    !              preconditioner of block_minres, c_null_funptr for none
    !   matvec_N : Y = N^-1 X, right preconditioner of block_gmres, c_null_funptr for none
    !   B        : right-hand sides, m-by-p, column-major
    !   userdata : passed unchanged to every callback
    !   opts     : solve options, c_null_ptr to use the defaults
    ! Returns 0, -1 on error, or -3 if a callback returned a nonzero value.
    function krylov_block_solve(ws, matvec_A, matvec_M, matvec_N, B, userdata, opts) &
        bind(c, name='krylov_block_solve') result(ret)
      use iso_c_binding
      type(c_ptr), value    :: ws
      type(c_funptr), value :: matvec_A
      type(c_funptr), value :: matvec_M
      type(c_funptr), value :: matvec_N
      type(c_ptr), value    :: B
      type(c_ptr), value    :: userdata
      type(c_ptr), value    :: opts
      integer(c_int)        :: ret
    end function krylov_block_solve

    ! Copy the n-by-p solution block (column-major) into `X`.
    ! Returns 0, or -1 on error.
    function krylov_block_get_X(ws, X, n, p) &
        bind(c, name='krylov_block_get_X') result(ret)
      use iso_c_binding
      type(c_ptr), value        :: ws
      type(c_ptr), value        :: X
      integer(c_int64_t), value :: n
      integer(c_int64_t), value :: p
      integer(c_int)            :: ret
    end function krylov_block_get_X

    ! Return 1 if the last block solve converged, 0 if it did not, or -1 on error.
    function krylov_block_is_solved(ws) &
        bind(c, name='krylov_block_is_solved') result(ret)
      use iso_c_binding
      type(c_ptr), value :: ws
      integer(c_int)     :: ret
    end function krylov_block_is_solved

    ! Return the number of iterations of the last block solve, or -1 on error.
    function krylov_block_niter(ws) &
        bind(c, name='krylov_block_niter') result(ret)
      use iso_c_binding
      type(c_ptr), value :: ws
      integer(c_int)     :: ret
    end function krylov_block_niter

    ! Return the duration of the last block solve in seconds, or -1.0 on error.
    function krylov_block_elapsed_time(ws) &
        bind(c, name='krylov_block_elapsed_time') result(ret)
      use iso_c_binding
      type(c_ptr), value :: ws
      real(c_double)     :: ret
    end function krylov_block_elapsed_time

    ! Return the status of the last block solve, a KrylovStatus value, or -1 if the handle
    ! is unknown.
    function krylov_block_status(ws) &
        bind(c, name='krylov_block_status') result(ret)
      use iso_c_binding
      type(c_ptr), value :: ws
      integer(c_int)     :: ret
    end function krylov_block_status

    ! Copy the status of the last block solve as text into `buf`, as
    ! krylov_status_message.
    ! Returns the length of the text, or -1 if the handle is unknown.
    function krylov_block_status_message(ws, buf, len) &
        bind(c, name='krylov_block_status_message') result(ret)
      use iso_c_binding
      type(c_ptr), value                   :: ws
      character(kind=c_char), dimension(*) :: buf
      integer(c_int64_t), value            :: len
      integer(c_int64_t)                   :: ret
    end function krylov_block_status_message

    ! Copy the residual norms of the last block solve into `buf`, as
    ! krylov_residual_norms.
    ! Returns the number of norms, or -1 if the handle is unknown.
    function krylov_block_residual_norms(ws, buf, len) &
        bind(c, name='krylov_block_residual_norms') result(ret)
      use iso_c_binding
      type(c_ptr), value        :: ws
      type(c_ptr), value        :: buf
      integer(c_int64_t), value :: len
      integer(c_int64_t)        :: ret
    end function krylov_block_residual_norms

    ! Set the initial guess (n-by-p block) of the next block solve.
    ! Returns 0, or -1 on error.
    function krylov_block_warm_start(ws, X0, n, p) &
        bind(c, name='krylov_block_warm_start') result(ret)
      use iso_c_binding
      type(c_ptr), value        :: ws
      type(c_ptr), value        :: X0
      integer(c_int64_t), value :: n
      integer(c_int64_t), value :: p
      integer(c_int)            :: ret
    end function krylov_block_warm_start

    ! Free the block workspace. Returns 0, or 1 if the handle is unknown.
    function krylov_block_workspace_free(ws) &
        bind(c, name='krylov_block_workspace_free') result(ret)
      use iso_c_binding
      type(c_ptr), value :: ws
      integer(c_int)     :: ret
    end function krylov_block_workspace_free

    ! BLAS and LAPACK backend (libblastrampoline)

    ! Forward the BLAS and LAPACK calls of Krylov.jl to the library `path`, for
    ! example "libmkl_rt.so", instead of the OpenBLAS of the bundle. The library
    ! must provide the ILP64 interface (64-bit integers). `suffix_hint` is the suffix
    ! of its ILP64 symbols when it cannot be detected, and an empty string (or NULL
    ! in C) otherwise. In Fortran, end the strings with c_null_char. The number of
    ! threads is kept. Call this function before the solves, from a single thread.
    ! Returns 0, or -1 if the library cannot be loaded or has no ILP64 interface,
    ! in which case the OpenBLAS of the bundle is used.
    function krylov_lbt_forward(path, suffix_hint) &
        bind(c, name='krylov_lbt_forward') result(ret)
      use iso_c_binding
      character(kind=c_char), dimension(*) :: path
      character(kind=c_char), dimension(*) :: suffix_hint
      integer(c_int)                       :: ret
    end function krylov_lbt_forward

    ! Go back to the OpenBLAS of the bundle, the library used by default. The number
    ! of threads is kept. Returns 0, or -1 on error.
    function krylov_lbt_default() &
        bind(c, name='krylov_lbt_default') result(ret)
      use iso_c_binding
      integer(c_int) :: ret
    end function krylov_lbt_default

    ! Copy the list of the BLAS and LAPACK libraries in use into `buf`, one per line,
    ! for example "[ILP64] /path/to/libopenblas64_.so". `buf` and `len` work as in
    ! krylov_last_error. Returns the length of the text, or -1 on error.
    function krylov_lbt_config(buf, len) &
        bind(c, name='krylov_lbt_config') result(ret)
      use iso_c_binding
      character(kind=c_char), dimension(*) :: buf
      integer(c_int64_t), value            :: len
      integer(c_int64_t)                   :: ret
    end function krylov_lbt_config

    ! Return the number of threads used by the BLAS and LAPACK library, or -1 on error.
    function krylov_lbt_get_num_threads() &
        bind(c, name='krylov_lbt_get_num_threads') result(ret)
      use iso_c_binding
      integer(c_int) :: ret
    end function krylov_lbt_get_num_threads

    ! Set the number of threads used by the BLAS and LAPACK library, for example 1
    ! in a program that already runs in parallel. Returns 0, or -1 on error.
    function krylov_lbt_set_num_threads(nthreads) &
        bind(c, name='krylov_lbt_set_num_threads') result(ret)
      use iso_c_binding
      integer(c_int), value :: nthreads
      integer(c_int)        :: ret
    end function krylov_lbt_set_num_threads

  end interface
