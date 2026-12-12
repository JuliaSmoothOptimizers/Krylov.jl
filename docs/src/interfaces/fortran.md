# [Fortran interface](@id fortran-interface)

A Fortran program uses `iso_c_binding`, includes `krylov.f90` after `implicit none`, and links against `libkrylov`. [Building libkrylov](@ref building-libkrylov) gives the compilation commands.
This page contains complete Fortran programs, and the [reference](@ref reference-interfaces) describes the API that they use.

## Example

The program [`examples/Fortran/basic_cg.f90`](https://github.com/JuliaSmoothOptimizers/Krylov.jl/blob/main/interfaces/examples/Fortran/basic_cg.f90) is the Fortran version of the [Quickstart](@ref quickstart-interfaces). It solves a 5×5 symmetric positive definite tridiagonal system with CG.

```fortran
program basic_cg
  use iso_c_binding
  implicit none
  include 'krylov.f90'

  integer(c_int64_t), parameter :: n = 5
  real(c_double), target      :: diag(n), off(n-1), b(n), x(n)
  type(KrylovOptions), target :: opts
  type(c_ptr)                 :: ws
  integer(c_int)              :: ret

  diag = 2.0_c_double ; off = -1.0_c_double
  b = 0.0_c_double ; b(1) = 1.0_c_double ; b(n) = 1.0_c_double

  ret = krylov_workspace_create(KRYLOV_CG, n, n, KRYLOV_FLOAT64, KRYLOV_CPU, &
                                c_null_ptr, ws)

  opts = krylov_default_options()
  opts%atol = 1d-10 ; opts%rtol = 1d-10
  ret = krylov_solve(ws, c_funloc(matvec_A), c_null_funptr, c_null_funptr, &
                     c_null_funptr, c_loc(b), c_null_ptr, c_loc(diag), c_loc(opts))
  ret = krylov_get_x(ws, c_loc(x), n)

  write(*,*) "Solved:", krylov_is_solved(ws) == 1, "  niter:", krylov_niter(ws)
  write(*,'(5F6.2)') x

  ret = krylov_workspace_free(ws)

contains
  function matvec_A(x_ptr, y_ptr, userdata) bind(c) result(ret)
    type(c_ptr), value :: x_ptr, y_ptr, userdata
    integer(c_int) :: ret
    real(c_double), pointer :: xv(:), yv(:), dg(:)
    integer :: i
    call c_f_pointer(x_ptr, xv, [n]) ; call c_f_pointer(y_ptr, yv, [n])
    call c_f_pointer(userdata, dg, [n])
    do i = 1, n
      yv(i) = dg(i)*xv(i)
      if (i > 1) yv(i) = yv(i) - xv(i-1)
      if (i < n) yv(i) = yv(i) - xv(i+1)
    end do
    ret = 0
  end function
end program
```

## Block example

The program [`examples/Fortran/block_gmres.f90`](https://github.com/JuliaSmoothOptimizers/Krylov.jl/blob/main/interfaces/examples/Fortran/block_gmres.f90) solves `A X = B` for several right-hand sides at once with block GMRES. Blocks are ordinary two-dimensional Fortran arrays, and `B` must have full column rank (see [Block Krylov solvers](@ref ref-block)). Replace `KRYLOV_BLOCK_GMRES` with `KRYLOV_BLOCK_MINRES` to use block MINRES.

```fortran
program block_gmres
  use iso_c_binding
  implicit none
  include 'krylov.f90'

  integer(c_int64_t), parameter :: n = 16  ! operator dimension
  integer(c_int64_t), parameter :: p = 3   ! number of right-hand sides (block width)

  real(c_double), target :: Xtrue(n,p), B(n,p), X(n,p)
  type(KrylovOptions), target :: opts
  type(c_ptr)    :: ws
  integer(c_int) :: ret
  integer        :: i, j
  real(c_double) :: t

  ! X_true with independent columns, then B = A * X_true.
  do j = 1, p
    do i = 1, n
      t = real(i, c_double) / n
      if (j == 1) then
        Xtrue(i,j) = 1.0_c_double
      else if (j == 2) then
        Xtrue(i,j) = t
      else
        Xtrue(i,j) = t*t
      end if
    end do
  end do
  call apply_A(Xtrue, B, int(p))

  ! Create a block workspace, solve, retrieve the n x p solution block.
  ret = krylov_block_workspace_create(KRYLOV_BLOCK_GMRES, n, n, p,        &
                                      KRYLOV_FLOAT64, KRYLOV_CPU,          &
                                      c_null_ptr, ws)

  opts = krylov_default_options()
  opts%atol = 1.0d-10 ; opts%rtol = 1.0d-10
  ret = krylov_block_solve(ws, c_funloc(cb_block_A), c_null_funptr,       &
                           c_null_funptr, c_loc(B), c_null_ptr, c_loc(opts))
  ret = krylov_block_get_X(ws, c_loc(X), n, p)

  write(*,'(A,L1,A,I0,A,ES8.1)')                                          &
    "Block solved: ", (krylov_block_is_solved(ws) == 1),                  &
    "   niter: ", krylov_block_niter(ws),                                 &
    "   max error: ", maxval(abs(X - Xtrue))

  ret = krylov_block_workspace_free(ws)

contains

  ! Y = A * X for a p-column block, A = tridiag(-1, 8, -1).
  subroutine apply_A(Xin, Yout, pp)
    integer, intent(in)         :: pp
    real(c_double), intent(in)  :: Xin(:,:)
    real(c_double), intent(out) :: Yout(:,:)
    integer :: ii, jj
    do jj = 1, pp
      do ii = 1, n
        Yout(ii,jj) = 8.0_c_double * Xin(ii,jj)
        if (ii > 1) Yout(ii,jj) = Yout(ii,jj) - Xin(ii-1,jj)
        if (ii < n) Yout(ii,jj) = Yout(ii,jj) - Xin(ii+1,jj)
      end do
    end do
  end subroutine apply_A

  ! Block matvec callback: Y = A*X for a block of p columns.
  function cb_block_A(x_ptr, y_ptr, pblk, userdata) bind(c) result(ret)
    type(c_ptr),    value :: x_ptr, y_ptr, userdata
    integer(c_int)          :: ret
    integer(c_int64_t), value :: pblk
    real(c_double), pointer :: xx(:,:), yy(:,:)
    call c_f_pointer(x_ptr, xx, [n, pblk])
    call c_f_pointer(y_ptr, yy, [n, pblk])
    call apply_A(xx, yy, int(pblk))
    ret = 0
  end function cb_block_A

end program block_gmres
```

## Fortran specifics

- `include 'krylov.f90'` must come after `implicit none`. The file declares the constants, the derived types `KrylovOptions` and `KrylovWorkspaceOptions` (both `bind(c)`), the abstract interfaces `krylov_matvec` and `krylov_block_matvec` of the callbacks, and the interfaces of all the functions. The compiler looks for it in the directory of the source file, then in the directories given with `-I`.
- To use a module instead, put the `include` line in a module of your project, and `use` it in the program units that call the library. The module only holds declarations, so it adds no code to link:

  ```fortran
  module krylov
    use iso_c_binding
    implicit none
    include 'krylov.f90'
  end module krylov
  ```
- Sizes are `integer(c_int64_t)`. Declare the dimensions with this kind, as in the examples, or convert them with `int(n, c_int64_t)`.
- Every variable passed with `c_loc` needs the `target` attribute, including the option structs (`type(KrylovOptions), target :: opts`).
- Arrays and structs are passed with `c_loc(array)` and `c_loc(opts)`. Pass `c_null_ptr` for an absent `c`, `opts` or `wopts`.
- Callbacks are passed with `c_funloc(my_function)`. They must be `bind(c)` functions with three `type(c_ptr), value` arguments, which return an `integer(c_int)`. The value `0` means success, and any other value stops the solve. The block callbacks take a third argument `integer(c_int64_t), value :: p`, before `userdata`. Pass `c_null_funptr` for an unused callback. Inside a callback, `c_f_pointer` turns the pointers into Fortran arrays.
- `krylov_last_error` and `krylov_status_message` write into a `character(kind=c_char, len=...)` buffer, passed with its length. The text ends with `c_null_char`, and the function returns its length `l`, so the text is `buf(1:l)` when it fits in the buffer.
- `krylov_lbt_forward` takes strings that end with `c_null_char`, such as `"libmkl_rt.so" // c_null_char`, and `"" // c_null_char` for an empty `suffix_hint`. Without `c_null_char`, the library reads past the end of the string. See [BLAS and LAPACK](@ref ref-lbt).
- The blocks of right-hand sides and solutions are two-dimensional Fortran arrays, passed with `c_loc`.

## More examples

The CI also compiles and runs the following programs of the repository.

- [`test/Fortran/test_all_solvers.f90`](https://github.com/JuliaSmoothOptimizers/Krylov.jl/blob/main/interfaces/test/Fortran/test_all_solvers.f90) runs every solver.
- [`test/Fortran/test_block.f90`](https://github.com/JuliaSmoothOptimizers/Krylov.jl/blob/main/interfaces/test/Fortran/test_block.f90) tests `block_gmres` and `block_minres`, through a module `krylov` defined as above.
