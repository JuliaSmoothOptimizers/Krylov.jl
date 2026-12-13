# An implementation of the restarted Lanczos method with full reorthogonalization
# for the smallest eigenvalue of a Hermitian linear operator.
#
# The implementation follows
# Y. Saad, Numerical Methods for Large Eigenvalue Problems, 2nd edition,
# SIAM, Philadelphia, 2011.
#
# B. N. Parlett, The Symmetric Eigenvalue Problem, SIAM, Philadelphia, 1998.

export lanczos_eigmin, lanczos_eigmin!

"""
    (λ, x, stats) = lanczos_eigmin(A, b::AbstractVector{FC};
                                   memory::Int=20, atol::T=√eps(T), rtol::T=√eps(T),
                                   itmin::Int=0, itmax::Int=0,
                                   timemax::Float64=Inf, verbose::Int=0, history::Bool=false,
                                   callback=workspace->false, iostream::IO=kstdout)

`T` is `Float32` or `Float64`.
`FC` is `T` or `Complex{T}`.

Estimate the smallest eigenvalue `λ` of the Hermitian linear operator `A` of size `n`
and an associated eigenvector `x` with the Lanczos process started from `b`.
Each iteration requires one operator-vector product with `A`.
The Lanczos vectors are fully reorthogonalized so that `λ` is the smallest eigenvalue
of the projection of `A` on the Krylov subspace, that is, the smallest Ritz value.
After `memory` iterations, the Lanczos process is restarted from the Ritz vector `x`.

`λ` is at least the smallest eigenvalue of `A` and an eigenvalue of `A` lies within
`stats.residual = ‖Ax - λx‖` of `λ`.
Therefore, `λ - stats.residual` is a lower bound on the smallest eigenvalue of `A`
once the Krylov subspace has captured its eigenvector.

#### Interface

For an in-place variant that reuses memory across solves, see [`lanczos_eigmin!`](@ref).

#### Input arguments

* `A`: a linear operator that models a Hermitian matrix of dimension `n`;
* `b`: a nonzero vector of length `n` used to start the Lanczos process.

#### Keyword arguments

* `memory`: the number of Lanczos iterations before a restart;
* `atol`: absolute stopping tolerance based on the residual norm `‖Ax - λx‖`;
* `rtol`: relative stopping tolerance based on the residual norm `‖Ax - λx‖` relative to `|λ|`;
* `itmin`: the minimum number of iterations before the stopping tolerances `atol` and `rtol` are checked.
  This is useful if `A` is close to a multiple of the identity as every vector is then close to an eigenvector;
* `itmax`: the maximum number of iterations. If `itmax=0`, the default number of iterations is set to `2n`;
* `timemax`: the time limit in seconds;
* `verbose`: additional details can be displayed if verbose mode is enabled (verbose > 0). Information will be displayed every `verbose` iterations;
* `history`: collect additional statistics on the run such as residual norms;
* `callback`: function or functor called as `callback(workspace)` that returns `true` if the Krylov method should terminate, and `false` otherwise;
* `iostream`: stream to which output is logged.

The method also stops when the residual norm is at most `eps(T)` times the largest absolute Ritz value,
which is an estimate of `‖A‖₂`, for instance when the Krylov subspace is invariant.

#### Output arguments

* `λ`: the smallest Ritz value;
* `x`: a dense vector of length `n` of unit norm, the associated Ritz vector;
* `stats`: statistics collected on the run in an [`EigenStats`](@ref) structure.

#### References

* Y. Saad, [*Numerical Methods for Large Eigenvalue Problems*](https://doi.org/10.1137/1.9781611970739), 2nd edition, SIAM, 2011.
* B. N. Parlett, [*The Symmetric Eigenvalue Problem*](https://doi.org/10.1137/1.9781611971163), SIAM, 1998.
"""
function lanczos_eigmin end

"""
    workspace = lanczos_eigmin!(workspace::LanczosEigminWorkspace, A, b; kwargs...)

In this call, `kwargs` are keyword arguments of [`lanczos_eigmin`](@ref) except `memory`.

See [`LanczosEigminWorkspace`](@ref) for instructions on how to create the `workspace`.
"""
function lanczos_eigmin! end

function lanczos_eigmin(A, b::AbstractVector{FC}; memory::Int = 20, timemax::Float64 = Inf, kwargs...) where FC <: FloatOrComplex
  start_time = time_ns()
  workspace = LanczosEigminWorkspace(A, b; memory)
  elapsed_time = start_time |> ktimer
  timemax -= elapsed_time
  lanczos_eigmin!(workspace, A, b; timemax, kwargs...)
  workspace.stats.timer += elapsed_time
  return results(workspace)
end

function lanczos_eigmin!(workspace :: LanczosEigminWorkspace{T,FC,S}, A, b :: AbstractVector{FC};
                         atol :: T = √eps(T), rtol :: T = √eps(T), itmin :: Int = 0, itmax :: Int = 0,
                         timemax :: Float64 = Inf, verbose :: Int = 0, history :: Bool = false,
                         callback = workspace -> false, iostream :: IO = kstdout) where {T <: BLAS.BlasReal, FC <: FloatOrComplex{T}, S <: AbstractVector{FC}}

  # Timer
  start_time = time_ns()
  timemax_ns = 1e9 * timemax

  m, n = size(A)
  (m == workspace.m && n == workspace.n) || error("(workspace.m, workspace.n) = ($(workspace.m), $(workspace.n)) is inconsistent with size(A) = ($m, $n)")
  m == n || error("System must be square")
  length(b) == n || error("Inconsistent problem size")
  (verbose > 0) && @printf(iostream, "LANCZOS-EIGMIN: operator of size %d\n", n)

  # Check type consistency
  eltype(A) == FC || @warn "eltype(A) ≠ $FC. This could lead to errors or additional allocations in operator-vector products."
  ktypeof(b) == S || error("ktypeof(b) must be equal to $S")

  # Set up workspace.
  x, V, α, β = workspace.x, workspace.V, workspace.α, workspace.β
  θ, Z, stats = workspace.θ, workspace.Z, workspace.stats
  memory = length(α)
  rNorms = stats.residuals
  reset!(stats)

  # Initial Lanczos vector v₁ = b / ‖b‖.
  kcopy!(n, V[1], b)
  bNorm = knorm(n, V[1])
  bNorm == 0 && error("b must be nonzero")
  kdiv!(n, V[1], bNorm)

  iter = 0
  itmax == 0 && (itmax = 2 * n)

  # `inner_iter` is the number of Lanczos vectors since the last restart.
  inner_iter = 0
  nrestart = 0
  λ = zero(T)
  rNorm = zero(T)
  Anorm = zero(T)

  (verbose > 0) && @printf(iostream, "%5s  %5s  %8s  %7s  %5s\n", "k", "nrest", "λ", "‖Ax-λx‖", "timer")

  solved = false
  tired = iter ≥ itmax
  status = "unknown"
  user_requested_exit = false
  overtimed = false

  while !(solved || tired || user_requested_exit || overtimed)
    if inner_iter == memory
      # Restart from the Ritz vector of the smallest Ritz value.
      _lanczos_ritz_vector!(x, V, Z, inner_iter, n)
      kcopy!(n, V[1], x)
      kdiv!(n, V[1], knorm(n, V[1]))
      inner_iter = 0
      nrestart += 1
    end
    inner_iter += 1
    iter += 1
    j = inner_iter

    # βⱼvⱼ₊₁ = Avⱼ - αⱼvⱼ - βⱼ₋₁vⱼ₋₁ with full reorthogonalization.
    w = V[j+1]
    kmul!(w, A, V[j])
    α[j] = kdotr(n, V[j], w)
    # Two passes of Gram-Schmidt are enough to make `w` orthogonal to the
    # Lanczos vectors up to rounding errors.
    for _ = 1 : 2
      for i = 1 : j
        h = kdot(n, V[i], w)
        kaxpy!(n, -h, V[i], w)
      end
    end
    β[j] = knorm(n, w)

    # Eigenvalues and eigenvectors of the tridiagonal matrix Tⱼ.
    _lanczos_ritz!(workspace, j)
    λ = θ[1]
    # The Ritz values lie in the numerical range of `A` so they give a lower bound on ‖A‖₂.
    Anorm = max(Anorm, abs(θ[1]), abs(θ[j]))
    # ‖Ax - λx‖ = βⱼ |eⱼᵀz| where z is the eigenvector of Tⱼ associated to λ.
    rNorm = β[j] * abs(Z[j,1])
    history && push!(rNorms, rNorm)
    kdisplay(iter, verbose) && @printf(iostream, "%5d  %5d  %8.1e  %7.1e  %.2fs\n", iter, nrestart, λ, rNorm, start_time |> ktimer)

    solved = (iter ≥ itmin && rNorm ≤ atol + rtol * abs(λ)) || rNorm ≤ eps(T) * Anorm
    solved || kdiv!(n, w, β[j])

    user_requested_exit = callback(workspace) :: Bool
    tired = iter ≥ itmax
    timer = time_ns() - start_time
    overtimed = timer > timemax_ns
  end
  (verbose > 0) && @printf(iostream, "\n")

  # Ritz vector associated to λ.
  _lanczos_ritz_vector!(x, V, Z, inner_iter, n)

  # Termination status
  tired               && (status = "maximum number of iterations exceeded")
  solved              && (status = "eigenvalue good enough given atol and rtol")
  user_requested_exit && (status = "user-requested exit")
  overtimed           && (status = "time limit exceeded")

  # Update stats
  workspace.λ = λ
  stats.niter = iter
  stats.nrestart = nrestart
  stats.solved = solved
  stats.residual = rNorm
  stats.timer = start_time |> ktimer
  stats.status = status
  return workspace
end

# x = V₁:ⱼ z where z is the eigenvector of Tⱼ associated to its smallest eigenvalue.
function _lanczos_ritz_vector!(x, V, Z, j, n)
  FC = eltype(x)
  kfill!(x, zero(FC))
  for i = 1 : j
    kaxpy!(n, FC(Z[i,1]), V[i], x)
  end
  return x
end

# `LinearAlgebra.LAPACK.stev!` allocates the eigenvectors and the work.
for (stev, T) in ((:dstev_, :Float64), (:sstev_, :Float32))
  @eval begin
    function _lanczos_ritz!(workspace :: LanczosEigminWorkspace{$T}, j :: Int)
      θ, e, Z = workspace.θ, workspace.e, workspace.Z
      copyto!(θ, 1, workspace.α, 1, j)
      copyto!(e, 1, workspace.β, 1, j - 1)
      info = Ref{BlasInt}()
      ccall((@blasfunc($stev), libblastrampoline), Cvoid,
            (Ref{UInt8}, Ref{BlasInt}, Ptr{$T}, Ptr{$T}, Ptr{$T}, Ref{BlasInt},
             Ptr{$T}, Ptr{BlasInt}, Clong),
            'V', j, θ, e, Z, size(Z, 1), workspace.work, info, 1)
      LAPACK.chklapackerror(info[])
      return
    end
  end
end

elapsed_time(workspace :: LanczosEigminWorkspace) = workspace.stats.timer
elapsed_allocation_time(workspace :: LanczosEigminWorkspace) = workspace.stats.allocation_timer
statistics(workspace :: LanczosEigminWorkspace) = workspace.stats
solution_count(workspace :: LanczosEigminWorkspace) = 2
solution(workspace :: LanczosEigminWorkspace) = (workspace.λ, workspace.x)
solution(workspace :: LanczosEigminWorkspace, p :: Integer) = (1 ≤ p ≤ 2) ? solution(workspace)[p] : error("solution(workspace) has only two outputs.")
results(workspace :: LanczosEigminWorkspace) = (workspace.λ, workspace.x, workspace.stats)
issolved(workspace :: LanczosEigminWorkspace) = workspace.stats.solved
iteration_count(workspace :: LanczosEigminWorkspace) = workspace.stats.niter
Aprod_count(workspace :: LanczosEigminWorkspace) = workspace.stats.niter
Atprod_count(workspace :: LanczosEigminWorkspace) = 0
