# Hermitian matrix of size `n` with spectrum `d` and random eigenvectors.
function hermitian_spectrum(d; FC=Float64)
  n = length(d)
  Q = Matrix(qr(randn(FC, n, n)).Q)
  return Hermitian(Q * Diagonal(d) * Q')
end

@testset "lanczos_eigmin" begin
  n = 100

  for FC in (Float32, Float64, ComplexF32, ComplexF64)
    @testset "Data Type: $FC" begin
      T = real(FC)
      d = collect(range(-one(T), 5 * one(T), length=n))
      A = hermitian_spectrum(d; FC)
      b = ones(FC, n)

      # Convergence with restarts.
      (λ, x, stats) = lanczos_eigmin(A, b, memory=20, rtol=√eps(T), itmax=20n)
      @test stats.solved
      @test stats.status == "eigenvalue good enough given atol and rtol"
      @test stats.nrestart ≥ 1
      @test λ ≈ -1 rtol=√eps(T)
      @test norm(x) ≈ 1
      @test norm(A * x - λ * x) ≈ stats.residual rtol=10 * √eps(T) atol=10 * eps(T)
      @test stats.residual ≤ √eps(T) * (1 + abs(λ))

      # History
      (λ, x, stats) = lanczos_eigmin(A, b, memory=20, history=true, itmax=20n)
      @test length(stats.residuals) == stats.niter
      @test last(stats.residuals) == stats.residual

      # Maximum number of iterations
      (λ, x, stats) = lanczos_eigmin(A, b, memory=5, itmax=7)
      @test !stats.solved
      @test stats.niter == 7
      @test stats.nrestart == 1
      @test stats.status == "maximum number of iterations exceeded"
      # The smallest Ritz value is at least the smallest eigenvalue.
      @test λ ≥ -1 - 10 * eps(T)

      # Invariant subspace: `b` is an eigenvector.
      D = Diagonal(FC.(d))
      e = zeros(FC, n)
      e[3] = 2
      (λ, x, stats) = lanczos_eigmin(D, e, itmin=6)
      @test stats.solved
      @test stats.niter == 1
      @test λ ≈ d[3]

      # Memory larger than `n`
      d2 = T[3, 1, 2]
      (λ, x, stats) = lanczos_eigmin(Diagonal(FC.(d2)), ones(FC, 3), memory=10, rtol=zero(T), atol=zero(T))
      @test stats.solved
      @test stats.niter == 3
      @test λ ≈ 1

      # `itmin`
      (λ, x, stats) = lanczos_eigmin(A, b, rtol=one(T), itmin=4)
      @test stats.niter == 4

      # In-place
      workspace = LanczosEigminWorkspace(A, b, memory=20)
      lanczos_eigmin!(workspace, A, b, itmax=20n)
      @test issolved(workspace)
      @test solution_count(workspace) == 2
      @test solution(workspace, 1) == workspace.λ
      @test solution(workspace, 2) === workspace.x
      @test results(workspace) == (workspace.λ, workspace.x, workspace.stats)
      @test iteration_count(workspace) == Aprod_count(workspace) == workspace.stats.niter
      @test Atprod_count(workspace) == 0
      @test statistics(workspace) === workspace.stats
      @test elapsed_time(workspace) ≥ 0
      @test elapsed_allocation_time(workspace) ≥ 0
      @test workspace.λ ≈ -1 rtol=√eps(T)

      # Other workspace constructors
      workspace = LanczosEigminWorkspace(n, n, Vector{FC}, memory=20)
      lanczos_eigmin!(workspace, A, b, itmax=20n)
      @test workspace.λ ≈ -1 rtol=√eps(T)
      workspace = LanczosEigminWorkspace(KrylovConstructor(b), memory=20)
      lanczos_eigmin!(workspace, A, b, itmax=20n)
      @test workspace.λ ≈ -1 rtol=√eps(T)
      @test length(workspace.V) == 21

      # Callback
      workspace = LanczosEigminWorkspace(A, b)
      lanczos_eigmin!(workspace, A, b, callback = workspace -> true)
      @test workspace.stats.status == "user-requested exit"
      @test workspace.stats.niter == 1
      @test_throws TypeError lanczos_eigmin(A, b, callback = workspace -> "string")

      # Time limit
      (λ, x, stats) = lanczos_eigmin(A, b, timemax=0.0)
      @test stats.status == "time limit exceeded"

      # Errors
      @test_throws ErrorException lanczos_eigmin(A, zeros(FC, n))
      @test_throws ErrorException lanczos_eigmin!(LanczosEigminWorkspace(A, b), A[1:n-1, 1:n-1], b[1:n-1])

      # Verbose
      io = IOBuffer()
      lanczos_eigmin(A, b, verbose=1, iostream=io)
      @test occursin("LANCZOS-EIGMIN", String(take!(io)))
      @test occursin("EigenStats", sprint(show, stats))
    end
  end
end
