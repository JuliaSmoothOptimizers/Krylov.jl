@testset "minres_qlp" begin
  minres_qlp_tol = 1.0e-6

  for FC in (Float64, ComplexF64)
    @testset "Data Type: $FC" begin

      # Cubic spline matrix.
      A, b = symmetric_definite(FC=FC)
      (x, stats) = minres_qlp(A, b)
      r = b - A * x
      resid = norm(r) / norm(b)
      @test(resid ≤ minres_qlp_tol * norm(A) * norm(x))
      @test(stats.solved)

      # Symmetric indefinite variant.
      A, b = symmetric_indefinite(FC=FC)
      (x, stats) = minres_qlp(A, b)
      r = b - A * x
      resid = norm(r) / norm(b)
      @test(resid ≤ minres_qlp_tol * norm(A) * norm(x))
      @test(stats.solved)

      # Sparse Laplacian.
      A, b = sparse_laplacian(FC=FC)
      (x, stats) = minres_qlp(A, b)
      r = b - A * x
      resid = norm(r) / norm(b)
      @test(resid ≤ minres_qlp_tol * norm(A) * norm(x))
      @test(stats.solved)

      # Symmetric indefinite variant, almost singular.
      A, b = almost_singular(FC=FC)
      (x, stats) = minres_qlp(A, b)
      r = b - A * x
      resid = norm(r) / norm(b)
      @test(resid ≤ minres_qlp_tol * norm(A) * norm(x))
      @test(stats.solved)

      # Test b == 0
      A, b = zero_rhs(FC=FC)
      (x, stats) = minres_qlp(A, b)
      @test norm(x) == 0
      @test stats.status == "x is a zero-residual solution"

      # Singular inconsistent system
      A, b = square_inconsistent(FC=FC)
      (x, stats) = minres_qlp(A, b)
      r = b - A * x
      Aresid = norm(A*r) / norm(A*b)
      @test(Aresid ≤ minres_qlp_tol)
      @test stats.inconsistent

      # Symmetric inconsistent system
      A, b = symmetric_inconsistent()
      (x, stats) = minres_qlp(A, b)
      r = b - A * x
      Aresid = norm(A*r) / norm(A*b)
      @test(Aresid ≤ minres_qlp_tol)
      @test stats.inconsistent

      # Lanczos breakdown before the tolerance is reached on a nonsingular system:
      # the system is consistent and the solution is returned.
      A, b = diagm(FC[1.0e-2, 1.0, 1.0e2]), ones(FC, 3)
      (x, stats) = minres_qlp(A, b, atol=0.0, rtol=1.0e-12)
      @test !stats.inconsistent
      @test stats.solved
      @test x ≈ A \ b

      # Lanczos breakdown on a singular inconsistent system: minimum-norm least-squares solution.
      A, b = diagm(FC[0.0; collect(1.0:19.0)]), ones(FC, 20)
      (x, stats) = minres_qlp(A, b, atol=0.0, rtol=1.0e-12)
      @test stats.inconsistent
      @test x ≈ pinv(Matrix(A)) * b

      # The decision does not depend on the scaling of b.
      A = diagm(FC[1.0e-2, 1.0, 1.0e2])
      for scale in (1.0e-8, 1.0e8)
        b = scale * ones(FC, 3)
        (x, stats) = minres_qlp(A, b, atol=0.0, rtol=1.0e-12)
        @test !stats.inconsistent
        @test stats.solved
        @test x ≈ A \ b
      end

      # With a preconditioner, ‖rₖ‖, ‖A‖ and ‖xₖ‖ are all measured in the preconditioned norms.
      b = ones(FC, 3)
      (x, stats) = minres_qlp(A, b, M=Diagonal([2.0, 0.5, 3.0]), atol=0.0, rtol=1.0e-12)
      @test !stats.inconsistent
      @test stats.solved
      @test x ≈ A \ b

      # βₖ₊₁ ≤ btol but βₖ₊₁ is not small relative to ‖A‖: the system is not declared consistent,
      # and the result does not depend on the scaling of b.
      A, b = FC[1.0e-4 1.0e-13; 1.0e-13 2.0e-22], FC[1.0, 0.0]
      (x₁, stats₁) = minres_qlp(A, b, atol=0.0, rtol=1.0e-12)
      (x₂, stats₂) = minres_qlp(A, 1.0e8 * b, atol=0.0, rtol=1.0e-12)
      @test stats₁.inconsistent == stats₂.inconsistent
      @test stats₁.solved == stats₂.solved
      @test x₂ ≈ 1.0e8 * x₁

      # Singular inconsistent system with ‖A‖ < btol: it must not be reported as solved.
      A, b = diagm(FC[0.0, 1.0e-13]), fill(FC(1.0e-10), 2)
      (x, stats) = minres_qlp(A, b, atol=0.0, rtol=1.0e-12)
      @test !stats.solved
      @test stats.inconsistent

      # Shifted system
      A, b = symmetric_indefinite(FC=FC)
      λ = 2.0
      (x, stats) = minres_qlp(A, b, λ=λ)
      r = b - (A + λ*I) * x
      resid = norm(r) / norm(b)
      @test(resid ≤ minres_qlp_tol * norm(A) * norm(x))
      @test(stats.solved)

      # Test with Jacobi (or diagonal) preconditioner
      A, b, M = square_preconditioned(FC=FC)
      (x, stats) = minres_qlp(A, b, M=M)
      r = b - A * x
      resid = sqrt(real(dot(r, M * r))) / norm(b)
      @test(resid ≤ minres_qlp_tol * norm(A) * norm(x))
      @test(stats.solved)

      # test callback function
      A, b = sparse_laplacian(FC=FC)
      workspace = MinresQlpWorkspace(A, b)
      tol = 1.0
      cb_n2 = TestCallbackN2(A, b, tol = tol)
      minres_qlp!(workspace, A, b, atol = 0.0, rtol = 0.0, Artol = 0.0, callback = cb_n2)
      @test workspace.stats.status == "user-requested exit"
      @test cb_n2(workspace)

      # Test linesearch
      A, b = symmetric_indefinite(FC=FC)
      workspace = MinresQlpWorkspace(A, b)
      minres_qlp!(workspace, A, b, linesearch=true)
      x, stats, npc_dir = workspace.x, workspace.stats, workspace.npc_dir
      @test stats.status == "nonpositive curvature"
      @test stats.indefinite == true
      # Verify that the returned direction indeed exhibits nonpositive curvature.
      # For both real and complex cases, ensure to take the real part.
      @test real(dot(npc_dir, A * npc_dir)) <= 0

      # Nonpositive curvature detected at iteration k > 1:
      # x must be the last iterate xₖ₋₁ without nonpositive curvature,
      # and npc_dir the direction detected at iteration k, i.e., b - Axₖ₋₁.
      for (λneg, bneg) in ((-1.0, 1.0), (-1.0e-2, 1.0e-3))  # NPC detected early / late
        A = diagm(FC[λneg; collect(1.0:19.0)])
        b = FC[bneg; ones(19)]
        workspace = MinresQlpWorkspace(A, b)
        minres_qlp!(workspace, A, b, linesearch=true, atol=0.0, rtol=0.0, Artol=0.0)
        x, stats, npc_dir = workspace.x, workspace.stats, workspace.npc_dir
        @test stats.status == "nonpositive curvature"
        k = stats.niter
        @test k > 1
        xₖ₋₁, _ = minres_qlp(A, b, itmax=k-1, atol=0.0, rtol=0.0, Artol=0.0)
        @test x ≈ xₖ₋₁
        @test npc_dir ≈ b - A * xₖ₋₁
      end

      # Test Linesearch which would stop on the first call since A is negative definite
      A, b = symmetric_indefinite(FC=FC; shift = 5)
      workspace = MinresQlpWorkspace(A, b)
      minres_qlp!(workspace, A, b, linesearch=true)
      x, stats, npc_dir = workspace.x, workspace.stats, workspace.npc_dir
      @test stats.status == "nonpositive curvature"
      @test stats.niter == 1 
      @test all(x .== b)
      @test stats.solved == true
      @test stats.indefinite == true
      @test stats.npcCount == 1
      @test real(dot(npc_dir, A * npc_dir)) <= 0      

      # Test when b^TAb=0 and linesearch is true
      A, b = system_zero_quad(FC=FC)
      workspace = MinresQlpWorkspace(A, b)
      minres_qlp!(workspace, A, b, linesearch=true)
      x, stats, npc_dir = workspace.x, workspace.stats, workspace.npc_dir
      @test stats.status == "nonpositive curvature"
      @test all(x .== b)
      @test stats.solved == true
      @test stats.indefinite == true
      @test real(dot(npc_dir, A * npc_dir)) ≈ 0.0

      # Test if warm_start and linesearch are both true, it should throw an error
      A, b = symmetric_indefinite(FC=FC)
      @test_throws MethodError minres_qlp(A, b, warm_start = true, linesearch = true)

      @test_throws TypeError minres_qlp(A, b, callback = workspace -> "string", history = true)

      # Test: Ensure stats are reset when reusing workspace
      # (pᵀAp < 0)
      A = FC[
        10.0 0.0 0.0 0.0;
        0.0 8.0 0.0 0.0;
        0.0 0.0 5.0 0.0;
        0.0 0.0 0.0 -1.0
      ]
      b = FC[1.0, 1.0, 1.0, 0.1]
      
      # Initialize workspace and solve
      solver = MinresQlpWorkspace(A, b)
      minres_qlp!(solver, A, b; linesearch=true)
      
      # Verify the "npc" state was recorded
      @test solver.stats.npcCount == 1
      @test solver.stats.indefinite == true
      @test solver.stats.status == "nonpositive curvature"

      # Reuse the SAME solver on a Positive Definite System

      A = FC[
        10.0 0.0 0.0 0.0;
        0.0 8.0 0.0 0.0;
        0.0 0.0 5.0 0.0;
        0.0 0.0 0.0 1.0
      ]
      b = FC[1.0, 1.0, 1.0, 1.0]

      # Run the solver again on the same workspace
      minres_qlp!(solver, A, b; linesearch=true)

      # Verify the RESET works
      @test solver.stats.npcCount == 0
      @test solver.stats.indefinite == false
      @test solver.stats.solved == true
    end
  end
end
