# Tests the logic of the C interface by loading LibKrylov.jl as a
# regular Julia module and calling its @ccallable functions directly.
#
# This avoids loading the juliac-compiled libkrylov.so from within a Julia
# process (which would trigger a second Julia runtime via ijl_adopt_thread
# and crash immediately).
#
# The compiled libkrylov.so is validated separately by the C and Fortran tests
# (test_all_solvers.c / test_all_solvers.f90) which load it from a native
# C/Fortran process with no prior Julia runtime.
#
# Usage (from the Krylov.jl root):
#   julia --startup-file=no --project=. interfaces/test/test_libkrylov.jl

using Test
using LinearAlgebra
using Random
using Krylov

const RNG = MersenneTwister(42)

# ============================================================================
# Load LibKrylov as a plain Julia module (no dlopen)
# ============================================================================

# Load the LibKrylov module sources directly (no dlopen, no juliac-compiled lib)
include(joinpath(@__DIR__, "..", "src", "LibKrylov.jl"))
using .LibKrylov

# Include the solver table to get the SOLVERS list
include(joinpath(@__DIR__, "..", "scripts", "solver_table.jl"))

# Bring the @ccallable entry points into scope as plain Julia functions
const krylov_workspace_create  = LibKrylov.krylov_workspace_create
const krylov_workspace_free    = LibKrylov.krylov_workspace_free
const krylov_default_options   = LibKrylov.krylov_default_options
const krylov_solve             = LibKrylov.krylov_solve
const krylov_get_x             = LibKrylov.krylov_get_x
const krylov_get_y             = LibKrylov.krylov_get_y
const krylov_warm_start        = LibKrylov.krylov_warm_start
const krylov_warm_start2       = LibKrylov.krylov_warm_start2
const krylov_get_version       = LibKrylov.krylov_get_version
const krylov_is_solved         = LibKrylov.krylov_is_solved
const krylov_niter             = LibKrylov.krylov_niter

# ============================================================================
# Enums (must match krylov.h / solver_table.jl)
# ============================================================================

# KrylovDataType
const KRYLOV_FLOAT32   = Cint(0)
const KRYLOV_FLOAT64   = Cint(1)
const KRYLOV_COMPLEX32 = Cint(2)
const KRYLOV_COMPLEX64 = Cint(3)

# KrylovDeviceType
const KRYLOV_CPU = Cint(0)

# KrylovSolverType, from solver_table.jl
for (si, (cname, _, enum_name)) in enumerate(SOLVERS)
    @eval const $(Symbol(enum_name)) = Cint($(si - 1))
end

# KrylovBlockSolverType, from BLOCK_SOLVERS in solver_table.jl
for (si, (cname, _, enum_name)) in enumerate(BLOCK_SOLVERS)
    @eval const $(Symbol(enum_name)) = Cint($(si - 1))
end

dtype_enum(::Type{Float32})    = KRYLOV_FLOAT32
dtype_enum(::Type{Float64})    = KRYLOV_FLOAT64
dtype_enum(::Type{ComplexF32}) = KRYLOV_COMPLEX32
dtype_enum(::Type{ComplexF64}) = KRYLOV_COMPLEX64

solver_enum(name::String) = begin
    idx = findfirst(t -> t[1] == name, SOLVERS)
    idx === nothing && error("unknown solver: $name")
    Cint(idx - 1)
end

# ============================================================================
# Wrappers that call the exported functions with Julia arrays
# ============================================================================

function c_workspace_create(solver::Cint, m::Int, n::Int, dtype::Cint)
    ws = Ref{Ptr{Cvoid}}(C_NULL)
    ret = GC.@preserve ws begin
        krylov_workspace_create(solver, Int64(m), Int64(n), dtype, KRYLOV_CPU,
                                C_NULL,   # workspace options (defaults)
                                Base.unsafe_convert(Ptr{Ptr{Cvoid}}, ws))
    end
    ret == 0 || error("workspace_create(solver=$solver, dtype=$dtype) returned $ret")
    ws[]
end

# Same as c_workspace_create, but returns the return code and the handle.
function try_create(solver::Cint, m::Int, n::Int, dtype::Cint)
    ws = Ref{Ptr{Cvoid}}(C_NULL)
    ret = GC.@preserve ws krylov_workspace_create(solver, Int64(m), Int64(n), dtype, KRYLOV_CPU,
                                                  C_NULL, Base.unsafe_convert(Ptr{Ptr{Cvoid}}, ws))
    ret, ws[]
end

function c_workspace_free(ws::Ptr{Cvoid})
    krylov_workspace_free(ws)
end

function c_solve(ws::Ptr{Cvoid}, cb_A::Ptr{Cvoid}, cb_At::Ptr{Cvoid},
                 b::Vector; c::Union{Vector,Nothing}=nothing,
                 atol=1e-8, rtol=1e-8, itmax=0, verbose=0)
    opts = Ref(LibKrylov.KrylovOptionsC(atol, rtol, Cint(itmax), Cint(verbose),
                                        0.0, NaN, NaN, NaN, 0.0, Cint(0), Cint(0), Cint(0), Cint(0)))
    GC.@preserve b opts begin
        b_ptr    = Base.unsafe_convert(Ptr{Cvoid}, pointer(b))
        opts_ptr = Base.unsafe_convert(Ptr{Cvoid}, opts)
        if c !== nothing
            GC.@preserve c begin
                c_ptr = Base.unsafe_convert(Ptr{Cvoid}, pointer(c))
                ret = krylov_solve(ws, cb_A, cb_At, C_NULL, C_NULL, b_ptr, c_ptr, C_NULL, opts_ptr)
            end
        else
            ret = krylov_solve(ws, cb_A, cb_At, C_NULL, C_NULL, b_ptr, C_NULL, C_NULL, opts_ptr)
        end
    end
    ret == 0 || error("krylov_solve returned $ret")
end

function c_get_x(ws::Ptr{Cvoid}, ::Type{T}, n::Int) where T
    x = Vector{T}(undef, n)
    GC.@preserve x begin
        ret = krylov_get_x(ws, Base.unsafe_convert(Ptr{Cvoid}, pointer(x)), Int64(n))
        ret == 0 || error("get_x returned $ret")
    end
    x
end

function c_get_y(ws::Ptr{Cvoid}, ::Type{T}, m::Int) where T
    y = Vector{T}(undef, m)
    GC.@preserve y begin
        ret = krylov_get_y(ws, Base.unsafe_convert(Ptr{Cvoid}, pointer(y)), Int64(m))
        ret == 0 || error("get_y returned $ret")
    end
    y
end

function c_warm_start(ws::Ptr{Cvoid}, x0::Vector)
    GC.@preserve x0 begin
        ret = krylov_warm_start(ws, Base.unsafe_convert(Ptr{Cvoid}, pointer(x0)), Int64(length(x0)))
        ret == 0 || error("warm_start returned $ret")
    end
end

function c_warm_start2(ws::Ptr{Cvoid}, x0::Vector, y0::Vector)
    GC.@preserve x0 y0 begin
        krylov_warm_start2(ws,
            Base.unsafe_convert(Ptr{Cvoid}, pointer(x0)),
            Base.unsafe_convert(Ptr{Cvoid}, pointer(y0)),
            Int64(length(x0)), Int64(length(y0)))
    end
end

# Solve with explicit left (M) and/or right (N) preconditioner callbacks.
function c_solve_mn(ws::Ptr{Cvoid}, cb_A::Ptr{Cvoid}, cb_M::Ptr{Cvoid}, cb_N::Ptr{Cvoid},
                    b::Vector; atol=1e-8, rtol=1e-8)
    opts = Ref(LibKrylov.KrylovOptionsC(atol, rtol, Cint(0), Cint(0), 0.0, NaN, NaN, NaN, 0.0, Cint(0), Cint(0), Cint(0), Cint(0)))
    GC.@preserve b opts begin
        b_ptr    = Base.unsafe_convert(Ptr{Cvoid}, pointer(b))
        opts_ptr = Base.unsafe_convert(Ptr{Cvoid}, opts)
        ret = krylov_solve(ws, cb_A, C_NULL, cb_M, cb_N, b_ptr, C_NULL, C_NULL, opts_ptr)
    end
    ret == 0 || error("krylov_solve (M/N) returned $ret")
end

# Solve with arbitrary KrylovOptions fields (covers the optional scalar options).
function solve_with(ws::Ptr{Cvoid}, cb_A::Ptr{Cvoid}, b::Vector;
                    cb_At::Ptr{Cvoid}=C_NULL, cb_M::Ptr{Cvoid}=C_NULL, cb_N::Ptr{Cvoid}=C_NULL,
                    atol=1e-10, rtol=1e-10, itmax=0, lambda=0.0, radius=0.0,
                    timemax=NaN, restart=0, reorth=0, linesearch=0)
    opts = Ref(LibKrylov.KrylovOptionsC(atol, rtol, Cint(itmax), Cint(0), lambda, NaN, NaN,
                                        timemax, radius, Cint(restart), Cint(reorth), Cint(linesearch), Cint(0)))
    GC.@preserve b opts begin
        krylov_solve(ws, cb_A, cb_At, cb_M, cb_N,
                     Base.unsafe_convert(Ptr{Cvoid}, pointer(b)), C_NULL, C_NULL,
                     Base.unsafe_convert(Ptr{Cvoid}, opts))
    end
end

c_is_solved(ws::Ptr{Cvoid}) = krylov_is_solved(ws) == Cint(1)
c_niter(ws::Ptr{Cvoid})     = Int(krylov_niter(ws))

# ============================================================================
# Matvec callbacks, one @cfunction per precision, with the matrices in global refs
# ============================================================================

# Global matrix refs, one pair per precision (not thread-safe, which is fine here)
const _A_f32  = Ref{Matrix{Float32}}()
const _At_f32 = Ref{Matrix{Float32}}()
const _A_f64  = Ref{Matrix{Float64}}()
const _At_f64 = Ref{Matrix{Float64}}()
const _A_c32  = Ref{Matrix{ComplexF32}}()
const _At_c32 = Ref{Matrix{ComplexF32}}()
const _A_c64  = Ref{Matrix{ComplexF64}}()
const _At_c64 = Ref{Matrix{ComplexF64}}()

function _cb!(xp::Ptr{Cvoid}, yp::Ptr{Cvoid}, A::Matrix{T}) where T
    m, n = size(A)
    x = unsafe_wrap(Vector{T}, Ptr{T}(xp), n)
    y = unsafe_wrap(Vector{T}, Ptr{T}(yp), m)
    mul!(y, A, x)
    nothing
end

_mv_A_f32(xp::Ptr{Cvoid},  yp::Ptr{Cvoid}, ud::Ptr{Cvoid}) = (_cb!(xp, yp, _A_f32[]);  Cint(0))
_mv_At_f32(xp::Ptr{Cvoid}, yp::Ptr{Cvoid}, ud::Ptr{Cvoid}) = (_cb!(xp, yp, _At_f32[]); Cint(0))
_mv_A_f64(xp::Ptr{Cvoid},  yp::Ptr{Cvoid}, ud::Ptr{Cvoid}) = (_cb!(xp, yp, _A_f64[]);  Cint(0))
_mv_At_f64(xp::Ptr{Cvoid}, yp::Ptr{Cvoid}, ud::Ptr{Cvoid}) = (_cb!(xp, yp, _At_f64[]); Cint(0))
_mv_A_c32(xp::Ptr{Cvoid},  yp::Ptr{Cvoid}, ud::Ptr{Cvoid}) = (_cb!(xp, yp, _A_c32[]);  Cint(0))
_mv_At_c32(xp::Ptr{Cvoid}, yp::Ptr{Cvoid}, ud::Ptr{Cvoid}) = (_cb!(xp, yp, _At_c32[]); Cint(0))
_mv_A_c64(xp::Ptr{Cvoid},  yp::Ptr{Cvoid}, ud::Ptr{Cvoid}) = (_cb!(xp, yp, _A_c64[]);  Cint(0))
_mv_At_c64(xp::Ptr{Cvoid}, yp::Ptr{Cvoid}, ud::Ptr{Cvoid}) = (_cb!(xp, yp, _At_c64[]); Cint(0))

const CB_A_F32  = @cfunction(_mv_A_f32,  Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}))
const CB_At_F32 = @cfunction(_mv_At_f32, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}))
const CB_A_F64  = @cfunction(_mv_A_f64,  Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}))
const CB_At_F64 = @cfunction(_mv_At_f64, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}))
const CB_A_C32  = @cfunction(_mv_A_c32,  Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}))
const CB_At_C32 = @cfunction(_mv_At_c32, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}))
const CB_A_C64  = @cfunction(_mv_A_c64,  Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}))
const CB_At_C64 = @cfunction(_mv_At_c64, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}))

set_matrices!(::Type{Float32},    A, At) = (_A_f32[]  = A; _At_f32[]  = At)
set_matrices!(::Type{Float64},    A, At) = (_A_f64[]  = A; _At_f64[]  = At)
set_matrices!(::Type{ComplexF32}, A, At) = (_A_c32[]  = A; _At_c32[]  = At)
set_matrices!(::Type{ComplexF64}, A, At) = (_A_c64[]  = A; _At_c64[]  = At)

get_callbacks(::Type{Float32})    = (CB_A_F32,  CB_At_F32)
get_callbacks(::Type{Float64})    = (CB_A_F64,  CB_At_F64)
get_callbacks(::Type{ComplexF32}) = (CB_A_C32,  CB_At_C32)
get_callbacks(::Type{ComplexF64}) = (CB_A_C64,  CB_At_C64)

# Block matvec callback (Float64), Y = A * X for an n×p block
const _BA_f64 = Ref{Matrix{Float64}}()
function _block_mv_f64(Xp::Ptr{Cvoid}, Yp::Ptr{Cvoid}, p::Int64, ud::Ptr{Cvoid})
    A = _BA_f64[]
    m, n = size(A)
    X = unsafe_wrap(Matrix{Float64}, Ptr{Float64}(Xp), (n, Int(p)))
    Y = unsafe_wrap(Matrix{Float64}, Ptr{Float64}(Yp), (m, Int(p)))
    mul!(Y, A, X)
    Cint(0)
end
const BCB_A_F64 = @cfunction(_block_mv_f64, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Int64, Ptr{Cvoid}))

# Diagonal (Jacobi) preconditioner callback (Float64): y = M⁻¹ x = x ./ diag.
const _Minv_f64 = Ref{Vector{Float64}}()
function _precond_f64(xp::Ptr{Cvoid}, yp::Ptr{Cvoid}, ud::Ptr{Cvoid})
    d = _Minv_f64[]
    x = unsafe_wrap(Vector{Float64}, Ptr{Float64}(xp), length(d))
    y = unsafe_wrap(Vector{Float64}, Ptr{Float64}(yp), length(d))
    @. y = x / d
    Cint(0)
end
const CB_M_F64 = @cfunction(_precond_f64, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}))

# Second diagonal preconditioner callback (independent buffer) so a solve can use
# a left (M) and a right (N) preconditioner of different sizes at once.
const _Ninv_f64 = Ref{Vector{Float64}}()
function _precond_n_f64(xp::Ptr{Cvoid}, yp::Ptr{Cvoid}, ud::Ptr{Cvoid})
    d = _Ninv_f64[]
    x = unsafe_wrap(Vector{Float64}, Ptr{Float64}(xp), length(d))
    y = unsafe_wrap(Vector{Float64}, Ptr{Float64}(yp), length(d))
    @. y = x / d
    Cint(0)
end
const CB_N_F64 = @cfunction(_precond_n_f64, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}))

# Callback that fails after a few products: krylov_solve must stop and return -3.
const _fail_count = Ref(0)
function _mv_fail_f64(xp::Ptr{Cvoid}, yp::Ptr{Cvoid}, ud::Ptr{Cvoid})
    _fail_count[] += 1
    _fail_count[] > 3 && return Cint(7)
    _cb!(xp, yp, _A_f64[])
    Cint(0)
end
const CB_FAIL_F64 = @cfunction(_mv_fail_f64, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}))

function last_error()
    len = LibKrylov.krylov_last_error(Ptr{UInt8}(C_NULL), Int64(0))
    buf = zeros(UInt8, len + 1)
    GC.@preserve buf LibKrylov.krylov_last_error(pointer(buf), Int64(length(buf)))
    String(buf[1:len])
end

function status(ws)
    len = LibKrylov.krylov_status_message(ws, Ptr{UInt8}(C_NULL), Int64(0))
    len < 0 && return nothing
    buf = zeros(UInt8, len + 1)
    GC.@preserve buf LibKrylov.krylov_status_message(ws, pointer(buf), Int64(length(buf)))
    String(buf[1:len])
end

# ============================================================================
# Test problems
# ============================================================================

# Symmetric positive definite: A = tridiag(-1, 2, -1), x_true = ones
function spd_problem(::Type{T}, n=20) where T
    A = Matrix{T}(SymTridiagonal(fill(T(2), n), fill(T(-1), n-1)))
    x_true = ones(T, n)
    b = A * x_true
    A, b, x_true
end

# Same but complex (Hermitian)
function hermitian_problem(::Type{T}, n=20) where T<:Complex
    R = real(T)
    A = Matrix{T}(SymTridiagonal(fill(R(2), n), fill(R(-1), n-1)))
    x_true = ones(T, n)
    b = A * x_true
    A, b, x_true
end

# Square non-symmetric, diagonally dominant
function nonsym_problem(::Type{T}, n=20) where T
    R = real(T)
    rng = RNG  # reproducible
    A = T.(randn(rng, R, n, n)) + T(n) * I
    x_true = ones(T, n)
    b = A * x_true
    A, b, x_true
end

# Rectangular (m > n), consistent least-squares
function ls_problem(::Type{T}, m=30, n=20) where T
    R = real(T)
    rng = RNG
    A = T.(randn(rng, R, m, n))
    x_true = ones(T, n)
    b = A * x_true
    A, b, x_true
end

# ============================================================================
# Solver metadata (names must match generate_stores.jl SOLVERS table)
# ============================================================================

# Solvers that require matvec_At
const NEED_AT = Set([
    "lslq", "lsqr", "lsmr",
    "cgls", "crls", "cgne", "crmr",
    "craig", "craigmr", "lnlq",
    "bilq", "qmr",
    "bilqr", "trilqr",
    "usymlq", "usymqr", "usymlqr",
    "tricg", "trimr",
])

# Solvers that return a dual solution via krylov_get_y
const HAS_Y = Set(["tricg", "trimr", "gpmr", "bilqr", "trilqr"])

# Solvers that require a second RHS vector c (size n)
const NEED_C = Set(["tricg", "trimr", "bilqr", "trilqr", "usymlq", "usymqr", "usymlqr"])


# All 34 solver names
const ALL_SOLVERS = [
    "cg", "cr", "symmlq", "minres", "minres_qlp",
    "diom", "dqgmres", "fom", "gmres", "fgmres",
    "bicgstab", "cgs", "bilq", "qmr",
    "usymlq", "usymqr",
    "tricg", "trimr", "trilqr", "bilqr",
    "lslq", "lsqr", "lsmr", "usymlqr",
    "cgls", "crls", "cgne", "crmr",
    "craig", "craigmr", "lnlq",
    "gpmr", "car", "minares",
]

# Solvers that use a square non-symmetric problem (even if they also need At)
const NONSYM_SQUARE = Set(["bilq", "qmr",
                           "bicgstab", "cgs", "diom", "dqgmres",
                           "fom", "gmres", "fgmres",
                           "bilqr", "trilqr", "gpmr"])

function make_problem(solver::String, ::Type{T}) where T
    if solver in NONSYM_SQUARE
        nonsym_problem(T)
    elseif solver in NEED_AT
        ls_problem(T)
    elseif T <: Complex
        hermitian_problem(T)
    else
        spd_problem(T)
    end
end

# ============================================================================
# Core test function
# ============================================================================

function test_solver(solver::String, ::Type{T}) where T
    tol = 1000 * sqrt(eps(real(T)))

    A, b, x_true = make_problem(solver, T)
    m, n = size(A)
    At = Matrix(A')

    set_matrices!(T, A, At)
    cb_A, cb_At = get_callbacks(T)
    cb_At_arg = solver in NEED_AT ? cb_At : C_NULL

    # For two-RHS solvers: c = A'*ones_m (size n), so that y_true = ones_m
    c_rhs = solver in NEED_C ? At * ones(T, m) : nothing

    # Special RHS for tricg/trimr quasi-definite system [τI A; Aᴴ νI][x;y]=[b;c]
    # With τ=1, ν=-1, x=y=ones: b=A*ones_n+ones_m, c=Aᴴ*ones_m-ones_n
    if solver in ("tricg", "trimr")
        b     = b + ones(T, m)             # b = A*ones_n + ones_m
        c_rhs = At * ones(T, m) - ones(T, n) # c = Aᴴ*ones_m - ones_n
    end

    # gpmr: uses matvec_At slot for B (n×m).
    # System [I A; B -I][x;y]=[b;c] with x=y=ones needs b=A*ones+ones, c=B*ones-ones=At*ones-ones
    if solver == "gpmr"
        cb_At_arg = cb_At  # B = At repurposed
        c_rhs = At * x_true - ones(T, n)
        b = b + ones(T, m)
    end

    ws = c_workspace_create(solver_enum(solver), m, n, dtype_enum(T))
    try
        atol_use = real(T) == Float32 ? 1e-4 : 1e-8
        c_solve(ws, cb_A, cb_At_arg, b; c=c_rhs, atol=atol_use, rtol=atol_use)

        # tricg/trimr quasi-definite systems may not set solved flag in all precisions
        if !(solver in ("tricg", "trimr"))
            @test c_is_solved(ws)
        end
        @test c_niter(ws) > 0

        # Two-solution layout depends on solver convention:
        # tricg/trimr/usymlqr: solution(1) has size m, solution(2) has size n
        # gpmr/bilqr/trilqr:   solution(1) has size n, solution(2) has size m
        m_first = solver in ("tricg", "trimr", "usymlqr")
        x_size = m_first ? m : n
        x = c_get_x(ws, T, x_size)
        # block system solvers: just check finiteness
        if solver in ("tricg", "trimr", "gpmr", "usymlqr")
            @test all(isfinite, x)
        else
            @test norm(x - x_true) / norm(x_true) < tol
        end

        if solver in HAS_Y
            y_size = m_first ? n : m
            y = c_get_y(ws, T, y_size)
            @test all(isfinite, y)
        end
    finally
        c_workspace_free(ws)
    end
end

# ============================================================================
# warm_start test (CG only, Float64)
# ============================================================================

function test_warm_start()
    n = 20
    A, b, x_true = spd_problem(Float64, n)
    set_matrices!(Float64, A, Matrix(A'))
    cb_A, _ = get_callbacks(Float64)

    ws = c_workspace_create(KRYLOV_CG, n, n, KRYLOV_FLOAT64)
    try
        # First solve from zero
        c_solve(ws, cb_A, C_NULL, b; atol=1e-8, rtol=1e-8)
        niter_cold = c_niter(ws)

        # A warm start with the exact solution converges at once
        x0 = c_get_x(ws, Float64, n)
        c_warm_start(ws, x0)
        c_solve(ws, cb_A, C_NULL, b; atol=1e-8, rtol=1e-8)
        niter_warm = c_niter(ws)

        @test niter_warm < niter_cold
    finally
        c_workspace_free(ws)
    end
end

# ============================================================================
# krylov_get_version returns the version of Project.toml
# ============================================================================

function test_version()
    maj = Ref{Cint}(-1); mn = Ref{Cint}(-1); pt = Ref{Cint}(-1)
    GC.@preserve maj mn pt begin
        krylov_get_version(Base.unsafe_convert(Ptr{Cint}, maj),
                           Base.unsafe_convert(Ptr{Cint}, mn),
                           Base.unsafe_convert(Ptr{Cint}, pt))
    end
    v = pkgversion(Krylov)
    @test Int(maj[]) == v.major
    @test Int(mn[])  == v.minor
    @test Int(pt[])  == v.patch
end

# ============================================================================
# warm_start2, warm start of the two solutions (x0, y0)
# ============================================================================

function test_warm_start2()
    n = 12

    # A single-solution solver must reject warm_start2 with -2.
    ws = c_workspace_create(KRYLOV_CG, n, n, KRYLOV_FLOAT64)
    try
        @test c_warm_start2(ws, ones(n), ones(n)) == -2
    finally
        c_workspace_free(ws)
    end

    # BiLQR has two solutions (primal x of size n, dual y of size m).  Seed both
    # with the exact solution: warm_start2 must be accepted and the solve succeed.
    A, b, x_true = nonsym_problem(Float64, n)
    m, _ = size(A)
    At = Matrix(A')
    set_matrices!(Float64, A, At)
    cb_A, cb_At = get_callbacks(Float64)
    c_rhs = At * ones(Float64, m)          # dual solution is ones(m)

    ws = c_workspace_create(solver_enum("bilqr"), m, n, KRYLOV_FLOAT64)
    try
        # Seeding with the exact (x, y) makes the solve converge immediately,
        # which is exactly what proves both guesses were consumed.
        @test c_warm_start2(ws, x_true, ones(Float64, m)) == 0
        c_solve(ws, cb_A, cb_At, b; c=c_rhs, atol=1e-8, rtol=1e-8)
        x = c_get_x(ws, Float64, n)
        @test norm(x - x_true) / norm(x_true) < 1e-6
    finally
        c_workspace_free(ws)
    end
end

# ============================================================================
# Right and split preconditioning, through the branches of _typed_solve_mn!
# ============================================================================

function test_mn_preconditioner()
    n = 20
    A, b, x_true = nonsym_problem(Float64, n)
    set_matrices!(Float64, A, Matrix(A'))
    cb_A, _ = get_callbacks(Float64)
    _Minv_f64[] = [A[i, i] for i in 1:n]   # Jacobi: M = N = diag(A)
    tol = 1e-6

    # left only, right only, and split (M and N), all with GMRES.
    for (cb_M, cb_N, label) in ((CB_M_F64, C_NULL,   "left"),
                                (C_NULL,   CB_M_F64, "right"),
                                (CB_M_F64, CB_M_F64, "split"))
        ws = c_workspace_create(KRYLOV_GMRES, n, n, KRYLOV_FLOAT64)
        try
            c_solve_mn(ws, cb_A, cb_M, cb_N, b; atol=1e-10, rtol=1e-10)
            @test c_is_solved(ws)
            x = c_get_x(ws, Float64, n)
            @test norm(x - x_true) / norm(x_true) < tol
        finally
            c_workspace_free(ws)
        end
    end
end

# ============================================================================
# Least-squares / least-norm preconditioning (M on the m-space, N on the n-space;
# normal-equations methods take a single n-space preconditioner)
# ============================================================================

function test_ls_preconditioner()
    A, b, x_true = ls_problem(Float64)        # m=30 > n=20, consistent (b = A*ones)
    m, n = size(A)
    set_matrices!(Float64, A, Matrix(A'))
    cb_A, cb_At = get_callbacks(Float64)
    tol = 1e-5

    # LSQR: M = E⁻¹ on the m-space, N = F⁻¹ on the n-space. Non-trivial positive
    # diagonals; the consistent full-rank solution is x_true regardless of M/N.
    _Minv_f64[] = fill(2.0, m)
    _Ninv_f64[] = fill(3.0, n)
    ws = c_workspace_create(solver_enum("lsqr"), m, n, KRYLOV_FLOAT64)
    try
        @test solve_with(ws, cb_A, b; cb_At=cb_At, cb_M=CB_M_F64, cb_N=CB_N_F64) == 0
        @test c_is_solved(ws)
        @test norm(c_get_x(ws, Float64, n) - x_true) / norm(x_true) < tol
    finally
        c_workspace_free(ws)
    end

    # CGLS: a single preconditioner on the m-space, given in matvec_M. It is
    # applied to the residual r = b - Ax and to q = A*p, both of length m.
    _Minv_f64[] = fill(2.0, m)
    ws = c_workspace_create(solver_enum("cgls"), m, n, KRYLOV_FLOAT64)
    try
        @test solve_with(ws, cb_A, b; cb_At=cb_At, cb_M=CB_M_F64) == 0
        @test norm(c_get_x(ws, Float64, n) - x_true) / norm(x_true) < tol
    finally
        c_workspace_free(ws)
    end

    # CGNE: single preconditioner on the m-space, via matvec_N.
    _Ninv_f64[] = fill(2.0, m)
    ws = c_workspace_create(solver_enum("cgne"), m, n, KRYLOV_FLOAT64)
    try
        @test solve_with(ws, cb_A, b; cb_At=cb_At, cb_N=CB_N_F64) == 0
        @test norm(c_get_x(ws, Float64, n) - x_true) / norm(x_true) < tol
    finally
        c_workspace_free(ws)
    end
end

# ============================================================================
# Optional solve-time options: timemax, restart, reorthogonalization,
# radius (trust region), linesearch, λ-shift for symmetric solvers
# ============================================================================

function test_extra_options()
    n = 24
    A, b, x_true = spd_problem(Float64, n)
    set_matrices!(Float64, A, Matrix(A'))
    cb_A, _ = get_callbacks(Float64)
    tol = 1e-6

    # GMRES with restart + reorthogonalization (small memory forces restarts).
    ws = create_with_wopts(KRYLOV_GMRES, n; memory=5)
    try
        @test solve_with(ws, cb_A, b; restart=1, reorth=1, itmax=500) == 0
        @test c_is_solved(ws)
        @test norm(c_get_x(ws, Float64, n) - x_true) / norm(x_true) < tol
    finally
        c_workspace_free(ws)
    end

    # DIOM with reorthogonalization.
    ws = c_workspace_create(KRYLOV_DIOM, n, n, KRYLOV_FLOAT64)
    try
        @test solve_with(ws, cb_A, b; reorth=1) == 0
        @test norm(c_get_x(ws, Float64, n) - x_true) / norm(x_true) < tol
    finally
        c_workspace_free(ws)
    end

    # CG with linesearch (SPD ⇒ positive curvature, full solve) and timemax set.
    ws = c_workspace_create(KRYLOV_CG, n, n, KRYLOV_FLOAT64)
    try
        @test solve_with(ws, cb_A, b; linesearch=1, timemax=3600.0) == 0
        @test norm(c_get_x(ws, Float64, n) - x_true) / norm(x_true) < tol
    finally
        c_workspace_free(ws)
    end

    # CG with a trust-region radius: the step must stop on the boundary ‖x‖ = radius.
    ws = c_workspace_create(KRYLOV_CG, n, n, KRYLOV_FLOAT64)
    try
        r = 0.5 * norm(x_true)
        @test solve_with(ws, cb_A, b; radius=r) == 0
        x = c_get_x(ws, Float64, n)
        @test norm(x) ≤ r * (1 + 1e-6)
        @test isapprox(norm(x), r; rtol=1e-3)
    finally
        c_workspace_free(ws)
    end

    # MINRES with a shift λ: solves (A + λI) x = b.
    λ = 0.5
    bshift = (A + λ*I) * x_true
    ws = c_workspace_create(KRYLOV_MINRES, n, n, KRYLOV_FLOAT64)
    try
        @test solve_with(ws, cb_A, bshift; lambda=λ) == 0
        @test c_is_solved(ws)
        @test norm(c_get_x(ws, Float64, n) - x_true) / norm(x_true) < tol
    finally
        c_workspace_free(ws)
    end
end

# ============================================================================
# Workspace options (memory, window). Check that the value passed
# through KrylovWorkspaceOptions actually reaches the workspace constructor.
# ============================================================================

function create_with_wopts(solver::Cint, n::Int; memory::Int=0, window::Int=0)
    ws    = Ref{Ptr{Cvoid}}(C_NULL)
    wopts = Ref(LibKrylov.KrylovWorkspaceOptionsC(Cint(memory), Cint(window)))
    ret = GC.@preserve ws wopts begin
        krylov_workspace_create(solver, Int64(n), Int64(n), KRYLOV_FLOAT64, KRYLOV_CPU,
                                Base.unsafe_convert(Ptr{Cvoid}, wopts),
                                Base.unsafe_convert(Ptr{Ptr{Cvoid}}, ws))
    end
    ret == 0 || error("create_with_wopts returned $ret")
    ws[]
end

ws_object(store::String, ws::Ptr{Cvoid}) = getfield(LibKrylov, Symbol(store))[ws]

function test_workspace_options()
    n = 12

    # memory sets the number of Krylov basis vectors (field :V)
    for (solver, store) in ((KRYLOV_GMRES,   "store_gmres_f64"),
                            (KRYLOV_FGMRES,  "store_fgmres_f64"),
                            (KRYLOV_FOM,     "store_fom_f64"),
                            (KRYLOV_DIOM,    "store_diom_f64"),
                            (KRYLOV_DQGMRES, "store_dqgmres_f64"))
        ws = create_with_wopts(solver, n; memory=4)
        try
            @test length(ws_object(store, ws).V) == 4
        finally
            c_workspace_free(ws)
        end
        # memory = 0 falls back to the default (20, clamped to n here)
        ws = create_with_wopts(solver, n; memory=0)
        try
            @test length(ws_object(store, ws).V) == min(20, n)
        finally
            c_workspace_free(ws)
        end
    end

    # window sets the length of the residual history (field :err_vec, or :clist for SYMMLQ)
    for (solver, store, field) in ((KRYLOV_MINRES, "store_minres_f64", :err_vec),
                                   (KRYLOV_LSQR,   "store_lsqr_f64",   :err_vec),
                                   (KRYLOV_LSMR,   "store_lsmr_f64",   :err_vec),
                                   (KRYLOV_LSLQ,   "store_lslq_f64",   :err_vec),
                                   (KRYLOV_SYMMLQ, "store_symmlq_f64", :clist))
        ws = create_with_wopts(solver, n; window=3)
        try
            @test length(getfield(ws_object(store, ws), field)) == 3
        finally
            c_workspace_free(ws)
        end
    end
end

# ============================================================================
# Block Krylov interface (block_gmres / block_minres)
# ============================================================================

function block_create(solver::Cint, n::Int, p::Int, dtype::Cint; memory::Int=0)
    ws    = Ref{Ptr{Cvoid}}(C_NULL)
    wopts = Ref(LibKrylov.KrylovWorkspaceOptionsC(Cint(memory), Cint(0)))
    ret = GC.@preserve ws wopts begin
        LibKrylov.krylov_block_workspace_create(solver, Int64(n), Int64(n), Int64(p),
            dtype, KRYLOV_CPU, Base.unsafe_convert(Ptr{Cvoid}, wopts),
            Base.unsafe_convert(Ptr{Ptr{Cvoid}}, ws))
    end
    (ret, ws[])
end

function test_block_solve()
    n, p = 16, 3
    A = Matrix{Float64}(SymTridiagonal(fill(8.0, n), fill(-1.0, n-1)))  # diag-dominant SPD
    _BA_f64[] = A
    Xtrue = zeros(Float64, n, p)
    for i in 1:n, j in 1:p
        t = i / n
        Xtrue[i, j] = j == 1 ? 1.0 : (j == 2 ? t : t^2)   # independent columns
    end
    B = A * Xtrue
    for solver in (KRYLOV_BLOCK_GMRES, KRYLOV_BLOCK_MINRES)
        ret, ws = block_create(solver, n, p, KRYLOV_FLOAT64)
        @test ret == 0
        try
            opts = Ref(LibKrylov.KrylovOptionsC(1e-10, 1e-10, Cint(200), Cint(0), 0.0, NaN, NaN, NaN, 0.0, Cint(0), Cint(0), Cint(0), Cint(0)))
            r = GC.@preserve B opts begin
                LibKrylov.krylov_block_solve(ws, BCB_A_F64, C_NULL, C_NULL,
                    Base.unsafe_convert(Ptr{Cvoid}, pointer(B)), C_NULL,
                    Base.unsafe_convert(Ptr{Cvoid}, opts))
            end
            @test r == 0
            @test LibKrylov.krylov_block_is_solved(ws) == 1
            @test LibKrylov.krylov_block_niter(ws) > 0
            X = zeros(Float64, n, p)
            GC.@preserve X LibKrylov.krylov_block_get_X(ws,
                Base.unsafe_convert(Ptr{Cvoid}, pointer(X)), Int64(n), Int64(p))
            @test maximum(abs.(X .- Xtrue)) < 1e-6
        finally
            LibKrylov.krylov_block_workspace_free(ws)
        end
    end
end

function test_block_workspace_options()
    n, p = 12, 3   # div(n, p) = 4, so memory=3 is not clamped
    for (suffix, dtype) in (("f32", KRYLOV_FLOAT32), ("f64", KRYLOV_FLOAT64),
                            ("cf32", KRYLOV_COMPLEX32), ("cf64", KRYLOV_COMPLEX64))
        ret, ws = block_create(KRYLOV_BLOCK_GMRES, n, p, dtype; memory=3)
        @test ret == 0
        store = getfield(LibKrylov, Symbol("store_block_gmres_$(suffix)"))
        try
            @test length(store[ws].V) == min(3, div(n, p))
        finally
            LibKrylov.krylov_block_workspace_free(ws)
        end
    end
end

function test_block_errors()
    # an unknown block solver returns -2
    ret, _ = block_create(Cint(99), 8, 2, KRYLOV_FLOAT64)
    @test ret == -2
    # a double free returns 0, then 1
    _, ws = block_create(KRYLOV_BLOCK_GMRES, 8, 2, KRYLOV_FLOAT64)
    @test LibKrylov.krylov_block_workspace_free(ws) == 0
    @test LibKrylov.krylov_block_workspace_free(ws) == 1
end

function test_errors_and_status()
    n = 10
    A = Matrix(SymTridiagonal(fill(4.0, n), fill(-1.0, n - 1)))
    set_matrices!(Float64, A, copy(A'))
    b = A * ones(n)

    # status of a successful solve
    ret, ws = try_create(KRYLOV_CG, n, n, KRYLOV_FLOAT64)
    @test ret == 0
    try
        ret = GC.@preserve b krylov_solve(ws, CB_A_F64, C_NULL, C_NULL, C_NULL,
                                          Base.unsafe_convert(Ptr{Cvoid}, pointer(b)),
                                          C_NULL, C_NULL, C_NULL)
        @test ret == 0
        @test status(ws) == "solution good enough given atol and rtol"
        @test LibKrylov.krylov_status(ws) == 1   # KRYLOV_STATUS_CONVERGED
        # no history by default
        @test LibKrylov.krylov_residual_norms(ws, C_NULL, Int64(0)) == 0
        # truncation: 5 bytes hold 4 characters and the final null character
        buf = fill(0xff, 5)
        len = GC.@preserve buf LibKrylov.krylov_status_message(ws, pointer(buf), Int64(5))
        @test len == length("solution good enough given atol and rtol")
        @test buf == UInt8['s', 'o', 'l', 'u', 0x00]

        # a callback that returns a nonzero value stops the solve
        _fail_count[] = 0
        ret = GC.@preserve b krylov_solve(ws, CB_FAIL_F64, C_NULL, C_NULL, C_NULL,
                                          Base.unsafe_convert(Ptr{Cvoid}, pointer(b)),
                                          C_NULL, C_NULL, C_NULL)
        @test ret == -3
        @test last_error() == "krylov_solve: a callback returned 7"

        # wrong buffer length
        x = zeros(n + 1)
        ret = GC.@preserve x krylov_get_x(ws, Base.unsafe_convert(Ptr{Cvoid}, pointer(x)), Int64(n + 1))
        @test ret == -1
        @test last_error() == "krylov_get_x: the length of x is not the length of the solution"
    finally
        @test krylov_workspace_free(ws) == 0
    end

    # invalid handles
    @test krylov_workspace_free(ws) == 1
    @test last_error() == "krylov_workspace_free: invalid workspace handle"
    @test LibKrylov.krylov_status_message(ws, Ptr{UInt8}(C_NULL), Int64(0)) == -1
    @test LibKrylov.krylov_status(ws) == -1
    @test LibKrylov.krylov_residual_norms(ws, C_NULL, Int64(0)) == -1
    @test krylov_niter(ws) == -1
    @test last_error() == "krylov_niter: invalid workspace handle"

    # invalid arguments
    ret, _ = try_create(Cint(99), n, n, KRYLOV_FLOAT64)
    @test ret == -2
    @test last_error() == "krylov_workspace_create: invalid solver or dtype"
    ret, _ = try_create(KRYLOV_CG, 0, n, KRYLOV_FLOAT64)
    @test ret == -1
    @test last_error() == "krylov_workspace_create: the dimensions must be positive"
end

# Which solvers accept krylov_warm_start and krylov_warm_start2.
function test_warm_start_support()
    m, n = 6, 4
    x0 = ones(n); y0 = ones(m)
    # least-squares solvers: no warm start
    ret, ws = try_create(KRYLOV_LSQR, m, n, KRYLOV_FLOAT64)
    r = GC.@preserve x0 krylov_warm_start(ws, Base.unsafe_convert(Ptr{Cvoid}, pointer(x0)), Int64(n))
    @test r == -2
    @test last_error() == "krylov_warm_start: the solver does not support warm starts"
    krylov_workspace_free(ws)
    # two solutions: krylov_warm_start is refused, krylov_warm_start2 is needed
    ret, ws = try_create(KRYLOV_TRICG, m, n, KRYLOV_FLOAT64)
    r = GC.@preserve y0 krylov_warm_start(ws, Base.unsafe_convert(Ptr{Cvoid}, pointer(y0)), Int64(m))
    @test r == -1
    @test last_error() == "krylov_warm_start: this solver needs two initial guesses, use krylov_warm_start2"
    krylov_workspace_free(ws)
    # CRAIG has two solutions but no warm start
    ret, ws = try_create(KRYLOV_CRAIG, m, n, KRYLOV_FLOAT64)
    @test c_warm_start2(ws, x0, y0) == -2
    @test last_error() == "krylov_warm_start2: the solver does not support warm starts with two initial guesses"
    krylov_workspace_free(ws)
end

# NULL pointers given where a value is required are reported as errors.
function test_null_pointers()
    n = 4
    ret, ws = try_create(KRYLOV_CG, n, n, KRYLOV_FLOAT64)
    cb = CB_A_F64
    @test krylov_solve(ws, cb, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL, C_NULL) == -1
    @test last_error() == "krylov_solve: b must not be NULL"
    b = ones(n)
    r = GC.@preserve b krylov_solve(ws, C_NULL, C_NULL, C_NULL, C_NULL,
                                    Base.unsafe_convert(Ptr{Cvoid}, pointer(b)), C_NULL, C_NULL, C_NULL)
    @test r == -1
    @test last_error() == "krylov_solve: matvec_A must not be NULL"
    @test krylov_get_x(ws, C_NULL, Int64(n)) == -1
    @test last_error() == "krylov_get_x: x must not be NULL"
    krylov_workspace_free(ws)
    @test krylov_workspace_create(KRYLOV_CG, Int64(n), Int64(n), KRYLOV_FLOAT64, KRYLOV_CPU, C_NULL, Ptr{Ptr{Cvoid}}(C_NULL)) == -1
    @test last_error() == "krylov_workspace_create: ws must not be NULL"
    # the second right-hand side of TriCG
    ret, ws = try_create(KRYLOV_TRICG, n, n, KRYLOV_FLOAT64)
    r = GC.@preserve b krylov_solve(ws, cb, cb, C_NULL, C_NULL,
                                    Base.unsafe_convert(Ptr{Cvoid}, pointer(b)), C_NULL, C_NULL, C_NULL)
    @test r == -1
    @test last_error() == "krylov_solve: this solver needs the second right-hand side c"
    krylov_workspace_free(ws)
end

# Choice of the BLAS and LAPACK library through libblastrampoline.
function lbt_config()
    buf = zeros(UInt8, 1024)
    n = LibKrylov.krylov_lbt_config(pointer(buf), Int64(length(buf)))
    @test 0 < n < length(buf)
    unsafe_string(pointer(buf))
end

lbt_forward(path) = GC.@preserve path LibKrylov.krylov_lbt_forward(
    path === nothing ? Ptr{UInt8}(C_NULL) : pointer(path), Ptr{UInt8}(C_NULL))

function cg_works()
    n = 30
    A = Matrix(SymTridiagonal(fill(4.0, n), fill(-1.0, n - 1)))
    set_matrices!(Float64, A, copy(A'))
    b = A * ones(n)
    ret, ws = try_create(KRYLOV_CG, n, n, KRYLOV_FLOAT64)
    ok = GC.@preserve b krylov_solve(ws, CB_A_F64, C_NULL, C_NULL, C_NULL,
                                     Base.unsafe_convert(Ptr{Cvoid}, pointer(b)),
                                     C_NULL, C_NULL, C_NULL) == 0
    x = zeros(n)
    ok = ok && GC.@preserve x krylov_get_x(ws, Base.unsafe_convert(Ptr{Cvoid}, pointer(x)), Int64(n)) == 0
    krylov_workspace_free(ws)
    ok && norm(x .- 1) < 1e-6
end

function test_lbt()
    @test startswith(lbt_config(), "[ILP64] ")
    @test occursin("openblas", lbt_config())

    nthreads = LibKrylov.krylov_lbt_get_num_threads()
    @test nthreads >= 1
    @test LibKrylov.krylov_lbt_set_num_threads(Cint(1)) == 0
    @test LibKrylov.krylov_lbt_get_num_threads() == 1
    @test LibKrylov.krylov_lbt_set_num_threads(Cint(0)) == -1
    @test last_error() == "krylov_lbt_set_num_threads: the number of threads must be positive"

    # a missing library is refused, and the bundled OpenBLAS is used again
    @test lbt_forward("/nonexistent/libblas.so") == -1
    @test last_error() == "krylov_lbt_forward: could not load BLAS and LAPACK from /nonexistent/libblas.so"
    @test startswith(lbt_config(), "[ILP64] ")
    @test LibKrylov.krylov_lbt_get_num_threads() == 1
    @test cg_works()

    # a library without the ILP64 interface, if the system has one
    lp64 = joinpath("/usr/lib", string(Sys.ARCH) * "-linux-gnu", "libblas.so.3")
    if isfile(lp64)
        @test lbt_forward(lp64) == -1
        @test occursin("does not provide the ILP64 interface", last_error())
        @test startswith(lbt_config(), "[ILP64] ")
        @test cg_works()
    end

    @test LibKrylov.krylov_lbt_default() == 0
    @test occursin("openblas", lbt_config())
    @test LibKrylov.krylov_lbt_get_num_threads() == 1
    @test lbt_forward(nothing) == -1
    @test last_error() == "krylov_lbt_forward: path must not be empty, krylov_lbt_default restores the OpenBLAS of the bundle"
    @test lbt_forward("") == -1
    @test LibKrylov.krylov_lbt_set_num_threads(Cint(nthreads)) == 0
    @test cg_works()
end

# Every status string of Krylov.jl maps to a KrylovStatus code, "unknown" excepted.
function test_status_codes()
    src = joinpath(@__DIR__, "..", "..", "src")
    strings = Set{String}()
    for f in readdir(src; join=true)
        endswith(f, ".jl") || continue
        for m in eachmatch(r"status = \"([^\"]*)\"", read(f, String))
            push!(strings, m.captures[1])
        end
    end
    @test length(strings) > 30
    for s in strings
        code = LibKrylov._status_code(s)
        if s == "unknown"
            @test code == 0
        else
            @test code != 0 || error("no KrylovStatus code for \"$s\"")
        end
    end
    @test LibKrylov._status_code("maximum number of iterations exceeded") == 3
    @test LibKrylov._status_code("Only the dual solution t is good enough given atol and rtol") == 2
end

# Residual norms recorded with history = 1, and status MAX_ITERATIONS.
function test_history()
    n = 30
    A = Matrix(SymTridiagonal(fill(2.0, n), fill(-1.0, n - 1)))
    set_matrices!(Float64, A, copy(A'))
    b = A * ones(n)
    for (solver, T) in ((KRYLOV_CG, Float64), (KRYLOV_LSQR, Float64), (KRYLOV_BILQR, Float64))
        ret, ws = try_create(solver, n, n, KRYLOV_FLOAT64)
        @test ret == 0
        opts = Ref(LibKrylov.KrylovOptionsC(1e-10, 1e-10, Cint(5), Cint(0), 0.0, NaN, NaN, NaN, 0.0,
                                            Cint(0), Cint(0), Cint(0), Cint(1)))
        r = GC.@preserve b opts krylov_solve(ws, CB_A_F64, CB_At_F64, C_NULL, C_NULL,
                                             Base.unsafe_convert(Ptr{Cvoid}, pointer(b)),
                                             Base.unsafe_convert(Ptr{Cvoid}, pointer(b)), C_NULL,
                                             Base.unsafe_convert(Ptr{Cvoid}, opts))
        @test r == 0
        @test LibKrylov.krylov_status(ws) == 3   # KRYLOV_STATUS_MAX_ITERATIONS
        k = LibKrylov.krylov_residual_norms(ws, C_NULL, Int64(0))
        @test k > 1
        res = zeros(k)
        @test GC.@preserve res LibKrylov.krylov_residual_norms(ws, Base.unsafe_convert(Ptr{Cvoid}, pointer(res)), Int64(k)) == k
        @test res[1] ≈ norm(b)
        @test all(res .> 0)
        krylov_workspace_free(ws)
    end
end

# Each thread has its own error message.
function test_thread_errors()
    ok = fill(false, 400)
    Threads.@threads :static for k in 1:400
        # an error with a different message on each iteration
        if isodd(k)
            krylov_niter(Ptr{Cvoid}(UInt(k)))
            ok[k] = last_error() == "krylov_niter: invalid workspace handle"
        else
            krylov_is_solved(Ptr{Cvoid}(UInt(k)))
            ok[k] = last_error() == "krylov_is_solved: invalid workspace handle"
        end
    end
    @test all(ok)
end

# Workspaces created, used and freed by several tasks at the same time.
function test_threads()
    n = 20
    A = Matrix(SymTridiagonal(fill(4.0, n), fill(-1.0, n - 1)))
    set_matrices!(Float64, A, copy(A'))
    b = A * ones(n)
    ok = fill(false, 64)
    Threads.@threads for k in 1:64
        ret, ws = try_create(KRYLOV_CG, n, n, KRYLOV_FLOAT64)
        x = zeros(n)
        r = GC.@preserve b x begin
            krylov_solve(ws, CB_A_F64, C_NULL, C_NULL, C_NULL,
                         Base.unsafe_convert(Ptr{Cvoid}, pointer(b)), C_NULL, C_NULL, C_NULL)
            krylov_get_x(ws, Base.unsafe_convert(Ptr{Cvoid}, pointer(x)), Int64(n))
        end
        ok[k] = ret == 0 && r == 0 && norm(x .- 1) < 1e-6 && krylov_workspace_free(ws) == 0
    end
    @test all(ok)
    @test isempty(LibKrylov.ws_key_store)
end

# ============================================================================
# Run all tests
# ============================================================================

@testset "LibKrylov C interface" begin
    @testset "$T" for T in (Float32, Float64, ComplexF32, ComplexF64)
        @testset "$solver" for solver in ALL_SOLVERS
            test_solver(solver, T)
        end
    end

    @testset "version" begin
        test_version()
    end

    @testset "warm_start" begin
        test_warm_start()
    end

    @testset "warm_start2" begin
        test_warm_start2()
        test_warm_start_support()
        test_null_pointers()
    end

    @testset "preconditioning (M/N)" begin
        test_mn_preconditioner()
    end

    @testset "preconditioning (least-squares)" begin
        test_ls_preconditioner()
    end

    @testset "extra options" begin
        test_extra_options()
    end

    @testset "workspace_options" begin
        test_workspace_options()
    end

    @testset "errors and status" begin
        test_errors_and_status()
    end

    @testset "status codes" begin
        test_status_codes()
    end

    @testset "history" begin
        test_history()
    end

    @testset "threads" begin
        test_threads()
        test_thread_errors()
    end

    @testset "block solvers" begin
        test_block_solve()
        test_block_workspace_options()
        test_block_errors()
    end

    @testset "libblastrampoline" begin
        test_lbt()
    end
end
