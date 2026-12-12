# Wrappers that turn the C callbacks into Julia linear operators.
#
# A callback computes y = A * x, y = Aᴴ * x or y = M⁻¹ * x and returns 0 on
# success (see KrylovMatvec in krylov.h):
#
#   int matvec(const void *x, void *y, void *userdata);
#   int block_matvec(const void *X, void *Y, int64_t p, void *userdata);
#
# A nonzero return value stops the solve: it is turned into a CallbackError,
# which krylov_solve reports with the return code -3.

# Raised when a callback returns a nonzero value.
struct CallbackError <: Exception
  code :: Cint
end

@inline function _check_callback(r::Cint)
  r == 0 || throw(CallbackError(r))
  return nothing
end

# ---------------------------------------------------------------------------
# COperator: the operator A, with its adjoint when matvec_At is given
# ---------------------------------------------------------------------------
struct COperator{T}
  m        :: Int
  n        :: Int
  fptr     :: Ptr{Cvoid}   # y = A * x
  fptr_t   :: Ptr{Cvoid}   # y = Aᴴ * x (C_NULL if not given)
  userdata :: Ptr{Cvoid}
end

Base.size(op::COperator)         = (op.m, op.n)
Base.size(op::COperator, d::Int) = d == 1 ? op.m : op.n
Base.eltype(::COperator{T}) where T = T

function LinearAlgebra.mul!(y::AbstractVector{T}, op::COperator{T}, x::AbstractVector{T}) where T
  GC.@preserve x y begin
    xptr = Base.unsafe_convert(Ptr{Cvoid}, pointer(x))
    yptr = Base.unsafe_convert(Ptr{Cvoid}, pointer(y))
    _check_callback(ccall(op.fptr, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), xptr, yptr, op.userdata))
  end
  return y
end

# Adjoint, used by the solvers that apply Aᴴ
struct COperatorAdjoint{T}
  op :: COperator{T}
end

Base.size(ot::COperatorAdjoint)         = (ot.op.n, ot.op.m)
Base.size(ot::COperatorAdjoint, d::Int) = d == 1 ? ot.op.n : ot.op.m
Base.eltype(::COperatorAdjoint{T}) where T = T

LinearAlgebra.adjoint(op::COperator{T}) where T = COperatorAdjoint{T}(op)
LinearAlgebra.adjoint(ot::COperatorAdjoint{T}) where T = ot.op

function LinearAlgebra.mul!(y::AbstractVector{T}, ot::COperatorAdjoint{T}, x::AbstractVector{T}) where T
  ot.op.fptr_t != C_NULL || throw(ArgumentError("this solver needs matvec_At"))
  GC.@preserve x y begin
    xptr = Base.unsafe_convert(Ptr{Cvoid}, pointer(x))
    yptr = Base.unsafe_convert(Ptr{Cvoid}, pointer(y))
    _check_callback(ccall(ot.op.fptr_t, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), xptr, yptr, ot.op.userdata))
  end
  return y
end

# ---------------------------------------------------------------------------
# CPreconditioner: the callback applies the inverse, y = M⁻¹ * x, so it is
# used with mul! (Krylov.jl is called with ldiv = false).
# ---------------------------------------------------------------------------
struct CPreconditioner{T}
  n        :: Int
  fptr     :: Ptr{Cvoid}
  userdata :: Ptr{Cvoid}
end

Base.size(p::CPreconditioner)         = (p.n, p.n)
Base.size(p::CPreconditioner, d::Int) = p.n
Base.eltype(::CPreconditioner{T}) where T = T

function LinearAlgebra.mul!(y::AbstractVector{T}, p::CPreconditioner{T}, x::AbstractVector{T}) where T
  GC.@preserve x y begin
    xptr = Base.unsafe_convert(Ptr{Cvoid}, pointer(x))
    yptr = Base.unsafe_convert(Ptr{Cvoid}, pointer(y))
    _check_callback(ccall(p.fptr, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Ptr{Cvoid}), xptr, yptr, p.userdata))
  end
  return y
end

# ---------------------------------------------------------------------------
# CBlockOperator: block callback of block_gmres and block_minres, applied to
# a column-major block of p columns. Also used for the preconditioners.
# ---------------------------------------------------------------------------
struct CBlockOperator{T}
  m        :: Int
  n        :: Int
  fptr     :: Ptr{Cvoid}
  userdata :: Ptr{Cvoid}
end

Base.size(op::CBlockOperator)         = (op.m, op.n)
Base.size(op::CBlockOperator, d::Int) = d == 1 ? op.m : op.n
Base.eltype(::CBlockOperator{T}) where T = T

function LinearAlgebra.mul!(Y::AbstractMatrix{T}, op::CBlockOperator{T}, X::AbstractMatrix{T}) where T
  p = Int64(size(X, 2))
  GC.@preserve X Y begin
    xptr = Base.unsafe_convert(Ptr{Cvoid}, pointer(X))
    yptr = Base.unsafe_convert(Ptr{Cvoid}, pointer(Y))
    _check_callback(ccall(op.fptr, Cint, (Ptr{Cvoid}, Ptr{Cvoid}, Int64, Ptr{Cvoid}), xptr, yptr, p, op.userdata))
  end
  return Y
end
