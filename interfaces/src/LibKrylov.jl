module LibKrylov

using LinearAlgebra
using Krylov

# Krylov.jl version compiled into this library (the KRYLOV_VERSION_* constants
# of the headers, and krylov_get_version at run time).
const _KRYLOV_VERSION = pkgversion(Krylov)

# Protects the workspace tables of c_stores.jl and the error messages.
# Solves run outside of the lock, so solves on different workspaces can run
# in parallel.
const _lock = ReentrantLock()

include("c_enums.jl")
include("c_operator.jl")
include("c_stores.jl")   # typed workspace tables and dispatch functions (generated)

# ---------------------------------------------------------------------------
# Signatures of the exported functions, read by scripts/generate_header.jl to
# write krylov.h and krylov.f90. Each entry: (name, C return type, [(argument, C type), ...]).
# ---------------------------------------------------------------------------
const function_sigs = Tuple{String, String, Vector{Tuple{String,String}}}[]

macro export_sig(name, ret, args...)
  arg_pairs = [(string(a.args[1]), string(a.args[2])) for a in args]
  push!(function_sigs, (string(name), string(ret), arg_pairs))
  esc(:(nothing))
end

# ---------------------------------------------------------------------------
# Error reporting
# ---------------------------------------------------------------------------
# Last error message of each thread, keyed by Threads.threadid().
const _last_error = Dict{Int, String}()

function _set_error(fname::String, msg::String)
  tid = Threads.threadid()
  lock(_lock)
  try
    _last_error[tid] = fname * ": " * msg
  finally
    unlock(_lock)
  end
  return nothing
end

# Message of an exception caught at the C boundary. Only concrete types are
# used, so that the function is compatible with --trim=safe.
function _error_message(e)::String
  if e isa CallbackError
    return "a callback returned " * string(e.code)
  elseif e isa DimensionMismatch
    msg = e.msg
    return msg isa String ? msg : "dimension mismatch"
  elseif e isa ArgumentError
    msg = e.msg
    return msg isa String ? msg : "invalid argument"
  elseif e isa BoundsError
    return "out-of-bounds access, check the sizes given to the library"
  elseif e isa OutOfMemoryError
    return "out of memory"
  else
    return "internal error"
  end
end

# Records the error and returns -3 for a callback error, -1 otherwise.
function _fail(fname::String, e)::Cint
  _set_error(fname, _error_message(e))
  return e isa CallbackError ? Cint(-3) : Cint(-1)
end

const _INVALID_HANDLE = "invalid workspace handle"

# Copies the string s into buf (at most len bytes, including the final NUL)
# and returns the length of s, as snprintf does.
function _copy_string(s::String, buf::Ptr{UInt8}, len::Int64)::Int64
  n = ncodeunits(s)
  if buf != C_NULL && len > 0
    k = min(n, Int(len) - 1)
    GC.@preserve s unsafe_copyto!(buf, pointer(s), k)
    unsafe_store!(buf, 0x00, k + 1)
  end
  return Int64(n)
end

# Raises an error for a NULL pointer given where a value is required.
_require(ptr::Ptr, msg::String) = ptr == C_NULL && throw(ArgumentError(msg))

_check_sizes(m::Int64, n::Int64) =
  (m > 0 && n > 0) || throw(ArgumentError("the dimensions must be positive"))

# ---------------------------------------------------------------------------
# Version and options
# ---------------------------------------------------------------------------
@export_sig krylov_get_version "void" (major, "int*") (minor, "int*") (patch, "int*")

Base.@ccallable function krylov_get_version(major::Ptr{Cint}, minor::Ptr{Cint}, patch::Ptr{Cint})::Cvoid
  unsafe_store!(major, Cint(_KRYLOV_VERSION.major))
  unsafe_store!(minor, Cint(_KRYLOV_VERSION.minor))
  unsafe_store!(patch, Cint(_KRYLOV_VERSION.patch))
  nothing
end

@export_sig krylov_default_workspace_options "KrylovWorkspaceOptions"

Base.@ccallable function krylov_default_workspace_options()::KrylovWorkspaceOptionsC
  KrylovWorkspaceOptionsC(Cint(0), Cint(0))
end

@export_sig krylov_default_options "KrylovOptions"

Base.@ccallable function krylov_default_options()::KrylovOptionsC
  _default_options()
end

@export_sig krylov_last_error "int64_t" (buf, "char*") (len, "int64_t")

Base.@ccallable function krylov_last_error(buf::Ptr{UInt8}, len::Int64)::Int64
  tid = Threads.threadid()
  lock(_lock)
  msg = try
    get(_last_error, tid, "")
  finally
    unlock(_lock)
  end
  _copy_string(msg, buf, len)
end

# ---------------------------------------------------------------------------
# Workspaces
# ---------------------------------------------------------------------------
@export_sig krylov_workspace_create "int" (solver, "KrylovSolverType") (m, "int64_t") (n, "int64_t") (dtype, "KrylovDataType") (device, "KrylovDeviceType") (wopts, "const KrylovWorkspaceOptions*") (ws, "KrylovWorkspace**")

Base.@ccallable function krylov_workspace_create(solver::Cint, m::Int64, n::Int64, dtype::Cint, device::Cint,
                                                 wopts_ptr::Ptr{Cvoid}, ws_out::Ptr{Ptr{Cvoid}})::Cint
  try
    _require(ws_out, "ws must not be NULL")
    _check_sizes(m, n)
    if device != 0
      _set_error("krylov_workspace_create", "invalid device")
      return Cint(-2)
    end
    wopts = wopts_ptr == C_NULL ? KrylovWorkspaceOptionsC(Cint(0), Cint(0)) :
                                  unsafe_load(Ptr{KrylovWorkspaceOptionsC}(wopts_ptr))
    r = _do_create!(solver, m, n, dtype, wopts, ws_out)
    r == -2 && _set_error("krylov_workspace_create", "invalid solver or dtype")
    r
  catch e
    _fail("krylov_workspace_create", e)
  end
end

@export_sig krylov_solve "int" (ws, "KrylovWorkspace*") (matvec_A, "KrylovMatvec") (matvec_At, "KrylovMatvec") (matvec_M, "KrylovMatvec") (matvec_N, "KrylovMatvec") (b, "const void*") (c, "const void*") (userdata, "void*") (opts, "const KrylovOptions*")

Base.@ccallable function krylov_solve(ws_ptr::Ptr{Cvoid}, fptr_A::Ptr{Cvoid}, fptr_At::Ptr{Cvoid},
                                      fptr_M::Ptr{Cvoid}, fptr_N::Ptr{Cvoid}, b_ptr::Ptr{Cvoid},
                                      c_ptr::Ptr{Cvoid}, userdata::Ptr{Cvoid}, opts_ptr::Ptr{Cvoid})::Cint
  try
    _require(fptr_A, "matvec_A must not be NULL")
    _require(b_ptr, "b must not be NULL")
    r = _do_solve!(ws_ptr, fptr_A, fptr_At, fptr_M, fptr_N, b_ptr, c_ptr, userdata, opts_ptr)
    r == -1 && _set_error("krylov_solve", _INVALID_HANDLE)
    r
  catch e
    _fail("krylov_solve", e)
  end
end

@export_sig krylov_get_x "int" (ws, "KrylovWorkspace*") (x, "void*") (nx, "int64_t")

Base.@ccallable function krylov_get_x(ws_ptr::Ptr{Cvoid}, x_ptr::Ptr{Cvoid}, nx::Int64)::Cint
  try
    _require(x_ptr, "x must not be NULL")
    r = _do_get_x!(ws_ptr, x_ptr, nx)
    r == -1 && _set_error("krylov_get_x", _INVALID_HANDLE)
    r
  catch e
    _fail("krylov_get_x", e)
  end
end

@export_sig krylov_get_y "int" (ws, "KrylovWorkspace*") (y, "void*") (ny, "int64_t")

Base.@ccallable function krylov_get_y(ws_ptr::Ptr{Cvoid}, y_ptr::Ptr{Cvoid}, ny::Int64)::Cint
  try
    _require(y_ptr, "y must not be NULL")
    r = _do_get_y!(ws_ptr, y_ptr, ny)
    r == -1 && _set_error("krylov_get_y", _INVALID_HANDLE)
    r == -2 && _set_error("krylov_get_y", "the solver has a single solution")
    r
  catch e
    _fail("krylov_get_y", e)
  end
end

@export_sig krylov_is_solved    "int"    (ws, "KrylovWorkspace*")
@export_sig krylov_niter        "int"    (ws, "KrylovWorkspace*")
@export_sig krylov_elapsed_time "double" (ws, "KrylovWorkspace*")

Base.@ccallable function krylov_is_solved(ws_ptr::Ptr{Cvoid})::Cint
  r = _do_is_solved(ws_ptr)
  r == -1 && _set_error("krylov_is_solved", _INVALID_HANDLE)
  r
end

Base.@ccallable function krylov_niter(ws_ptr::Ptr{Cvoid})::Cint
  r = _do_niter(ws_ptr)
  r == -1 && _set_error("krylov_niter", _INVALID_HANDLE)
  r
end

Base.@ccallable function krylov_elapsed_time(ws_ptr::Ptr{Cvoid})::Cdouble
  r = _do_elapsed_time(ws_ptr)
  r == -1.0 && _set_error("krylov_elapsed_time", _INVALID_HANDLE)
  r
end

@export_sig krylov_status "int" (ws, "KrylovWorkspace*")

Base.@ccallable function krylov_status(ws_ptr::Ptr{Cvoid})::Cint
  if _ws_key(ws_ptr) == 0xff
    _set_error("krylov_status", _INVALID_HANDLE)
    return Cint(-1)
  end
  _status_code(_do_status(ws_ptr))
end

@export_sig krylov_status_message "int64_t" (ws, "KrylovWorkspace*") (buf, "char*") (len, "int64_t")

Base.@ccallable function krylov_status_message(ws_ptr::Ptr{Cvoid}, buf::Ptr{UInt8}, len::Int64)::Int64
  if _ws_key(ws_ptr) == 0xff
    _set_error("krylov_status_message", _INVALID_HANDLE)
    return Int64(-1)
  end
  _copy_string(_do_status(ws_ptr), buf, len)
end

@export_sig krylov_residual_norms "int64_t" (ws, "KrylovWorkspace*") (buf, "void*") (len, "int64_t")

Base.@ccallable function krylov_residual_norms(ws_ptr::Ptr{Cvoid}, buf::Ptr{Cvoid}, len::Int64)::Int64
  r = _do_residuals!(ws_ptr, buf, len)
  r == -1 && _set_error("krylov_residual_norms", _INVALID_HANDLE)
  r
end

@export_sig krylov_warm_start "int" (ws, "KrylovWorkspace*") (x0, "const void*") (nx, "int64_t")

Base.@ccallable function krylov_warm_start(ws_ptr::Ptr{Cvoid}, x0_ptr::Ptr{Cvoid}, nx::Int64)::Cint
  try
    _require(x0_ptr, "x0 must not be NULL")
    r = _do_warm_start!(ws_ptr, x0_ptr, nx)
    r == -1 && _set_error("krylov_warm_start", _INVALID_HANDLE)
    r == -2 && _set_error("krylov_warm_start", "the solver does not support warm starts")
    r
  catch e
    _fail("krylov_warm_start", e)
  end
end

@export_sig krylov_warm_start2 "int" (ws, "KrylovWorkspace*") (x0, "const void*") (y0, "const void*") (nx, "int64_t") (ny, "int64_t")

Base.@ccallable function krylov_warm_start2(ws_ptr::Ptr{Cvoid}, x0_ptr::Ptr{Cvoid}, y0_ptr::Ptr{Cvoid},
                                            nx::Int64, ny::Int64)::Cint
  try
    _require(x0_ptr, "x0 must not be NULL")
    _require(y0_ptr, "y0 must not be NULL")
    r = _do_warm_start2!(ws_ptr, x0_ptr, y0_ptr, nx, ny)
    r == -1 && _set_error("krylov_warm_start2", _INVALID_HANDLE)
    r == -2 && _set_error("krylov_warm_start2", "the solver does not support warm starts with two initial guesses")
    r
  catch e
    _fail("krylov_warm_start2", e)
  end
end

@export_sig krylov_workspace_free "int" (ws, "KrylovWorkspace*")

Base.@ccallable function krylov_workspace_free(ws_ptr::Ptr{Cvoid})::Cint
  r = _do_free!(ws_ptr)
  r == 1 && _set_error("krylov_workspace_free", _INVALID_HANDLE)
  r
end

# ===========================================================================
# Block Krylov solvers (block_gmres and block_minres)
#
# The right-hand side B is an m×p block and the solution X an n×p block, both
# column-major. The block callbacks apply the operator to a whole block.
# ===========================================================================

@export_sig krylov_block_workspace_create "int" (solver, "KrylovBlockSolverType") (m, "int64_t") (n, "int64_t") (p, "int64_t") (dtype, "KrylovDataType") (device, "KrylovDeviceType") (wopts, "const KrylovWorkspaceOptions*") (ws, "KrylovBlockWorkspace**")

Base.@ccallable function krylov_block_workspace_create(solver::Cint, m::Int64, n::Int64, p::Int64, dtype::Cint,
                                                       device::Cint, wopts_ptr::Ptr{Cvoid},
                                                       ws_out::Ptr{Ptr{Cvoid}})::Cint
  try
    _require(ws_out, "ws must not be NULL")
    _check_sizes(m, n)
    p > 0 || throw(ArgumentError("the number of right-hand sides must be positive"))
    if device != 0
      _set_error("krylov_block_workspace_create", "invalid device")
      return Cint(-2)
    end
    wopts = wopts_ptr == C_NULL ? KrylovWorkspaceOptionsC(Cint(0), Cint(0)) :
                                  unsafe_load(Ptr{KrylovWorkspaceOptionsC}(wopts_ptr))
    r = _do_block_create!(solver, m, n, p, dtype, wopts, ws_out)
    r == -2 && _set_error("krylov_block_workspace_create", "invalid solver or dtype")
    r
  catch e
    _fail("krylov_block_workspace_create", e)
  end
end

@export_sig krylov_block_solve "int" (ws, "KrylovBlockWorkspace*") (matvec_A, "KrylovBlockMatvec") (matvec_M, "KrylovBlockMatvec") (matvec_N, "KrylovBlockMatvec") (B, "const void*") (userdata, "void*") (opts, "const KrylovOptions*")

Base.@ccallable function krylov_block_solve(ws_ptr::Ptr{Cvoid}, fptr_A::Ptr{Cvoid}, fptr_M::Ptr{Cvoid},
                                            fptr_N::Ptr{Cvoid}, B_ptr::Ptr{Cvoid}, userdata::Ptr{Cvoid},
                                            opts_ptr::Ptr{Cvoid})::Cint
  try
    _require(fptr_A, "matvec_A must not be NULL")
    _require(B_ptr, "B must not be NULL")
    r = _do_block_solve!(ws_ptr, fptr_A, fptr_M, fptr_N, B_ptr, userdata, opts_ptr)
    r == -1 && _set_error("krylov_block_solve", _INVALID_HANDLE)
    r
  catch e
    _fail("krylov_block_solve", e)
  end
end

@export_sig krylov_block_get_X "int" (ws, "KrylovBlockWorkspace*") (X, "void*") (n, "int64_t") (p, "int64_t")

Base.@ccallable function krylov_block_get_X(ws_ptr::Ptr{Cvoid}, X_ptr::Ptr{Cvoid}, n::Int64, p::Int64)::Cint
  try
    _require(X_ptr, "X must not be NULL")
    r = _do_block_get_X!(ws_ptr, X_ptr, n, p)
    r == -1 && _set_error("krylov_block_get_X", _INVALID_HANDLE)
    r
  catch e
    _fail("krylov_block_get_X", e)
  end
end

@export_sig krylov_block_is_solved    "int"    (ws, "KrylovBlockWorkspace*")
@export_sig krylov_block_niter        "int"    (ws, "KrylovBlockWorkspace*")
@export_sig krylov_block_elapsed_time "double" (ws, "KrylovBlockWorkspace*")

Base.@ccallable function krylov_block_is_solved(ws_ptr::Ptr{Cvoid})::Cint
  r = _do_block_is_solved(ws_ptr)
  r == -1 && _set_error("krylov_block_is_solved", _INVALID_HANDLE)
  r
end

Base.@ccallable function krylov_block_niter(ws_ptr::Ptr{Cvoid})::Cint
  r = _do_block_niter(ws_ptr)
  r == -1 && _set_error("krylov_block_niter", _INVALID_HANDLE)
  r
end

Base.@ccallable function krylov_block_elapsed_time(ws_ptr::Ptr{Cvoid})::Cdouble
  r = _do_block_elapsed_time(ws_ptr)
  r == -1.0 && _set_error("krylov_block_elapsed_time", _INVALID_HANDLE)
  r
end

@export_sig krylov_block_status "int" (ws, "KrylovBlockWorkspace*")

Base.@ccallable function krylov_block_status(ws_ptr::Ptr{Cvoid})::Cint
  if _block_ws_key(ws_ptr) == 0xff
    _set_error("krylov_block_status", _INVALID_HANDLE)
    return Cint(-1)
  end
  _status_code(_do_block_status(ws_ptr))
end

@export_sig krylov_block_status_message "int64_t" (ws, "KrylovBlockWorkspace*") (buf, "char*") (len, "int64_t")

Base.@ccallable function krylov_block_status_message(ws_ptr::Ptr{Cvoid}, buf::Ptr{UInt8}, len::Int64)::Int64
  if _block_ws_key(ws_ptr) == 0xff
    _set_error("krylov_block_status_message", _INVALID_HANDLE)
    return Int64(-1)
  end
  _copy_string(_do_block_status(ws_ptr), buf, len)
end

@export_sig krylov_block_residual_norms "int64_t" (ws, "KrylovBlockWorkspace*") (buf, "void*") (len, "int64_t")

Base.@ccallable function krylov_block_residual_norms(ws_ptr::Ptr{Cvoid}, buf::Ptr{Cvoid}, len::Int64)::Int64
  r = _do_block_residuals!(ws_ptr, buf, len)
  r == -1 && _set_error("krylov_block_residual_norms", _INVALID_HANDLE)
  r
end

@export_sig krylov_block_warm_start "int" (ws, "KrylovBlockWorkspace*") (X0, "const void*") (n, "int64_t") (p, "int64_t")

Base.@ccallable function krylov_block_warm_start(ws_ptr::Ptr{Cvoid}, X0_ptr::Ptr{Cvoid}, n::Int64, p::Int64)::Cint
  try
    _require(X0_ptr, "X0 must not be NULL")
    r = _do_block_warm_start!(ws_ptr, X0_ptr, n, p)
    r == -1 && _set_error("krylov_block_warm_start", _INVALID_HANDLE)
    r
  catch e
    _fail("krylov_block_warm_start", e)
  end
end

@export_sig krylov_block_workspace_free "int" (ws, "KrylovBlockWorkspace*")

Base.@ccallable function krylov_block_workspace_free(ws_ptr::Ptr{Cvoid})::Cint
  r = _do_block_free!(ws_ptr)
  r == 1 && _set_error("krylov_block_workspace_free", _INVALID_HANDLE)
  r
end

# ===========================================================================
# BLAS and LAPACK backend (libblastrampoline)
#
# Krylov.jl calls BLAS and LAPACK through libblastrampoline (LBT), which
# forwards each call to a backend, the OpenBLAS of the bundle by default.
# Julia uses the ILP64 interface (64-bit integers), so a backend must provide it.
# The configuration of LBT is read directly from lbt_config_t, because
# LinearAlgebra.BLAS.get_config() builds dictionaries that --trim=safe rejects.
# ===========================================================================
const _LBT_INTERFACE_LP64  = Int32(32)
const _LBT_INTERFACE_ILP64 = Int32(64)

# Libraries loaded by LBT, as (path, interface) pairs.
function _lbt_libraries()
  libs = Tuple{String, Int32}[]
  config_ptr = ccall((:lbt_get_config, LinearAlgebra.BLAS.libblastrampoline),
                     Ptr{LinearAlgebra.BLAS.lbt_config_t}, ())
  config = unsafe_load(config_ptr)
  idx = 1
  lib_ptr = unsafe_load(config.loaded_libs, idx)
  while lib_ptr != C_NULL
    info = unsafe_load(lib_ptr)
    push!(libs, (unsafe_string(info.libname), info.interface))
    idx += 1
    lib_ptr = unsafe_load(config.loaded_libs, idx)
  end
  return libs
end

# Forwards BLAS and LAPACK to `path`, replacing the current backend. The first
# ccall into LBT loads it, together with the OpenBLAS of the bundle, before the
# call runs, so the bundled OpenBLAS never overrides this forward afterwards.
function _lbt_forward(path::String, suffix::String)::Int32
  if isempty(suffix)
    ccall((:lbt_forward, LinearAlgebra.BLAS.libblastrampoline), Int32,
          (Cstring, Int32, Int32, Ptr{UInt8}), path, Int32(1), Int32(0), C_NULL)
  else
    ccall((:lbt_forward, LinearAlgebra.BLAS.libblastrampoline), Int32,
          (Cstring, Int32, Int32, Cstring), path, Int32(1), Int32(0), suffix)
  end
end

_lbt_has_ilp64() = any(lib -> lib[2] == _LBT_INTERFACE_ILP64, _lbt_libraries())

_bundled_openblas() = LinearAlgebra.OpenBLAS_jll.libopenblas_path

@export_sig krylov_lbt_forward "int" (path, "const char*") (suffix_hint, "const char*")

Base.@ccallable function krylov_lbt_forward(path_ptr::Ptr{UInt8}, suffix_ptr::Ptr{UInt8})::Cint
  try
    target = path_ptr == C_NULL ? "" : unsafe_string(path_ptr)
    suffix = suffix_ptr == C_NULL ? "" : unsafe_string(suffix_ptr)
    isempty(target) && throw(ArgumentError("path must not be empty, " *
                                           "krylov_lbt_default restores the OpenBLAS of the bundle"))
    lock(_lock)
    try
      # The number of threads is kept from one library to the next.
      nthreads = LinearAlgebra.BLAS.lbt_get_num_threads()
      nforwarded = _lbt_forward(target, suffix)
      if nforwarded > 0 && _lbt_has_ilp64()
        LinearAlgebra.BLAS.lbt_set_num_threads(nthreads)
        return Cint(0)
      end
      detected = any(lib -> lib[2] == _LBT_INTERFACE_LP64, _lbt_libraries()) ?
                 "only the LP64 interface was detected" : "no interface was detected"
      # Back to the bundled OpenBLAS, so that the library keeps working.
      _lbt_forward(_bundled_openblas(), "")
      LinearAlgebra.BLAS.lbt_set_num_threads(nthreads)
      if nforwarded <= 0
        throw(ArgumentError("could not load BLAS and LAPACK from " * target))
      else
        throw(ArgumentError(target * " does not provide the ILP64 interface " *
                            "(64-bit integers) of BLAS and LAPACK, " * detected))
      end
    finally
      unlock(_lock)
    end
  catch e
    _fail("krylov_lbt_forward", e)
  end
end

@export_sig krylov_lbt_default "int"

Base.@ccallable function krylov_lbt_default()::Cint
  try
    lock(_lock)
    try
      nthreads = LinearAlgebra.BLAS.lbt_get_num_threads()
      _lbt_forward(_bundled_openblas(), "") > 0 ||
        throw(ArgumentError("could not load the OpenBLAS of the bundle"))
      LinearAlgebra.BLAS.lbt_set_num_threads(nthreads)
      Cint(0)
    finally
      unlock(_lock)
    end
  catch e
    _fail("krylov_lbt_default", e)
  end
end

@export_sig krylov_lbt_config "int64_t" (buf, "char*") (len, "int64_t")

Base.@ccallable function krylov_lbt_config(buf::Ptr{UInt8}, len::Int64)::Int64
  try
    lines = String[]
    for (libname, interface) in _lbt_libraries()
      label = interface == _LBT_INTERFACE_ILP64 ? "[ILP64] " :
              interface == _LBT_INTERFACE_LP64  ? "[LP64] "  : "[unknown] "
      push!(lines, label * libname)
    end
    _copy_string(join(lines, "\n"), buf, len)
  catch e
    _fail("krylov_lbt_config", e)
    Int64(-1)
  end
end

@export_sig krylov_lbt_get_num_threads "int"

Base.@ccallable function krylov_lbt_get_num_threads()::Cint
  try
    Cint(LinearAlgebra.BLAS.lbt_get_num_threads())
  catch e
    _fail("krylov_lbt_get_num_threads", e)
  end
end

@export_sig krylov_lbt_set_num_threads "int" (nthreads, "int")

Base.@ccallable function krylov_lbt_set_num_threads(nthreads::Cint)::Cint
  try
    nthreads > 0 || throw(ArgumentError("the number of threads must be positive"))
    LinearAlgebra.BLAS.lbt_set_num_threads(Int32(nthreads))
    Cint(0)
  catch e
    _fail("krylov_lbt_set_num_threads", e)
  end
end

end  # module LibKrylov
