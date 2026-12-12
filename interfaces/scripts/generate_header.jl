#!/usr/bin/env julia
# Generate the C header interfaces/include/krylov.h and the Fortran include file
# interfaces/include/krylov.f90 from a single description of the API:
#   - the version of Krylov.jl (Project.toml),
#   - the solver lists of solver_table.jl,
#   - the option structs KrylovOptionsC and KrylovWorkspaceOptionsC (c_enums.jl),
#   - the function signatures registered with @export_sig (LibKrylov.jl),
#   - the documentation strings below.
#
# Usage: julia --project=. interfaces/scripts/generate_header.jl

using Krylov

const _KV = pkgversion(Krylov)

include(joinpath(@__DIR__, "solver_table.jl"))
include(joinpath(@__DIR__, "..", "src", "LibKrylov.jl"))

const INCLUDE_DIR = joinpath(@__DIR__, "..", "include")
const DOC_URL = "https://jso.dev/Krylov.jl/dev/interfaces/overview/"
const COPYRIGHT = "Copyright (c) 2015-present: Alexis Montoison, Dominique Orban, and other contributors"

# ---------------------------------------------------------------------------
# Enumerations: (C type name, [(constant, value), ...])
# ---------------------------------------------------------------------------
const ENUMS = [
  ("KrylovDataType", [("KRYLOV_FLOAT32", 0), ("KRYLOV_FLOAT64", 1),
                      ("KRYLOV_COMPLEX32", 2), ("KRYLOV_COMPLEX64", 3)]),
  ("KrylovDeviceType", [("KRYLOV_CPU", 0)]),
  ("KrylovSolverType", [(e, i - 1) for (i, (_, _, e)) in enumerate(SOLVERS)]),
  ("KrylovBlockSolverType", [(e, i - 1) for (i, (_, _, e)) in enumerate(BLOCK_SOLVERS)]),
  ("KrylovStatus", [(c, v) for (c, v, _) in LibKrylov.STATUS_CODES]),
]
# Comments of the enumeration constants
const ENUM_DOCS = Dict(c => d for (c, _, d) in LibKrylov.STATUS_CODES)
const ENUM_NAMES = Set(first.(ENUMS))

# ---------------------------------------------------------------------------
# Option structs. The fields, their order and their types are read from the
# Julia mirrors, so that the headers always match the layout used by the library.
# ---------------------------------------------------------------------------
const STRUCTS = [
  ("KrylovWorkspaceOptions", LibKrylov.KrylovWorkspaceOptionsC,
   "Options given to krylov_workspace_create. 0 means the solver default."),
  ("KrylovOptions", LibKrylov.KrylovOptionsC,
   "Options given to krylov_solve. NaN or 0 means the solver default."),
]

const FIELD_DOCS = Dict(
  "memory"              => "0: 20, 5 for block_gmres. Krylov basis size (GMRES family, GPMR)",
  "window"              => "0: 5. Residual-norm estimate (MINRES, SYMMLQ, LSQR, LSMR, LSLQ)",
  "atol"                => "NaN: sqrt(eps) of the precision. Absolute tolerance",
  "rtol"                => "NaN: sqrt(eps) of the precision. Relative tolerance",
  "itmax"               => "0: solver default. Maximum number of iterations",
  "verbose"             => "0: silent. Print every `verbose` iterations",
  "lambda"              => "0.0: none. Regularization or shift",
  "tau"                 => "NaN: 1.0. Diagonal scaling of TriCG and TriMR",
  "nu"                  => "NaN: -1.0. Diagonal scaling of TriCG and TriMR",
  "timemax"             => "NaN: no limit. Time limit in seconds",
  "radius"              => "0.0: none. Trust-region radius",
  "restart"             => "0 or 1. Restart every `memory` iterations (GMRES family)",
  "reorthogonalization" => "0 or 1. Reorthogonalize the Krylov basis",
  "linesearch"          => "0 or 1. Stop on nonpositive curvature",
  "history"             => "0 or 1. Record the residual norms",
)

const C_FIELD_TYPE = Dict(Cint => "int", Cdouble => "double")
const F_FIELD_TYPE = Dict(Cint => "integer(c_int)", Cdouble => "real(c_double)")

# ---------------------------------------------------------------------------
# Documentation of each function, shared by both headers. {null} is replaced
# with NULL in C and c_null_ptr in Fortran, {nullf} with NULL in C and
# c_null_funptr in Fortran.
# ---------------------------------------------------------------------------
const FUNCTION_DOCS = Dict{String,String}(
  "krylov_workspace_create" =>
    "Create a workspace for `solver`, for an m-by-n operator in precision `dtype`.\n" *
    "`device` must be KRYLOV_CPU. `wopts` can be {null} to use the defaults.\n" *
    "Returns 0, -1 on error, or -2 if `solver`, `dtype` or `device` is invalid.",
  "krylov_default_workspace_options" =>
    "Return workspace options set to the solver defaults.",
  "krylov_default_options" =>
    "Return solve options set to the solver defaults.",
  "krylov_get_version" =>
    "Write the version of Krylov.jl compiled into the library.",
  "krylov_last_error" =>
    "Copy the message of the last error into `buf`, a buffer of `len` bytes. The\n" *
    "message is truncated if needed and always ends with a null character.\n" *
    "Returns the length of the message, or 0 if no error occurred. With `len` = 0,\n" *
    "nothing is written and only the length is returned. Each thread has its own\n" *
    "message.",
  "krylov_solve" =>
    "Solve the linear system with the solver of the workspace.\n" *
    "  matvec_A  : y = A x (required)\n" *
    "  matvec_At : y = A^H x, {nullf} for the solvers that do not use the adjoint\n" *
    "  matvec_M  : y = M^-1 x, centered preconditioner of the symmetric solvers and\n" *
    "              left preconditioner of the others, {nullf} for none\n" *
    "  matvec_N  : y = N^-1 x, right preconditioner, {nullf} for none\n" *
    "  b         : right-hand side, length m\n" *
    "  c         : second right-hand side, length n, {null} if not needed\n" *
    "  userdata  : passed unchanged to every callback\n" *
    "  opts      : solve options, {null} to use the defaults\n" *
    "Returns 0, -1 on error, or -3 if a callback returned a nonzero value.",
  "krylov_get_x" =>
    "Copy the solution into `x`, of length `nx`. It is m for TriCG, TriMR, USYMLQR\n" *
    "and GPMR, and n for the others.\n" *
    "Returns 0, or -1 on error.",
  "krylov_get_y" =>
    "Copy the second solution into `y`, for TriCG, TriMR, USYMLQR, GPMR, BiLQR,\n" *
    "TriLQR, CRAIG, CRAIGMR and LNLQ. Its length `ny` is n for TriCG, TriMR, USYMLQR\n" *
    "and GPMR, and m for the others.\n" *
    "Returns 0, -1 on error, or -2 if the solver has a single solution.",
  "krylov_is_solved" =>
    "Return 1 if the last solve converged, 0 if it did not, or -1 on error.",
  "krylov_niter" =>
    "Return the number of iterations of the last solve, or -1 on error.",
  "krylov_elapsed_time" =>
    "Return the duration of the last solve in seconds, or -1.0 on error.",
  "krylov_status" =>
    "Return the status of the last solve, a KrylovStatus value, or -1 if the handle\n" *
    "is unknown.",
  "krylov_status_message" =>
    "Copy the status of the last solve as text into `buf`, for example \"solution\n" *
    "good enough given atol and rtol\". `buf` and `len` work as in krylov_last_error.\n" *
    "The text comes from Krylov.jl and may change between versions, so test the\n" *
    "value of krylov_status instead.\n" *
    "Returns the length of the text, or -1 if the handle is unknown.",
  "krylov_residual_norms" =>
    "Copy the residual norms of the last solve into `buf`, an array of `len` float\n" *
    "(KRYLOV_FLOAT32, KRYLOV_COMPLEX32) or double (KRYLOV_FLOAT64, KRYLOV_COMPLEX64).\n" *
    "The norms are only recorded when the solve option `history` is 1.\n" *
    "Returns the number of norms, which can exceed `len`, or -1 if the handle is unknown.",
  "krylov_warm_start" =>
    "Set the initial guess of the next solve, of length `nx` (see krylov_get_x).\n" *
    "The solvers with two solutions use krylov_warm_start2 instead.\n" *
    "Returns 0, -1 on error, or -2 if the solver does not support warm starts\n" *
    "(LSLQ, LSQR, LSMR, CGLS, CRLS, CGNE, CRMR, CRAIG, CRAIGMR and LNLQ).",
  "krylov_warm_start2" =>
    "Set both initial guesses of the next solve, for TriCG, TriMR, GPMR, BiLQR,\n" *
    "TriLQR and USYMLQR. `x0` has the length of the solution (nx) and `y0` the\n" *
    "length of the second solution (ny).\n" *
    "Returns 0, -1 on error, or -2 for the other solvers.",
  "krylov_workspace_free" =>
    "Free the workspace. The handle must not be used afterwards.\n" *
    "Returns 0, or 1 if the handle is unknown.",
  "krylov_block_workspace_create" =>
    "Create a workspace for the block solver `solver`, for an m-by-n operator and\n" *
    "p right-hand sides. `wopts` can be {null} to use the defaults.\n" *
    "Returns 0, -1 on error, or -2 if `solver`, `dtype` or `device` is invalid.",
  "krylov_block_solve" =>
    "Solve A X = B, where B is an m-by-p block.\n" *
    "  matvec_A : Y = A X (required)\n" *
    "  matvec_M : Y = M^-1 X, left preconditioner of block_gmres and centered\n" *
    "             preconditioner of block_minres, {nullf} for none\n" *
    "  matvec_N : Y = N^-1 X, right preconditioner of block_gmres, {nullf} for none\n" *
    "  B        : right-hand sides, m-by-p, column-major\n" *
    "  userdata : passed unchanged to every callback\n" *
    "  opts     : solve options, {null} to use the defaults\n" *
    "Returns 0, -1 on error, or -3 if a callback returned a nonzero value.",
  "krylov_block_get_X" =>
    "Copy the n-by-p solution block (column-major) into `X`.\n" *
    "Returns 0, or -1 on error.",
  "krylov_block_is_solved" =>
    "Return 1 if the last block solve converged, 0 if it did not, or -1 on error.",
  "krylov_block_niter" =>
    "Return the number of iterations of the last block solve, or -1 on error.",
  "krylov_block_elapsed_time" =>
    "Return the duration of the last block solve in seconds, or -1.0 on error.",
  "krylov_block_status" =>
    "Return the status of the last block solve, a KrylovStatus value, or -1 if the handle\n" *
    "is unknown.",
  "krylov_block_status_message" =>
    "Copy the status of the last block solve as text into `buf`, as\n" *
    "krylov_status_message.\n" *
    "Returns the length of the text, or -1 if the handle is unknown.",
  "krylov_block_residual_norms" =>
    "Copy the residual norms of the last block solve into `buf`, as\n" *
    "krylov_residual_norms.\n" *
    "Returns the number of norms, or -1 if the handle is unknown.",
  "krylov_block_warm_start" =>
    "Set the initial guess (n-by-p block) of the next block solve.\n" *
    "Returns 0, or -1 on error.",
  "krylov_block_workspace_free" =>
    "Free the block workspace. Returns 0, or 1 if the handle is unknown.",
  "krylov_lbt_forward" =>
    "Forward the BLAS and LAPACK calls of Krylov.jl to the library `path`, for\n" *
    "example \"libmkl_rt.so\", instead of the OpenBLAS of the bundle. The library\n" *
    "must provide the ILP64 interface (64-bit integers). `suffix_hint` is the suffix\n" *
    "of its ILP64 symbols when it cannot be detected, and an empty string (or NULL\n" *
    "in C) otherwise. In Fortran, end the strings with c_null_char. The number of\n" *
    "threads is kept. Call this function before the solves, from a single thread.\n" *
    "Returns 0, or -1 if the library cannot be loaded or has no ILP64 interface,\n" *
    "in which case the OpenBLAS of the bundle is used.",
  "krylov_lbt_default" =>
    "Go back to the OpenBLAS of the bundle, the library used by default. The number\n" *
    "of threads is kept. Returns 0, or -1 on error.",
  "krylov_lbt_config" =>
    "Copy the list of the BLAS and LAPACK libraries in use into `buf`, one per line,\n" *
    "for example \"[ILP64] /path/to/libopenblas64_.so\". `buf` and `len` work as in\n" *
    "krylov_last_error. Returns the length of the text, or -1 on error.",
  "krylov_lbt_get_num_threads" =>
    "Return the number of threads used by the BLAS and LAPACK library, or -1 on error.",
  "krylov_lbt_set_num_threads" =>
    "Set the number of threads used by the BLAS and LAPACK library, for example 1\n" *
    "in a program that already runs in parallel. Returns 0, or -1 on error.",
)

const sigs = LibKrylov.function_sigs
for (name, _, _) in sigs
  haskey(FUNCTION_DOCS, name) || error("no documentation for $name in generate_header.jl")
end

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
c_doc(text) = replace(text, "{nullf}" => "NULL", "{null}" => "NULL")
f_doc(text) = replace(text, "{nullf}" => "c_null_funptr", "{null}" => "c_null_ptr")

c_comment(io, text; indent="") = begin
  lines = split(text, '\n')
  if length(lines) == 1
    println(io, indent, "/* ", lines[1], " */")
  else
    println(io, indent, "/*")
    foreach(l -> println(io, indent, rstrip(" * " * l)), lines)
    println(io, indent, " */")
  end
end

f_comment(io, text; indent="") = foreach(l -> println(io, indent, rstrip("! " * l)), split(text, '\n'))

c_section(io, title; lead=true) =
  println(io, lead ? "\n" : "", "/* ", "-"^71, "\n * ", title, "\n * ", "-"^71, " */\n")
indent_lines(text, pad) = join([isempty(l) ? l : pad * l for l in split(text, '\n')], '\n')

# Title of the group of functions that `name` belongs to ("" for the main group).
section_title(name) =
  startswith(name, "krylov_block_") ? "Block solvers (block_gmres and block_minres)" :
  startswith(name, "krylov_lbt_")   ? "BLAS and LAPACK backend (libblastrampoline)" : ""

f_section(io, title) = println(io, "\n  ! ", "-"^71, "\n  ! ", title, "\n  ! ", "-"^71, "\n")

# Fortran declaration of a C argument type.
function f_arg_type(ctype)
  ctype in ENUM_NAMES && return "integer(c_int), value"
  ctype == "int" && return "integer(c_int), value"
  ctype == "int64_t" && return "integer(c_int64_t), value"
  ctype == "int*" && return "integer(c_int), intent(out)"
  ctype in ("char*", "const char*") && return "character(kind=c_char), dimension(*)"
  endswith(ctype, "**") && return "type(c_ptr), intent(out)"
  ctype in ("KrylovMatvec", "KrylovBlockMatvec") && return "type(c_funptr), value"
  endswith(ctype, "*") && return "type(c_ptr), value"
  error("no Fortran mapping for the C type $ctype")
end

# Fortran type of a C return type (nothing for void).
function f_ret_type(ctype)
  ctype == "void" && return nothing
  ctype == "int" && return "integer(c_int)"
  ctype == "int64_t" && return "integer(c_int64_t)"
  ctype == "double" && return "real(c_double)"
  any(s -> s[1] == ctype, STRUCTS) && return "type($ctype)"
  error("no Fortran mapping for the C return type $ctype")
end

# Join `items` with ", ", breaking lines with Fortran continuations.
function f_wrap(prefix, items, suffix; width=88)
  lines = String[]
  cur = prefix
  for (k, it) in enumerate(items)
    piece = it * (k < length(items) ? ", " : "")
    if length(cur) + length(piece) > width && cur != prefix
      push!(lines, rstrip(cur) * " &")
      cur = " "^length(prefix) * piece
    else
      cur *= piece
    end
  end
  push!(lines, cur * suffix)
  join(lines, "\n")
end

const VERSION_STRING = "$(_KV.major).$(_KV.minor).$(_KV.patch)"

# C declaration of an argument: "int64_t n", "const void *b", "KrylovWorkspace **ws".
function c_decl(ctype, aname)
  i = findfirst('*', ctype)
  i === nothing && return "$ctype $aname"
  return rstrip(ctype[1:i-1]) * " " * ctype[i:end] * aname
end

# ---------------------------------------------------------------------------
# krylov.h
# ---------------------------------------------------------------------------
function write_c_header(io)
  println(io, """
/* krylov.h: C interface to Krylov.jl $VERSION_STRING.
 *
 * SPDX-License-Identifier: MPL-2.0
 * $COPYRIGHT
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
 * Documentation: $DOC_URL
 */

#ifndef KRYLOV_H
#define KRYLOV_H

#include <stdint.h>

#define KRYLOV_VERSION_MAJOR $(_KV.major)
#define KRYLOV_VERSION_MINOR $(_KV.minor)
#define KRYLOV_VERSION_PATCH $(_KV.patch)

#ifdef __cplusplus
extern "C" {
#endif""")

  c_section(io, "Enumerations")
  for (k, (tname, entries)) in enumerate(ENUMS)
    w = maximum(length(first(e)) for e in entries)
    println(io, "typedef enum {")
    for (c, v) in entries
      haskey(ENUM_DOCS, c) && println(io, "  /* ", ENUM_DOCS[c], " */")
      println(io, "  ", rpad(c, w), " = ", v, ",")
    end
    println(io, "} ", tname, ";")
    k < length(ENUMS) && println(io)
  end

  c_section(io, "Option structs")
  for (k, (sname, T, doc)) in enumerate(STRUCTS)
    names = string.(fieldnames(T))
    decls = [C_FIELD_TYPE[t] * " " * n * ";" for (n, t) in zip(names, fieldtypes(T))]
    w = maximum(length.(decls))
    c_comment(io, c_doc(doc))
    println(io, "typedef struct {")
    for (n, d) in zip(names, decls)
      println(io, "  ", rpad(d, w), "  /* ", FIELD_DOCS[n], " */")
    end
    println(io, "} ", sname, ";")
    k < length(STRUCTS) && println(io)
  end

  c_section(io, "Workspaces")
  println(io, """
/* Opaque workspace handles, created by krylov_workspace_create and
 * krylov_block_workspace_create. */
typedef struct KrylovWorkspace KrylovWorkspace;
typedef struct KrylovBlockWorkspace KrylovBlockWorkspace;""")

  c_section(io, "Callbacks")
  println(io, """
/* y = A x, y = A^H x or y = M^-1 x. x and y are owned by the library and are
 * only valid during the call. `userdata` is the pointer given to krylov_solve.
 * Return 0 on success. Any other value stops the solve, which returns -3. */
typedef int (*KrylovMatvec)(const void *x, void *y, void *userdata);

/* Y = A X or Y = M^-1 X for blocks of p columns, stored column-major.
 * Same return value as KrylovMatvec. */
typedef int (*KrylovBlockMatvec)(const void *X, void *Y, int64_t p, void *userdata);""")

  c_section(io, "Functions")
  section = ""
  for (name, ret, args) in sigs
    title = section_title(name)
    if title != section
      c_section(io, title; lead=false)
      section = title
    end
    c_comment(io, c_doc(FUNCTION_DOCS[name]))
    items = isempty(args) ? ["void"] : [c_decl(ctype, aname) for (aname, ctype) in args]
    println(io, replace(f_wrap("$ret $name(", items, ");"), " &\n" => "\n"), "\n")
  end

  println(io, """
#ifdef __cplusplus
}
#endif

#endif /* KRYLOV_H */""")
end

# ---------------------------------------------------------------------------
# krylov.f90
# ---------------------------------------------------------------------------
function write_f_header(io)
  println(io, """
! krylov.f90: Fortran interface to Krylov.jl $VERSION_STRING.
!
! SPDX-License-Identifier: MPL-2.0
! $COPYRIGHT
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
! Documentation: $DOC_URL

  integer(c_int), parameter :: KRYLOV_VERSION_MAJOR = $(_KV.major)
  integer(c_int), parameter :: KRYLOV_VERSION_MINOR = $(_KV.minor)
  integer(c_int), parameter :: KRYLOV_VERSION_PATCH = $(_KV.patch)""")

  f_section(io, "Enumerations")
  for (k, (tname, entries)) in enumerate(ENUMS)
    w = maximum(length(first(e)) for e in entries)
    println(io, "  ! ", tname)
    for (c, v) in entries
      haskey(ENUM_DOCS, c) && println(io, "  ! ", ENUM_DOCS[c])
      println(io, "  integer(c_int), parameter :: ", rpad(c, w), " = ", v)
    end
    k < length(ENUMS) && println(io)
  end

  f_section(io, "Option structs")
  for (k, (sname, T, doc)) in enumerate(STRUCTS)
    names = string.(fieldnames(T))
    decls = [F_FIELD_TYPE[t] * " :: " * n for (n, t) in zip(names, fieldtypes(T))]
    w = maximum(length.(decls))
    f_comment(io, f_doc(doc); indent="  ")
    println(io, "  type, bind(c) :: ", sname)
    for (n, d) in zip(names, decls)
      println(io, "    ", rpad(d, w), "  ! ", FIELD_DOCS[n])
    end
    println(io, "  end type ", sname)
    k < length(STRUCTS) && println(io)
  end

  f_section(io, "Callbacks")
  print(io, indent_lines("""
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
  """, "  "))

  f_section(io, "Functions")
  println(io, "  interface")
  section = ""
  for (name, ret, args) in sigs
    title = section_title(name)
    if title != section
      println(io)
      println(io, "    ! ", title)
      section = title
    end
    println(io)
    f_comment(io, f_doc(FUNCTION_DOCS[name]); indent="    ")
    rtype = f_ret_type(ret)
    kind = rtype === nothing ? "subroutine" : "function"
    anames = [a for (a, _) in args]
    println(io, f_wrap("    $kind $name(", anames, ") &"))
    println(io, "        bind(c, name='$name')", rtype === nothing ? "" : " result(ret)")
    println(io, "      use iso_c_binding")
    rtype !== nothing && startswith(rtype, "type(") && println(io, "      import :: ", ret)
    decls = [(f_arg_type(ctype), aname) for (aname, ctype) in args]
    rtype === nothing || push!(decls, (rtype, "ret"))
    if !isempty(decls)
      w = maximum(length(first(d)) for d in decls)
      foreach(((t, a),) -> println(io, "      ", rpad(t, w), " :: ", a), decls)
    end
    println(io, "    end ", kind, " ", name)
  end
  println(io, "\n  end interface")
end

for (file, writer) in (("krylov.h", write_c_header), ("krylov.f90", write_f_header))
  path = joinpath(INCLUDE_DIR, file)
  mkpath(INCLUDE_DIR)
  text = sprint(writer)
  write(path, text)
  println("Generated ", normpath(path))
end
