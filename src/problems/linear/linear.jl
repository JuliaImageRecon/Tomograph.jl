# Linear problems: the data term, the subproblem a backend receives, and the solve of one subproblem

"""
    DataTerm(; A=nothing, AHA=nothing, b=nothing, AHb=nothing, basis=nothing, x0=nothing)

The data term `||A x - b||^2` of one subproblem: the forward operator `A` and/or its normal operator
`AHA = A^H A`, and the data `b` or its back projection `AHb = A^H b`. `A` and `AHA` can be of any
type the backend accepts. The unknown of the subproblem is a flat vector in the memory order of the
problem's domain without the separable dimensions; `b` is in the row order of `A`.

What must be given depends on the solver: a solver that needs `A` (Kaczmarz) needs `A` and `b`; a
solver on the normal equations (CGNR, FISTA, ADMM) accepts `AHA` and `AHb` alone. Without `A`,
an initial guess and `SystemMatrixBasedNormalization` are not available, and
`MeasurementBasedNormalization` is computed from `AHb`. Without `AHA`, the
backend forms `A' * A`, once per solver (see [`Separable`](@ref)); give `AHA` when a cheaper normal
operator exists or the subproblems share one.

With `basis = B`, `A` (and `AHA`, `AHb`) work on the coefficients `c` of the subproblem's image in the
basis `B`: the image is `x = B c`. Penalties stay on the image; Tomograph maps them through `B`, solves
for `c` and returns `B c`. Most solvers apply a penalty on `B c` exactly only if `B` is orthogonal,
which nothing checks: with another basis, penalties and constraints are wrong without a warning.
[`ADMMSpec`](@ref) and [`SplitBregmanSpec`](@ref) apply penalties exactly for any `B` (their
projections still need an orthogonal one).

`x0` is the initial guess of the solver: a flat vector in the solver's variable, the subproblem's unknown
(or its coefficients with a basis). Without it, solvers start from zero.
"""
struct DataTerm{A,H,B,G,Q,X}
  A::A
  AHA::H
  b::B
  AHb::G
  basis::Q
  x0::X
end

function DataTerm(; A=nothing, AHA=nothing, b=nothing, AHb=nothing, basis=nothing, x0=nothing)
  (A === nothing && AHA === nothing) && throw(ArgumentError("a data term needs A or AHA"))
  (b === nothing && AHb === nothing) && throw(ArgumentError("a data term needs b or AHb"))
  (A === nothing && b !== nothing) && throw(ArgumentError("b without A: give AHb = A^H b instead"))
  n = size(something(A, AHA), 2)
  basis === nothing || n == size(basis, 2) ||
    throw(DimensionMismatch("A works on $n coefficients, the basis has $(size(basis, 2))"))
  x0 === nothing || length(x0) == n ||
    throw(DimensionMismatch("x0 has $(length(x0)) values, the solver's variable $n"))
  DataTerm(A, AHA, b, AHb, basis, x0)
end

# the number of image values of a subproblem
unknowns(t::DataTerm) = t.basis !== nothing ? size(t.basis, 1) : size(something(t.A, t.AHA), 2)

# the sizes of what a data term holds, such as "A 40x30, b 40"
function termsizes(t::DataTerm)
  given = filter(n -> getfield(t, n) !== nothing, fieldnames(DataTerm))
  join(("$n $(join(size(getfield(t, n)), "\u00d7"))" for n in given), ", ")
end
Base.show(io::IO, t::DataTerm) = print(io, "DataTerm(", termsizes(t), ")")
describeterm(t::DataTerm) = termsizes(t)
termstorage(t::DataTerm) = typeof(similar(something(t.b, t.AHb), 0))

# the data term of a subproblem against the unknown without the separable dimensions ind
function checksubproblem(t::DataTerm, xdomain, ind, which)
  nx = nvalues(subshapes(partsof(xdomain), keys(ind)))
  m = unknowns(t)
  m == nx || throw(DimensionMismatch("$which: the data term has $m image values, " *
                                     "the unknown without $(join(keys(ind), ", ")) has $nx"))
end

# --- Solving one subproblem ---------------------------------------------------------------------

"""
    AbstractLinearSolverSpec

A solver for linear problems with its options. A backend defines an abstract subtype with one
concrete spec per solver, and implements [`check`](@ref), [`init`](@ref) and [`solve!`](@ref).
"""
abstract type AbstractLinearSolverSpec end

"""
    solverspec(solver; options...)

The spec of `solver` with the given options, for code that keeps the solver and its options apart,
such as the parameters of a reconstruction package, so that changing the solver keeps the options.
`solver` is a spec type, such as `FISTASpec`, or a name a backend gives its solvers; the backend of
RegularizedLeastSquares takes its solver types, such as `RegularizedLeastSquares.FISTA`. Options the
spec doesn't have, and options that are `nothing`, are left out, so the spec uses its default:

    solverspec(FISTASpec; iterations=50, rho=nothing, iterationsCG=5)  # FISTASpec(; iterations=50)
"""
solverspec(::Type{S}; options...) where {S<:AbstractLinearSolverSpec} =
  S(; (k => v for (k, v) in pairs(options) if v !== nothing && hasfield(S, k))...)

"""
    Subproblem(term, penalties, constraints, ranges, shapes)

One subproblem of a linear problem, as a backend receives it in [`init`](@ref): the
[`DataTerm`](@ref), the penalties and constraints of the problem, the range of every part of the
unknown in the subproblem's flat vector (a `NamedTuple`, `(unknown = 1:n,)` for a single domain),
and the shape of every part: its dimensions and sizes in memory order, without the dimensions the
problem separates along (a `NamedTuple` of `NamedTuple`s such as `(unknown = (x = 64, y = 64),)`).
"""
struct Subproblem{T<:DataTerm,P<:Tuple,C<:Tuple,R<:NamedTuple,S<:NamedTuple}
  term::T
  penalties::P
  constraints::C
  ranges::R
  shapes::S
end

# what a solver is built for: everything but the values of the data and the initial guess. Two keys are compared
# with ===, which takes arrays and other mutable objects by identity and immutable ones (a transpose, a view,
# L2(0.1)) by their fields. The ranges follow from the shapes.
function solverkey(sp::Subproblem, ctx::Context)
  t = sp.term
  (t.A, t.AHA, t.basis, datakind(t.b), datakind(t.AHb), sp.penalties, sp.constraints, sp.shapes, ctx)
end
datakind(::Nothing) = nothing
datakind(b) = (typeof(b), size(b))

function solvesubproblem!(out, p::TomographicProblem, spec::AbstractLinearSolverSpec, t::DataTerm,
                          i::NamedTuple, ctx::Context, callbacks, cache::SolverCache)
  checksubproblem(t, p.xdomain, i, "subproblem $i")
  parts = partsof(p.xdomain)
  shapes = subshapes(parts, keys(i))
  penalties, constraints = subproblemterms(p, ctx, i)
  sp = Subproblem(t, penalties, constraints, partranges(shapes), shapes)
  x = solve!(cachedsolver!(cache, sp, spec, ctx); callbacks=callbacks === nothing ? nothing : callbacks(i))
  x = t.basis === nothing ? x : t.basis * x
  # the result lives in host memory: copy a solution from a device once
  x = x isa Array ? x : Array(x)
  n = sum(length, sp.ranges)
  length(x) == n || throw(DimensionMismatch("subproblem $i: the solution has $(length(x)) values, the unknown $n"))
  for (k, r) in pairs(sp.ranges)
    writesubproblem!(out[k], parts[k], i, view(x, r))
  end
  out
end
solvesubproblem!(out, p::TomographicProblem, spec, t, i::NamedTuple, ctx::Context, callbacks,
                 cache::SolverCache) =
  throw(ArgumentError("subproblem $i: $(typeof(spec)) can't solve a data term of type $(typeof(t))"))

include("regls/regls.jl")
