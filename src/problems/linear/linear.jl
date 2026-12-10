# Linear inverse problems: data terms, the problem, and the solve of one subproblem through a backend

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
backend forms `A' * A`, once per subproblem; give `AHA` when a cheaper normal operator exists or the
subproblems share one.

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

"""
    LinearInverseProblem(xdomain, data; penalties=(), constraints=())

The problem on the domain `xdomain` of the unknown: `data` is a [`DataTerm`](@ref), or
[`Separable`](@ref) with a data term per subproblem. Each subproblem `i` solves
`min ||A_i x_i - b_i||^2 + penalties(x_i)` subject to the constraints; penalties and constraints
are the same for all subproblems.

`xdomain` is a domain (`Tomograms.AbstractDomain`, usually an `ImageDomain`) or a
[`JointDomain`](@ref) of several parts; the dimensions the problem separates along must be in every
part. The unknown of a subproblem has the other dimensions, in the memory order of the domain; a
modality whose operators expect another order gives the domain in that order and permutes the result.

Penalties are penalty functions such as [`L2`](@ref) or [`TV`](@ref), also of a transform of the
unknown ([`Transformed`](@ref)); constraints are [`RealProjection`](@ref),
[`PositiveProjection`](@ref) or [`Projection`](@ref). Both lists also take regularization terms
of the backend (RegularizedLeastSquares), which are passed on as they are. [`OnPart`](@ref)
restricts a penalty or constraint to parts of a joint domain.

Building the problem calls no function of a `Separable`. It follows the first subproblem of every
dimension as far as it can without one, down to and including the first generated subproblems, and
checks the dimensions it finds and, if it reaches one, that subproblem's data term. Everything else
is checked subproblem by subproblem in [`solve`](@ref).
"""
struct LinearInverseProblem{X,D,P<:Tuple,C<:Tuple} <: AbstractInverseProblem
  xdomain::X
  data::D
  penalties::P
  constraints::C
end

function LinearInverseProblem(xdomain::Union{AbstractDomain,JointDomain}, data::Union{Separable,DataTerm};
                              penalties=(), constraints=())
  ind = knowndims(data)
  for (d, n) in pairs(ind)
    checkdim(xdomain, d, n)
  end
  t = knownterm(data)
  t === nothing || checksubproblem(t, xdomain, ind, "a subproblem")
  penalties, constraints = Tuple(penalties), Tuple(constraints)
  foreach(q -> checkterm(q, Union{AbstractPenalty,Transformed}, "penalty", xdomain), penalties)
  foreach(q -> checkterm(q, AbstractConstraint, "constraint", xdomain), constraints)
  LinearInverseProblem(xdomain, data, penalties, constraints)
end

# the data term of a subproblem against the unknown without the separable dimensions ind
function checksubproblem(t::DataTerm, xdomain, ind, which)
  nx = nvalues(subshapes(partsof(xdomain), keys(ind)))
  m = unknowns(t)
  m == nx || throw(DimensionMismatch("$which: the data term has $m image values, " *
                                     "the unknown without $(join(keys(ind), ", ")) has $nx"))
end

function Base.show(io::IO, p::LinearInverseProblem)
  print(io, "LinearInverseProblem(", describe(p.xdomain), "; ",
        p.data isa Separable ? "separable $(dimsline(p.data))" : p.data, ")")
end

function Base.show(io::IO, ::MIME"text/plain", p::LinearInverseProblem)
  print(io, "LinearInverseProblem\n  unknown:        ", describe(p.xdomain))
  t = knownterm(p.data)
  if p.data isa Separable
    levels = knownlevels(p.data)
    shapes = subshapes(partsof(p.xdomain), first.(levels))
    print(io, "\n  separable:      ", dimsline(p.data), "\n  per subproblem: ",
          join(((length(shapes) == 1 ? "" : "$n: ") * describe(s) for (n, s) in pairs(shapes)), "; "))
    # the subproblems a function gives are only known when it runs
    t === nothing && print(io, ", unless the function of $(first(last(levels))) separates further")
  end
  t === nothing || print(io, "\n  data term:      ", t isa DataTerm ? termsizes(t) : repr(t))
  isempty(p.penalties) || print(io, "\n  penalties:      ", join(map(repr, p.penalties), ", "))
  isempty(p.constraints) || print(io, "\n  constraints:    ", join(map(repr, p.constraints), ", "))
end

# --- Solving one subproblem ---------------------------------------------------------------------

"""
    AbstractLinearSolverSpec

A solver for linear problems with its options. A backend defines an abstract subtype with one
concrete spec per solver, and implements [`check`](@ref), [`init`](@ref) and [`solve!`](@ref).
"""
abstract type AbstractLinearSolverSpec end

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

function solvesubproblem!(out, p::LinearInverseProblem, spec::AbstractLinearSolverSpec, t::DataTerm,
                          i::NamedTuple, ctx::Context, callbacks)
  checksubproblem(t, p.xdomain, i, "subproblem $i")
  parts = partsof(p.xdomain)
  shapes = subshapes(parts, keys(i))
  sp = Subproblem(t, p.penalties, p.constraints, partranges(shapes), shapes)
  x = solve!(init(sp, spec; ctx); callbacks=callbacks === nothing ? nothing : callbacks(i))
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
solvesubproblem!(out, p::LinearInverseProblem, spec, t, i::NamedTuple, ctx::Context, callbacks) =
  throw(ArgumentError("subproblem $i: a linear problem needs a DataTerm per subproblem, got $(typeof(t))"))

include("regls/regls.jl")
