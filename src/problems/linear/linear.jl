# Linear inverse problems: data terms, the problem, and the solve of one block through a backend

"""
    DataTerm(; A=nothing, AHA=nothing, b=nothing, AHb=nothing, basis=nothing, x0=nothing)

The data term `||A x - b||^2` of one block: the forward operator `A` and/or its normal operator
`AHA = A^H A`, and the data `b` or its back projection `AHb = A^H b`. `A` and `AHA` can be of any
type the backend accepts. The unknown of the block is a flat vector in the memory order of the
problem's domain without the independent axes; `b` is in the row order of `A`.

What must be given depends on the solver: a solver that needs `A` (Kaczmarz) needs `A` and `b`; a
solver on the normal equations (CGNR, FISTA, ADMM) accepts `AHA` and `AHb` alone. Without `A`,
an initial guess and `SystemMatrixBasedNormalization` are not available, and
`MeasurementBasedNormalization` is computed from `AHb`. Without `AHA`, the
backend forms `A' * A`, once per block; give `AHA` when a cheaper normal operator exists or the
blocks share one.

With `basis = B`, `A` (and `AHA`, `AHb`) work on the coefficients `c` of the block's image in the
basis `B`: the image is `x = B c`. Penalties stay on the image; Tomograph maps them through `B`, solves
for `c` and returns `B c`. Most solvers apply a penalty on `B c` exactly only if `B` is orthogonal,
which nothing checks: with another basis, penalties and constraints are wrong without a warning.
[`ADMMSpec`](@ref) and [`SplitBregmanSpec`](@ref) apply penalties exactly for any `B` (their
projections still need an orthogonal one).

`x0` is the initial guess of the solver: a flat vector in the solver's variable, the block's unknown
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
  if basis !== nothing
    n = A !== nothing ? size(A, 2) : size(AHA, 2)
    n == size(basis, 2) ||
      throw(DimensionMismatch("A works on $n coefficients, the basis has $(size(basis, 2))"))
  end
  if x0 !== nothing
    n = A !== nothing ? size(A, 2) : size(AHA, 2)
    length(x0) == n ||
      throw(DimensionMismatch("x0 has $(length(x0)) values, the solver's variable $n"))
  end
  DataTerm(A, AHA, b, AHb, basis, x0)
end

# the number of image values of a block
unknowns(t::DataTerm) = t.basis !== nothing ? size(t.basis, 1) : t.A !== nothing ? size(t.A, 2) : size(t.AHA, 2)

function Base.show(io::IO, t::DataTerm)
  parts = String[]
  t.A === nothing || push!(parts, "A: $(join(size(t.A), "\u00d7"))")
  t.AHA === nothing || push!(parts, "AHA: $(join(size(t.AHA), "\u00d7"))")
  t.b === nothing || push!(parts, "b: $(length(t.b))")
  t.AHb === nothing || push!(parts, "AHb: $(length(t.AHb))")
  t.basis === nothing || push!(parts, "basis: $(join(size(t.basis), "\u00d7"))")
  t.x0 === nothing || push!(parts, "x0: $(length(t.x0))")
  print(io, "DataTerm(", join(parts, ", "), ")")
end

"""
    LinearInverseProblem(xdomain, blocks; penalties=(), constraints=())

The problem on the domain `xdomain` of the unknown: `blocks` is a [`DataTerm`](@ref), or
[`Blocks`](@ref) along independent axes with a data term per block. Each block `i` solves
`min ||A_i x_i - b_i||^2 + penalties(x_i)` subject to the constraints; penalties and constraints
are the same for all blocks.

`xdomain` is a domain (`Tomograms.AbstractDomain`, usually an `ImageDomain`) or a
[`JointDomain`](@ref) of several parts; the independent axes must be in every part. The unknown of
a block has the axes that are not independent, in the memory order of the domain; a modality whose
operators expect another order gives the domain in that order and permutes the result.

Penalties are penalty functions such as [`L2`](@ref) or [`TV`](@ref), also of a transform of the
unknown ([`Transformed`](@ref)); constraints are [`RealProjection`](@ref),
[`PositiveProjection`](@ref) or [`Projection`](@ref). Both lists also take regularization terms
of the backend (RegularizedLeastSquares), which are passed on as they are. [`OnPart`](@ref)
restricts a penalty or constraint to parts of a joint domain.

Building the problem calls no block function. It follows the first block of every axis as far as
it can without one, down to and including the first built blocks, and checks the axes it finds
and, if it reaches one, that block's data term. Everything else is checked block by block in
[`solve`](@ref).
"""
struct LinearInverseProblem{X,B,P<:Tuple,C<:Tuple} <: AbstractInverseProblem
  xdomain::X
  blocks::B
  penalties::P
  constraints::C
end

function LinearInverseProblem(xdomain::Union{AbstractDomain,JointDomain}, blocks::Union{Blocks,DataTerm};
                              penalties=(), constraints=())
  ind = knownaxes(blocks)
  for (a, n) in pairs(ind)
    checkaxis(xdomain, a, n)
  end
  t = knownterm(blocks)
  t === nothing || checkterm(t, xdomain, ind, "a block")
  penalties, constraints = Tuple(penalties), Tuple(constraints)
  foreach(q -> checkterm(q, Union{AbstractPenalty,Transformed}, "penalty", xdomain), penalties)
  foreach(q -> checkterm(q, AbstractConstraint, "constraint", xdomain), constraints)
  LinearInverseProblem(xdomain, blocks, penalties, constraints)
end

# the data term of a block against the unknown without the independent axes ind
function checkterm(t::DataTerm, xdomain, ind, which)
  nx = sum(blockvalues(partsof(xdomain), keys(ind)))
  m = unknowns(t)
  m == nx || throw(DimensionMismatch("$which: the data term has $m image values, the unknown without $(join(keys(ind), ", ")) has $nx"))
end

function Base.show(io::IO, p::LinearInverseProblem)
  print(io, "LinearInverseProblem(", describe(p.xdomain), ", ", p.blocks, ")")
end

function Base.show(io::IO, ::MIME"text/plain", p::LinearInverseProblem)
  println(io, "LinearInverseProblem")
  println(io, "  unknown:     ", describe(p.xdomain))
  print(io, "  data:        ", p.blocks)
  isempty(p.penalties) || print(io, "\n  penalties:   ", join(map(repr, p.penalties), ", "))
  isempty(p.constraints) || print(io, "\n  constraints: ", join(map(repr, p.constraints), ", "))
end

# --- Solving one block --------------------------------------------------------------------------

"""
    AbstractLinearSolverSpec

A solver for linear problems with its options. A backend defines an abstract subtype with one
concrete spec per solver, and implements [`check`](@ref), [`init`](@ref) and [`solve!`](@ref).
"""
abstract type AbstractLinearSolverSpec end

"""
    BlockProblem(term, penalties, constraints, ranges, shapes)

The linear problem of one block, as a backend receives it in [`init`](@ref): the
[`DataTerm`](@ref), the penalties and constraints of the problem, the range of every part of the
unknown in the block's flat vector (a `NamedTuple`, `(unknown = 1:n,)` for a single domain), and the
shape of every part: its dimensions and sizes in memory order, without the independent axes (a
`NamedTuple` of `NamedTuple`s such as `(unknown = (x = 64, y = 64),)`).
"""
struct BlockProblem{T<:DataTerm,P<:Tuple,C<:Tuple,R<:NamedTuple,S<:NamedTuple}
  term::T
  penalties::P
  constraints::C
  ranges::R
  shapes::S
end

# the number of values of the block's unknown
unknowns(bp::BlockProblem) = last(last(Tuple(bp.ranges)))

function solveleaf!(out, p::LinearInverseProblem, spec::AbstractLinearSolverSpec, t::DataTerm, i::NamedTuple,
                    ctx::Context, callbacks)
  checkterm(t, p.xdomain, i, "block $i")
  parts = partsof(p.xdomain)
  bp = BlockProblem(t, p.penalties, p.constraints, partranges(blockvalues(parts, keys(i))),
                    blockshapes(parts, keys(i)))
  x = solve!(init(bp, spec; ctx); callbacks=callbacks === nothing ? nothing : callbacks(i))
  x = t.basis === nothing ? x : t.basis * x
  # the result lives in host memory: copy a solution from a device once
  x = x isa Array ? x : Array(x)
  n = unknowns(bp)
  length(x) == n || throw(DimensionMismatch("block $i: the solution has $(length(x)) values, the unknown $n"))
  for (k, r) in pairs(bp.ranges)
    writeblock!(out[k], parts[k], i, view(x, r))
  end
  out
end
solveleaf!(out, p::LinearInverseProblem, spec, leaf, i::NamedTuple, ctx::Context, callbacks) =
  throw(ArgumentError("block $i: a linear problem needs a DataTerm per block, got $(typeof(leaf))"))

include("regls/regls.jl")
