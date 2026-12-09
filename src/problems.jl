# Problems: what is solved

abstract type AbstractPenaltyTerm end

"""
    L2(lambda)

The term `lambda * ||x||_2^2`.
"""
struct L2{T<:Real} <: AbstractPenaltyTerm
  lambda::T
end

"""
    L1(lambda)

The term `lambda * ||x||_1`: sparsity, usually of a transform of the image (see [`Penalty`](@ref)).
"""
struct L1{T<:Real} <: AbstractPenaltyTerm
  lambda::T
end

"""
    Penalty(term; transform=nothing)

A penalty of the problem, the same for every block: `term` of the image, or with `transform = W` of
`W x`, such as the wavelet coefficients of the image. `W` is an operator Tomograph does not look into.
"""
struct Penalty{R<:AbstractPenaltyTerm,W}
  term::R
  transform::W
end
Penalty(term::AbstractPenaltyTerm; transform=nothing) = Penalty(term, transform)

abstract type AbstractConstraint end

"""
    RealProjection()

Projects the unknown onto real values in every iteration.
"""
struct RealProjection <: AbstractConstraint end

"""
    PositiveProjection()

Projects the unknown onto nonnegative real values in every iteration (also takes the real part).
"""
struct PositiveProjection <: AbstractConstraint end

# terms of the backend, passed through untranslated: only that backend accepts them
const BackendTerm = RegularizedLeastSquares.AbstractRegularization

"""
    OnPart(part, term)
    OnPart((part1, part2, ...), term)

Restricts a [`Penalty`](@ref), a constraint ([`PositiveProjection`](@ref)) or a term of the backend
to parts of a [`JointDomain`](@ref): `OnPart(:particles, PositiveProjection())`. Without it, a term
acts on the whole unknown.
"""
struct OnPart{P<:Tuple{Vararg{Symbol}},T}
  part::P
  term::T
  function OnPart(part::Tuple{Vararg{Symbol}}, term::T) where {T<:Union{Penalty,AbstractConstraint,BackendTerm}}
    isempty(part) && throw(ArgumentError("OnPart needs at least one part"))
    new{typeof(part),T}(part, term)
  end
end
OnPart(part::Symbol, term) = OnPart((part,), term)
OnPart(part::Tuple{Vararg{Symbol}}, ::OnPart) = throw(ArgumentError("OnPart of OnPart: give the parts as a tuple"))

# --- The domain of the unknown ------------------------------------------------------------------

"""
    JointDomain(; name = domain, ...)

The domain of an unknown with several parts solved together, such as particles on an image domain
and background coefficients on a domain the modality defines: `JointDomain(particles = imgdom,
background = bgdom)`. Each part is a `Tomograms.AbstractDomain` (named dimensions and a size). The
order of the keywords is the order of the parts in the columns of `A`: a block's unknown is the
values of the first part, then those of the second, each in its own memory order without the
independent axes. Solving gives a `NamedTuple` with one result per part.
"""
struct JointDomain{N,D<:Tuple{Vararg{AbstractDomain}}}
  parts::NamedTuple{N,D}
end

function JointDomain(; parts...)
  isempty(parts) && throw(ArgumentError("a joint domain needs at least one part"))
  for (name, d) in pairs(parts)
    d isa AbstractDomain || throw(ArgumentError("part $name is a $(typeof(d)), not a domain (Tomograms.AbstractDomain)"))
  end
  JointDomain(NamedTuple(parts))
end

function Base.show(io::IO, d::JointDomain)
  print(io, "JointDomain(", join(("$n: $(join(Tomograms.dims(p), ", "))" for (n, p) in pairs(d.parts)), "; "), ")")
end

# a domain in one line: its size and the names of its dimensions
describe(d::AbstractDomain) = "$(join(size(d), "\u00d7")) on ($(join(Tomograms.dims(d), ", ")))"
describe(d::JointDomain) = sprint(show, d)

# the parts of the unknown; a single domain is the only part
partsof(d::JointDomain) = d.parts
partsof(d::AbstractDomain) = (unknown=d,)

# the number of values of every part in one block, without the independent axes
function blockvalues(parts::NamedTuple, independent)
  map(parts) do d
    names, sz = Tomograms.dims(d), size(d)
    prod((sz[k] for k in eachindex(names) if !(names[k] in independent)); init=1)
  end
end

# the range of every part in a block's unknown
function partranges(lens::NamedTuple)
  stops = accumulate(+, Tuple(lens))
  NamedTuple{keys(lens)}(map((s, l) -> (s-l+1):s, stops, Tuple(lens)))
end

# --- Problems -----------------------------------------------------------------------------------

abstract type AbstractInverseProblem end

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

Penalties are [`Penalty`](@ref) terms, constraints [`RealProjection`](@ref) or
[`PositiveProjection`](@ref); both lists also take terms of the backend (a RegularizedLeastSquares
regularization), which are passed through. [`OnPart`](@ref) restricts any of them to parts.

Building the problem calls no block function: it checks what is known without, the axes of shared
and indexed blocks and of the outermost built ones; the rest is checked block by block in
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
  parts = partsof(xdomain)
  ind = knownaxes(blocks)
  for (a, n) in pairs(ind)
    checkaxis(xdomain, a, n)
  end
  t = knownterm(blocks)
  t === nothing || checkterm(t, xdomain, ind, "a block")
  penalties, constraints = Tuple(penalties), Tuple(constraints)
  foreach(q -> checkterm(q, Union{Penalty,BackendTerm}, "penalty", xdomain), penalties)
  foreach(q -> checkterm(q, Union{AbstractConstraint,BackendTerm}, "constraint", xdomain), constraints)
  LinearInverseProblem(xdomain, blocks, penalties, constraints)
end

partname(xdomain, name) = xdomain isa JointDomain ? "part $name of the unknown" : "the domain of the unknown"

# an independent axis with n blocks must be in every part, with length n
function checkaxis(xdomain, a::Symbol, n::Integer)
  for (name, d) in pairs(partsof(xdomain))
    k = findfirst(==(a), Tomograms.dims(d))
    k === nothing && throw(ArgumentError("the blocks are split along $a, which $(partname(xdomain, name)) lacks"))
    N = size(d)[k]
    n == N || throw(DimensionMismatch("axis $a has $n blocks and length $N in $(partname(xdomain, name))"))
  end
end

# the data term of a block against the unknown without the independent axes ind
function checkterm(t::DataTerm, xdomain, ind, which)
  nx = sum(blockvalues(partsof(xdomain), keys(ind)))
  m = unknowns(t)
  m == nx || throw(DimensionMismatch("$which: the data term has $m image values, the unknown without $(join(keys(ind), ", ")) has $nx"))
end

function checkterm(q, kind, what, xdomain)
  q isa Union{kind,OnPart{<:Any,<:kind}} || throw(ArgumentError("$(typeof(q)) is not a $what"))
  q isa OnPart || return
  xdomain isa JointDomain || throw(ArgumentError("OnPart needs a JointDomain; this unknown has one part"))
  for n in q.part
    haskey(xdomain.parts, n) ||
      throw(ArgumentError("OnPart: no part $n; the parts are $(join(keys(xdomain.parts), ", "))"))
  end
end

Base.show(io::IO, q::Penalty) =
  print(io, "Penalty(", q.term, q.transform === nothing ? "" : "; transform=$(nameof(typeof(q.transform)))", ")")
Base.show(io::IO, t::L2) = print(io, "L2(", t.lambda, ")")
Base.show(io::IO, t::L1) = print(io, "L1(", t.lambda, ")")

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
