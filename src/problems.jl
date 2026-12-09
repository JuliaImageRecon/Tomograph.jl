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
    Penalty(term)

A penalty of the problem, the same for every block. Transforms and the axes a term acts on come
later.
"""
struct Penalty{R<:AbstractPenaltyTerm}
  term::R
end

abstract type AbstractConstraint end

"""
    Positive()

The constraint that the unknown is nonnegative.
"""
struct Positive <: AbstractConstraint end

"""
    OnPart(part, term)
    OnPart((part1, part2, ...), term)

Restricts a [`Penalty`](@ref) or a constraint ([`Positive`](@ref)) to parts of a
[`JointDomain`](@ref): `OnPart(:particles, Positive())`. Without it, a term acts on the whole
unknown.
"""
struct OnPart{P<:Tuple{Vararg{Symbol}},T}
  part::P
  term::T
  function OnPart(part::Tuple{Vararg{Symbol}}, term::T) where {T<:Union{Penalty,AbstractConstraint}}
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
    LinearInverseProblem(xdomain, blocks; penalties=(), constraints=(), ctx)

The problem on the domain `xdomain` of the unknown: `blocks` is a [`DataTerm`](@ref), or
[`Blocks`](@ref) along independent axes with a data term per block. Each block `i` solves
`min ||A_i x_i - b_i||^2 + penalties(x_i)` subject to the constraints; penalties and constraints
are the same for all blocks.

`xdomain` is a domain (`Tomograms.AbstractDomain`, usually an `ImageDomain`) or a
[`JointDomain`](@ref) of several parts; the independent axes must be in every part. The unknown of
a block has the axes that are not independent, in the memory order of the domain; a modality whose
operators expect another order gives the domain in that order and permutes the result. Building the
problem builds the first block (with `ctx`) to check the sizes.
"""
struct LinearInverseProblem{X,B,P<:Tuple,C<:Tuple} <: AbstractInverseProblem
  xdomain::X
  blocks::B
  penalties::P
  constraints::C
end

function LinearInverseProblem(xdomain::Union{AbstractDomain,JointDomain}, blocks::Union{Blocks,DataTerm};
                              penalties=(), constraints=(), ctx::Context)
  parts = partsof(xdomain)
  where_(name) = xdomain isa JointDomain ? "part $name of the unknown" : "the domain of the unknown"
  ind = independentaxes(blocks, ctx)
  for (a, n) in pairs(ind), (name, d) in pairs(parts)
    k = findfirst(==(a), Tomograms.dims(d))
    k === nothing && throw(ArgumentError("the blocks are split along $a, which $(where_(name)) lacks"))
    N = size(d)[k]
    n == N || throw(DimensionMismatch("axis $a has $n blocks and length $N in $(where_(name))"))
  end
  nx = sum(blockvalues(parts, keys(ind)))
  m = unknowns(firstterm(blocks, ctx))
  m == nx || throw(DimensionMismatch("a block has $m image values, the unknown without $(join(keys(ind), ", ")) has $nx"))
  penalties, constraints = Tuple(penalties), Tuple(constraints)
  foreach(q -> checkterm(q, Penalty, xdomain), penalties)
  foreach(q -> checkterm(q, AbstractConstraint, xdomain), constraints)
  LinearInverseProblem(xdomain, blocks, penalties, constraints)
end

function checkterm(q, kind, xdomain)
  q isa Union{kind,OnPart{<:Any,<:kind}} || throw(ArgumentError("$(typeof(q)) is not a $(nameof(kind))"))
  q isa OnPart || return
  xdomain isa JointDomain || throw(ArgumentError("OnPart needs a JointDomain; this unknown has one part"))
  for n in q.part
    haskey(xdomain.parts, n) ||
      throw(ArgumentError("OnPart: no part $n; the parts are $(join(keys(xdomain.parts), ", "))"))
  end
end
