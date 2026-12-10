# Problems: what is solved. The generic parts (the domain of the unknown, its checks) and the
# interface of backends; the problems themselves are in linear/ (and later nonlinear/).

"""
    AbstractInverseProblem

An inverse problem that [`solve`](@ref) solves block by block: for now
[`LinearInverseProblem`](@ref).
"""
abstract type AbstractInverseProblem end

"""
    check(problem, spec)

Checks that the solver of `spec` accepts the penalties and constraints of `problem` (for linear
problems a [`LinearInverseProblem`](@ref), whose fields `xdomain`, `penalties` and `constraints` a
backend may read). [`solve`](@ref) calls it once, before any block is built; it throws an
`ArgumentError` if the solver can't take the problem, and its return value is ignored. What depends
on the data terms (which operators are given) is checked per block in [`init`](@ref). Implemented
by each backend, for its specs (subtypes of [`AbstractLinearSolverSpec`](@ref) for linear
problems).
"""
function check end

"""
    init(blockproblem, spec; ctx)

The solver state for one block: the problem of the block (for linear problems a
[`BlockProblem`](@ref)) translated into the backend of `spec`, for the [`Context`](@ref) `ctx`.

The backend decides which of `A`, `AHA`, `b` and `AHb` of the data term it uses, and throws an
`ArgumentError` if what it needs is missing. With a `basis`, the backend solves for the
coefficients: it maps the penalties and constraints, which are stated on the unknown, through the
basis (the `ranges` and `shapes` of the block problem describe the unknown, not the
coefficients). It starts from the term's `x0` if one is given. Implemented by each backend, as a
method of `CommonSolve.init`.
"""
init

"""
    solve!(state; callbacks=nothing)

Runs the solver of `state` (from [`init`](@ref)) and returns the solution of the block as a flat
vector: the unknown, or with a basis its coefficients, which Tomograph multiplies by the basis. It
may live on a device; Tomograph copies it into the result. `callbacks` are the backend's callbacks
for this block, from the function given to [`solve`](@ref), or `nothing`. Implemented by each
backend, as a method of `CommonSolve.solve!`.
"""
solve!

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
    d isa AbstractDomain ||
      throw(ArgumentError("part $name is a $(typeof(d)), not a domain (Tomograms.AbstractDomain)"))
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

# the dimensions and sizes of every part in a block's unknown, in memory order, without the
# independent axes
function blockshapes(parts::NamedTuple, independent)
  map(parts) do d
    names, sz = Tomograms.dims(d), size(d)
    keep = [k for k in eachindex(names) if !(names[k] in independent)]
    NamedTuple{Tuple(names[keep])}(Tuple(sz[keep]))
  end
end

# the range of every part in a block's unknown
function partranges(lens::NamedTuple)
  stops = accumulate(+, Tuple(lens))
  NamedTuple{keys(lens)}(map((s, l) -> (s-l+1):s, stops, Tuple(lens)))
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

function checkterm(q, kind, what, xdomain)
  t = q isa OnPart ? q.term : q
  t isa kind || isbackendterm(t) || throw(ArgumentError("$(typeof(q)) is not a $what"))
  q isa OnPart || return
  xdomain isa JointDomain || throw(ArgumentError("OnPart needs a JointDomain; this unknown has one part"))
  for n in q.part
    haskey(xdomain.parts, n) ||
      throw(ArgumentError("OnPart: no part $n; the parts are $(join(keys(xdomain.parts), ", "))"))
  end
end

include("terms.jl")
include("linear/linear.jl")
