# Problems: what is solved. The generic parts (the domain of the unknown, its checks) and the
# interface of backends; the problems themselves are in linear/ (and later nonlinear/).

"""
    AbstractInverseProblem

An inverse problem that [`solve`](@ref) solves subproblem by subproblem: for now
[`LinearInverseProblem`](@ref).
"""
abstract type AbstractInverseProblem end

"""
    check(problem, spec)

Checks that the solver of `spec` accepts the penalties and constraints of `problem` (for linear
problems a [`LinearInverseProblem`](@ref), whose fields `xdomain`, `penalties` and `constraints` a
backend may read). [`solve`](@ref) calls it once, before any subproblem is built; it throws an
`ArgumentError` if the solver can't take the problem, and its return value is ignored. What depends
on the data terms (which operators are given) is checked per subproblem in [`init`](@ref). Implemented
by each backend, for its specs (subtypes of [`AbstractLinearSolverSpec`](@ref) for linear
problems).
"""
function check end

"""
    init(blockproblem, spec; ctx)

The solver state for one subproblem: the problem of the subproblem (for linear problems a
[`Subproblem`](@ref)) translated into the backend of `spec`, for the [`Context`](@ref) `ctx`.

The backend decides which of `A`, `AHA`, `b` and `AHb` of the data term it uses, and throws an
`ArgumentError` if what it needs is missing. With a `basis`, the backend solves for the
coefficients: it maps the penalties and constraints, which are stated on the unknown, through the
basis (the `ranges` and `shapes` of the subproblem describe the unknown, not the
coefficients). It starts from the term's `x0` if one is given. Implemented by each backend, as a
method of `CommonSolve.init`.
"""
init

"""
    solve!(state; callbacks=nothing)

Runs the solver of `state` (from [`init`](@ref)) and returns the solution of the subproblem as a flat
vector: the unknown, or with a basis its coefficients, which Tomograph multiplies by the basis. It
may live on a device; Tomograph copies it into the result. `callbacks` are the backend's callbacks
for this subproblem, from the function given to [`solve`](@ref), or `nothing`. Implemented by each
backend, as a method of `CommonSolve.solve!`.
"""
solve!

# --- The domain of the unknown ------------------------------------------------------------------

"""
    JointDomain(; name = domain, ...)

The domain of an unknown with several parts solved together, such as particles on an image domain
and background coefficients on a domain the modality defines: `JointDomain(particles = imgdom,
background = bgdom)`. Each part is a `Tomograms.AbstractDomain` (named dimensions and a size). The
order of the keywords is the order of the parts in the columns of `A`: a subproblem's unknown is the
values of the first part, then those of the second, each in its own memory order without the
separable dimensions. Solving gives a `NamedTuple` with one result per part.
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

# a domain, or a shape, in one line: its size and the names of its dimensions
describe(d::AbstractDomain) = describe(shape(d))
describe(d::JointDomain) = sprint(show, d)
describe(s::NamedTuple) = isempty(s) ? "1 value" : "$(join(Tuple(s), "\u00d7")) on ($(join(keys(s), ", ")))"

# the parts of the unknown; a single domain is the only part
partsof(d::JointDomain) = d.parts
partsof(d::AbstractDomain) = (unknown=d,)

# the dimensions and sizes of a domain, in memory order
shape(d) = NamedTuple{Tuple(Tomograms.dims(d))}(Tuple(size(d)))
# the shape of every part in a subproblem's unknown: without the dimensions the problem separates along
subshapes(parts::NamedTuple, separated) =
  map(d -> (; (n => v for (n, v) in pairs(shape(d)) if !(n in separated))...), parts)
# the number of values of a subproblem's unknown with these shapes
nvalues(shapes) = sum(s -> prod(s; init=1), shapes)

# the range of every part in a subproblem's unknown
function partranges(shapes::NamedTuple)
  lens = map(s -> prod(s; init=1), Tuple(shapes))
  NamedTuple{keys(shapes)}(map((s, l) -> (s-l+1):s, accumulate(+, lens), lens))
end

partname(xdomain, name) = xdomain isa JointDomain ? "part $name of the unknown" : "the domain of the unknown"

# a dimension the problem separates along into n subproblems must be in every part, with length n
function checkdim(xdomain, dim::Symbol, n::Integer)
  for (name, d) in pairs(partsof(xdomain))
    s = shape(d)
    haskey(s, dim) ||
      throw(ArgumentError("the problem separates along $dim, which $(partname(xdomain, name)) lacks"))
    N = s[dim]
    n == N || throw(DimensionMismatch("dimension $dim has $n subproblems and length $N in $(partname(xdomain, name))"))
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
