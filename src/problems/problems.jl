# Problems: what is solved. The problem with its domain and checks, and the interface of backends;
# the data terms and their solve are in linear/ (and later nonlinear/).

"""
    AbstractInverseProblem

An inverse problem that [`solve`](@ref) solves subproblem by subproblem, such as a
[`TomographicProblem`](@ref).
"""
abstract type AbstractInverseProblem end

"""
    check(problem, spec)

Checks that the solver of `spec` accepts the penalties and constraints of `problem` (a
[`TomographicProblem`](@ref), whose fields `xdomain`, `penalties` and `constraints` a backend may
read). [`solve`](@ref) calls it once, before any subproblem is built; it throws an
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
    reinit!(state, blockproblem, spec; ctx)

The solver state for `blockproblem`, reusing the `state` of an earlier subproblem. [`solve`](@ref) calls it
instead of [`init`](@ref) when the two differ only in the values of `b`, `AHb` and `x0`: the operators, the
basis, the penalties and the constraints are identical objects, and shapes, spec and context are the same (see
[`Separable`](@ref)). The solution must be the one a new state gives. Default: `init`, a new state.
"""
reinit!(state, blockproblem, spec; ctx::Context) = init(blockproblem, spec; ctx)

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

# --- The problem ---------------------------------------------------------------------------------

"""
    TomographicProblem(xdomain, data; storage=nothing, penalties=(), constraints=())

The problem on the domain `xdomain` of the unknown: `data` is a data term, or [`Separable`](@ref)
with a data term per subproblem. The data term decides the kind of problem: with a
[`DataTerm`](@ref), the problem is linear, and each subproblem `i` solves
`min ||A_i x_i - b_i||^2 + penalties(x_i)` subject to the constraints. Penalties and constraints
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

`penalties` and `constraints` are each a list of terms or a function of the [`Context`](@ref) that
returns the list, `ctx -> [Transformed(W(ctx), L1(lambda))]`. Terms given as a list are shared by
all subproblems, as they are; an object in them, such as the operator of a transform, the model of
[`PlugAndPlay`](@ref), the function of a [`Projection`](@ref) or a term of the backend, must then be
safe to use from several tasks at once if the subproblems run in parallel. The function is instead
called for every subproblem, with the context it is built for, so it can build objects that keep
buffers, or that live on the device of the context, for each subproblem. It must return the same
kinds of terms every time (it may differ in the objects, not in the terms); building the problem
calls it once with the problem's context to check them.

`storage` is the array type the data terms are built for, such as `Vector{Float32}` or
`CuVector{Float32}`; the problem keeps it in a [`Context`](@ref), which the functions of a
`Separable` receive and whose element type the result of [`solve`](@ref) has. If the data term of
the first subproblem is already built, the storage is that of its data (`b`, or `AHb`), and a
`storage` given as well must match it. If the subproblems are generated by a function, `storage`
must be given.

Building the problem calls no function of a `Separable`. It follows the first subproblem of every
dimension as far as it can without one, down to and including the first generated subproblems, and
checks the dimensions it finds and, if it reaches one, that subproblem's data term. Everything else
is checked subproblem by subproblem in [`solve`](@ref).
"""
struct TomographicProblem{X,D,P<:Tuple,C<:Tuple,Ctx<:Context,B<:NamedTuple} <: AbstractInverseProblem
  xdomain::X
  data::D
  # the terms, for the problem's context if they are built by a function; what check reads
  penalties::P
  constraints::C
  context::Ctx
  # the functions that build penalties and constraints per subproblem, or nothing for shared terms
  builders::B
end

function TomographicProblem(xdomain::Union{AbstractDomain,JointDomain}, data; storage=nothing,
                            penalties=(), constraints=())
  ind = knowndims(data)
  for (d, n) in pairs(ind)
    checkdim(xdomain, d, n)
  end
  t = knownterm(data)
  t === nothing || checksubproblem(t, xdomain, ind, "a subproblem")
  ctx = problemcontext(t, storage)
  builders = (penalties=builder(penalties), constraints=builder(constraints))
  penalties = checkpenalties(buildterms(penalties, ctx, "penalties"), xdomain)
  constraints = checkconstraints(buildterms(constraints, ctx, "constraints"), xdomain)
  TomographicProblem(xdomain, data, penalties, constraints, ctx, builders)
end

# terms given as a function of the context are built per subproblem
builder(f::Function) = f
builder(terms) = nothing
buildterms(f::Function, ctx::Context, what) = termlist(f(ctx), what)
buildterms(terms, ctx::Context, what) = termlist(terms, what)
termlist(terms::Union{Tuple,AbstractVector}, what) = Tuple(terms)
termlist(terms, what) = throw(ArgumentError("$what are a list of terms or a function of the context that returns " *
                                            "one, got $(typeof(terms))"))
function checkpenalties(qs, xdomain)
  foreach(q -> checkterm(q, Union{AbstractPenalty,Transformed}, "penalty", xdomain), qs)
  qs
end
function checkconstraints(qs, xdomain)
  foreach(q -> checkterm(q, AbstractConstraint, "constraint", xdomain), qs)
  qs
end

# the penalties and constraints of a subproblem built for ctx: those of the problem, or built by
# its functions, which must give the kinds of terms the problem was checked with
function subproblemterms(p::TomographicProblem, ctx::Context, i::NamedTuple)
  penalties = subproblemterms(p.builders.penalties, p.penalties, ctx, i, "penalties")
  constraints = subproblemterms(p.builders.constraints, p.constraints, ctx, i, "constraints")
  penalties, constraints
end
subproblemterms(::Nothing, terms, ctx, i, what) = terms
function subproblemterms(f, checked, ctx, i, what)
  terms = termlist(f(ctx), what)
  map(termkind, terms) == map(termkind, checked) ||
    throw(ArgumentError("subproblem $i: the function of the $what gave $(join(map(termkind, terms), ", ")), " *
                        "but for the problem $(join(map(termkind, checked), ", "))"))
  terms
end

# the context of a problem: from the data of the first subproblem if it is built (t), else the given storage
function problemcontext(t, storage)
  if t === nothing
    storage === nothing && throw(ArgumentError("the subproblems are generated by a function: give the storage " *
                                               "they are built for, such as storage = Vector{Float32}"))
    return Context(storage)
  end
  built = termstorage(t)
  storage === nothing && return Context(built)
  built <: storage || throw(ArgumentError("storage $storage, but the data of the first subproblem are $built"))
  Context(storage)
end

# what the data term of a subproblem needs from the unknown, and the data term in one line; methods for
# each kind of data term (linear/)
checksubproblem(t, xdomain, ind, which) = throw(ArgumentError("$which: $(typeof(t)) is not a data term"))
describeterm(t) = repr(t)
# the array type the data of a built data term are stored in
function termstorage end

function Base.show(io::IO, p::TomographicProblem)
  print(io, "TomographicProblem(", describe(p.xdomain), "; ",
        p.data isa Separable ? "separable $(dimsline(p.data))" : p.data, ")")
end

function Base.show(io::IO, ::MIME"text/plain", p::TomographicProblem)
  print(io, "TomographicProblem\n  unknown:        ", describe(p.xdomain))
  print(io, "\n  storage:        ", storage(p.context))
  t = knownterm(p.data)
  if p.data isa Separable
    levels = knownlevels(p.data)
    shapes = subshapes(partsof(p.xdomain), first.(levels))
    print(io, "\n  separable:      ", dimsline(p.data), "\n  per subproblem: ",
          join(((length(shapes) == 1 ? "" : "$n: ") * describe(s) for (n, s) in pairs(shapes)), "; "))
    # the subproblems a function gives are only known when it runs
    t === nothing && print(io, ", unless the function of $(first(last(levels))) separates further")
  end
  t === nothing || print(io, "\n  data term:      ", describeterm(t))
  built(what) = getfield(p.builders, what) === nothing ? "" : " (built per subproblem)"
  isempty(p.penalties) || print(io, "\n  penalties:      ", join(map(repr, p.penalties), ", "), built(:penalties))
  isempty(p.constraints) ||
    print(io, "\n  constraints:    ", join(map(repr, p.constraints), ", "), built(:constraints))
end

include("cache.jl")
include("terms.jl")
include("linear/linear.jl")
