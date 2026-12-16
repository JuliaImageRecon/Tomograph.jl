# Macros: a thin layer over Separable and TomographicProblem. Every macro expands to the
# constructors (see @macroexpand); nothing here is needed to use Tomograph.
#
# The body of @separable reads like the nested loops a modality writes today: @separate lines
# separate it, the statements after a line run once per subproblem of that dimension, and the last
# expression is the data term. The context is a hidden variable, __ctx__, an argument of every
# generated function; @storage and @context read it, also in helper functions that declare @context
# as an argument.

const CTX = :__ctx__

"""
    @separable begin ... end
    @separable function f(args...) ... end

Builds [`Separable`](@ref) from a body that reads like nested loops:

```julia
@separable begin
  @separate z in 1:numSlices(acq) => :slice   # separates along z, named slice in the data
  E = encoding(acq, z; S = @storage)          # once per slice
  N = normalOperator(E)
  @separate repetition in 1:numRepetitions(acq)
  DataTerm(A = E, AHA = N, b = data(acq, z, repetition))
end
```

Each `@separate dim in 1:n` (or `dim in 1:n => dataname`) separates the problem along `dim`; the
statements after it run once per subproblem of that dimension, so what is computed before an inner
`@separate` is shared by its subproblems. `@separate z in 1:n reuse = false` builds a new solver for every
subproblem of that dimension, see [`Separable`](@ref). The ranges are subproblem numbers and start at 1. The last
expression is the [`DataTerm`](@ref) of a subproblem. Statements before the first `@separate` run
once. A body without `@separate` gives that data term itself, not `Separable`.

[`@storage`](@ref) gives the storage type of the hidden context and [`@context`](@ref) the context
itself, to pass it to helper functions. The expansion is `Separable(:z => :slice, n) do z, __ctx__ ...
end`, nested once per dimension. The function form defines `f(args...)` returning the `Separable`.
"""
macro separable(ex)
  if Meta.isexpr(ex, :function) || (Meta.isexpr(ex, :(=)) && Meta.isexpr(ex.args[1], :call))
    sig, body = ex.args
    return esc(Expr(ex.head, sig, separablebody(body)))
  end
  esc(Expr(:let, Expr(:block), separablebody(ex)))
end

"""
    @problem xdomain [keyword = value ...] begin ... end

`TomographicProblem(xdomain, @separable(begin ... end); keyword = value ...)`: the body is that of
[`@separable`](@ref), the keywords those of [`TomographicProblem`](@ref) (`storage`, `penalties`,
`constraints`). A body with `@separate` generates its data terms, so it needs `storage`:
`@problem xdomain storage = Vector{Float32} begin ... end`.
"""
macro problem(xdomain, args...)
  isempty(args) && throw(ArgumentError("@problem needs a body: @problem xdomain [keywords] begin ... end"))
  body = args[end]
  kws = map(args[1:end-1]) do a
    Meta.isexpr(a, :(=)) || throw(ArgumentError("@problem: expected keyword = value, got $a"))
    Expr(:kw, a.args...)
  end
  esc(Expr(:call, GlobalRef(@__MODULE__, :TomographicProblem), Expr(:parameters, kws...), xdomain,
           Expr(:let, Expr(:block), separablebody(body))))
end

"""
    @separate dim in 1:n
    @separate dim in 1:n => dataname
    @separate dim in 1:n reuse = false

Separates the problem along `dim` in the body of [`@separable`](@ref) or [`@problem`](@ref); not allowed
elsewhere.
"""
macro separate(args...)
  throw(ArgumentError("@separate is only allowed as a statement in the body of @separable or @problem"))
end

"""
    @storage

The storage type of the hidden context, `storage(__ctx__)`: in the body of [`@separable`](@ref) after
the first `@separate`, and in functions that declare [`@context`](@ref) as an argument.
"""
macro storage()
  :($(GlobalRef(@__MODULE__, :storage))($(esc(CTX))))
end

"""
    @context

The hidden context, `__ctx__`: passes it to a helper function, `encoding(acq, z, @context)`, which
declares it the same way, `function encoding(acq, z, @context)`, and may use [`@storage`](@ref).
"""
macro context()
  esc(CTX)
end

# --- the expansion ------------------------------------------------------------------------------

ismarker(ex) =
  Meta.isexpr(ex, :macrocall) && ex.args[1] in (Symbol("@separate"), GlobalRef(@__MODULE__, Symbol("@separate")))

function separablebody(body; outer::Bool=true)
  stmts = Meta.isexpr(body, :block) ? body.args : Any[body]
  i = findfirst(ismarker, stmts)
  pre = i === nothing ? stmts : stmts[1:i-1]
  outer && any(usesctx, pre) &&
    throw(ArgumentError("@storage and @context need the context of a subproblem: use them after the first @separate"))
  i === nothing && return Expr(:block, map(qualify, stmts)...)
  var, range, names, options = parsemarker(stmts[i])
  inner = separablebody(Expr(:block, stmts[i+1:end]...); outer=false)
  f = Expr(:->, Expr(:tuple, var, CTX), inner)
  call = Expr(:call, GlobalRef(@__MODULE__, :Separable), options..., f, names,
              Expr(:call, GlobalRef(@__MODULE__, :rangecount), range))
  Expr(:block, map(qualify, pre)..., call)
end

function parsemarker(m)
  args = filter(a -> !(a isa LineNumberNode), m.args[2:end])
  usage = "@separate takes dim in 1:n [=> dataname] [reuse = false]"
  1 <= length(args) <= 2 || throw(ArgumentError(usage))
  ex = args[1]
  options = map(args[2:end]) do a
    Meta.isexpr(a, :(=)) && a.args[1] == :reuse || throw(ArgumentError("$usage, got $a"))
    Expr(:parameters, Expr(:kw, :reuse, a.args[2]))
  end
  dataname = nothing
  if Meta.isexpr(ex, :call) && ex.args[1] == :(=>)
    ex, d = ex.args[2], ex.args[3]
    d isa QuoteNode && d.value isa Symbol ||
      throw(ArgumentError("@separate: the name in the data must be a symbol, as in z in 1:n => :slice"))
    dataname = d.value
  end
  Meta.isexpr(ex, :call) && ex.args[1] in (:in, :∈) && ex.args[2] isa Symbol ||
    throw(ArgumentError("@separate: expected dim in 1:n, got $ex"))
  var, range = ex.args[2], ex.args[3]
  names = dataname === nothing ? QuoteNode(var) : Expr(:call, :(=>), QuoteNode(var), QuoteNode(dataname))
  var, range, names, options
end

# the number of subproblems of a range of subproblem numbers
function rangecount(r::AbstractUnitRange{<:Integer})
  first(r) == 1 || throw(ArgumentError("subproblem numbers start at 1, got $r"))
  length(r)
end
rangecount(r) = throw(ArgumentError("subproblem numbers are a range 1:n, got $r"))

# whether an expression is @storage or @context, or uses them
isctxmacro(ex) = Meta.isexpr(ex, :macrocall) && ex.args[1] in (Symbol("@storage"), Symbol("@context"))
usesctx(ex) = false
usesctx(ex::Expr) = isctxmacro(ex) || any(usesctx, ex.args)

# @storage and @context in the body refer to Tomograph's macros, also where the caller has not
# imported them
qualify(ex) = ex
function qualify(ex::Expr)
  if isctxmacro(ex)
    return Expr(:macrocall, GlobalRef(@__MODULE__, ex.args[1]), ex.args[2:end]...)
  end
  ismarker(ex) && throw(ArgumentError("@separate must be a statement of the body, not inside another expression"))
  Expr(ex.head, map(qualify, ex.args)...)
end
