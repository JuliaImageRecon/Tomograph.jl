# Macros: a thin layer over Blocks and LinearInverseProblem. Every macro expands to the constructors
# (see @macroexpand); nothing here is needed to use Tomograph.
#
# The body of @blocks reads like the nested loops a modality writes today: @independent lines
# split it, the statements after a line run once per block of that axis, and the last expression is
# the data term. The context is a hidden variable, __ctx__, an argument of every generated block
# function; @storage and @context read it, also in helper functions that declare @context as an
# argument.

const CTX = :__ctx__

"""
    @blocks begin ... end
    @blocks function f(args...) ... end

Builds [`Blocks`](@ref) from a body that reads like nested loops:

```julia
@blocks begin
  @independent z in 1:numSlices(acq) => :slice     # an independent axis, named slice in the data
  E = encoding(acq, z; S = @storage)                # once per slice
  N = normalOperator(E)
  @independent repetition in 1:numRepetitions(acq)
  DataTerm(A = E, AHA = N, b = data(acq, z, repetition))
end
```

Each `@independent name in 1:n` (or `name in 1:n => dataname`) starts an axis; the statements
after it run once per block of that axis, so what is computed before an inner `@independent` is
shared by its blocks. The ranges are block indices and start at 1. The last expression is the
[`DataTerm`](@ref) of a block. Statements before the first `@independent` run once. A body without
`@independent` gives that data term itself, not `Blocks`.

[`@storage`](@ref) gives the storage type of the hidden context and [`@context`](@ref) the context
itself, to pass it to helper functions. The expansion is `Blocks(:z => :slice, n) do z, __ctx__ ...
end`, nested once per axis. The function form defines `f(args...)` returning the blocks.
"""
macro blocks(ex)
  if Meta.isexpr(ex, :function) || (Meta.isexpr(ex, :(=)) && Meta.isexpr(ex.args[1], :call))
    sig, body = ex.args
    return esc(Expr(ex.head, sig, blocksbody(body)))
  end
  esc(Expr(:let, Expr(:block), blocksbody(ex)))
end

"""
    @problem xdomain [keyword = value ...] begin ... end

`LinearInverseProblem(xdomain, @blocks(begin ... end); keyword = value ...)`: the body is that of
[`@blocks`](@ref), the keywords those of [`LinearInverseProblem`](@ref) (`penalties`, `constraints`).
"""
macro problem(xdomain, args...)
  isempty(args) && throw(ArgumentError("@problem needs a body: @problem xdomain [keywords] begin ... end"))
  body = args[end]
  kws = map(args[1:end-1]) do a
    Meta.isexpr(a, :(=)) || throw(ArgumentError("@problem: expected keyword = value, got $a"))
    Expr(:kw, a.args...)
  end
  esc(Expr(:call, GlobalRef(@__MODULE__, :LinearInverseProblem), Expr(:parameters, kws...), xdomain,
           Expr(:let, Expr(:block), blocksbody(body))))
end

"""
    @independent name in 1:n
    @independent name in 1:n => dataname

Marks an independent axis in the body of [`@blocks`](@ref) or [`@problem`](@ref); not allowed
elsewhere.
"""
macro independent(args...)
  throw(ArgumentError("@independent is only allowed as a statement in the body of @blocks or @problem"))
end

"""
    @storage

The storage type of the hidden context, `storage(__ctx__)`: in the body of [`@blocks`](@ref) after
the first `@independent`, and in functions that declare [`@context`](@ref) as an argument.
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

ismarker(ex) = Meta.isexpr(ex, :macrocall) && ex.args[1] in (Symbol("@independent"), GlobalRef(@__MODULE__, Symbol("@independent")))

function blocksbody(body; outer::Bool=true)
  stmts = Meta.isexpr(body, :block) ? body.args : Any[body]
  i = findfirst(ismarker, stmts)
  if i === nothing
    return Expr(:block, map(qualify, stmts)...)
  end
  pre = stmts[1:i-1]
  for s in pre
    outer && usesctx(s) && throw(ArgumentError("@storage and @context need the context of a block: use them after the first @independent"))
  end
  var, range, names = parsemarker(stmts[i])
  inner = blocksbody(Expr(:block, stmts[i+1:end]...); outer=false)
  f = Expr(:->, Expr(:tuple, var, CTX), inner)
  call = Expr(:call, GlobalRef(@__MODULE__, :Blocks), f, names,
              Expr(:call, GlobalRef(@__MODULE__, :blockcount), range))
  Expr(:block, map(qualify, pre)..., call)
end

function parsemarker(m)
  args = filter(a -> !(a isa LineNumberNode), m.args[2:end])
  length(args) == 1 || throw(ArgumentError("@independent takes one argument: name in 1:n [=> dataname]"))
  ex = args[1]
  dataname = nothing
  if Meta.isexpr(ex, :call) && ex.args[1] == :(=>)
    ex, d = ex.args[2], ex.args[3]
    d isa QuoteNode && d.value isa Symbol ||
      throw(ArgumentError("@independent: the name in the data must be a symbol, as in z in 1:n => :slice"))
    dataname = d.value
  end
  Meta.isexpr(ex, :call) && ex.args[1] in (:in, :∈) && ex.args[2] isa Symbol ||
    throw(ArgumentError("@independent: expected name in 1:n, got $ex"))
  var, range = ex.args[2], ex.args[3]
  names = dataname === nothing ? QuoteNode(var) : Expr(:call, :(=>), QuoteNode(var), QuoteNode(dataname))
  var, range, names
end

# the number of blocks of a range of block indices
function blockcount(r::AbstractUnitRange{<:Integer})
  first(r) == 1 || throw(ArgumentError("block indices start at 1, got $r"))
  length(r)
end
blockcount(r) = throw(ArgumentError("block indices are a range 1:n, got $r"))

# whether an expression uses the context
usesctx(ex) = false
usesctx(ex::Expr) = (Meta.isexpr(ex, :macrocall) && ex.args[1] in (Symbol("@storage"), Symbol("@context"))) ||
                    any(usesctx, ex.args)

# @storage and @context in the body refer to Tomograph's macros, also where the caller has not
# imported them
qualify(ex) = ex
function qualify(ex::Expr)
  if Meta.isexpr(ex, :macrocall) && ex.args[1] in (Symbol("@storage"), Symbol("@context"))
    return Expr(:macrocall, GlobalRef(@__MODULE__, ex.args[1]), ex.args[2:end]...)
  end
  ismarker(ex) && throw(ArgumentError("@independent must be a statement of the body, not inside another expression"))
  Expr(ex.head, map(qualify, ex.args)...)
end
