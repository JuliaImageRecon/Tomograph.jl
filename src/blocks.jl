# Blocks: a problem split along independent axes. Each block has a data term; the operators in it
# are opaque to Tomograph, which only checks sizes and hands them to the backend.

"""
    Context(storage)

What the parts of one block are built for: the storage type (`Vector{Float32}`, a GPU array type),
later the device.
"""
struct Context{S}
  storage::Type{S}
end

"""
    storage(ctx)

The storage type the parts of a block are built for.
"""
storage(ctx::Context) = ctx.storage

"""
    DataTerm(; A=nothing, AHA=nothing, b=nothing, AHb=nothing, basis=nothing)

The data term `||A x - b||^2` of one block: the forward operator `A` and/or its normal operator
`AHA = A^H A`, and the data `b` or its back projection `AHb = A^H b`. The operators are opaque: any
type the backend accepts. The unknown of the block is a flat vector in the memory order of the
problem's domain without the independent axes; `b` is in the row order of `A`.

What must be given depends on the solver: a solver that needs `A` (Kaczmarz) needs `A` and `b`; a
solver on the normal equations (CGNR) accepts `AHA` and `AHb` alone.

With `basis = B`, `A` (and `AHA`, `AHb`) work on the coefficients `c` of the block's image in the
basis `B`: the image is `x = B c`. Penalties stay on the image; Tomograph maps them through `B`, solves
for `c` and returns `B c`. The backend may require an orthogonal `B` (RegularizedLeastSquares does).
"""
struct DataTerm{A,H,B,G,Q}
  A::A
  AHA::H
  b::B
  AHb::G
  basis::Q
end

function DataTerm(; A=nothing, AHA=nothing, b=nothing, AHb=nothing, basis=nothing)
  (A === nothing && AHA === nothing) && throw(ArgumentError("a data term needs A or AHA"))
  (b === nothing && AHb === nothing) && throw(ArgumentError("a data term needs b or AHb"))
  (A === nothing && b !== nothing) && throw(ArgumentError("b without A: give AHb = A^H b instead"))
  if basis !== nothing
    n = A !== nothing ? size(A, 2) : size(AHA, 2)
    n == size(basis, 2) ||
      throw(DimensionMismatch("A works on $n coefficients, the basis has $(size(basis, 2))"))
  end
  DataTerm(A, AHA, b, AHb, basis)
end

# the number of image values of a block
unknowns(t::DataTerm) = t.basis !== nothing ? size(t.basis, 1) : t.A !== nothing ? size(t.A, 2) : size(t.AHA, 2)

# --- The blocks along one axis ------------------------------------------------------------------

abstract type AbstractBlocks end

# one part for every index
struct SharedBlocks{O} <: AbstractBlocks
  part::O
  length::Int
end

# one part per index, given
struct IndexedBlocks{V<:AbstractVector} <: AbstractBlocks
  parts::V
end

# one part per index, built on demand by f(k, ctx)
struct BuiltBlocks{F} <: AbstractBlocks
  f::F
  length::Int
end

block(b::SharedBlocks, k::Integer, ctx::Context) = b.part
block(b::IndexedBlocks, k::Integer, ctx::Context) = b.parts[k]
block(b::BuiltBlocks, k::Integer, ctx::Context) = b.f(k, ctx)

blocklength(b::SharedBlocks) = b.length
blocklength(b::IndexedBlocks) = length(b.parts)
blocklength(b::BuiltBlocks) = b.length

checklength(n::Integer) = n >= 1 ? Int(n) : throw(ArgumentError("the number of blocks must be positive, got $n"))
toblocks(f::Function, n::Integer) = BuiltBlocks(f, checklength(n))
toblocks(parts::AbstractVector, n::Integer) =
  n == length(parts) ? IndexedBlocks(parts) :
  throw(ArgumentError("$(length(parts)) parts for an axis of length $n"))
toblocks(part, n::Integer) = SharedBlocks(part, checklength(n))

"""
    Blocks(name, n) do k, ctx ... end
    Blocks(xname => bname, n) do k, ctx ... end
    Blocks(name, part, n)
    Blocks(name, parts::AbstractVector)

A problem split along the independent axis `name` into `n` blocks. The function gives the part of
block `k`: a [`DataTerm`](@ref), or `Blocks` along the next axis. What the function computes
before an inner `Blocks` is shared by all blocks of that inner axis. A part that is the same for
every index is given directly, a vector lists one per index. The axis may have another name in the
data (`:z => :slice`); Tomograph uses it in messages only.
"""
struct Blocks{X,B,Bl<:AbstractBlocks}
  blocks::Bl
end
Blocks{X,B}(bl::AbstractBlocks) where {X,B} = Blocks{X,B,typeof(bl)}(bl)

Blocks(p::Pair{Symbol,Symbol}, part, n::Integer) = Blocks{p.first,p.second}(toblocks(part, n))
Blocks(name::Symbol, part, n::Integer) = Blocks(name => name, part, n)
Blocks(p::Union{Symbol,Pair{Symbol,Symbol}}, parts::AbstractVector) = Blocks(p, parts, length(parts))
Blocks(f::Function, p::Union{Symbol,Pair{Symbol,Symbol}}, n::Integer) = Blocks(p, f, n)

xname(::Blocks{X}) where {X} = X
bname(::Blocks{X,B}) where {X,B} = B
blocklength(b::Blocks) = blocklength(b.blocks)

# the axes and the first data term known without calling a block function: shared and indexed
# blocks are looked into, built blocks are not
knownaxes(t::DataTerm) = NamedTuple()
function knownaxes(b::Blocks)
  ax = NamedTuple{(xname(b),)}((blocklength(b),))
  b.blocks isa BuiltBlocks ? ax : merge(ax, knownaxes(firstpart(b.blocks)))
end
knownterm(t::DataTerm) = t
knownterm(b::Blocks) = b.blocks isa BuiltBlocks ? nothing : knownterm(firstpart(b.blocks))
firstpart(b::SharedBlocks) = b.part
firstpart(b::IndexedBlocks) = first(b.parts)

"""
    independentaxes(blocks, ctx)

The independent axes of a split problem as a `NamedTuple` from the name in the unknown to the
number of blocks, from the outside in. Built blocks are built once for the first index; for
inspection, the solve does not use it.
"""
independentaxes(t::DataTerm, ctx::Context) = NamedTuple()
independentaxes(b::Blocks, ctx::Context) =
  merge(NamedTuple{(xname(b),)}((blocklength(b),)), independentaxes(block(b.blocks, 1, ctx), ctx))

function Base.show(io::IO, t::DataTerm)
  parts = String[]
  t.A === nothing || push!(parts, "A: $(join(size(t.A), "\u00d7"))")
  t.AHA === nothing || push!(parts, "AHA: $(join(size(t.AHA), "\u00d7"))")
  t.b === nothing || push!(parts, "b: $(length(t.b))")
  t.AHb === nothing || push!(parts, "AHb: $(length(t.AHb))")
  t.basis === nothing || push!(parts, "basis: $(join(size(t.basis), "\u00d7"))")
  print(io, "DataTerm(", join(parts, ", "), ")")
end

function Base.show(io::IO, b::Blocks)
  name = xname(b) == bname(b) ? repr(xname(b)) : "$(repr(xname(b))) => $(repr(bname(b)))"
  how = b.blocks isa SharedBlocks ? "shared" : b.blocks isa IndexedBlocks ? "indexed" : "built"
  print(io, "Blocks(", name, ", ", blocklength(b), ", ", how, ")")
end
