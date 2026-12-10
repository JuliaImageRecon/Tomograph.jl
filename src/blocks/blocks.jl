# Blocks: a problem split along independent axes. The leaves are the problems of single blocks
# (for linear problems a DataTerm); anything that is not Blocks is a leaf.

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

A problem split along the independent axis `name` into `n` blocks. The function gives the content
of block `k`, built for the context `ctx`: a [`DataTerm`](@ref), or `Blocks` along the next axis.
What the function computes before an inner `Blocks` is shared by all blocks of that inner axis. A
content that is the same for every block is given directly; a vector gives one per block. The
second name of `xname => bname` is a label for the axis in the data (`:z => :slice`), only shown
when printing.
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

# the axes (name, name in the data, number of blocks) and the first leaf known without calling a block
# function: shared and indexed blocks are looked into, built blocks are not
knownlevels(leaf) = []
knownlevels(b::Blocks) =
  [(xname(b), bname(b), blocklength(b)); b.blocks isa BuiltBlocks ? [] : knownlevels(firstpart(b.blocks))]
knownaxes(b) = (; (x => n for (x, _, n) in knownlevels(b))...)
knownterm(leaf) = leaf
knownterm(b::Blocks) = b.blocks isa BuiltBlocks ? nothing : knownterm(firstpart(b.blocks))
firstpart(b::SharedBlocks) = b.part
firstpart(b::IndexedBlocks) = first(b.parts)

"""
    independentaxes(blocks, ctx)

The independent axes of a split problem as a `NamedTuple` from the name in the unknown to the
number of blocks, from the outside in. Built blocks are built once for the first index. Meant for
inspecting a problem; [`solve`](@ref) does not call it.
"""
independentaxes(leaf, ctx::Context) = NamedTuple()
independentaxes(b::Blocks, ctx::Context) =
  merge(NamedTuple{(xname(b),)}((blocklength(b),)), independentaxes(block(b.blocks, 1, ctx), ctx))

# the known axes from the outside in, such as "z (3, slice in the data) -> repetition (2)"
axesline(b) = join(("$x ($n$(x == d ? "" : ", $d in the data"))" for (x, d, n) in knownlevels(b)), " \u2192 ")

Base.show(io::IO, b::Blocks) = print(io, "Blocks: ", axesline(b))
