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

abstract type AbstractInverseProblem end

"""
    LinearInverseProblem(xdomain, blocks; penalties=(), ctx)

The problem on the domain `xdomain` of the unknown: `blocks` is a [`DataTerm`](@ref), or
[`Blocks`](@ref) along independent axes of `xdomain` with a data term per block. Each block `i`
solves `min ||A_i x_i - b_i||^2 + penalties(x_i)`; the penalties are the same for all blocks.

The unknown of a block has the axes of `xdomain` that are not independent, in the memory order of
`xdomain`; a modality whose operators expect another order gives the domain in that order and
permutes the result. Building the problem builds the first block (with `ctx`) to check the sizes.
"""
struct LinearInverseProblem{X<:ImageDomain,B,P<:Tuple} <: AbstractInverseProblem
  xdomain::X
  blocks::B
  penalties::P
end

function LinearInverseProblem(xdomain::ImageDomain, blocks::Union{Blocks,DataTerm}; penalties=(),
                              ctx::Context)
  ind = independentaxes(blocks, ctx)
  names = Tomograms.dims(xdomain)
  for (a, n) in pairs(ind)
    a in names || throw(ArgumentError("the blocks are split along $a, which the domain of the unknown lacks"))
    N = size(xdomain, dimnum(xdomain, a))
    n == N || throw(DimensionMismatch("axis $a has $n blocks and length $N in the domain"))
  end
  rest = filter(n -> !haskey(ind, n), names)
  nx = prod(map(n -> size(xdomain, dimnum(xdomain, n)), rest); init=1)
  m = unknowns(firstterm(blocks, ctx))
  m == nx || throw(DimensionMismatch("a block has $m image values, the domain without $(join(keys(ind), ", ")) has $nx"))
  LinearInverseProblem(xdomain, blocks, Tuple(penalties))
end
