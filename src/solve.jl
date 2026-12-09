# Solving: block by block, translated to RegularizedLeastSquares

abstract type AbstractLinearSolverSpec end

const NoNormalization = RegularizedLeastSquares.NoNormalization
const Normalization = RegularizedLeastSquares.AbstractRegularizationNormalization

"""
    CGNRSpec(; iterations=10, normalizeReg=NoNormalization())

Conjugate gradients on the normal equations (RegularizedLeastSquares' `CGNR`). Needs `AHA` or `A`,
and `b` or `AHb`. Allows `L2` penalties with one weight for the whole unknown, and projections.
`normalizeReg` is RegularizedLeastSquares' normalization of the penalty weights, computed per block.
"""
struct CGNRSpec{N<:Normalization} <: AbstractLinearSolverSpec
  iterations::Int
  normalizeReg::N
end
CGNRSpec(; iterations::Integer=10, normalizeReg::Normalization=NoNormalization()) = CGNRSpec(iterations, normalizeReg)

"""
    KaczmarzSpec(; iterations=10, normalizeReg=NoNormalization())

Kaczmarz' method (RegularizedLeastSquares' `Kaczmarz`). Needs `A` and `b`. Allows `L2` penalties,
also with different weights per part (all positive; then without or with system matrix based
normalization), and projections. `normalizeReg` as for [`CGNRSpec`](@ref).
"""
struct KaczmarzSpec{N<:Normalization} <: AbstractLinearSolverSpec
  iterations::Int
  normalizeReg::N
end
KaczmarzSpec(; iterations::Integer=10, normalizeReg::Normalization=NoNormalization()) = KaczmarzSpec(iterations, normalizeReg)

"""
    FISTASpec(; iterations=50, normalizeReg=NoNormalization())

The fast iterative shrinkage-thresholding algorithm (RegularizedLeastSquares' `FISTA`). Needs `AHA` or
`A`, and `b` or `AHb`. Allows one penalty of any kind, such as `L1` of a transform of the image, and
projections. `normalizeReg` as for [`CGNRSpec`](@ref).
"""
struct FISTASpec{N<:Normalization} <: AbstractLinearSolverSpec
  iterations::Int
  normalizeReg::N
end
FISTASpec(; iterations::Integer=50, normalizeReg::Normalization=NoNormalization()) = FISTASpec(iterations, normalizeReg)

rlssolver(::CGNRSpec) = RegularizedLeastSquares.CGNR
rlssolver(::KaczmarzSpec) = RegularizedLeastSquares.Kaczmarz
rlssolver(::FISTASpec) = RegularizedLeastSquares.FISTA
rlsoptions(s::AbstractLinearSolverSpec) = (; iterations=s.iterations, normalizeReg=s.normalizeReg)
# whether the solver needs A and b (rows), or also runs on AHA and AHb
needsA(::AbstractLinearSolverSpec) = false
needsA(::KaczmarzSpec) = true
# whether the solver folds L2 penalties into its iteration (and takes no other penalties), or applies
# the proximal map of one penalty of any kind
foldsL2(::AbstractLinearSolverSpec) = false
foldsL2(::Union{CGNRSpec,KaczmarzSpec}) = true
# whether the solver takes an L2 weight per value of the unknown
perentryL2(::AbstractLinearSolverSpec) = false
perentryL2(::KaczmarzSpec) = true

"""
    Tomograph.allocate(T, domain)

The array the solution on `domain` (a part of the unknown) is written to: a `Tomogram` for an
`ImageDomain`, a zero `Array` of `size(domain)` for other domains. A modality may add a method for its
own domain; the result must have an array in the domain's memory order as its `parent`.
"""
allocate(::Type{T}, d::ImageDomain) where {T} = similar(Array{T}, d)
allocate(::Type{T}, d::AbstractDomain) where {T} = zeros(T, size(d))

"""
    solve(problem, spec; ctx, eltype=ComplexF64)

Solves the problem with the solver of `spec`, block by block. Returns the solution on the domain of
the unknown (a `Tomogram` for an `ImageDomain`, see [`Tomograph.allocate`](@ref)), or for a
[`JointDomain`](@ref) a `NamedTuple` with one per part. The loops follow the nesting of the blocks: an
outer block is built once for all of its inner blocks.
"""
function solve(p::LinearInverseProblem, spec::AbstractLinearSolverSpec; ctx::Context, eltype::Type=ComplexF64)
  out = map(d -> allocate(eltype, d), partsof(p.xdomain))
  solveblocks!(out, p, spec, p.blocks, NamedTuple(), ctx)
  p.xdomain isa JointDomain ? out : out[1]
end

function solveblocks!(out, p, spec, b::Blocks, i::NamedTuple, ctx)
  haskey(i, xname(b)) && throw(ArgumentError("block $i: the blocks are split along $(xname(b)) twice"))
  checkaxis(p.xdomain, xname(b), blocklength(b))
  for k in 1:blocklength(b)
    solveblocks!(out, p, spec, block(b.blocks, k, ctx), merge(i, NamedTuple{(xname(b),)}((k,))), ctx)
  end
end

function solveblocks!(out, p, spec, t::DataTerm, i::NamedTuple, ctx)
  name = nameof(typeof(spec))
  needsA(spec) && (t.A === nothing || t.b === nothing) && throw(ArgumentError("$name needs the forward operator A and the data b"))
  checkterm(t, p.xdomain, i, "block $i")
  parts = partsof(p.xdomain)
  ranges = partranges(blockvalues(parts, keys(i)))
  reg = rlsterms(p, spec, t, ranges)
  opts = (; (isempty(reg) ? (;) : (; reg))..., rlsoptions(spec)...)
  if needsA(spec)
    solver = rlssolver(spec)(t.A; opts...)
    data = t.b
  elseif t.AHb !== nothing
    # the backend runs on the normal equations
    solver = rlssolver(spec)(nothing; AHA=something(t.AHA, t.A === nothing ? nothing : t.A' * t.A), opts...)
    data = t.AHb
  else
    solver = t.AHA === nothing ? rlssolver(spec)(t.A; opts...) : rlssolver(spec)(t.A; AHA=t.AHA, opts...)
    data = t.b
  end
  x = RegularizedLeastSquares.solve!(solver, data)
  x = t.basis === nothing ? x : t.basis * x
  n = last(last(Tuple(ranges)))
  length(x) == n || throw(DimensionMismatch("block $i: the solution has $(length(x)) values, the unknown $n"))
  for (k, r) in pairs(ranges)
    writeblock!(out[k], parts[k], i, view(x, r))
  end
  out
end

# --- Penalties and constraints as RegularizedLeastSquares terms ---------------------------------

lambda(q::Penalty) = q.term.lambda
lambda(q::OnPart) = lambda(q.term)
# a plain L2 penalty of the image, which solvers like CGNR fold into their iteration
isl2(q) = q isa Union{Penalty{<:L2,Nothing},OnPart{<:Any,<:Penalty{<:L2,Nothing}}}
termranges(q, ranges) = Tuple(ranges)
termranges(q::OnPart, ranges) = map(n -> ranges[n], q.part)

function rlsterms(p, spec, t::DataTerm, ranges)
  n = last(last(Tuple(ranges)))
  name = nameof(typeof(spec))
  terms = Any[]
  if foldsL2(spec)
    for q in p.penalties
      isl2(q) || q isa BackendTerm || (q isa OnPart && q.term isa BackendTerm) ||
        throw(ArgumentError("$name allows plain L2 penalties only; for other penalties, such as L1 or a penalty with a transform, use FISTASpec"))
    end
    l2 = filter(isl2, p.penalties)
    if !isempty(l2)
      # the L2 weight of every value of the unknown
      w = zeros(n)
      for q in l2, r in termranges(q, ranges)
        w[r] .+= lambda(q)
      end
      if allequal(w)
        push!(terms, inbasis(RegularizedLeastSquares.L2Regularization(w[1]), t.basis))
      else
        perentryL2(spec) ||
          throw(ArgumentError("$name takes one L2 weight for the whole unknown; for weights per part use KaczmarzSpec"))
        t.basis === nothing || throw(ArgumentError("L2 weights per part together with a basis are not supported yet"))
        all(>(0), w) || throw(ArgumentError("with L2 weights per part, every part needs a positive weight"))
        push!(terms, RegularizedLeastSquares.L2Regularization(w))
      end
    end
    others = filter(!isl2, p.penalties)
  else
    length(p.penalties) <= 1 || throw(ArgumentError("$name allows one penalty, got $(length(p.penalties))"))
    others = p.penalties
  end
  # the other penalties and the constraints, as terms of the backend
  for q in (others..., p.constraints...)
    push!(terms, inbasis(rlsterm(q, n, ranges), t.basis))
  end
  identity.(terms)
end

rlsterm(q::Penalty, n, ranges) = transformed(rlspenalty(q.term), q.transform)
rlspenalty(r::L2) = RegularizedLeastSquares.L2Regularization(r.lambda)
rlspenalty(r::L1) = RegularizedLeastSquares.L1Regularization(r.lambda)
transformed(reg, ::Nothing) = reg
transformed(reg, W) = RegularizedLeastSquares.TransformedRegularization(reg, W)
rlsterm(::RealProjection, n, ranges) = RegularizedLeastSquares.RealRegularization()
rlsterm(::PositiveProjection, n, ranges) = RegularizedLeastSquares.PositiveRegularization()
rlsterm(r::BackendTerm, n, ranges) = r
function rlsterm(q::OnPart, n, ranges)
  mask = zeros(Bool, n)
  for r in termranges(q, ranges)
    mask[r] .= true
  end
  RegularizedLeastSquares.MaskedRegularization(rlsterm(q.term, n, ranges), mask)
end

# a term on the image x = B c as a term on the coefficients c
inbasis(reg, ::Nothing) = reg
inbasis(reg, B) = RegularizedLeastSquares.TransformedRegularization(reg, B)

# writes the flat solution of one block into the result of a part: the axes not in i, in domain order
function writeblock!(img, xdomain, i::NamedTuple, x::AbstractVector)
  names = Tomograms.dims(xdomain)
  idx = map(n -> haskey(i, n) ? i[n] : Colon(), names)
  v = view(parent(img), idx...)
  length(v) == length(x) ||
    throw(DimensionMismatch("block $i: the solution has $(length(x)) values, the domain $(length(v))"))
  copyto!(v, reshape(x, size(v)))
  img
end
