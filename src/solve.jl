# Solving: block by block, translated to RegularizedLeastSquares

abstract type AbstractLinearSolverSpec end

"""
    CGNRSpec(; iterations=10)

Conjugate gradients on the normal equations (RegularizedLeastSquares' `CGNR`). Needs `AHA` or `A`,
and `b` or `AHb`. Allows `L2` penalties with one weight for the whole unknown, and constraints.
"""
struct CGNRSpec <: AbstractLinearSolverSpec
  iterations::Int
end
CGNRSpec(; iterations::Integer=10) = CGNRSpec(iterations)

"""
    KaczmarzSpec(; iterations=10)

Kaczmarz' method (RegularizedLeastSquares' `Kaczmarz`). Needs `A` and `b`. Allows `L2` penalties,
also with different weights per part (all positive), and constraints.
"""
struct KaczmarzSpec <: AbstractLinearSolverSpec
  iterations::Int
end
KaczmarzSpec(; iterations::Integer=10) = KaczmarzSpec(iterations)

rlssolver(::CGNRSpec) = RegularizedLeastSquares.CGNR
rlssolver(::KaczmarzSpec) = RegularizedLeastSquares.Kaczmarz
rlsoptions(s::AbstractLinearSolverSpec) = (; iterations=s.iterations)
# whether the solver needs A and b (rows), or also runs on AHA and AHb
needsA(::CGNRSpec) = false
needsA(::KaczmarzSpec) = true
# whether the solver takes an L2 weight per value of the unknown
perentryL2(::CGNRSpec) = false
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
  for k in 1:blocklength(b)
    solveblocks!(out, p, spec, block(b.blocks, k, ctx), merge(i, NamedTuple{(xname(b),)}((k,))), ctx)
  end
end

function solveblocks!(out, p, spec, t::DataTerm, i::NamedTuple, ctx)
  name = nameof(typeof(spec))
  needsA(spec) && (t.A === nothing || t.b === nothing) && throw(ArgumentError("$name needs the forward operator A and the data b"))
  parts = partsof(p.xdomain)
  ranges = partranges(blockvalues(parts, keys(i)))
  reg = rlsterms(p, spec, t, ranges)
  opts = (; (isempty(reg) ? (;) : (; reg))..., normalizeReg=RegularizedLeastSquares.NoNormalization(), rlsoptions(spec)...)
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

lambda(q::Penalty{<:L2}) = q.term.lambda
lambda(q::OnPart) = lambda(q.term)
termranges(q, ranges) = Tuple(ranges)
termranges(q::OnPart, ranges) = map(n -> ranges[n], q.part)

function rlsterms(p, spec, t::DataTerm, ranges)
  n = last(last(Tuple(ranges)))
  terms = Any[]
  if !isempty(p.penalties)
    # the L2 weight of every value of the unknown
    w = zeros(n)
    for q in p.penalties, r in termranges(q, ranges)
      w[r] .+= lambda(q)
    end
    if allequal(w)
      push!(terms, inbasis(RegularizedLeastSquares.L2Regularization(w[1]), t.basis))
    else
      perentryL2(spec) ||
        throw(ArgumentError("$(nameof(typeof(spec))) takes one L2 weight for the whole unknown; for weights per part use KaczmarzSpec"))
      t.basis === nothing || throw(ArgumentError("L2 weights per part together with a basis are not supported yet"))
      all(>(0), w) || throw(ArgumentError("with L2 weights per part, every part needs a positive weight"))
      push!(terms, RegularizedLeastSquares.L2Regularization(w))
    end
  end
  for c in p.constraints
    push!(terms, inbasis(rlsconstraint(c, n, ranges), t.basis))
  end
  identity.(terms)
end

rlsconstraint(::Positive, n, ranges) = RegularizedLeastSquares.PositiveRegularization()
function rlsconstraint(c::OnPart, n, ranges)
  mask = zeros(Bool, n)
  for r in termranges(c, ranges)
    mask[r] .= true
  end
  RegularizedLeastSquares.MaskedRegularization(rlsconstraint(c.term, n, ranges), mask)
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
