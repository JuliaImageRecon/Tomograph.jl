# Solving: block by block, translated to RegularizedLeastSquares

abstract type AbstractLinearSolverSpec end

"""
    CGNRSpec(; iterations=10)

Conjugate gradients on the normal equations (RegularizedLeastSquares' `CGNR`). Needs `AHA` or `A`,
and `b` or `AHb`; allows an `L2` penalty only.
"""
struct CGNRSpec <: AbstractLinearSolverSpec
  iterations::Int
end
CGNRSpec(; iterations::Integer=10) = CGNRSpec(iterations)

rlssolver(::CGNRSpec) = RegularizedLeastSquares.CGNR
rlsoptions(s::CGNRSpec) = (; iterations=s.iterations)
needsA(::CGNRSpec) = false

translate(p::Penalty{<:L2}) = RegularizedLeastSquares.L2Regularization(p.term.lambda)

"""
    solve(problem, spec; ctx, eltype=ComplexF64)

Solves the problem with the solver of `spec`, block by block, and returns a `Tomogram` on the
problem's domain of the unknown. The loops follow the nesting of the blocks: an outer block is built
once for all of its inner blocks.
"""
function solve(p::LinearInverseProblem, spec::AbstractLinearSolverSpec; ctx::Context, eltype::Type=ComplexF64)
  img = similar(Array{eltype}, p.xdomain)
  solveblocks!(img, p, spec, p.blocks, NamedTuple(), ctx)
  img
end

function solveblocks!(img, p, spec, b::Blocks, i::NamedTuple, ctx)
  for k in 1:blocklength(b)
    solveblocks!(img, p, spec, block(b.blocks, k, ctx), merge(i, NamedTuple{(xname(b),)}((k,))), ctx)
  end
end

function solveblocks!(img, p, spec, t::DataTerm, i::NamedTuple, ctx)
  needsA(spec) && t.A === nothing && throw(ArgumentError("$(nameof(typeof(spec))) needs the forward operator A"))
  # without penalties the backend's default applies (no regularization)
  regs = isempty(p.penalties) ? (;) : (; reg=map(q -> inbasis(translate(q), t.basis), collect(p.penalties)))
  opts = (; regs..., normalizeReg=RegularizedLeastSquares.NoNormalization(), rlsoptions(spec)...)
  # with b: A is needed for A^H b; with AHb alone: the backend runs on the normal equations
  if t.AHb !== nothing
    solver = rlssolver(spec)(nothing; AHA=something(t.AHA, t.A === nothing ? nothing : t.A' * t.A), opts...)
    data = t.AHb
  else
    solver = t.AHA === nothing ? rlssolver(spec)(t.A; opts...) : rlssolver(spec)(t.A; AHA=t.AHA, opts...)
    data = t.b
  end
  x = RegularizedLeastSquares.solve!(solver, data)
  writeblock!(img, p.xdomain, i, t.basis === nothing ? x : t.basis * x)
end

# a penalty on the image x = B c as a term on the coefficients c
inbasis(reg, ::Nothing) = reg
inbasis(reg, B) = RegularizedLeastSquares.TransformedRegularization(reg, B)

# writes the flat solution of one block into the image: the axes not in i, in domain order
function writeblock!(img, xdomain, i::NamedTuple, x::AbstractVector)
  names = Tomograms.dims(xdomain)
  idx = map(n -> haskey(i, n) ? i[n] : Colon(), names)
  v = view(parent(img), idx...)
  length(v) == length(x) ||
    throw(DimensionMismatch("block $i: the solution has $(length(x)) values, the domain $(length(v))"))
  copyto!(v, reshape(x, size(v)))
  img
end
