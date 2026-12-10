# The solvers of RegularizedLeastSquares: specs, their capabilities, and init/solve! for one block

const NoNormalization = RegularizedLeastSquares.NoNormalization
const Normalization = RegularizedLeastSquares.AbstractRegularizationNormalization

"""
    CGNRSpec(; iterations=10, normalizeReg=NoNormalization())

Conjugate gradients on the normal equations (RegularizedLeastSquares' `CGNR`). Needs `AHA` or `A`,
and `b` or `AHb`. Allows `L2` penalties with one weight for the whole unknown, and projections.
`normalizeReg` is RegularizedLeastSquares' normalization of the penalty weights, computed per block.
"""
struct CGNRSpec{N<:Normalization} <: RegLSSpec
  iterations::Int
  normalizeReg::N
end
CGNRSpec(; iterations::Integer=10, normalizeReg::Normalization=NoNormalization()) = CGNRSpec(iterations, normalizeReg)

"""
    KaczmarzSpec(; iterations=10, normalizeReg=NoNormalization())

Kaczmarz's method (RegularizedLeastSquares' `Kaczmarz`). Needs `A` and `b`. Allows `L2` penalties,
also with different weights per part (all positive; then without or with system matrix based
normalization), and projections. `normalizeReg` as for [`CGNRSpec`](@ref).
"""
struct KaczmarzSpec{N<:Normalization} <: RegLSSpec
  iterations::Int
  normalizeReg::N
end
KaczmarzSpec(; iterations::Integer=10, normalizeReg::Normalization=NoNormalization()) =
  KaczmarzSpec(iterations, normalizeReg)

"""
    FISTASpec(; iterations=50, normalizeReg=NoNormalization())

The fast iterative shrinkage-thresholding algorithm (RegularizedLeastSquares' `FISTA`). Needs `AHA` or
`A`, and `b` or `AHb`. Allows one penalty of any kind, such as `L1` of a transform of the image, and
projections. `normalizeReg` as for [`CGNRSpec`](@ref).
"""
struct FISTASpec{N<:Normalization} <: RegLSSpec
  iterations::Int
  normalizeReg::N
end
FISTASpec(; iterations::Integer=50, normalizeReg::Normalization=NoNormalization()) = FISTASpec(iterations, normalizeReg)

rlssolver(::CGNRSpec) = RegularizedLeastSquares.CGNR
rlssolver(::KaczmarzSpec) = RegularizedLeastSquares.Kaczmarz
rlssolver(::FISTASpec) = RegularizedLeastSquares.FISTA
rlsoptions(s::RegLSSpec) = (; iterations=s.iterations, normalizeReg=s.normalizeReg)
# whether the solver needs A and b (rows), or also runs on AHA and AHb
needsA(::RegLSSpec) = false
needsA(::KaczmarzSpec) = true
# whether the solver folds L2 penalties into its iteration (and takes no other penalties), or applies
# the proximal map of one penalty of any kind
foldsL2(::RegLSSpec) = false
foldsL2(::Union{CGNRSpec,KaczmarzSpec}) = true
# whether the solver takes an L2 weight per value of the unknown
perentryL2(::RegLSSpec) = false
perentryL2(::KaczmarzSpec) = true

function check(p::LinearInverseProblem, spec::RegLSSpec)
  name = nameof(typeof(spec))
  if foldsL2(spec)
    for q in p.penalties
      isl2(q) || isbackendterm(q) || (q isa OnPart && isbackendterm(q.term)) ||
        throw(ArgumentError("$name allows plain L2 penalties only; for other penalties, such as L1 or a penalty " *
                            "with a transform, use FISTASpec"))
    end
  else
    length(p.penalties) <= 1 || throw(ArgumentError("$name allows one penalty, got $(length(p.penalties))"))
  end
  nothing
end

"""
    RegLSState

The solver of RegularizedLeastSquares for one block and the data it runs on.
"""
struct RegLSState{S,D}
  solver::S
  data::D
end

function init(bp::BlockProblem, spec::RegLSSpec; ctx::Context)
  t = bp.term
  needsA(spec) && (t.A === nothing || t.b === nothing) &&
    throw(ArgumentError("$(nameof(typeof(spec))) needs the forward operator A and the data b"))
  reg = rlsterms(bp, spec)
  opts = (; (isempty(reg) ? (;) : (; reg))..., rlsoptions(spec)...)
  if needsA(spec)
    RegLSState(rlssolver(spec)(t.A; opts...), t.b)
  elseif t.AHb !== nothing
    # the backend runs on the normal equations
    AHA = something(t.AHA, t.A === nothing ? nothing : t.A' * t.A)
    RegLSState(rlssolver(spec)(nothing; AHA, opts...), t.AHb)
  elseif t.AHA === nothing
    RegLSState(rlssolver(spec)(t.A; opts...), t.b)
  else
    RegLSState(rlssolver(spec)(t.A; AHA=t.AHA, opts...), t.b)
  end
end

solve!(s::RegLSState) = RegularizedLeastSquares.solve!(s.solver, s.data)
