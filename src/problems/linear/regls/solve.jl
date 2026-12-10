# The solvers of RegularizedLeastSquares: specs, their capabilities, and init/solve! for one block

const NoNormalization = RegularizedLeastSquares.NoNormalization
const Normalization = RegularizedLeastSquares.AbstractRegularizationNormalization

# Every field of a spec is a keyword of its solver, under the same name and with the same default;
# `nothing` stands for a default the solver computes from the operator (such as `rho` and `relTol`)
# and is not passed on.

const NORMALIZE_DOC = """`normalizeReg` is RegularizedLeastSquares' normalization of the penalty weights
(`NoNormalization()`, `MeasurementBasedNormalization()`, `SystemMatrixBasedNormalization()`), computed per
block; `SystemMatrixBasedNormalization()` needs `A`."""

"""
    CGNRSpec(; iterations=10, normalizeReg=NoNormalization(), relTol=nothing)

Conjugate gradients on the normal equations (RegularizedLeastSquares' `CGNR`). Needs `AHA` or `A`,
and `b` or `AHb`. Allows `L2` penalties with one weight for the whole unknown, and `RealProjection`
and `PositiveProjection`, which CGNR applies once, after its last iteration. $NORMALIZE_DOC `relTol`
stops the iteration early (default: the machine precision of the operator).
"""
Base.@kwdef struct CGNRSpec <: RegLSSpec
  iterations::Int = 10
  normalizeReg::Normalization = NoNormalization()
  relTol::Union{Nothing,Real} = nothing
end

"""
    KaczmarzSpec(; iterations=10, normalizeReg=NoNormalization(), randomized=false, subMatrixFraction=0.15,
                 shuffleRows=false, seed=1234, greedy_randomized=false, theta=nothing)

Kaczmarz's method (RegularizedLeastSquares' `Kaczmarz`). Needs `A` with row access (a matrix) and
`b`. Allows `L2` penalties, projections, and one other penalty such as `L1`, applied by its
proximal map after each sweep over the rows. Different L2 weights per part are allowed if all are
positive, `normalizeReg` is `NoNormalization()` or `SystemMatrixBasedNormalization()`, and there is
no basis. $NORMALIZE_DOC The other options choose the order of the rows
(randomized, shuffled, greedy) as in RegularizedLeastSquares.
"""
Base.@kwdef struct KaczmarzSpec <: RegLSSpec
  iterations::Int = 10
  normalizeReg::Normalization = NoNormalization()
  randomized::Bool = false
  subMatrixFraction::Real = 0.15
  shuffleRows::Bool = false
  seed::Int = 1234
  greedy_randomized::Bool = false
  theta::Union{Nothing,Float64} = nothing
end

"""
    FISTASpec(; iterations=50, normalizeReg=NoNormalization(), rho=nothing, theta=1, relTol=nothing,
              restart=:none, verbose=false)

The fast iterative shrinkage-thresholding algorithm (RegularizedLeastSquares' `FISTA`). Needs `AHA`
or `A`, and `b` or `AHb`. Allows one penalty of any kind, such as `L1` of a transform of the
image, and projections in every iteration. A penalty of a transform is exact only for an orthogonal
transform. $NORMALIZE_DOC `rho` is the step size (default: from a power iteration on `AHA`).
"""
Base.@kwdef struct FISTASpec <: RegLSSpec
  iterations::Int = 50
  normalizeReg::Normalization = NoNormalization()
  rho::Union{Nothing,Real} = nothing
  theta::Real = 1
  relTol::Union{Nothing,Real} = nothing
  restart::Symbol = :none
  verbose::Bool = false
end

"""
    OptISTASpec(; iterations=50, normalizeReg=NoNormalization(), rho=nothing, theta=1, relTol=nothing,
                verbose=false)

The optimized iterative shrinkage-thresholding algorithm (RegularizedLeastSquares' `OptISTA`).
Needs and allows the same as [`FISTASpec`](@ref).
"""
Base.@kwdef struct OptISTASpec <: RegLSSpec
  iterations::Int = 50
  normalizeReg::Normalization = NoNormalization()
  rho::Union{Nothing,Real} = nothing
  theta::Real = 1
  relTol::Union{Nothing,Real} = nothing
  verbose::Bool = false
end

"""
    POGMSpec(; iterations=50, normalizeReg=NoNormalization(), rho=nothing, theta=1, sigma_fac=1,
             relTol=nothing, restart=:none, verbose=false)

The proximal optimized gradient method (RegularizedLeastSquares' `POGM`). Needs and allows the
same as [`FISTASpec`](@ref).
"""
Base.@kwdef struct POGMSpec <: RegLSSpec
  iterations::Int = 50
  normalizeReg::Normalization = NoNormalization()
  rho::Union{Nothing,Real} = nothing
  theta::Real = 1
  sigma_fac::Real = 1
  relTol::Union{Nothing,Real} = nothing
  restart::Symbol = :none
  verbose::Bool = false
end

"""
    ADMMSpec(; iterations=10, normalizeReg=NoNormalization(), precon=nothing, rho=0.1, vary_rho=:none,
             iterationsCG=10, absTol=nothing, relTol=nothing, tolInner=1e-5, verbose=false)

The alternating direction method of multipliers (RegularizedLeastSquares' `ADMM`). Needs `AHA` or
`A`, and `b` or `AHb`. Allows any number of penalties and projections. A penalty of a transform is
split off with its transform, so it is exact for any linear transform, and with a basis that is not
orthogonal. Projections, and penalties restricted with `OnPart`, still go through the basis as in
the other solvers. $NORMALIZE_DOC `precon` preconditions the inner conjugate gradients (default: none).
"""
Base.@kwdef struct ADMMSpec <: RegLSSpec
  iterations::Int = 10
  normalizeReg::Normalization = NoNormalization()
  precon::Any = nothing
  rho::Any = 0.1
  vary_rho::Symbol = :none
  iterationsCG::Int = 10
  absTol::Union{Nothing,Real} = nothing
  relTol::Union{Nothing,Real} = nothing
  tolInner::Real = 1e-5
  verbose::Bool = false
end

"""
    SplitBregmanSpec(; iterations=10, normalizeReg=NoNormalization(), precon=nothing, rho=0.1,
                     iterationsInner=10, iterationsCG=10, absTol=nothing, relTol=nothing, tolInner=1e-5,
                     verbose=false)

The split Bregman method (RegularizedLeastSquares' `SplitBregman`). Needs and allows the same as
[`ADMMSpec`](@ref).
"""
Base.@kwdef struct SplitBregmanSpec <: RegLSSpec
  iterations::Int = 10
  normalizeReg::Normalization = NoNormalization()
  precon::Any = nothing
  rho::Any = 0.1
  iterationsInner::Int = 10
  iterationsCG::Int = 10
  absTol::Union{Nothing,Real} = nothing
  relTol::Union{Nothing,Real} = nothing
  tolInner::Real = 1e-5
  verbose::Bool = false
end

"""
    DirectSolverSpec(; normalizeReg=NoNormalization())

Solves the regularized normal equations with an LU factorization (RegularizedLeastSquares'
`DirectSolver`). Needs `A` as a matrix and `b`. Allows `L2` penalties with one weight for the
whole unknown, projections and one other term, applied after the solve.

!!! warning
    RegularizedLeastSquares' `DirectSolver` currently adds the L2 weight to every entry of `A'A`
    instead of its diagonal, so a nonzero L2 penalty gives a wrong solution. Use
    [`PseudoInverseSpec`](@ref) for L2 penalties until this is fixed. $NORMALIZE_DOC
"""
Base.@kwdef struct DirectSolverSpec <: RegLSSpec
  normalizeReg::Normalization = NoNormalization()
end

"""
    PseudoInverseSpec(; normalizeReg=NoNormalization())

Solves with the regularized pseudoinverse from a singular value decomposition of `A`
(RegularizedLeastSquares' `PseudoInverse`). Needs and allows the same as
[`DirectSolverSpec`](@ref).
"""
Base.@kwdef struct PseudoInverseSpec <: RegLSSpec
  normalizeReg::Normalization = NoNormalization()
end

"""
    OSSARTSpec(; iterations=10, normalizeReg=NoNormalization(), relaxation=1)

The ordered-subset simultaneous algebraic reconstruction technique (RegularizedLeastSquares'
`OSSART`). Needs `A` and `b`. If `A` is a `RowBlockOp` of LinearOperatorCollection.jl, its blocks
are the ordered subsets; otherwise `A` is one block (SIRT). The row and column sums are computed
from the blocks. Allows projections, applied after each block, and one penalty, applied after each
pass. $NORMALIZE_DOC `relaxation` lies in (0, 2).
"""
Base.@kwdef struct OSSARTSpec <: RegLSSpec
  iterations::Int = 10
  normalizeReg::Normalization = NoNormalization()
  relaxation::Real = 1
end

const RLS = RegularizedLeastSquares
rlssolver(::CGNRSpec) = RLS.CGNR
rlssolver(::KaczmarzSpec) = RLS.Kaczmarz
rlssolver(::FISTASpec) = RLS.FISTA
rlssolver(::OptISTASpec) = RLS.OptISTA
rlssolver(::POGMSpec) = RLS.POGM
rlssolver(::ADMMSpec) = RLS.ADMM
rlssolver(::SplitBregmanSpec) = RLS.SplitBregman
rlssolver(::DirectSolverSpec) = RLS.DirectSolver
rlssolver(::PseudoInverseSpec) = RLS.PseudoInverse
rlssolver(::OSSARTSpec) = RLS.OSSART
# the fields of the spec that are set, as keywords of the solver
rlsoptions(s::RegLSSpec) =
  (; (n => getfield(s, n) for n in fieldnames(typeof(s)) if getfield(s, n) !== nothing)...)
# whether the solver needs A and b (rows, a matrix), or also runs on AHA and AHb
needsA(::RegLSSpec) = false
needsA(::Union{KaczmarzSpec,DirectSolverSpec,PseudoInverseSpec,OSSARTSpec}) = true
# whether the solver needs A as a matrix
needsmatrix(::RegLSSpec) = false
needsmatrix(::Union{DirectSolverSpec,PseudoInverseSpec}) = true
# whether the solver folds L2 penalties into its iteration, or applies every penalty by its
# proximal map
foldsL2(::RegLSSpec) = false
foldsL2(::Union{CGNRSpec,KaczmarzSpec,DirectSolverSpec,PseudoInverseSpec}) = true
# whether the solver takes an L2 weight per value of the unknown
perentryL2(::RegLSSpec) = false
perentryL2(::KaczmarzSpec) = true
# whether the solver splits off every penalty with its own transform (regTrafo)
splits(::RegLSSpec) = false
splits(::Union{ADMMSpec,SplitBregmanSpec}) = true

# The role of a penalty or constraint in a solver of RegularizedLeastSquares, as its constructors
# sort the terms: a plain L2 penalty folded into the iteration (:fold), a projection, another term
# whose innermost term is L2 (:l2, which the L2-folding solvers would take for their L2 term), or
# any other term applied by its proximal map (:prox)
role(q::OnPart) = role(q.term)
role(q::AbstractPenalty) = q isa L2 ? :fold : :prox
role(q::Transformed) = role(q.term) in (:fold, :l2) ? :l2 : :prox
role(::Union{RealProjection,PositiveProjection,Projection}) = :projection
function role(r::RegularizedLeastSquares.AbstractRegularization)
  T = RegularizedLeastSquares.sinktype(r)
  T <: RegularizedLeastSquares.AbstractProjectionRegularization ? :projection :
    T <: RegularizedLeastSquares.L2Regularization ? :l2 : :prox
end

# The rules of the constructors, checked before any block is built: how many terms of a role the
# solver takes besides the folded L2 penalties and the projections
# CGNR applies only the real and the positive projection
takesprojection(::RegLSSpec, q) = true
takesprojection(spec::CGNRSpec, q::OnPart) = takesprojection(spec, q.term)
takesprojection(::CGNRSpec, q) =
  q isa Union{RealProjection,PositiveProjection} || q isa RLS.AbstractRegularization &&
    RLS.sinktype(q) <: Union{RLS.RealRegularization,RLS.PositiveRegularization}
maxprox(::RegLSSpec) = 1
maxprox(::CGNRSpec) = 0
maxprox(::Union{ADMMSpec,SplitBregmanSpec}) = typemax(Int)
function check(p::LinearInverseProblem, spec::RegLSSpec)
  name = nameof(typeof(spec))
  for q in p.constraints
    role(q) == :projection ||
      throw(ArgumentError("$(typeof(q)) is not a projection; it belongs to the penalties"))
  end
  for q in (p.constraints..., p.penalties...)
    role(q) == :projection && !takesprojection(spec, q) &&
      throw(ArgumentError("$name takes only RealProjection and PositiveProjection, got $(typeof(q))"))
  end
  roles = map(role, p.penalties)
  if foldsL2(spec)
    :l2 in roles && throw(ArgumentError("$name takes L2 penalties only without a transform; " *
                                        "for an L2 penalty of a transform use FISTASpec"))
    nprox = count(==(:prox), roles)
  else
    nprox = count(in((:fold, :l2, :prox)), roles)
  end
  if nprox > maxprox(spec)
    what = foldsL2(spec) ? "penalties besides plain L2 penalties" : "penalties"
    throw(ArgumentError("$name allows $(maxprox(spec)) $what, got $nprox" *
                        (spec isa CGNRSpec ? "; for L1 or a penalty with a transform use FISTASpec" : "")))
  end
  nothing
end

"""
    RegLSState

The solver of RegularizedLeastSquares for one block and the data it runs on.
"""
struct RegLSState{S,D,X}
  solver::S
  data::D
  x0::X
end

function init(bp::BlockProblem, spec::RegLSSpec; ctx::Context)
  t = bp.term
  name = nameof(typeof(spec))
  needsA(spec) && (t.A === nothing || t.b === nothing) &&
    throw(ArgumentError("$name needs the forward operator A and the data b"))
  needsmatrix(spec) && !(t.A isa AbstractMatrix) &&
    throw(ArgumentError("$name needs A as a matrix, got $(typeof(t.A))"))
  opts = merge(regoptions(bp, spec, ctx), rlsoptions(spec), blockoptions(t, spec))
  if needsA(spec)
    RegLSState(rlssolver(spec)(t.A; opts...), t.b, t.x0)
  elseif t.AHb !== nothing
    # the backend runs on the normal equations
    AHA = something(t.AHA, t.A === nothing ? nothing : t.A' * t.A)
    RegLSState(rlssolver(spec)(nothing; AHA, opts...), t.AHb, t.x0)
  elseif t.AHA === nothing
    RegLSState(rlssolver(spec)(t.A; opts...), t.b, t.x0)
  else
    RegLSState(rlssolver(spec)(t.A; AHA=t.AHA, opts...), t.b, t.x0)
  end
end

# the penalties and constraints as keywords of the solver
function regoptions(bp, spec, ctx)
  if splits(spec)
    reg, regTrafo = rlssplitterms(bp, ctx)
    isempty(reg) ? (;) : (; reg, regTrafo)
  else
    reg = rlsterms(bp, spec)
    # without such a term among the projections, DirectSolver and PseudoInverse need an L2 term and
    # the proximal gradient solvers one other term; their defaults are these terms with weight zero
    if !isempty(reg) && needsL2(spec) && !any(r -> RLS.sinktype(r) <: RLS.L2Regularization, reg)
      reg = [RLS.L2Regularization(0.0); reg]
    elseif !isempty(reg) && needsprox(spec) &&
           all(r -> RLS.sinktype(r) <: RLS.AbstractProjectionRegularization, reg)
      reg = [RLS.L1Regularization(0.0); reg]
    end
    isempty(reg) ? (;) : (; reg)
  end
end
needsL2(::RegLSSpec) = false
needsL2(::Union{DirectSolverSpec,PseudoInverseSpec}) = true
needsprox(::RegLSSpec) = false
needsprox(::Union{FISTASpec,OptISTASpec,POGMSpec}) = true
# keywords that come from the data term: the row blocks of OSSART
blockoptions(t, spec) = (;)
blockoptions(t, ::OSSARTSpec) =
  t.A isa RLS.LinearOperatorCollection.RowBlockOp ? (; blocks=t.A) : (;)

function solve!(s::RegLSState; callbacks=nothing)
  opts = (; (s.x0 === nothing ? (;) : (; x0=s.x0))..., (callbacks === nothing ? (;) : (; callbacks))...)
  RegularizedLeastSquares.solve!(s.solver, s.data; opts...)
end
