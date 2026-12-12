# The solvers of RegularizedLeastSquares as specs: one per solver, its options as fields

const NoNormalization = RLS.NoNormalization
const Normalization = RLS.AbstractRegularizationNormalization

# Every field of a spec is a keyword of its solver, under the same name and with the same default;
# `nothing` stands for a default the solver computes from the operator (such as `rho` and `relTol`)
# and is not passed on.

const NORMALIZE_DOC = """`normalizeReg` is RegularizedLeastSquares' normalization of the penalty weights
(`NoNormalization()`, `MeasurementBasedNormalization()`, `SystemMatrixBasedNormalization()`), computed per
subproblem; `SystemMatrixBasedNormalization()` needs `A`."""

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


# the solver types of RegularizedLeastSquares as names of their specs, for solverspec
for (solver, spec) in ((:CGNR, :CGNRSpec), (:Kaczmarz, :KaczmarzSpec), (:FISTA, :FISTASpec), (:OptISTA, :OptISTASpec),
                       (:POGM, :POGMSpec), (:ADMM, :ADMMSpec), (:SplitBregman, :SplitBregmanSpec),
                       (:DirectSolver, :DirectSolverSpec), (:PseudoInverse, :PseudoInverseSpec), (:OSSART, :OSSARTSpec))
  @eval solverspec(::Type{RLS.$solver}; options...) = solverspec($spec; options...)
end
