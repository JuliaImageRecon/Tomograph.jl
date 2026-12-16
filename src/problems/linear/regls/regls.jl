# The backend RegularizedLeastSquares: solver specs, the translation of problems into its terms, and
# the interface of backends (check, init, reinit!, solve!). A module of its own that uses only the public
# interface of Tomograph, listed here.
module RegLS

import RegularizedLeastSquares, Tomograms
const RLS = RegularizedLeastSquares
using ..Tomograph: Context, DataTerm, Subproblem, TomographicProblem, AbstractLinearSolverSpec, AbstractPenalty,
                   Transformed, OnPart, L2, L1, TV, L21, Nuclear, LLR, PlugAndPlay, RealProjection, PositiveProjection,
                   Projection
import ..Tomograph: check, init, reinit!, solve!, isbackendterm, solverspec

"""
    RegLSSpec <: AbstractLinearSolverSpec

The solver specs of RegularizedLeastSquares: [`CGNRSpec`](@ref), [`KaczmarzSpec`](@ref),
[`FISTASpec`](@ref), [`OptISTASpec`](@ref), [`POGMSpec`](@ref), [`ADMMSpec`](@ref),
[`SplitBregmanSpec`](@ref), [`DirectSolverSpec`](@ref), [`PseudoInverseSpec`](@ref) and
[`OSSARTSpec`](@ref). Each field of a spec is a keyword of its solver, under the same name and with
the same default; the RegularizedLeastSquares docstring of the solver explains it.
"""
abstract type RegLSSpec <: AbstractLinearSolverSpec end

# terms of RegularizedLeastSquares, passed through untranslated
isbackendterm(::RLS.AbstractRegularization) = true

include("specs.jl")
include("terms.jl")
include("solvers.jl")

end

using .RegLS: RegLSSpec, CGNRSpec, KaczmarzSpec, FISTASpec, OptISTASpec, POGMSpec, ADMMSpec, SplitBregmanSpec,
              DirectSolverSpec, PseudoInverseSpec, OSSARTSpec
