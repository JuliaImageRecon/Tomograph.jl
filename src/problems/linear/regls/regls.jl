# The backend RegularizedLeastSquares: solver specs, the translation of problems into its terms, and
# the interface of backends (check, init, solve!)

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
isbackendterm(::RegularizedLeastSquares.AbstractRegularization) = true

include("problem.jl")
include("solve.jl")
