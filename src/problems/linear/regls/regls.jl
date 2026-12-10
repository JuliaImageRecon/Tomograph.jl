# The backend RegularizedLeastSquares: solver specs, the translation of problems into its terms, and
# the interface of backends (check, init, solve!)

"""
    RegLSSpec <: AbstractLinearSolverSpec

The solver specs of RegularizedLeastSquares: [`CGNRSpec`](@ref), [`KaczmarzSpec`](@ref),
[`FISTASpec`](@ref).
"""
abstract type RegLSSpec <: AbstractLinearSolverSpec end

# terms of RegularizedLeastSquares, passed through untranslated
isbackendterm(::RegularizedLeastSquares.AbstractRegularization) = true

include("problem.jl")
include("solve.jl")
