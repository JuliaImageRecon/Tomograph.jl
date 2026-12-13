# Solving and Executors

[`solve`](@ref solve(::Tomograph.AbstractInverseProblem, ::Any)) takes a problem and a solver spec
(see [RegularizedLeastSquares Solvers](@ref)), checks that the solver accepts the problem, solves
every subproblem and returns the result. The [`Context`](@ref) of the problem, from its `storage`
or its data, is passed to every function of a [`Separable`](@ref) and says what to build the
operators and data for. An executor decides where and
when the subproblems run:
[`Serial`](@ref) one after another, [`Threaded`](@ref) in parallel tasks. Writing your own
executor is on [Extending](@ref).

```@docs
solve(::Tomograph.AbstractInverseProblem, ::Any)
Context
storage
Serial
Threaded
```
