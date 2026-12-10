# Solving and Executors

[`solve`](@ref solve(::Tomograph.AbstractInverseProblem, ::Any)) takes a problem and a solver spec
(see [RegularizedLeastSquares Solvers](@ref)), checks that the solver accepts the problem, solves
every block and returns the result. The [`Context`](@ref) is passed to every block function and
says what to build the operators and data for. An executor decides where and when the blocks run:
[`Serial`](@ref) one after another, [`Threaded`](@ref) in parallel tasks. Writing your own
executor is on [Extending](@ref).

```@docs
solve(::Tomograph.AbstractInverseProblem, ::Any)
Context
storage
Serial
Threaded
```
