# RegularizedLeastSquares Solvers

The solvers of [RegularizedLeastSquares.jl](https://github.com/JuliaImageRecon/RegularizedLeastSquares.jl)
([documentation](https://juliaimagerecon.github.io/RegularizedLeastSquares.jl/stable/)) are
Tomograph's backend for linear problems. Each solver has a spec, whose fields are the keyword
options of the solver under the same names and with the same defaults; the RegularizedLeastSquares
docstrings of the solvers explain them in detail. An option left at `nothing` is computed by the
solver. The docstrings below say what each solver needs from a data term and which penalties and
constraints it takes; `solve` checks this before any subproblem is built.

Code that keeps the solver and its options apart, such as the parameters of a reconstruction
package, builds the spec with `Tomograph.solverspec`. It takes the solver types of
RegularizedLeastSquares as names, and leaves out the options a solver doesn't have, so the same
options work with every solver.

```@docs
Tomograph.RegLSSpec
CGNRSpec
KaczmarzSpec
FISTASpec
OptISTASpec
POGMSpec
ADMMSpec
SplitBregmanSpec
DirectSolverSpec
PseudoInverseSpec
OSSARTSpec
Tomograph.solverspec
```
