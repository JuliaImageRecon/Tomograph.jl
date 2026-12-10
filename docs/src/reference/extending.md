# Extending

## Domains

A modality package defines domains for unknowns without a grid as subtypes of
`Tomograms.AbstractDomain` with methods of `Tomograms.dims` and `Base.size`, and may choose the
array its solution is written to:

```@docs
Tomograph.allocate
```

## Backends

A backend defines an abstract subtype of `AbstractLinearSolverSpec` with one spec per solver, and
implements `check`, `init` and `solve!` for it. Its own terms pass through with `isbackendterm`.

```@docs
Tomograph.AbstractLinearSolverSpec
Tomograph.BlockProblem
Tomograph.check
Tomograph.init
Tomograph.solve!
Tomograph.isbackendterm
Tomograph.RegLSSpec
Tomograph.RegLSState
```

## Executors

An executor names the axes it may run in parallel and runs the jobs of those axes, either itself
(`foreachjob`) or as a pool of workers (`workers`, `withworker`).

```@docs
Tomograph.AbstractExecutor
Tomograph.Worker
Tomograph.parallelaxes
Tomograph.foreachjob
Tomograph.workers
Tomograph.withworker
```
