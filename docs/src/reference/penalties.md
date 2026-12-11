# Penalties and Constraints

Penalties favor plausible images, and constraints exclude impossible ones. Both are stated in
Tomograph's terms, independent of the solver, and they are the same for every subproblem. A penalty is
given on its own (`L2(1.0)`), of a transform of the unknown ([`Transformed`](@ref)), or restricted
to parts of a joint domain ([`OnPart`](@ref)). Penalties such as [`TV`](@ref) name the dimensions
they act along, and Tomograph finds them in the domain. Which solver takes which penalties is listed
with the solvers ([RegularizedLeastSquares Solvers](@ref)). Terms of the backend that Tomograph
doesn't have can be passed as they are ([Use Terms of the Backend](@ref)).

## Penalties

```@docs
L2
L1
TV
L21
Nuclear
LLR
PlugAndPlay
```

## Constraints

```@docs
RealProjection
PositiveProjection
Projection
```

## Where a term acts

```@docs
Transformed
OnPart
```
