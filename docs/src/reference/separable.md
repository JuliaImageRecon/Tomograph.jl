# Separable Problems and Macros

When values along a dimension of the domain are independent, such as slices or time frames, the
problem separates along that dimension into subproblems, and each subproblem is solved on its own.
[`Separable`](@ref) gives the data term of every subproblem, usually by a function that builds it
when the subproblem is solved. `Separable` nests like loops. The macros write the same nested
`Separable` in the form of a reconstruction loop; [Write Separable Problems with Macros](@ref) shows
them in use.

```@docs
Separable
@problem
@separable
@separate
@storage
@context
```
