# Problems and Domains

A reconstruction is stated as a [`LinearInverseProblem`](@ref): the domain of the unknown, the
data of every subproblem, and the penalties and constraints. The domain is a domain of Tomograms.jl,
usually an `ImageDomain`, or a [`JointDomain`](@ref) when the unknown has several parts. The data
of a subproblem is a [`DataTerm`](@ref): the operator and the measured data, or their
normal-equation forms. How a problem separates into subproblems is on
[Separable Problems and Macros](@ref), how it is solved on
[Solving and Executors](@ref).

```@docs
Tomograph
LinearInverseProblem
DataTerm
JointDomain
```
