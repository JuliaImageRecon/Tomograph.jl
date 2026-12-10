# The context of a subproblem: what its operators and vectors are built for

"""
    Context(storage)

Where the operators and vectors of a subproblem live: for now the vector type, such as
`Vector{Float32}` or `CuVector{Float32}`. [`solve`](@ref) passes it to every function of a
[`Separable`](@ref), and an executor may give each of its workers its own. The solver computes with
what these functions build; the context only tells them what to build.
"""
struct Context{S}
  storage::Type{S}
end

"""
    storage(ctx)

The storage type the operators and vectors of a subproblem are built for.
"""
storage(ctx::Context) = ctx.storage
