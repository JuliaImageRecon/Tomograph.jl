# The context of a block: what its parts are built for

"""
    Context(storage)

Where the operators and vectors of a block live: for now the vector type, such as
`Vector{Float32}` or `CuVector{Float32}`. [`solve`](@ref) passes it to every block function, and an
executor may give each of its workers its own. The solver computes with what the block functions
build; the context only tells them what to build.
"""
struct Context{S}
  storage::Type{S}
end

"""
    storage(ctx)

The storage type the parts of a block are built for.
"""
storage(ctx::Context) = ctx.storage
