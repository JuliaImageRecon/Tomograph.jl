# The context of a subproblem: what its operators and vectors are built for

"""
    Context(storage)

Where the operators and vectors of a subproblem live: for now the vector type, such as
`Vector{Float32}` or `CuVector{Float32}`. A [`TomographicProblem`](@ref) holds one, given as its
`storage` or taken from its data; [`solve`](@ref) passes it to every function of a
[`Separable`](@ref), and an executor may give each of its workers its own. The solver computes with
what these functions build; the context only tells them what to build. `eltype(ctx)` is the element
type of the storage, which the storage type must name; the result of `solve` has the element type
of the problem's context.
"""
struct Context{S}
  storage::Type{S}
  function Context(storage::Type{S}) where {S}
    isconcretetype(eltype(storage)) ||
      throw(ArgumentError("a Context needs a storage type with an element type, such as Context(Vector{Float32}), " *
                          "got $storage"))
    new{S}(storage)
  end
end

"""
    storage(ctx)

The storage type the operators and vectors of a subproblem are built for.
"""
storage(ctx::Context) = ctx.storage

# the element type of the context: of its storage
Base.eltype(::Type{Context{S}}) where {S} = eltype(S)
