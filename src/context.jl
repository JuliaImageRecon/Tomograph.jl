# The context of a block: what its parts are built for

"""
    Context(storage)

What the parts of one block are built for: the storage type (`Vector{Float32}`, a GPU array type),
later the device.
"""
struct Context{S}
  storage::Type{S}
end

"""
    storage(ctx)

The storage type the parts of a block are built for.
"""
storage(ctx::Context) = ctx.storage
