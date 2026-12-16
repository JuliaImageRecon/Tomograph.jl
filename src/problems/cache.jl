# The solver kept between subproblems: subproblems that differ only in their data use one solver, with its
# work arrays and everything it computed from the operator, one after another.

# the solver state of a subproblem and the key of what it was built for
struct CachedSolver{K,S}
  key::K
  state::S
end

"""
    SolverCache()

The solver of the latest subproblem, a `CachedSolver`, or `nothing`, for subproblems that run one after
another. Its type may change from one subproblem to the next, for example with the type of the operator, so
the cache has no type parameters.
"""
mutable struct SolverCache
  latest::Union{Nothing,CachedSolver}
end
SolverCache() = SolverCache(nothing)

# drops the solver, so that its memory can be freed
clear!(c::SolverCache) = (c.latest = nothing; c)

# the solver for a subproblem: the cached one if it was built for the same key, otherwise a new one. The old
# solver is dropped before the new one is built, so that only one is in memory.
function cachedsolver!(c::SolverCache, subproblem, spec, ctx::Context)
  key = solverkey(subproblem, ctx)
  if c.latest !== nothing && c.latest.key === key
    state = reinit!(c.latest.state, subproblem, spec; ctx)
  else
    clear!(c)
    state = init(subproblem, spec; ctx)
  end
  c.latest = CachedSolver(key, state)
  state
end

"""
    SolverPool()

The caches of a parallel dimension that no running subproblem uses, by the number of their worker. Each
subproblem borrows one with `withcache`, so no two tasks use a solver at the same time and there are never
more caches than subproblems running at once, whichever tasks the executor runs them in.
"""
struct SolverPool
  idle::Dict{Int,Vector{SolverCache}}
  lock::ReentrantLock
end
SolverPool() = SolverPool(Dict{Int,Vector{SolverCache}}(), ReentrantLock())

# calls f with a cache the same worker used before, or a new one, and returns the cache to the pool
function withcache(f, pool::SolverPool, worker::Integer)
  caches(w) = get!(Vector{SolverCache}, pool.idle, w)
  cache = lock(() -> isempty(caches(worker)) ? SolverCache() : pop!(caches(worker)), pool.lock)
  f(cache)
  lock(() -> push!(caches(worker), cache), pool.lock)
  nothing
end
