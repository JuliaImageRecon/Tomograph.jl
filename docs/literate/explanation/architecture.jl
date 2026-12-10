# # Modalities, Problems, Backends and Executors
#
# Reconstruction software needs several kinds of knowledge. What a scanner measures and how its
# data is stored belongs to a *modality*. How a reconstruction is set up as an optimization
# problem belongs to the *problem*. How to solve one block of it fast belongs to a *solver
# backend*, and where and when the blocks run to an *executor*. Tomograph holds the problem, talks
# to backends and executors through small interfaces, and leaves the modality out.

using Tomograph #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
diagram([(0.2, 2.5, 2.8, 1.2, "modality package\ndata, operators,\npre- and post-processing", :steelblue), #hide
         (3.6, 2.5, 2.8, 1.2, "Tomograph\ndomains, blocks,\npenalties, solver specs", :darkorange), #hide
         (7.0, 2.5, 2.8, 1.2, "solver backend\nCGNR, Kaczmarz, FISTA\n(RegularizedLeastSquares)", :seagreen), #hide
         (7.0, 0.3, 2.8, 1.2, "executor\nserial, threads,\nyour own", :firebrick), #hide
         (3.6, 0.3, 2.8, 1.2, "Tomograms\ndomains and images", :purple)], #hide
        [((3.0, 3.1), (3.6, 3.1)), ((6.4, 3.1), (7.0, 3.1)), ((6.4, 0.9), (7.0, 0.9)), #hide
         ((5.0, 2.5), (5.0, 1.5))]; size=(760, 300)) #hide

# ## The modality
#
# A modality package reads the measured data and knows what it means. It builds the operators,
# which may be anything from a matrix read from disk to a GPU kernel. It decides the
# reconstruction grid, which axes of the acquisition are independent, and which penalties its
# users may choose. After the reconstruction, it post-processes: takes the real part, scales to
# physical units, corrects, combines. None of this is general, and none of it is in Tomograph.
#
# ## The problem
#
# Tomograph knows the structure of a reconstruction: the domain of the unknown, how the problem
# splits into blocks, what data term each block has, which penalties and constraints apply.
# It sees operators only through their size. With this, it checks a problem before any expensive
# work (do the blocks match the domain, does every operator fit), calls the code of each block,
# and writes each solution into the right place of the result.
#
# ## The backend
#
# A solver backend runs the iterations. Tomograph translates its problems into the backend's
# terms: a solver spec into a solver, penalties into regularization terms, a penalty on a part of
# the unknown into a masked term, a basis into transformed terms. The specs name what a
# reconstruction needs (`CGNRSpec`, `KaczmarzSpec`, `FISTASpec`), not how the backend spells it,
# and a different backend could take their place.
#
# A backend implements three functions: `check` looks at the whole problem before anything is
# built and refuses what its solver can't do, `init` turns the problem of one block into a solver,
# and `solve!` runs it. [Extending](@ref) lists them.
#
# ## The executor
#
# The blocks of an independent axis can run in any order and at the same time. Whether they
# should, and where, depends on the machine and on the operators: a GPU per task, a pool of
# threads, or one after another because the operators keep state. An executor makes this choice.
# It names the axes it may run in parallel and runs their blocks; `solve` does the rest. The
# package that builds the operators picks the executor, since only it knows whether they may be
# shared. [Reconstruct in Parallel](@ref) uses one, [Write an Executor](@ref) writes one.
#
# ## Why not one package
#
# The reconstruction packages of different modalities set up the same kind of problems and solve
# them with the same backend. Each writes its own loops over slices and frames, its own
# translation of parameters into solver options, its own handling of threads and devices.
# Tomograph is that shared middle. A modality package that uses it keeps its own vocabulary toward
# its users, and all of them return images that other packages can read.
