# # Modalities, Problems, Backends and Executors
#
# Reconstruction software combines several kinds of knowledge. A *modality* package knows what a
# scanner measures and how its data are stored. The *problem* describes the reconstruction as an
# optimization problem. A *solver backend* solves one subproblem of it, and an *executor* decides
# where and when the subproblems run. Tomograph holds the problem and talks to backends and
# executors through small interfaces. It knows nothing about any modality.
#
# In the diagram, an arrow points from a package to one it uses.

using Tomograph #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
diagram([(0.2, 2.5, 2.8, 1.2, "modality package\ndata, operators,\npre- and post-processing", :steelblue), #hide
         (3.6, 2.5, 2.8, 1.2, "Tomograph\ndomains, subproblems,\npenalties, solver specs", :darkorange), #hide
         (7.0, 2.5, 2.8, 1.2, "solver backend\nCGNR, Kaczmarz, FISTA\n(RegularizedLeastSquares)", :seagreen), #hide
         (7.0, 0.3, 2.8, 1.2, "executor\nserial, threads,\nyour own", :firebrick), #hide
         (3.6, 0.3, 2.8, 1.2, "Tomograms\ndomains and images", :purple)], #hide
        [((3.0, 3.1), (3.6, 3.1)), ((6.4, 3.1), (7.0, 3.1)), ((6.4, 2.6), (7.0, 1.5)), #hide
         ((5.0, 2.5), (5.0, 1.5)), ((1.6, 2.5), (3.6, 1.0))]; size=(760, 300)) #hide

# ## What a modality provides
#
# A modality package reads the measured data and knows what they mean. It builds the operators,
# which may be anything from a matrix read from disk to a GPU kernel. It decides the
# reconstruction grid, which dimensions of the acquisition are independent, and which penalties its
# users may choose. After the reconstruction, it post-processes the image, for example by taking
# the real part, scaling to physical units, or combining images. All of this is specific to the
# modality, so none of it is in Tomograph.
#
# ## What a problem describes
#
# Tomograph knows the structure of a reconstruction: the domain of the unknown, how the problem
# separates into subproblems, the data term of each subproblem, and the penalties and constraints.
# It sees operators only through their size. With this, it checks a problem before any expensive
# work (whether the subproblems match the domain and the operators fit), runs the code of each
# subproblem, and writes each solution into the right place of the result. The code is in
# `src/problems/` and `src/separable/`.
#
# ## How a backend solves it
#
# A solver backend runs the iterations. Tomograph translates its problems into the backend's
# terms: penalties into regularization terms, a penalty on a part of the unknown into a masked
# term, a basis into transformed terms. The solver specs belong to the backend. `CGNRSpec` and
# the others are the solvers of RegularizedLeastSquares (in `src/problems/linear/regls/`), with
# their options under the same names. Another backend would bring its own specs, while the
# problems stay the same.
#
# A backend implements three functions. `check` looks at the penalties and constraints of the whole
# problem before any subproblem is built, and refuses what its solver can't do. `init` turns one
# subproblem into a solver, and refuses data terms that lack what the solver needs, such as a
# matrix for Kaczmarz. `reinit!` gives an existing solver the data of another subproblem with the same
# operator. `solve!` runs the solver. [Extending](@ref) lists them.
#
# ## How an executor runs subproblems
#
# The subproblems along a dimension can run in any order and at the same time. Whether they should,
# and where, depends on the machine and on the operators: a GPU per task, a pool of threads, or one
# after another because the operators keep state. An executor makes this choice (in
# `src/execution/`). It names the dimensions it may run in parallel and runs their subproblems, and
# `solve` does the rest. The package that builds the operators picks the executor, since only it
# knows whether they may be shared. [Reconstruct in Parallel](@ref) uses one, and [Write an
# Executor](@ref) writes one.
#
# ## Why not one package
#
# The reconstruction packages of different modalities set up the same kind of problems and solve
# them with the same backend. Each writes its own loops over slices and frames, translates its
# parameters into solver options, and handles threads and devices. Tomograph is meant to do this
# once for all of them. A modality package that uses it keeps its own vocabulary for its users,
# and returns images as `Tomogram`s that other packages can read.
