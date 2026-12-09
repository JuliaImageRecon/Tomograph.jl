# # Modalities, Problems and Backends
#
# Reconstruction software has three kinds of knowledge. What a scanner measures and how data is
# stored is the knowledge of a *modality*. How a reconstruction is set up as an optimization
# problem is the knowledge of *problems*. How to solve the problem fast is the knowledge of a
# *solver backend*. Tomograph holds the middle one and keeps the others out.

using Tomograph #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
diagram([(0.2, 2.5, 2.8, 1.2, "modality package\ndata, operators,\npre- and post-processing", :steelblue), #hide
         (3.6, 2.5, 2.8, 1.2, "Tomograph\ndomains, blocks,\npenalties, solver specs", :darkorange), #hide
         (7.0, 2.5, 2.8, 1.2, "solver backend\nCGNR, Kaczmarz, FISTA\n(RegularizedLeastSquares)", :seagreen), #hide
         (3.6, 0.3, 2.8, 1.2, "Tomograms\ndomains and images", :purple)], #hide
        [((3.0, 3.1), (3.6, 3.1)), ((6.4, 3.1), (7.0, 3.1)), ((5.0, 2.5), (5.0, 1.5))]; size=(760, 300)) #hide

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
# ## Why not one package
#
# The reconstruction packages of different modalities set up the same kind of problems and solve
# them with the same backend; each writes its own loops over slices and frames, its own
# translation of parameters into solver options, its own handling of devices. Tomograph is that
# shared middle. A modality package that uses it keeps its own vocabulary toward its users, and
# all of them return images that other packages can read.
