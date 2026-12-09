"""
    Tomograph

Linear inverse problems on named domains, independent of the imaging modality. A problem states
what is solved: the operator, the measured data with its domain, the domain of the unknown,
penalties and constraints. Solver specs state how, and Tomograph translates a problem into the
details of a solver backend. Independent blocks run serially or in parallel, and the result is a
`Tomogram` for an image domain. Modalities keep loading data, pre- and post-processing and
building their problems.
"""
module Tomograph

using Tomograms: Tomograms, AbstractDomain, ImageDomain
import RegularizedLeastSquares

include("blocks.jl")
include("problems.jl")
include("solve.jl")
include("macros.jl")

end
