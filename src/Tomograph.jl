"""
    Tomograph

Linear inverse problems on named domains, independent of the imaging modality. A problem states
what is solved: the operator, the measured data with its domain, the domain of the unknown,
penalties and constraints. Solver specs state how, and Tomograph translates a problem into the
details of a solver backend. Independent blocks run serially or in parallel, and the result is a
`Tomogram` for an image domain. Modalities keep loading data, pre- and post-processing and
building their problems.

The code has three layers: problems (`problems/`, what is solved), backends
(`problems/linear/regls/`, how one block is solved) and executors (`execution/`, where and when
the blocks run).
"""
module Tomograph

using Tomograms: Tomograms, AbstractDomain, ImageDomain
import RegularizedLeastSquares
import OhMyThreads

include("context.jl")
include("blocks/blocks.jl")
include("blocks/macros.jl")
include("problems/problems.jl")
include("execution/execution.jl")

end
