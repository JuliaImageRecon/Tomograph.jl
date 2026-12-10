"""
    Tomograph

Linear inverse problems of tomographic reconstruction, independent of the imaging modality. A
problem gives the domain of the unknown, the operator and data of each block, and the penalties and
constraints. A solver spec chooses a solver of a backend (RegularizedLeastSquares), an executor
chooses where the blocks run, and the result is a `Tomogram` for an image domain. Loading data,
pre- and post-processing and building the problems stay in the modality packages.

Code layout: `context.jl` (what blocks are built for), `blocks/` (splitting a problem along
independent axes, and the macros), `problems/` (domains, penalties and constraints, linear problems
and the backend interface), `problems/linear/regls/` (the RegularizedLeastSquares backend) and
`execution/` (executors and `solve`).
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

# the documented interface; nothing is exported
public Context, storage, Blocks, independentaxes, @blocks, @problem, @independent, @storage, @context
public AbstractInverseProblem, JointDomain, LinearInverseProblem, DataTerm, OnPart, Penalty, L2, L1, TV, L21,
       Nuclear, LLR, PlugAndPlay, RealProjection, PositiveProjection, Projection
public AbstractLinearSolverSpec, BlockProblem, check, init, solve!, isbackendterm, allocate
public RegLSSpec, RegLSState, CGNRSpec, KaczmarzSpec, FISTASpec, OptISTASpec, POGMSpec, ADMMSpec, SplitBregmanSpec,
       DirectSolverSpec, PseudoInverseSpec, OSSARTSpec
public solve, AbstractExecutor, Worker, Serial, Threaded, parallelaxes, foreachjob, workers, withworker

end
