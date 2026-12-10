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
import CommonSolve: solve, solve!, init

include("context.jl")
include("blocks/blocks.jl")
include("blocks/macros.jl")
include("problems/problems.jl")
include("execution/execution.jl")

# what users and modality packages use
export solve, LinearInverseProblem, DataTerm, JointDomain, Blocks, Context, storage
export @problem, @blocks, @independent, @storage, @context
export L2, L1, TV, L21, Nuclear, LLR, PlugAndPlay, Transformed, OnPart, RealProjection, PositiveProjection, Projection
export CGNRSpec, KaczmarzSpec, FISTASpec, OptISTASpec, POGMSpec, ADMMSpec, SplitBregmanSpec, DirectSolverSpec,
       PseudoInverseSpec, OSSARTSpec
export Serial, Threaded
# what backends, executors and new penalties use
public AbstractInverseProblem, AbstractLinearSolverSpec, BlockProblem, AbstractPenalty, check, init, solve!,
       isbackendterm, allocate, RegLSSpec
public AbstractExecutor, Worker, parallelaxes, foreachjob, workers, withworker

end
