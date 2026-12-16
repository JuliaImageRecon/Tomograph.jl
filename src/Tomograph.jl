"""
    Tomograph

Linear inverse problems of tomographic reconstruction, independent of the imaging modality. A
problem gives the domain of the unknown, the operator and data of each subproblem, and the penalties
and constraints. A solver spec chooses a solver of a backend (RegularizedLeastSquares), an executor
chooses where the subproblems run, and the result is a `Tomogram` for an image domain. Loading data,
pre- and post-processing and building the problems stay in the modality packages.

Code layout: `context.jl` (what subproblems are built for), `separable/` (separating a problem
along dimensions, and the macros), `problems/` (domains, penalties and constraints, linear problems
and the backend interface), `problems/linear/regls/` (the RegularizedLeastSquares backend) and
`execution/` (executors and `solve`).
"""
module Tomograph

using Compat: @compat

using Tomograms: Tomograms, AbstractDomain, ImageDomain
import OhMyThreads
import CommonSolve: solve, solve!, init

include("context.jl")
include("separable/separable.jl")
include("separable/macros.jl")
include("problems/problems.jl")
include("execution/execution.jl")

# what users and modality packages use
export solve, TomographicProblem, DataTerm, JointDomain, Separable, Context, storage
export @problem, @separable, @separate, @storage, @context
export L2, L1, TV, L21, Nuclear, LLR, PlugAndPlay, Transformed, OnPart, RealProjection, PositiveProjection, Projection
export CGNRSpec, KaczmarzSpec, FISTASpec, OptISTASpec, POGMSpec, ADMMSpec, SplitBregmanSpec, DirectSolverSpec,
       PseudoInverseSpec, OSSARTSpec
export Serial, Threaded
# what backends, executors and new penalties use
@compat public AbstractInverseProblem, AbstractLinearSolverSpec, Subproblem, AbstractPenalty, check, init, reinit!,
       solve!, isbackendterm, allocate, RegLSSpec, solverspec
@compat public AbstractExecutor, Worker, paralleldims, foreachsubproblem, workers, withworker

end
