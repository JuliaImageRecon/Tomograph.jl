# # Match the Value Order of an Operator
#
# The unknown of a block is a flat vector. Tomograph orders its values as the domain of the
# problem orders them in memory, with the independent axes left out, and the operator must take
# them in that order. (For a joint domain, the parts follow each other in the order of the
# [`JointDomain`](@ref Tomograph.JointDomain) keywords.) When an operator expects another order,
# you can either name the axes of the domain in the operator's order, or put a permutation in front
# of the operator.

using Tomograph, Tomograms, LinearOperators
using Tomograph: Context, DataTerm, LinearInverseProblem, CGNRSpec

# ## An operator in another order
#
# Two frames of 4 × 3 pixels, observed by an operator that takes the values with the frame index
# fastest: `[x₁ at frame 1, x₁ at frame 2, x₂ at frame 1, …]`. The domain lists `x`, `y`, `frame`;
# in memory, `x` varies fastest.

grid = GridGeometry((4, 3))
A = randn(40, 24)
truth = randn(2, 4, 3)          # in the operator's order: frame, x, y
b = A * vec(truth)
ctx = Context(Vector{Float64})
solveit(xdomain, A) = Tomograph.solve(LinearInverseProblem(xdomain, DataTerm(A=A, b=b)),
                                      CGNRSpec(; iterations=50); ctx, eltype=Float64)
nothing #hide

# ## Name the axes in the operator's order
#
# The order of the axes of an `ImageDomain` is its memory order. With `frame` first, the domain
# matches the operator, and the result is stored with the frame fastest, in the same order as
# `truth`:

framefirst = ImageDomain(grid; axes=(frame=1:2, x=GridAxis(1), y=GridAxis(2)))
reco = solveit(framefirst, A)
Tomograms.dims(reco), isapprox(parent(reco), truth; rtol=1e-4)

# ## Permute in front of the operator
#
# To keep the domain in the order the rest of the package uses, put a permutation in front of the
# operator: `A P`, where `P` reorders the domain's values into the operator's order. The result is
# then stored as `x`, `y`, `frame`, so it equals `truth` permuted into that order:

xyframe = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2), frame=1:2))
P = LinearOperator(Float64, 24, 24, false, false,
                   (y, x) -> copyto!(y, vec(permutedims(reshape(x, 4, 3, 2), (3, 1, 2)))), nothing,
                   (x, y) -> copyto!(x, vec(permutedims(reshape(y, 2, 4, 3), (2, 3, 1)))))
reco = solveit(xyframe, A * P)
Tomograms.dims(reco), isapprox(parent(reco), permutedims(truth, (2, 3, 1)); rtol=1e-4)

# Both give the same values, up to the tolerance at which the solver stops. The first costs
# nothing while solving, but the result has the operator's order, and the package may have to
# permute it afterwards. The second costs a permutation per product and gives the result in the
# order the package uses.
