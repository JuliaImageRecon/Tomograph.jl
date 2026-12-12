# # Independent and Coupled Values
#
# The values of a reconstruction depend on each other through the measurement. If a measured
# sample depends on two values, they must be solved together, because the operator couples them.
# If no sample depends on both, and no penalty connects them, they are independent, and the
# problem can be split.
#
# ## When a problem separates
#
# Tomograph splits a problem only where the modality says so. A dimension of the domain is
# independent when the operator of the whole problem is block-diagonal along it: sorted by that
# dimension, the data and the unknown fall into groups, and each group of data depends only on its
# own group of the unknown:
#
# ```math
# \begin{pmatrix} A_1 & & \\ & \ddots & \\ & & A_n \end{pmatrix}
# \begin{pmatrix} x_1 \\ \vdots \\ x_n \end{pmatrix}
# = \begin{pmatrix} b_1 \\ \vdots \\ b_n \end{pmatrix}
# ```
#
# If the penalties and constraints also act on each group separately, the
# objective is a sum of one term per group: the problem is *separable* along that dimension, and
# each group is a *subproblem* with its own data and operator. Slices of a slice-by-slice scan with
# parallel or fan beams are independent, and so are frames of a dynamic scan that is reconstructed
# frame by frame. In a cone-beam CT scan, rays cross several slices, so the slices are coupled. Each
# subproblem is a problem of its own, solved with its own solver; [Reconstruct a Stack of
# Slices](@ref) shows an example.
#
# A subproblem's operator acts on its own values alone: the domain without the dimensions the
# problem separates along. Tomograph doesn't decide independence. Splitting coupled values gives
# wrong images, and merging independent ones gives slower solvers. Tomograph checks that the
# problem separates along dimensions of the domain with the right lengths, and that every penalty
# and constraint can be applied to each subproblem on its own.
#
# ## When values are coupled
#
# Coupled values stay in one subproblem. In MRI with a receive array, all coils measure the same
# image, so the coil is a dimension of the data, and one operator maps the image to the data of all
# coils ([Reconstruct Coupled Values](@ref)). Its blocks are stacked, one row of blocks per coil,
# all acting on the same image:
#
# ```math
# \begin{pmatrix} A_1 \\ \vdots \\ A_n \end{pmatrix} x
# = \begin{pmatrix} b_1 \\ \vdots \\ b_n \end{pmatrix}
# ```
#
# Frames that a penalty along time connects, such as [`Nuclear`](@ref Tomograph.Nuclear), also stay
# together: the time dimension stays in the domain of the subproblem, and the operator takes all
# frames.
#
# ## How values are ordered
#
# A solver sees a flat vector. Tomograph orders a subproblem's values as the domain stores them in
# memory, without the dimensions the problem separates along. For a domain `(x, y, time)` separable
# along `time`, the unknown of a subproblem has `x` fastest, then `y`. Without separating along
# `time`, it is `x`, then `y`,
# then `time`. The operator must take its values in this order. A modality whose operator expects
# another order names the dimensions of its domain in that order, or permutes
# ([Match the Value Order of an Operator](@ref)). Tomograph never permutes data itself, since only
# the modality knows what a permutation costs.
#
# ## Several unknowns
#
# An unknown can have parts on different domains, such as an image and a background. A joint domain
# lists them. A subproblem's vector holds the values of the parts one after the other, each in its
# own order, and the operator's columns follow ([Reconstruct Unknowns of Several Parts](@ref)): its
# blocks sit side by side, one column of blocks per part.
#
# ```math
# \begin{pmatrix} A_1 & A_2 \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} = b
# ```
#
# A dimension the problem separates along must exist in every part.
#
# The same form arises on a single domain, along a dimension the problem doesn't separate along. In
# multi-contrast MPI, each particle type has its own system matrix `S_k`, and the measured signal is
# the sum of their signals, so the blocks of `S_k` sit side by side. The unknown is one image domain
# with dimensions `(x, y, z, contrast)`: with `contrast` last in memory, the columns of the operator
# follow the contrasts, and the result is one `Tomogram` with a contrast dimension. A joint domain
# is needed when the parts lie on different domains, such as an image and per-view offsets, or when
# they need different penalties, since [`OnPart`](@ref Tomograph.OnPart) selects parts of a joint
# domain.
