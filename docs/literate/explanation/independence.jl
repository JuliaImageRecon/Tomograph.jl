# # Independent and Coupled Values
#
# The values of a reconstruction depend on each other through the measurement. If two values are
# measured together, by the same samples, they must be solved together: the operator couples them.
# If no measurement involves both, they are independent, and the problem splits.
#
# ## Blocks
#
# Tomograph splits a problem only where the modality says so. An axis of the domain is
# independent when every block along it has its own data and its own operator, and no
# penalty or constraint connects the blocks. Slices of a slice-by-slice scan are independent,
# and so are frames of a dynamic scan measured one after the other. Each block is a problem of its
# own, solved with its own solver. The [tutorials](../tutorials/slices.md) show examples.
#
# A block's operator acts on the values of the block alone, the domain without its independent
# axes. Tomograph does not decide independence: splitting coupled values gives wrong images, and
# merging independent ones gives slow solvers. Tomograph checks only that the blocks run along
# axes of the domain with the right lengths.
#
# ## Coupled values
#
# Values measured together stay in one block: the coils of a receive array that measure the same
# image ([Reconstruct Coupled Values](@ref)), frames that a penalty along time connects, the
# echoes of a model with shared parameters. Their axis stays in the domain of the block, and the
# operator takes all of them.
#
# ## The order of the values
#
# A solver sees a flat vector. Tomograph orders a block's values as the domain stores them in
# memory, without the independent axes: for a domain `(x, y, time)` with blocks along `time`, the
# unknown of a block is `x` fastest, then `y`. Without blocks along `time`, it is `x`, then `y`,
# then `time`. The operator must take its values in this order; a modality whose operator
# expects another order names the axes of its domain in that order, or permutes
# ([Match the Value Order of an Operator](@ref)). Tomograph never permutes data itself: the
# modality knows whether a permutation is free.
#
# ## Several unknowns
#
# An unknown can have parts on different domains, such as an image and a background. A joint
# domain lists them; the block's vector holds the values of the parts one after the other, each in
# its own order, and the operator's columns follow ([Reconstruct Unknowns of Several Parts](@ref)).
# An axis that blocks split along must exist in every part.
