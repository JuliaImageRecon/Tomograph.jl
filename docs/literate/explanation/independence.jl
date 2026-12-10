# # Independent and Coupled Values
#
# The values of a reconstruction depend on each other through the measurement. If a measured
# sample depends on two values, they must be solved together, because the operator couples them.
# If no sample depends on both, and no penalty connects them, they are independent, and the
# problem can be split.
#
# ## Blocks
#
# Tomograph splits a problem only where the modality says so. An axis of the domain is
# independent when the operator of the whole problem is block-diagonal along it: sorted by that
# axis, the data and the unknown fall into groups, and each group of data depends only on its own
# group of the unknown. Each block then has its own data and operator, and the penalties and
# constraints act on each block separately. Slices of a slice-by-slice scan with parallel or fan
# beams are independent, and so are frames of a dynamic scan that is reconstructed frame by
# frame. In a cone-beam CT scan, rays cross several slices, so the slices are coupled. Each block
# is a problem of its own, solved with its own solver; [Reconstruct a Stack of Slices](@ref)
# shows an example.
#
# A block's operator acts on the values of the block alone: the domain without its independent
# axes. Tomograph doesn't decide independence. Splitting coupled values gives wrong images, and
# merging independent ones gives slower solvers. Tomograph checks that the blocks run along axes
# of the domain with the right lengths, and that every penalty and constraint can be applied to
# each block on its own.
#
# ## Coupled values
#
# Coupled values stay in one block. In MRI with a receive array, all coils measure the same image,
# so the coil is an axis of the data, and one operator maps the image to the data of all coils
# ([Reconstruct Coupled Values](@ref)). Frames that a penalty along time connects, such as
# [`Nuclear`](@ref Tomograph.Nuclear), also stay together: the time axis stays in the domain of
# the block, and the operator takes all frames.
#
# ## The order of the values
#
# A solver sees a flat vector. Tomograph orders a block's values as the domain stores them in
# memory, without the independent axes. For a domain `(x, y, time)` with blocks along `time`, the
# unknown of a block has `x` fastest, then `y`. Without blocks along `time`, it is `x`, then `y`,
# then `time`. The operator must take its values in this order. A modality whose operator expects
# another order names the axes of its domain in that order, or permutes
# ([Match the Value Order of an Operator](@ref)). Tomograph never permutes data itself, since only
# the modality knows what a permutation costs.
#
# ## Several unknowns
#
# An unknown can have parts on different domains, such as an image and a background. A joint
# domain lists them. The block's vector holds the values of the parts one after the other, each in
# its own order, and the operator's columns follow ([Reconstruct Unknowns of Several Parts](@ref)).
# An axis that blocks split along must exist in every part.
