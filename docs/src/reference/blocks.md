# Blocks and Macros

When values along an axis of the domain are independent, such as slices or time frames, the
problem splits into blocks along that axis, and each block is solved on its own. [`Blocks`](@ref)
give the data term of every block, usually by a function that builds it when the block is solved.
Blocks nest like loops. The macros write the same nested `Blocks` in the form of a reconstruction
loop; [Write Blocks with Macros](@ref) shows them in use.

```@docs
Blocks
@problem
@blocks
@independent
@storage
@context
```
