# Test items (TestItemRunner): run all with `Pkg.test()`, a selection by tags with e.g.
# `Pkg.test(test_args=["aqua"])`, single items from VS Code.
#
# Tags: :aqua, :separable, :macros, :joint, :penalties, :execution, :solvers, :reuse, :terms, :gpu
# Items tagged :gpu run on Array here and on JLArrays or a GPU with `julia test/gpu/run.jl <backend>`.

using TestItemRunner

const TAGS = Symbol.(ARGS)

@run_package_tests filter = ti -> isempty(TAGS) || any(in(ti.tags), TAGS)
