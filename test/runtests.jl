# Test items (TestItemRunner): run all with `Pkg.test()`, a selection by tags with e.g.
# `Pkg.test(test_args=["aqua"])`, single items from VS Code.
#
# Tags: :aqua, :blocks, :macros, :joint, :penalties, :execution, :solvers, :terms

using TestItemRunner

const TAGS = Symbol.(ARGS)

@run_package_tests filter = ti -> isempty(TAGS) || any(in(ti.tags), TAGS)
