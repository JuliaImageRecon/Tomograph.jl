# The test items tagged :gpu on a GPU backend: `julia test/gpu/run.jl <backend>` with backend
# jlarrays (GPU arrays on the CPU), cuda, rocm or metal. Runs in a temporary environment with
# Tomograph from this repository, its test dependencies and the backend package, so the GPU packages
# never become test dependencies. The local checkouts named in [sources] are developed as well,
# since a temporary environment does not read the sources of its dependencies.

using Pkg, TOML

const BACKENDS = Dict("jlarrays" => "JLArrays", "cuda" => "CUDA", "rocm" => "AMDGPU", "metal" => "Metal")
length(ARGS) == 1 && haskey(BACKENDS, ARGS[1]) ||
  error("usage: julia test/gpu/run.jl <backend>, backend one of $(join(keys(BACKENDS), ", "))")

const ROOT = normpath(joinpath(@__DIR__, "..", ".."))
const PROJECT = TOML.parsefile(joinpath(ROOT, "Project.toml"))
const TESTDEPS = [collect(keys(PROJECT["deps"])); PROJECT["targets"]["test"]]
const SOURCES = [normpath(joinpath(ROOT, s["path"]))
                 for s in values(get(PROJECT, "sources", Dict())) if haskey(s, "path")]

Pkg.activate(; temp=true)
Pkg.develop([[PackageSpec(path=p) for p in SOURCES]; PackageSpec(path=ROOT)])
Pkg.add([BACKENDS[ARGS[1]]; setdiff(TESTDEPS, [basename(p) for p in SOURCES], ["Tomograms"])])

ENV["TOMOGRAPH_TEST_DEVICE"] = ARGS[1]
using TestItemRunner
TestItemRunner.run_tests(ROOT; filter=ti -> :gpu in ti.tags)
