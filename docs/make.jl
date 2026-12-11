using Documenter, Literate, Tomograph
# loaded before the pages, which draw with it
using CairoMakie

# Pages are Literate scripts in literate/<section>/, rendered to src/generated/<section>/ and run
# when the documentation is built, so that they also test the package.
const LITERATE = joinpath(@__DIR__, "literate")
const GENERATED = joinpath(@__DIR__, "src", "generated")
for dir in readdir(LITERATE), file in filter(endswith(".jl"), readdir(joinpath(LITERATE, dir)))
  Literate.markdown(joinpath(LITERATE, dir, file), joinpath(GENERATED, dir); documenter=true)
end

DocMeta.setdocmeta!(Tomograph, :DocTestSetup, :(using Tomograph); recursive=true)

makedocs(;
  modules=[Tomograph],
  sitename="Tomograph.jl",
  pagesonly=true,
  warnonly=get(ENV, "DOCS_DRAFT", "") == "1" ? [:cross_references, :missing_docs] : Symbol[],  # DRAFT
  checkdocs=:public,
  authors="Niklas Hackelberg and contributors",
  repo=Remotes.GitHub("JuliaImageRecon", "Tomograph.jl"),
  format=Documenter.HTML(;
    prettyurls=get(ENV, "CI", "false") == "true",
    canonical="https://JuliaImageRecon.github.io/Tomograph.jl",
    edit_link="main",
    collapselevel=1,
  ),
  # Diataxis: tutorials to learn, how-to guides for tasks, explanation for understanding,
  # reference for looking things up
  pages=[
    "Home" => "index.md",
    "Getting Started" => "generated/examples/getting_started.md",
    "Tutorials" => [
      "Reconstruct a Stack of Slices" => "generated/tutorials/slices.md",
      "Reconstruct a Time Series" => "generated/tutorials/timeseries.md",
      "Reconstruct Coupled Values" => "generated/tutorials/coupled.md",
      "Choose Penalties and Constraints" => "generated/tutorials/penalties.md",
      "Reconstruct from Few Samples" => "generated/tutorials/compressed.md",
      "Reconstruct in Parallel" => "generated/tutorials/parallel.md",
    ],
    "How-To Guides" => [
      "Modality" => [
        "Connect a Modality Package" => "generated/howto/modality.md",
      ],
      "Operators" => [
        "Use Operators from Other Packages" => "generated/howto/native.md",
        "Write Your Own Operator" => "generated/howto/own.md",
        "Solve from the Normal Equations" => "generated/howto/normal.md",
        "Reconstruct Coefficients in a Basis" => "generated/howto/basis.md",
        "Weight the Data" => "generated/howto/weights.md",
        "Match the Value Order of an Operator" => "generated/howto/order.md",
      ],
      "Problems" => [
        "Reconstruct Unknowns of Several Parts" => "generated/howto/joint.md",
        "Use Terms of the Backend" => "generated/howto/backend.md",
        "Write Separable Problems with Macros" => "generated/howto/macros.md",
      ],
      "Execution" => [
        "Run on the GPU" => "generated/howto/gpu.md",
        "Share or Copy Operators Across Subproblems" => "generated/howto/sharing.md",
        "Follow the Iterations" => "generated/howto/callbacks.md",
        "Write an Executor" => "generated/howto/executor.md",
      ],
    ],
    "Explanation" => [
      "Tomography and Inverse Problems" => "generated/explanation/tomography.md",
      "Modalities, Problems, Backends and Executors" => "generated/explanation/architecture.md",
      "Independent and Coupled Values" => "generated/explanation/independence.md",
    ],
    "Reference" => [
      "Problems and Domains" => "reference/problems.md",
      "Penalties and Constraints" => "reference/penalties.md",
      "Separable Problems and Macros" => "reference/separable.md",
      "Solving and Executors" => "reference/solving.md",
      "RegularizedLeastSquares Solvers" => "reference/regls.md",
      "Extending" => "reference/extending.md",
    ],
  ],
)

deploydocs(repo="github.com/JuliaImageRecon/Tomograph.jl.git", devbranch="main", push_preview=true)
