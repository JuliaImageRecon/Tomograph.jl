using Documenter, Tomograph

DocMeta.setdocmeta!(Tomograph, :DocTestSetup, :(using Tomograph); recursive=true)

makedocs(;
  modules=[Tomograph],
  sitename="Tomograph.jl",
  pagesonly=true,
  checkdocs=:exports,
  authors="Niklas Hackelberg and contributors",
  repo=Remotes.GitHub("JuliaImageRecon", "Tomograph.jl"),
  format=Documenter.HTML(;
    prettyurls=get(ENV, "CI", "false") == "true",
    canonical="https://JuliaImageRecon.github.io/Tomograph.jl",
    edit_link="main",
  ),
  pages=["Home" => "index.md"],
)

deploydocs(repo="github.com/JuliaImageRecon/Tomograph.jl.git", devbranch="main", push_preview=true)
