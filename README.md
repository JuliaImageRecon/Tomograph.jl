# Tomograph.jl

Tomograph.jl solves linear inverse problems on named domains, independent of the imaging modality.
A problem states the operator, the measured data with its domain, the domain of the unknown,
penalties and constraints; solver specs say how to solve it, and Tomograph translates both into the
details of a solver backend such as
[RegularizedLeastSquares.jl](https://github.com/JuliaImageRecon/RegularizedLeastSquares.jl).
Independent blocks run serially or in parallel, and images come back as
[Tomograms.jl](https://github.com/JuliaImageRecon/Tomograms.jl) `Tomogram`s. Modality packages keep
loading data, pre- and post-processing and building their problems.

[![](https://img.shields.io/badge/docs-dev-blue.svg)](https://JuliaImageRecon.github.io/Tomograph.jl/dev)
[![Build Status](https://github.com/JuliaImageRecon/Tomograph.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/JuliaImageRecon/Tomograph.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![codecov](https://codecov.io/gh/JuliaImageRecon/Tomograph.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/JuliaImageRecon/Tomograph.jl)

> [!IMPORTANT]
> Tomograph.jl is in early development. Nothing is released and the interface changes freely.

Part of the [JuliaImageRecon](https://github.com/JuliaImageRecon) family.
