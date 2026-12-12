# # Reconstruct Coupled Values
#
# In MRI with a receive array, all coils measure the same image at once, each weighted with its
# own sensitivity. We reconstruct the coils separately, as independent subproblems, and then
# together, as one problem whose operator couples them, from undersampled data.

using Tomograph, Tomograms, LinearOperatorCollection, FFTW
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
nothing #hide

# ## Simulating coil sensitivities
#
# Four coils sit around a slice of 64 × 64 pixels of 1 mm. Each coil sees the part of the object
# near it best. Its sensitivity is a smooth complex map with its own phase; the figure shows its
# magnitude. `slice_phantom` and `coil_sensitivities` are helpers of these docs (in
# `docs/utils/data.jl`).

n, nc = 64, 4
grid = GridGeometry((n, n); center=(0, 0))
truth = ComplexF64.(slice_phantom(grid))
sensitivities = coil_sensitivities(grid, nc)
images_figure(["coil $c" => Tomogram(sensitivities[c], grid) for c in 1:nc]; px=180) #hide

# ## Measuring through the coils
#
# Every coil measures the Fourier transform of the image times its sensitivity. To shorten the
# scan, only every second line of the Fourier space is measured, plus the lines in the center. The
# operator of coil `c` samples the FFT of the weighted image. It is composed from operators of
# LinearOperatorCollection.jl:

sampled = [iseven(ky) || abs(ky - (n ÷ 2 + 1)) <= 4 for kx in 1:n, ky in 1:n]
F = FFTOp(ComplexF64; shape=(n, n))
S = SamplingOp(ComplexF64; pattern=findall(vec(sampled)), shape=(n, n))
coil(c) = S * F * WeightingOp(ComplexF64; weights=vec(sensitivities[c]))
data = [coil(c) * vec(truth) for c in 1:nc]
sum(sampled) / n^2

# A little more than half of the lines are measured.

# ## Reconstructing each coil separately
#
# Reconstructed one at a time, each coil gives its own image, the object times the coil's
# sensitivity. The domain of the unknown has a coil dimension, and the problem separates along it.
# We combine the coil images by the root of the sum of squares and divide by the combined
# sensitivity, so that only the reconstruction errors remain.

coildomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2), coil=CategoricalAxis(1:nc)))
percoil = Separable(:coil, nc) do c, ctx
  DataTerm(A=S * F, b=data[c])
end
ctx = Context(Vector{ComplexF64})
separate = TomographicProblem(coildomain, percoil; penalties=[L2(1e-3)])
coilimages = solve(separate, CGNRSpec(; iterations=20); ctx)
rss(images) = sqrt.(dropdims(sum(abs2, images; dims=3); dims=3))
combined = rss(parent(coilimages)) ./ rss(cat(sensitivities...; dims=3))
images_figure(["coil image $c" => Tomogram(abs.(parent(coilimages)[:, :, c]), grid) for c in 1:nc]; #hide
              colorrange=(0, 0.6), px=180) #hide

# Each coil image misses half of its Fourier lines, so it is folded: a copy shifted by half the
# field of view lies on top of it. Solving every coil on its own can't bring the missing lines
# back.
#
# ## Reconstructing all coils together
#
# All coils see the same image. Solved together, the unknown is that one image, and the operator
# stacks the operators of the coils on top of each other:
#
# ```math
# \begin{pmatrix} A_1 \\ \vdots \\ A_{n_c} \end{pmatrix} x
# = \begin{pmatrix} b_1 \\ \vdots \\ b_{n_c} \end{pmatrix}
# ```
#
# Separated along the coils, as above, each row of blocks had an image of its own; here all rows
# share `x`. Two pixels that fold onto each other are weighted differently by each coil, so with
# four coils their values can be told apart. This is the idea of SENSE. The problem has one data
# term and doesn't separate:

E = vcat([coil(c) for c in 1:nc]...)
imagedomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2)))
problem = TomographicProblem(imagedomain, DataTerm(A=E, AHA=normalOperator(E), b=vcat(data...));
                               penalties=[L2(1e-3)])
reco = solve(problem, CGNRSpec(; iterations=20); ctx)
images_figure(["phantom" => Tomogram(truth, grid), "coils one by one" => Tomogram(combined, grid), #hide
               "coils together" => reco]; truth=Tomogram(truth, grid), colorrange=(0, 0.6), px=230) #hide

# Values that must be solved together go into one operator, and the problem separates only along
# values that can be solved separately. Both occur together: in a stack of slices measured with
# several coils, the slices are independent subproblems, and each holds all coils of its slice.
# [Independent and Coupled Values](@ref) explains the choice.
