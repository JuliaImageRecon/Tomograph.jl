# # Reconstruct Coupled Values
#
# Not every axis of a measurement is independent. A receive array of several coils measures the
# same image at once, each coil weighted with its own sensitivity. The coils can be reconstructed
# one by one, as independent blocks, or together, as one block whose operator couples them. This
# tutorial does both and shows why the difference matters when data is missing.

using Tomograph, Tomograms, LinearOperatorCollection, FFTW
using Tomograph: Context, Blocks, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
nothing #hide

# ## The coils
#
# Four coils around a slice of 64 × 64 pixels of 1 mm. Each coil sees the part of the object near it
# best; its sensitivity is a smooth map with its own phase.

n, nc = 64, 4
grid = GridGeometry((n, n); center=(0, 0))
truth = ComplexF64.(slice_phantom(grid))
sensitivities = coil_sensitivities(grid, nc)
images_figure(["coil $c" => Tomogram(sensitivities[c], grid) for c in 1:nc]; px=180) #hide

# ## The measurement
#
# Every coil measures the Fourier transform of the image times its sensitivity. To halve the scan
# time, only every second line of the Fourier space is measured, plus the lines in the center. The
# operator of coil `c` samples the FFT of the weighted image; it is composed from the operators of
# LinearOperatorCollection.jl:

lines = [iseven(ky) || abs(ky - (n ÷ 2 + 1)) <= 4 for kx in 1:n, ky in 1:n]
F = FFTOp(ComplexF64; shape=(n, n))
S = SamplingOp(ComplexF64; pattern=findall(vec(lines)), shape=(n, n))
coil(c) = S * F * WeightingOp(ComplexF64; weights=vec(sensitivities[c]))
data = [coil(c) * vec(truth) for c in 1:nc]
sum(lines) / n^2

# ## The coils as independent blocks
#
# Reconstructed one by one, each coil gives its own image: the object times the coil's
# sensitivity. The domain of the unknown has a coil axis, and the blocks run along it. The coil
# images are then combined by the root of the sum of squares.

coildomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2), coil=CategoricalAxis(1:nc)))
blocks = Blocks(:coil, nc) do c, ctx
  DataTerm(A=S * F, b=data[c])
end
ctx = Context(Vector{ComplexF64})
coilimages = Tomograph.solve(LinearInverseProblem(coildomain, blocks; penalties=[Penalty(L2(1e-3))]), CGNRSpec(; iterations=20); ctx)
combined = sqrt.(dropdims(sum(abs2, parent(coilimages); dims=3); dims=3))
images_figure(vcat(["coil image $c" => parent(coilimages)[:, :, c] for c in 1:nc], ["combined" => combined])) #hide

# Each coil image misses half of its Fourier lines, so it is folded: a copy shifted by half the
# field of view lies on top of it. The missing lines cannot come back when every coil is solved on
# its own.
#
# ## The coils as one block
#
# All coils see the same image. Solved together, the unknown is that one image, and the operator
# stacks the operators of the coils; the sensitivities tell apart what the folding mixes. This is
# one data term without blocks:

E = vcat([coil(c) for c in 1:nc]...)
problem = LinearInverseProblem(ImageDomain(grid), DataTerm(A=E, AHA=normalOperator(E), b=vcat(data...));
                               penalties=[Penalty(L2(1e-3))])
reco = Tomograph.solve(problem, CGNRSpec(; iterations=20); ctx)
images_figure(["phantom" => truth, "coils one by one" => combined, "coils together" => parent(reco)]; #hide
              truth=truth, colorrange=(0, 0.6), px=230) #hide

# Coupled values belong inside one block, in the operator; independent values are blocks. Both can
# be combined: a stack of slices with several coils has independent slices, each a block of all its
# coils. [Independent and Coupled Values](@ref) explains the choice.
