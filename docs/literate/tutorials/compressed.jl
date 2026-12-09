# # Reconstruct from Few Samples
#
# Images are compressible: in a suitable basis, a few coefficients carry almost all of the image.
# Compressed sensing uses this to reconstruct from far fewer samples than pixels: among all images
# that fit the data, it looks for the one with the fewest large coefficients. This tutorial shows a
# wavelet basis, how sparse the phantom is in it, and reconstructs from a fifth of the Fourier
# samples.

using Tomograph, Tomograms, LinearOperatorCollection, FFTW, Wavelets
using Tomograph: Context, DataTerm, LinearInverseProblem, Penalty, L1, L2, CGNRSpec, FISTASpec
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
using Random
Random.seed!(5)

n = 128
grid = GridGeometry((n, n); center=(0, 0))
truth = ComplexF64.(slice_phantom(grid))
nothing #hide

# ## A wavelet basis
#
# The wavelet transform `W` of LinearOperatorCollection.jl maps an image to its coefficients; it is
# orthogonal, so `W'` maps coefficients back to an image. The basis functions are the images of
# single coefficients: coarse ones cover large regions, fine ones small details at one position.

W = WaveletOp(ComplexF64; shape=(n, n), wt=wavelet(WT.db2))
function basisfunction(i, j)
  c = zeros(ComplexF64, n, n)
  c[i, j] = 1
  real.(reshape(W' * vec(c), n, n))
end
images_figure(["coefficient ($i, $j)" => basisfunction(i, j) for (i, j) in ((6, 6), (12, 20), (40, 24), (90, 70))]; #hide
              colormap=:RdBu, symmetric=true, px=180) #hide

# ## How sparse the phantom is
#
# The coefficients of the phantom, on a logarithmic scale: most are tiny. Keeping only the largest
# 10 % (the others are blank) and transforming back gives almost the same image.

c = reshape(W * vec(truth), n, n)
threshold = sort(abs.(vec(c)); rev=true)[round(Int, 0.1 * n^2)]
kept = [abs(v) >= threshold ? v : zero(v) for v in c]
shown = [abs(v) >= threshold ? log10(abs(v)) : NaN for v in c]
approx = reshape(W' * vec(kept), n, n)
images_figure(["all coefficients (log10)" => log10.(abs.(c) .+ 1e-6), "the largest 10 %" => shown, #hide
               "image from them" => approx]; px=230) #hide

#-

relerror(approx, truth)

# ## Few samples
#
# The measurement samples a fifth of the Fourier space: densely in the center, where most of the
# energy lies, and at random farther out.

radius(i, j) = hypot(i - (n ÷ 2 + 1), j - (n ÷ 2 + 1)) / (n ÷ 2)
pattern = [radius(i, j) < 0.12 || rand() < 0.8 * max(0, 1 - radius(i, j)) for i in 1:n, j in 1:n]
A = SamplingOp(ComplexF64; pattern=findall(vec(pattern)), shape=(n, n)) * FFTOp(ComplexF64; shape=(n, n))
b = A * vec(truth)
images_figure(["sampled Fourier points" => Float64.(pattern)]; px=230) #hide

#-

sum(pattern) / n^2

# ## Reconstruction
#
# With an L2 penalty, the missing samples are filled with what is smallest, and the image shows
# streaks and blur. With an L1 penalty on the wavelet coefficients, the solution is the sparsest
# image that fits the data:
#
# ```math
# \min_x \; \| A x - b \|_2^2 + \lambda \| W x \|_1 .
# ```
#
# The penalty acts on a transform of the image: `Penalty(L1(λ); transform=W)`. An L1 penalty needs
# a solver with proximal steps, FISTA here.

xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2)))
ctx = Context(Vector{ComplexF64})
l2 = Tomograph.solve(LinearInverseProblem(xdomain, DataTerm(A=A, b=b); penalties=[Penalty(L2(1e-3))]),
                     CGNRSpec(; iterations=30); ctx)
l1 = Tomograph.solve(LinearInverseProblem(xdomain, DataTerm(A=A, b=b); penalties=[Penalty(L1(3e-3); transform=W)]),
                     FISTASpec(; iterations=300); ctx)
images_figure(["phantom" => Tomogram(truth, grid), "L2" => l2, "L1 of wavelet coefficients" => l1]; truth=Tomogram(truth, grid), colorrange=(0, 0.5)) #hide

# [Reconstruct Coefficients in a Basis](@ref) shows the other use of a basis: an operator that
# works on coefficients instead of pixels.
