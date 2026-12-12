# # Reconstruct from Few Samples
#
# In a suitable basis, a few coefficients carry almost all of an image. Compressed sensing uses this
# to reconstruct from fewer samples than pixels. Among the images that fit the data, it prefers one
# with few large coefficients. We look at a wavelet basis and at how sparse the phantom is in it,
# and then reconstruct from about a fifth of the Fourier samples.

using Tomograph, Tomograms, LinearOperatorCollection, FFTW, Wavelets
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
using Random
Random.seed!(5)
nothing #hide

# `slice_phantom` (from `docs/utils/data.jl`) is the Shepp-Logan phantom on the grid, and
# `relerror(x, truth)` (from `docs/utils/figures.jl`) is `‖x − truth‖ / ‖truth‖`.

n = 128
grid = GridGeometry((n, n); center=(0, 0))
truth = ComplexF64.(slice_phantom(grid))
nothing #hide

# ## Choosing a wavelet basis
#
# The wavelet transform `W` of LinearOperatorCollection.jl maps an image to its coefficients. It is
# orthogonal, so `W'` maps coefficients back to an image. The basis functions are the images of
# single coefficients. Coarse ones cover large regions, fine ones small details at one position.

W = WaveletOp(ComplexF64; shape=(n, n), wt=wavelet(WT.db2))
function basisfunction(i, j)
  c = zeros(ComplexF64, n, n)
  c[i, j] = 1
  real.(reshape(W' * vec(c), n, n))
end
images_figure(["coefficient ($i, $j)" => basisfunction(i, j) for (i, j) in ((6, 6), (12, 20), (40, 24), (90, 70))]; #hide
              colormap=:RdBu, symmetric=true, px=180) #hide

# ## Measuring how sparse the phantom is
#
# The first panel shows the magnitudes of all coefficients of the phantom on a logarithmic scale,
# and most of them are tiny. The second shows only the largest 10 %, with the others left white. The
# third transforms these back into an image.

c = reshape(W * vec(truth), n, n)
threshold = sort(abs.(vec(c)); rev=true)[round(Int, 0.1 * n^2)]
kept = [abs(v) >= threshold ? v : zero(v) for v in c]
shown = [abs(v) >= threshold ? log10(abs(v)) : NaN for v in c]
approx = reshape(W' * vec(kept), n, n)
logrange = (-6, log10(maximum(abs, c))) #hide
images_figure(["all coefficients (log10)" => log10.(abs.(c) .+ 1e-6), "the largest 10 % (log10)" => shown]; #hide
              colorrange=logrange, colormap=:viridis, colorbar=true, px=230) #hide

#-

images_figure(["phantom" => truth, "image from 10 %" => approx]; colorrange=(0, 0.5), px=230) #hide

#-

relerror(approx, truth)

# One coefficient in ten gives the image with an error of about 7 %.

# ## Sampling part of the Fourier space
#
# The measurement samples part of the Fourier space: densely in the center, where most of the
# energy lies, and at random farther out. Random sampling matters. Regular gaps, as in
# [Reconstruct Coupled Values](@ref), fold the image into a few sharp copies, which look like
# image content. Random gaps spread the error over the whole image as a faint noise, and the
# sparsity penalty can tell that noise apart from the image.
#
# The operator is the Fourier transform `F` followed by `P`, which keeps the sampled points. It has
# far fewer rows than columns, so many images fit the data exactly:
#
# ```math
# A = P F, \qquad A \in \mathbb{C}^{m \times n^2}, \quad m \ll n^2 .
# ```

radius(i, j) = hypot(i - (n ÷ 2 + 1), j - (n ÷ 2 + 1)) / (n ÷ 2)
pattern = [radius(i, j) < 0.12 || rand() < 0.8 * max(0, 1 - radius(i, j)) for i in 1:n, j in 1:n]
A = SamplingOp(ComplexF64; pattern=findall(vec(pattern)), shape=(n, n)) * FFTOp(ComplexF64; shape=(n, n))
b = A * vec(truth)
images_figure(["sampled Fourier points" => Float64.(pattern)]; px=230) #hide

#-

sum(pattern) / n^2   # the fraction of samples

# ## Reconstructing with an L1 penalty
#
# With an L2 penalty, the missing samples stay close to zero, and the image is blurred and noisy.
# An L1 penalty on the wavelet coefficients favors images with few large coefficients among those
# that fit the data:
#
# ```math
# \min_x \; \| A x - b \|_2^2 + \lambda \| W x \|_1 .
# ```
#
# The penalty acts on a transform of the image: `Transformed(W, L1(λ))`. An L1 penalty needs
# a solver with proximal steps, FISTA here. FISTA applies the penalty through `W` exactly only
# because `W` is orthogonal; for other transforms, use [`ADMMSpec`](@ref Tomograph.ADMMSpec).

xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2)))
ctx = Context(Vector{ComplexF64})
l2 = solve(TomographicProblem(xdomain, DataTerm(A=A, b=b); penalties=[L2(1e-3)]),
                     CGNRSpec(; iterations=30); ctx)
l1 = solve(TomographicProblem(xdomain, DataTerm(A=A, b=b); penalties=[Transformed(W, L1(3e-3))]),
                     FISTASpec(; iterations=300); ctx)
images_figure(["phantom" => Tomogram(truth, grid), "L2" => l2, "L1 of wavelet coefficients" => l1]; #hide
              truth=Tomogram(truth, grid), colorrange=(0, 0.5)) #hide

# [Reconstruct Coefficients in a Basis](@ref) shows the other use of a basis: an operator that
# works on coefficients instead of pixels.
