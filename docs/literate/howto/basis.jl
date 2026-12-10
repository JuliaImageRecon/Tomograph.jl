# # Reconstruct Coefficients in a Basis
#
# Some operators are much cheaper in a basis than on pixels. If the measurements of a scanner
# respond smoothly to where the signal is, as in a measured MPI system matrix, the rows of its
# system matrix are smooth. In a wavelet basis, each such row has a few large coefficients and many
# tiny ones. Dropping the tiny ones gives a sparse matrix that is fast to apply. The unknowns are
# then the coefficients `c` of the image `x = B c` in the basis `B`. The data term says so with
# `basis = B`. Tomograph solves for `c`, states the penalties on the image `B c`, and returns the
# image.

using Tomograph, Tomograms, LinearOperatorCollection, Wavelets, SparseArrays, LinearAlgebra
using Tomograph: Context, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
using Random
Random.seed!(6)
nothing #hide

# ## A smooth system matrix
#
# Every one of the 3000 measurements weights the 48 × 48 pixels with a smooth bump at its own
# position and width. The rows of the system matrix `S` are these weights.

n, m = 48, 3000
grid = GridGeometry((n, n); center=(0, 0))
truth = slice_phantom(grid)
xs = axiscoords(grid, 1)
function bump(cx, cy, s)
  w = [exp(-((x - cx)^2 + (y - cy)^2) / (2s^2)) for x in xs, y in xs]
  vec(w / sum(w))
end
S = permutedims(reduce(hcat, bump((rand(2) .- 0.5) .* n..., 0.7 + rand()) for _ in 1:m))
b = S * vec(truth)
size(S)

# ## The rows in a wavelet basis
#
# `W` is the orthogonal wavelet transform, and its adjoint `W'` maps coefficients to an image, so
# the basis is `B = W'`. We build it as a dense matrix to keep the example short; a real package
# would use the operator itself. The system matrix in the basis is `S B`, whose row `i` holds the
# coefficients of measurement `i`. Of every row, we keep the largest 5 %.
#
# The figure shows one row: its weights on the pixels, all of its wavelet coefficients on a
# logarithmic scale, and the 5 % that are kept (the others are white).

W = WaveletOp(Float64; shape=(n, n), wt=wavelet(WT.db2))
B = reduce(hcat, W' * Float64.(1:n^2 .== j) for j in 1:n^2)
SB = S * B
function keeplargest(row, fraction)
  t = sort(abs.(row); rev=true)[ceil(Int, fraction * length(row))]
  [abs(v) >= t ? v : zero(v) for v in row]
end
sparseSB = sparse(permutedims(reduce(hcat, keeplargest(SB[i, :], 0.05) for i in 1:m)))
i = 7 #hide
row = reshape(S[i, :], n, n) #hide
coefficients = reshape([v == 0 ? NaN : log10(abs(v)) for v in sparseSB[i, :]], n, n) #hide
images_figure(["row $i of S (pixels)" => row]; px=230, colorbar=true) #hide

#-

logrange = (-8, log10(maximum(abs, SB[i, :]))) #hide
images_figure(["row $i of S B, log10 (all)" => log10.(abs.(reshape(SB[i, :], n, n)) .+ 1e-12), #hide
               "the largest 5 %, log10" => coefficients]; px=230, colorrange=logrange, colormap=:viridis, colorbar=true) #hide

#-

nnz(sparseSB) / length(SB)   # the fraction of entries kept

# ## The problem in the basis
#
# The data term takes the sparse matrix as its operator, which works on coefficients, and the
# basis that turns them into the image. For comparison, we also solve on pixels with the dense `S`:

xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2)))
ctx = Context(Vector{Float64})
inbasis = LinearInverseProblem(xdomain, DataTerm(A=sparseSB, b=b, basis=B); penalties=[Penalty(L2(1e-5))])
compressed = Tomograph.solve(inbasis, CGNRSpec(; iterations=100); ctx, eltype=Float64)
onpixels = Tomograph.solve(LinearInverseProblem(xdomain, DataTerm(A=S, b=b); penalties=[Penalty(L2(1e-5))]),
                           CGNRSpec(; iterations=100); ctx, eltype=Float64)
images_figure(["phantom" => Tomogram(truth, grid), "on pixels, dense S" => onpixels, #hide
               "in the basis, 5 % of S B" => compressed]; truth=Tomogram(truth, grid), #hide
              colorrange=(0, 0.5)) #hide

# With a twentieth of the entries, the reconstruction in the basis is about as good as the one on
# pixels. The result is the image, a `Tomogram` on the domain of the problem, not the
# coefficients:

summary(compressed)

# The L2 penalty is stated on the image `B c`. For an orthogonal basis, `‖B c‖ = ‖c‖`, so the
# backend applies it to the coefficients. For a basis that is not orthogonal, most solvers apply
# penalties and constraints wrongly, without a warning. [`ADMMSpec`](@ref Tomograph.ADMMSpec) and
# [`SplitBregmanSpec`](@ref Tomograph.SplitBregmanSpec) apply penalties exactly for any basis,
# but their projections still need an orthogonal one.
