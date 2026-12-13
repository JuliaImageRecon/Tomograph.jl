# # Reconstruct a Stack of Slices
#
# If a volume is scanned slice by slice, each slice can be reconstructed on its own. Here we
# reconstruct four slices of a 3D phantom as four independent subproblems of one problem and get
# back one 3D `Tomogram`. [Independent and Coupled Values](@ref) explains when values are
# independent.

using Tomograph, Tomograms, CTOperators, LinearOperatorCollection, LinearAlgebra
using Tomograms: axiscoords
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
using Random
Random.seed!(2)
nothing #hide

# ## Simulating the volume and its scan
#
# The volume has 128 × 128 pixels of 1 mm in four slices 4 mm apart. `volume_phantom` is a helper
# of these docs (in `docs/utils/data.jl`) that samples the 3D Shepp-Logan phantom of
# ImagePhantoms.jl on a grid. Every slice is scanned as in [Getting Started](@ref): parallel rays
# from 180 directions (*views*) onto a detector row of 192 cells. `slice` is the 2D grid of one
# slice, with the same pixels as `volume`, and `scan_slice(z)` simulates the noisy sinogram of
# slice `z`.

n, nz = 128, 4
volume = GridGeometry((n, n, nz); spacing=(1.0, 1.0, 4.0), center=(0, 0, 0))
truth = Float32.(volume_phantom(volume))
slice = GridGeometry((n, n); center=(0, 0))
angles = range(0, pi, 181)[1:180]
A = JosephProjector(slice, parallel_beam(; angles, nu=192, nv=1, du=1.0))
function scan_slice(A, z)
  b = A * truth[:, :, z]
  b .+ 0.01f0 * maximum(b) .* randn(Float32, size(b))
end
data = [scan_slice(A, z) for z in 1:nz]
images_figure(["z = $(axiscoords(volume, 3)[z]) mm" => truth[:, :, z] for z in 1:nz]; colorrange=(0, 0.4), px=200) #hide

# ## Separating along z
#
# The domain of the unknown is the 3D grid, with its dimensions named `x`, `y` and `z`.
# [`Separable`](@ref Tomograph.Separable) separates the problem along `z`. The function gives the
# data term of subproblem `z`. It receives the number of the subproblem and a context, which says
# what array type to build for and which this example doesn't need (see [Run on the GPU](@ref)).
# Because the problem only calls the function when it is solved, it can't see the data yet, so we
# give their array type as `storage`. The operator is the same for all slices, so we build it once,
# outside the function.
#
# Written as one system, the operator of the volume is block diagonal, with one block per slice.
# Each block only connects the data of a slice to the image of that slice, which is why the slices
# can be solved one by one:
#
# ```math
# \begin{pmatrix} A_1 & & \\ & \ddots & \\ & & A_{n_z} \end{pmatrix}
# \begin{pmatrix} x_1 \\ \vdots \\ x_{n_z} \end{pmatrix}
# = \begin{pmatrix} b_1 \\ \vdots \\ b_{n_z} \end{pmatrix}
# ```

xdomain = ImageDomain(volume; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3)))
N = normalOperator(A)
perslice = Separable(:z, nz) do z, ctx
  DataTerm(A=A, AHA=N, b=vec(data[z]))
end
problem = TomographicProblem(xdomain, perslice; storage=Vector{Float32}, penalties=[L2(1.0)])

# Each subproblem solves `min ‖A x_z − b_z‖² + λ ‖x_z‖²` for the values of its slice, and its
# solution is written into its slice of the result:

reco = solve(problem, CGNRSpec(; iterations=30))
summary(reco), norm(parent(reco) - truth) / norm(truth)

#-

images_figure(permutedims(hcat(["truth, slice $z" => truth[:, :, z] for z in 1:nz], #hide
                               ["slice $z" => parent(reco)[:, :, z] for z in 1:nz])); colorrange=(0, 0.4), px=200) #hide

# The number after the summary is the relative error of the whole volume. The result is a single
# 3D `Tomogram`, and its z coordinates are the slice positions:

axiscoords(geometry(reco), 3)

# Sharing `N` between the subproblems is fine here, because they run one after another. A normal
# operator keeps a buffer, so subproblems that run in parallel need one each; [Reconstruct in
# Parallel](@ref) shows how.
#
# ## Building an operator per slice
#
# If the scan differs from slice to slice, each subproblem builds its own operator. Here every
# second slice is scanned with half the views. The operator is built inside the function, once per
# slice, and the data are as noisy as before:

views(z) = isodd(z) ? angles : range(0, pi, 91)[1:90]
perslice = Separable(:z, nz) do z, ctx
  Az = JosephProjector(slice, parallel_beam(; angles=views(z), nu=192, nv=1, du=1.0))
  DataTerm(A=Az, AHA=normalOperator(Az), b=vec(scan_slice(Az, z)))
end
ownoperators = TomographicProblem(xdomain, perslice; storage=Vector{Float32}, penalties=[L2(1.0)])
reco = solve(ownoperators, CGNRSpec(; iterations=30))
images_figure(["slice $z, $(length(views(z))) views" => parent(reco)[:, :, z] for z in 1:nz]; colorrange=(0, 0.4), px=200) #hide

# The slices with 90 views are noisier and show faint streaks.
#
# ## Solving the stack as one problem
#
# Separating is optional. CTOperators can also project the whole volume at once: a detector with
# four rows 4 mm apart sees one slice per row, because parallel rays stay within their slice. With
# this operator the problem has a single data term, and the solver handles all slices together.

scan3d = parallel_beam(; angles, nu=192, nv=nz, du=1.0, dv=4.0)
A3 = JosephProjector(volume, scan3d)
b3 = A3 * truth
b3 .+= 0.01f0 * maximum(b3) .* randn(Float32, size(b3))
whole = TomographicProblem(xdomain, DataTerm(A=A3, AHA=normalOperator(A3), b=vec(b3));
                             penalties=[L2(1.0)])
reco3 = solve(whole, CGNRSpec(; iterations=30))
norm(parent(reco3) - truth) / norm(truth)

#-

images_figure(["slice $z, one operator" => parent(reco3)[:, :, z] for z in 1:nz]; colorrange=(0, 0.4), px=200) #hide

# Both ways give similar errors. Subproblems are small, solved one at a time, and can run in
# parallel. One operator solves the whole volume at once and needs memory for all of it. In a
# cone-beam scan the rays are tilted, so a ray passes through several slices; then only the single
# operator is correct.
#
# [Reconstruct a Time Series](@ref) separates a problem along time and writes it as a loop.
