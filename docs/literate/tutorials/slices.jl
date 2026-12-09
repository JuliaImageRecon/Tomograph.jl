# # Reconstruct a Stack of Slices
#
# A volume scanned slice by slice is reconstructed slice by slice: the slices do not depend on
# each other. This tutorial reconstructs four slices of a 3D phantom as four independent blocks of
# one problem, and gets back one 3D `Tomogram`. [Independent and Coupled Values](@ref) explains
# when values are independent.

using Tomograph, Tomograms, CTOperators, LinearOperatorCollection
using Tomograph: Context, Blocks, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec
using Tomograms: axiscoords
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
using Random
Random.seed!(2)
nothing #hide

# ## The volume and its scan
#
# The volume has 128 × 128 pixels of 1 mm in four slices 8 mm apart. Every slice is scanned with
# the same parallel-beam geometry, as in [Getting Started](@ref); `scan_slice` simulates the
# sinogram of slice `z`.

n, nz = 128, 4
volume = GridGeometry((n, n, nz); spacing=(1.0, 1.0, 8.0), center=(0, 0, 0))
truth = Float32.(volume_phantom(volume))
slice = GridGeometry((n, n); center=(0, 0))
scan = parallel_beam(; angles=range(0, pi, 181)[1:180], nu=192, nv=1, du=1.0)
A = JosephProjector(slice, scan)
N = normalOperator(A)
function scan_slice(z)
  b = A * truth[:, :, z]
  b .+ 0.01f0 * maximum(b) .* randn(Float32, size(b))
end
data = [scan_slice(z) for z in 1:nz]
images_figure(["z = $(axiscoords(volume, 3)[z]) mm" => truth[:, :, z] for z in 1:nz]; colorrange=(0, 0.4), px=200) #hide

# ## Blocks along z
#
# The domain of the unknown is the 3D grid, with its dimensions named `x`, `y` and `z`.
# [`Blocks`](@ref Tomograph.Blocks) split the problem along it: block `z` has the slice's own data
# term. The function receives the index of the block and a context; the operator is the same for
# all slices, so it is built once, outside.

xdomain = ImageDomain(volume; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3)))
blocks = Blocks(:z, nz) do z, ctx
  DataTerm(A=A, AHA=N, b=vec(data[z]))
end
problem = LinearInverseProblem(xdomain, blocks; penalties=[Penalty(L2(1.0))])

# Each block solves its own problem `min ‖A x_z − b_z‖² + λ ‖x_z‖²` for the values of its slice.
# The solution of each block is written into its slice of one image:

ctx = Context(Vector{Float32})
reco = Tomograph.solve(problem, CGNRSpec(; iterations=30); ctx, eltype=Float32)
summary(reco)

#-

images_figure(permutedims(hcat(["truth, slice $z" => truth[:, :, z] for z in 1:nz], #hide
                               ["slice $z" => parent(reco)[:, :, z] for z in 1:nz])); colorrange=(0, 0.4), px=200) #hide

# The result is one `Tomogram` of the whole volume: its grid places the slices at their heights.

axiscoords(geometry(reco), 3)

# ## Blocks with an operator per block
#
# When the scan differs from slice to slice, each block builds its own operator. Here every second
# slice is scanned with half the views; the operator is built inside the block function, once per
# slice:

views(z) = isodd(z) ? range(0, pi, 181)[1:180] : range(0, pi, 91)[1:90]
blocks = Blocks(:z, nz) do z, ctx
  Az = JosephProjector(slice, parallel_beam(; angles=views(z), nu=192, nv=1, du=1.0))
  DataTerm(A=Az, AHA=normalOperator(Az), b=vec(Az * truth[:, :, z]))
end
reco = Tomograph.solve(LinearInverseProblem(xdomain, blocks; penalties=[Penalty(L2(1.0))]), CGNRSpec(; iterations=30);
                        ctx, eltype=Float32)
images_figure(["slice $z, $(length(views(z))) views" => parent(reco)[:, :, z] for z in 1:nz]; colorrange=(0, 0.4), px=200) #hide

# [Reconstruct a Time Series](@ref) splits along time instead, and writes the blocks as a loop.
