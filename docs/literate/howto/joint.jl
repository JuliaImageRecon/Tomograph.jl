# # Reconstruct Unknowns of Several Parts
#
# Sometimes the data depend on more than the image. Suppose a CT detector adds an unknown offset
# to every view, drifting over the scan. Reconstructing the image alone turns the offsets into
# artifacts. Instead, we make the offsets unknowns too. The unknown then has two parts, the image
# and the offsets, on two domains. A [`JointDomain`](@ref Tomograph.JointDomain) joins them, and
# the result has one array per part.
#
# Parts on the same grid, such as the particle types of multi-contrast MPI, need no joint domain
# unless they need different penalties: they are one image domain with a further dimension such as
# `contrast`, and the result is one `Tomogram` ([Independent and Coupled Values](@ref)).

using Tomograph, Tomograms, CTOperators, LinearAlgebra
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide

# ## Simulating a scan with offsets
#
# We scan a 32 × 32 slice from 60 views, and every view has its own offset. We turn the projector
# into a matrix, because Kaczmarz's method below works on its rows.

n, nu, nviews = 32, 48, 60
grid = GridGeometry((n, n); center=(0, 0))
truth = slice_phantom(grid)
P = JosephProjector(grid, parallel_beam(; angles=range(0, pi, nviews + 1)[1:nviews], nu=nu, nv=1, du=1.0); eltype=Float64)
M = reduce(hcat, vec(P * reshape(Float64.(1:n^2 .== j), n, n)) for j in 1:n^2)
offsets = 0.5 .* sin.(range(0, 3pi, nviews))
b = M * vec(truth) .+ repeat(offsets; inner=nu)
nothing #hide

# ## Giving the offsets a domain
#
# The offsets have no grid, since they belong to the views of the scan. The modality defines a
# domain for them, a subtype of `Tomograms.AbstractDomain` with the names and sizes of its
# dimensions:

struct ViewDomain <: Tomograms.AbstractDomain
  nviews::Int
end
Tomograms.dims(::ViewDomain) = (:view,)
Base.size(d::ViewDomain) = (d.nviews,)

# ## Solving for image and offsets together
#
# The operator maps both parts to the data: the projection of the image plus the offset of each
# view on all of its detector cells. Its columns follow the parts, the image first: the blocks of
# the two parts sit side by side, with the projector `M` on the image `x` and `E` on the offsets
# `o`:
#
# ```math
# \begin{pmatrix} M & E \end{pmatrix} \begin{pmatrix} x \\ o \end{pmatrix} = M x + E o = b
# ```

E = kron(Matrix(1.0I, nviews, nviews), ones(nu))
A = hcat(M, E)
imagedomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2)))
xdomain = JointDomain(image=imagedomain, offset=ViewDomain(nviews))

# The offsets get a stronger penalty than the image. [`OnPart`](@ref Tomograph.OnPart) restricts a
# penalty to one part. Kaczmarz's method takes different L2 weights per part directly. With a
# projector instead of a matrix, [`ADMMSpec`](@ref Tomograph.ADMMSpec) also takes them, with
# `hcat` of the operators from LinearOperators.jl as `A`.

problem = TomographicProblem(xdomain, DataTerm(A=A, b=b);
                               penalties=[OnPart(:image, L2(1e-2)), OnPart(:offset, L2(1.0))])
ctx = Context(Vector{Float64})
result = solve(problem, KaczmarzSpec(; iterations=30); ctx, eltype=Float64)
keys(result)

# Without the offsets as unknowns, the same data give a distorted image:

imageonly = solve(TomographicProblem(imagedomain, DataTerm(A=M, b=b); penalties=[L2(1e-2)]),
                            KaczmarzSpec(; iterations=30); ctx, eltype=Float64)
images_figure(["phantom" => Tomogram(truth, grid), "image alone" => imageonly, "image and offsets" => result.image]; #hide
              truth=Tomogram(truth, grid), colorrange=(0, 0.5)) #hide

#-

fig = Figure(size=(500, 240)) #hide
ax = Axis(fig[1, 1]; xlabel="view", ylabel="offset") #hide
lines!(ax, offsets; label="true", color=:gray40) #hide
scatter!(ax, result.offset; markersize=6, label="estimated", color=:darkorange) #hide
axislegend(ax; position=:lb) #hide
fig #hide

# The estimated offsets follow the true ones. The penalty pulls them slightly towards zero, and
# part of an offset can also be explained by the image, so they don't match exactly.
#
# The image part is a `Tomogram`, and the offsets are a plain array of the size of their domain. A
# modality that wants more can add a method of [`Tomograph.allocate`](@ref) for its domain; see
# [Connect a Modality Package](@ref).
