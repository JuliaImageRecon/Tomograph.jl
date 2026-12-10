# # Connect a Modality Package
#
# A modality package knows its scanner: how the data are stored, what the acquisition parameters
# mean, and how the image relates to the measurement. Tomograph only solves the inverse problem.
# This page builds a small CT package, `ToyCT`, that reconstructs a stack of slices with Tomograph.
# The package does four things:
#
# 1. It builds the domain: where the image lies and what its dimensions are called.
# 2. It builds the operators and data of each block, on the requested device and in matching order.
# 3. It states the problem: the independent axes, the penalties and the solver.
# 4. It post-processes the result, here into Hounsfield units.
#
# [Modalities, Problems, Backends and Executors](@ref) explains why the work is divided like this.

using Tomograph, Tomograms, CTOperators, LinearOperatorCollection
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide

# ## The package
#
# The acquisition holds what the scanner recorded: the view angles and the detector of a
# parallel-beam scan, the heights of the slices, and one sinogram per slice.

module ToyCT

using Tomograph, Tomograms, CTOperators, LinearOperatorCollection
using Tomograph: Context, DataTerm, Penalty, L2, CGNRSpec, PositiveProjection, Serial, @problem, @storage

struct Acquisition
  angles::Vector{Float64}           # view angles (rad)
  nu::Int                           # detector cells
  du::Float64                       # cell size (mm)
  heights::Vector{Float64}          # slice positions (mm)
  sinograms::Array{Float32,3}       # cells × views × slices
end

## 1. Domains: the grid from the reconstruction parameters, the slices at their heights.
function imagedomain(acq::Acquisition, matrix::Int, fov::Float64)
  spacing = fov / matrix
  dz = length(acq.heights) > 1 ? acq.heights[2] - acq.heights[1] : 1.0
  grid = GridGeometry((matrix, matrix, length(acq.heights)); spacing=(spacing, spacing, dz),
                      center=(0.0, 0.0, sum(acq.heights) / length(acq.heights)))
  ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3)))
end

## 2. Operators: the projector of one slice, on the device of the storage type. CTOperators
## selects the device by an array type such as `Array` or `CuArray`; a GPU extension of the
## package would add a method for its vector type.
devicearray(::Type{<:Array}) = Array
function projector(acq::Acquisition, xdomain, S)
  g = Tomograms.geometry(xdomain)
  slice = GridGeometry(size(g)[1:2]; spacing=voxelsize(g)[1:2], center=(0, 0))
  scan = parallel_beam(; angles=acq.angles, nu=acq.nu, nv=1, du=acq.du)
  JosephProjector(slice, scan; storage=devicearray(S))
end

## 3. The problem: the slices are independent. All slices share the scan, so the projector is
## built once, for the storage type of `solve`'s context, and shared. An executor that gives each
## worker its own device would need the projector built per block, with `@storage`. The normal
## operator keeps a buffer, so it is built per block, which keeps the problem safe for a threaded
## executor.
function reconstruct(acq::Acquisition; matrix=128, fov=128.0, lambda=1.0, iterations=30,
                     storage=Vector{Float32}, executor=Serial(), water=0.2)
  xdomain = imagedomain(acq, matrix, fov)
  A = projector(acq, xdomain, storage)
  problem = @problem xdomain penalties = [Penalty(L2(lambda))] constraints = [PositiveProjection()] begin
    @independent z in 1:length(acq.heights)
    DataTerm(A=A, AHA=normalOperator(A), b=convert(@storage, vec(acq.sinograms[:, :, z])))
  end
  image = Tomograph.solve(problem, CGNRSpec(; iterations); ctx=Context(storage), eltype=Float32, executor)
  ## 4. The result: Hounsfield units, the attenuation relative to that of water
  parent(image) .= 1000 .* (parent(image) .- water) ./ water
  image
end

end # module
nothing #hide

# ## Using it
#
# We simulate an acquisition of three slices. A user of the package sees only its own vocabulary:
# an acquisition and reconstruction parameters. The attenuation of water in this phantom is 0.2
# (an arbitrary unit), so the brain is near 0 HU and the skull near 4000 HU.

grid = GridGeometry((128, 128, 3); spacing=(1.0, 1.0, 10.0), center=(0, 0, 0))
truth = Float32.(volume_phantom(grid))
angles = collect(range(0, pi, 181)[1:180])
P = JosephProjector(GridGeometry((128, 128); center=(0, 0)), parallel_beam(; angles, nu=192, nv=1, du=1.0))
sinograms = cat((dropdims(P * truth[:, :, z]; dims=2) for z in 1:3)...; dims=3)
acq = ToyCT.Acquisition(angles, 192, 1.0, [-10.0, 0.0, 10.0], sinograms)
reco = ToyCT.reconstruct(acq; matrix=96, fov=128.0)
summary(reco)

#-

images_figure(["z = $(Tomograms.axiscoords(geometry(reco), 3)[z]) mm" => reco[z=z] for z in 1:3]; #hide
              colorrange=(-1000, 1000), colorbar=true) #hide

# The reconstruction grid (96 pixels of 1.33 mm) differs from that of the simulation. The
# `Tomogram` carries its own grid, so the slices are drawn at the right size and height.
#
# ## The checklist
#
# **Domains.** Build the domain of the unknown from the acquisition and the reconstruction
# parameters: a `GridGeometry` in millimeters, and axes named as the package calls them. If the
# coordinate system of the scanner or patient is known, give it to the grid as its space (see
# [Tomograms.jl](https://juliaimagerecon.github.io/Tomograms.jl/dev)), so that the result can be
# placed in the patient. Unknowns without a grid get a domain of the package
# ([Reconstruct Unknowns of Several Parts](@ref)).
#
# **Operators and data.** Build them per block, with the storage type of the context
# (`@storage`), so that the same code runs on the CPU and the GPU. The operator takes the values
# of a block in the memory order of the domain ([Match the Value Order of an Operator](@ref)) and
# returns the data in the order of `b`. Decide what is shared between blocks by where it is
# built ([Share or Copy Operators Across Blocks](@ref)).
# A data term may also hold an initial guess, `DataTerm(A=A, b=b, x0=x0)`, a flat vector over the
# block's unknown (or its coefficients, with a basis), for example from a quick direct
# reconstruction. Without it, the solver starts from zero.
#
# **The problem.** Mark the independent axes; values that are measured together stay in one
# block ([Independent and Coupled Values](@ref)). Translate the package's parameters into
# penalties, constraints and a solver spec.
#
# **The result.** `solve` returns a `Tomogram` on the domain, with the element type given by
# `eltype`. The default is `ComplexF64`, which suits MRI and MPI; a CT package passes a real type.
# Post-processing stays with the package: taking the real part or magnitude, scaling to physical
# units, adding metadata. If one reconstruction feeds the next, the package calls `solve` twice.
#
# **The executor.** The package also knows whether its operators may be used by several tasks at
# once, so it chooses the executor and passes it to `solve`, for example `Threaded(over=:z)` for a
# stack of slices ([Reconstruct in Parallel](@ref)). Its users only choose how many threads or
# devices to use.
