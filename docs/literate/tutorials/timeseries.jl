# # Reconstruct a Time Series
#
# A dynamic scan measures the same slice again and again while something changes. Here a lesion
# takes up a contrast agent and washes it out again. We reconstruct every frame on its own, so time
# is an independent axis. (A penalty along time, such as [`Nuclear`](@ref Tomograph.Nuclear), would
# couple the frames instead.) We start from the loop a modality package would write, then express
# it as [`Blocks`](@ref Tomograph.Blocks), and then with the macro
# [`@problem`](@ref Tomograph.@problem).

using Tomograph, Tomograms, LinearOperatorCollection, NFFT, RegularizedLeastSquares
using Tomograph: Context, Blocks, DataTerm, LinearInverseProblem, Penalty, L2, CGNRSpec, @problem
using Tomograms: axiscoords
include(joinpath(pkgdir(Tomograph), "docs", "utils", "data.jl")) #hide
include(joinpath(pkgdir(Tomograph), "docs", "utils", "figures.jl")) #hide
nothing #hide

# ## The frames
#
# Twelve frames, one per second, of a slice of 64 × 64 pixels of 2 mm. `dynamic_phantom(g, t)`, a
# helper of these docs (in `docs/utils/data.jl`), gives the Shepp-Logan phantom with the lesion at
# time `t`. The lesion lights up after a few seconds:

n, nt = 64, 12
grid = GridGeometry((n, n); spacing=(2.0, 2.0), center=(0, 0))
times = collect(0.0:1.0:nt-1)
frames = [dynamic_phantom(GridGeometry((n, n); center=(0, 0)), t) for t in times]
images_figure(["t = $(Int(times[t])) s" => frames[t] for t in 1:3:nt]; colorrange=(0, 0.8), px=180) #hide

# ## The measurement
#
# Each frame is measured along 24 radial lines (*spokes*) through the Fourier space of the image,
# as in radial MRI. Each spoke is rotated by the golden angle from the previous one, also from one
# frame to the next, so consecutive frames sample different directions. The non-uniform FFT of
# [LinearOperatorCollection.jl](https://github.com/JuliaImageRecon/LinearOperatorCollection.jl)
# computes these samples, and `encoding(t)` builds the operator of frame `t`.

spokes, samples = 24, 2n
golden = pi * (sqrt(5) - 1) / 2
function trajectory(t)
  r = range(-0.5, 0.5, samples + 1)[1:samples]
  angles = [((t - 1) * spokes + k) * golden for k in 1:spokes]
  hcat([[ri * cos(a), ri * sin(a)] for a in angles for ri in r]...)
end
encoding(t) = NFFTOp(ComplexF64; shape=(n, n), nodes=trajectory(t))
data = [encoding(t) * ComplexF64.(vec(frames[t])) for t in 1:nt]
length(data[1])

# That is 3072 samples for 4096 pixels per frame. A fully sampled radial scan of 64 × 64 pixels
# would need about 100 spokes, so each frame is undersampled four times.
#
# ## The loop
#
# A modality package today writes a loop, with one operator and one solver per frame:

λ, iterations = 1e-2, 20
result = zeros(ComplexF64, n, n, nt)
for t in 1:nt
  E = encoding(t)
  solver = createLinearSolver(CGNR, E; AHA=normalOperator(E), reg=L2Regularization(λ), iterations)
  result[:, :, t] = reshape(solve!(solver, data[t]), n, n)
end

# ## The same as blocks
#
# The domain of the unknown gets a time axis with the times of the frames. `Blocks` split the
# problem along it, and the block function builds what the body of the loop built:

xdomain = ImageDomain(grid; axes=(x=GridAxis(1), y=GridAxis(2), time=NumericAxis(times; unit="s")))
blocks = Blocks(:time, nt) do t, ctx
  E = encoding(t)
  DataTerm(A=E, AHA=normalOperator(E), b=data[t])
end
problem = LinearInverseProblem(xdomain, blocks; penalties=[Penalty(L2(λ))])
ctx = Context(Vector{ComplexF64})
reco = Tomograph.solve(problem, CGNRSpec(; iterations); ctx)
parent(reco) ≈ result

# The result is the same as the loop's. The frames show texture from the undersampling, even though
# the data have no noise. The mean value in the lesion follows the phantom:

images_figure(["t = $(Int(times[t])) s" => parent(reco)[:, :, t] for t in 1:3:nt]; colorrange=(0, 0.8), px=180) #hide

#-

lesion = [abs(x - 0.3n)^2 / (0.14n)^2 + abs(y - 0.2n)^2 / (0.1n)^2 < 1 for x in axiscoords(grid, 1), y in axiscoords(grid, 2)] #hide
fig = Figure(size=(500, 260)) #hide
ax = Axis(fig[1, 1]; xlabel="time (s)", ylabel="mean in the lesion") #hide
lines!(ax, times, [sum(frames[t][lesion]) / count(lesion) for t in 1:nt]; label="phantom", color=:gray40) #hide
scatter!(ax, times, [sum(abs.(parent(reco)[:, :, t])[lesion]) / count(lesion) for t in 1:nt]; label="reconstruction", #hide
         color=:darkorange) #hide
axislegend(ax; position=:rb) #hide
fig #hide

# The time axis of the result carries the frame times:

Tomograms.axis(reco, :time)

# ## The same with a macro
#
# [`@problem`](@ref Tomograph.@problem) reads like the loop. The line `@independent time in 1:nt`
# splits the problem along the axis `time` of `xdomain`, so the name must match the domain. The
# lines after it run once per frame, and the last expression is the data term. The macro expands
# to the constructors above.

problem = @problem xdomain penalties = [Penalty(L2(λ))] begin
  @independent time in 1:nt
  E = encoding(time)
  DataTerm(A=E, AHA=normalOperator(E), b=data[time])
end
parent(Tomograph.solve(problem, CGNRSpec(; iterations); ctx)) ≈ result

# Blocks nest like loops. `@independent z in 1:nz` before `@independent time in 1:nt` would split a
# stack of slices first and share what is computed per slice among its frames.
# [Write Blocks with Macros](@ref) shows more. [Reconstruct Coupled Values](@ref) shows the
# opposite case: values that must be solved together.
