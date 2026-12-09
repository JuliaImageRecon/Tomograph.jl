# The data of the documentation's examples: the Shepp-Logan phantom in millimeters, as a slice, a
# stack of slices and a time series, and the coil sensitivities of a receive array. Included
# invisibly by the pages.

using ImagePhantoms, Tomograms
using Tomograms: axiscoords

# the phantom on a 2D grid centered at the origin
slice_phantom(g) = phantom(axiscoords(g, 1), axiscoords(g, 2), shepp_logan(SheppLoganToft(); fovs=size(g)), 2)

# the 3D phantom on a 3D grid, the head `fovs` millimeters large, with the contrast of the 2D
# phantom (Toft's values instead of the original low contrast)
const toft = (1.0, -0.8, -0.2, -0.2, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1)
function volume_phantom(g; fovs=(size(g, 1), size(g, 1), size(g, 1)))
  params = [(p[1:end-1]..., v) for (p, v) in zip(ellipsoid_parameters(; fovs), toft)]
  phantom(axiscoords(g, 1), axiscoords(g, 2), axiscoords(g, 3), ellipsoid(params), 2)
end

# the phantom at time t (seconds): a lesion takes up contrast and washes out again
uptake(t) = 0.6 * (t / 4) * exp(1 - t / 4)
function dynamic_phantom(g, t)
  n = size(g, 1)
  lesion = ellipse(0.15n, 0.1n, 0.07n, 0.05n, 0, uptake(t))
  slice_phantom(g) .+ phantom(axiscoords(g, 1), axiscoords(g, 2), [lesion], 2)
end

# the sensitivities of nc receive coils around the object: smooth, with a phase each
function coil_sensitivities(g, nc)
  n = size(g, 1)
  xs, ys = axiscoords(g, 1), axiscoords(g, 2)
  map(1:nc) do c
    phi = 2pi * (c - 1) / nc
    px, py = 0.7n * cos(phi), 0.7n * sin(phi)
    [exp(-((x - px)^2 + (y - py)^2) / (2 * (0.5n)^2)) * cis(phi) for x in xs, y in ys]
  end
end
