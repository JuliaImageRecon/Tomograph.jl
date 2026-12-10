# Figures of the documentation (CairoMakie). Included invisibly by the pages.

using CairoMakie, Tomograms
using Tomograms: axiscoords
CairoMakie.activate!(type="png")

# the values to draw: the parent of a Tomogram, the magnitude of complex values
drawable(img) = (a = img isa Tomograms.AbstractTomogram ? parent(img) : img; eltype(a) <: Complex ? abs.(a) : a)
relerror(x, truth) = sqrt(sum(abs2, drawable(x) .- drawable(truth)) / sum(abs2, drawable(truth)))

# 2D images in a grid. `panels` is a matrix (or vector, drawn as a row) of `title => image`; a
# Tomogram is drawn in millimeters, an array in pixels. With `truth`, the titles show the relative
# error of each image to it; with `colorbar`, each panel gets a color bar.
function images_figure(panels::AbstractMatrix; colorrange=nothing, truth=nothing, px=230, colormap=:grays,
                       labels=true, symmetric=false, colorbar=false)
  fig = Figure(size=((colorbar ? px + 60 : px) * size(panels, 2), (px + 30) * size(panels, 1)))
  for i in axes(panels, 1), j in axes(panels, 2)
    title, img = panels[i, j]
    img === nothing && continue
    a = drawable(img)
    truth === nothing || img === truth || (title *= "\nrel. error $(round(100 * relerror(img, truth); digits=1)) %")
    range = something(colorrange, extrema(filter(!isnan, a)))
    symmetric && (range = (-1, 1) .* maximum(abs, range))
    if img isa Tomograms.AbstractTomogram && labels
      g = geometry(img)
      ax = Axis(fig[i, j]; aspect=DataAspect(), title, xlabel="x (mm)", ylabel="y (mm)", titlesize=13)
      hm = heatmap!(ax, axiscoords(g, 1), axiscoords(g, 2), a; colormap, colorrange=range, nan_color=:white)
    else
      ax = Axis(fig[i, j]; aspect=DataAspect(), title, titlesize=13)
      hidedecorations!(ax)
      hm = heatmap!(ax, a; colormap, colorrange=range, nan_color=:white)
    end
    colorbar && Colorbar(fig[i, j][1, 2], hm; height=Relative(0.8))
  end
  fig
end
images_figure(panels::AbstractVector; kwargs...) = images_figure(reshape(panels, 1, :); kwargs...)

# a sinogram: detector cells along x, the angles of the views (radians, drawn in degrees) along y
function sinogram_figure(y, angles; title="sinogram", px=320)
  fig = Figure(size=(px + 70, px))
  ax = Axis(fig[1, 1]; title, xlabel="detector cell", ylabel="angle (degrees)")
  hm = heatmap!(ax, 1:size(y, 1), rad2deg.(angles), dropdims(drawable(y); dims=2); colormap=:grays)
  Colorbar(fig[1, 2], hm)
  fig
end

# boxes with text and arrows between them, for diagrams; `boxes` are (x, y, w, h, text)
function diagram(boxes, arrows; size=(700, 300), limits=(0, 10, 0, 4))
  fig = Figure(; size)
  ax = Axis(fig[1, 1]; limits)
  hidedecorations!(ax)
  hidespines!(ax)
  for (x, y, w, h, text, color) in boxes
    poly!(ax, Rect2f(x, y, w, h); color=(color, 0.25), strokecolor=color, strokewidth=1.5)
    text!(ax, x + w / 2, y + h / 2; text, align=(:center, :center), fontsize=13)
  end
  for (p, q) in arrows
    arrows2d!(ax, [Point2f(p)], [Point2f(q) - Point2f(p)]; shaftwidth=1.5, tipwidth=8, tiplength=8)
  end
  fig
end
nothing
