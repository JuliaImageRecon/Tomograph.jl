@testsnippet Frames begin
  using Tomograms, RegularizedLeastSquares
  using Tomograph: Context, Blocks, DataTerm, LinearInverseProblem, L2, CGNRSpec
  # an MPI-shaped problem: one system matrix for all frames, two contrasts side by side; the domain
  # is in the operator's order (voxels, then contrast)
  g = GridGeometry((4, 3, 2))
  S = rand(60, 48)
  L = 5
  u = rand(60, L)
  xdom = ImageDomain(g; axes=(x=GridAxis(1), y=GridAxis(2), z=GridAxis(3), contrast=CategoricalAxis(["A", "B"]),
                              frame=1:L))
  ctx = Context(Vector{Float64})
end

@testitem "Blocks: construction" tags = [:blocks] setup = [Frames] begin
  shared = Blocks(:frame, DataTerm(A=S, b=u[:, 1]), L)
  built = Blocks(:frame, L) do f, ctx
    DataTerm(A=S, b=u[:, f])
  end
  indexed = Blocks(:frame, [DataTerm(A=S, b=u[:, f]) for f in 1:L])
  for b in (shared, built, indexed)
    @test Tomograph.independentaxes(b, ctx) == (frame=L,)
  end
  nested = Blocks(:z => :slice, 2) do z, ctx
    Blocks(:repetition, 3) do r, ctx
      DataTerm(A=S, b=u[:, 1])
    end
  end
  @test Tomograph.independentaxes(nested, ctx) == (z=2, repetition=3)
  @test sprint(show, nested) == "Blocks: z (2, slice in the data)"
  @test_throws ArgumentError Blocks(:frame, [DataTerm(A=S, b=u[:, 1])], 2)
  @test_throws ArgumentError Blocks(:frame, DataTerm(A=S, b=u[:, 1]), 0)
  @test_throws ArgumentError DataTerm(b=u[:, 1])
  @test_throws ArgumentError DataTerm(A=S)
  @test_throws ArgumentError DataTerm(AHA=S' * S, b=u[:, 1])
end

@testitem "Problem: checks against the domain" tags = [:blocks] setup = [Frames] begin
  blocks(A, n) = Blocks(:frame, n) do f, ctx
    DataTerm(A=A, b=u[:, 1])
  end
  @test LinearInverseProblem(xdom, blocks(S, L)) isa LinearInverseProblem
  # the axes and terms known without building are checked at once, the rest when solving
  @test_throws DimensionMismatch LinearInverseProblem(xdom, blocks(S, L - 1))
  @test_throws ArgumentError LinearInverseProblem(xdom, Blocks(:time, DataTerm(A=S, b=u[:, 1]), L))
  @test_throws DimensionMismatch LinearInverseProblem(xdom, Blocks(:frame, DataTerm(A=S[:, 1:24], b=u[:, 1]), L))
  small = LinearInverseProblem(xdom, blocks(S[:, 1:24], L))
  @test_throws DimensionMismatch Tomograph.solve(small, CGNRSpec(); ctx, eltype=Float64)
  # an axis that is split twice
  twice = LinearInverseProblem(xdom, Blocks(:frame, L) do f, ctx
    Blocks(:frame, DataTerm(A=S, b=u[:, 1]), L)
  end)
  @test_throws ArgumentError Tomograph.solve(twice, CGNRSpec(); ctx, eltype=Float64)
  # building the problem calls no block function; solving calls each once per index
  calls = Ref(0)
  counted = Blocks(:frame, L) do f, ctx
    calls[] += 1
    DataTerm(A=S, b=u[:, f])
  end
  prob = LinearInverseProblem(xdom, counted)
  @test calls[] == 0
  Tomograph.solve(prob, CGNRSpec(); ctx, eltype=Float64)
  @test calls[] == L
end

@testitem "Solve: block by block" tags = [:blocks] setup = [Frames] begin
  blocks = Blocks(:frame, L) do f, ctx
    DataTerm(A=S, b=u[:, f])
  end
  prob = LinearInverseProblem(xdom, blocks; penalties=[L2(1e-3)])
  img = Tomograph.solve(prob, CGNRSpec(; iterations=50); ctx, eltype=Float64)
  @test img isa Tomogram && Tomograms.domain(img) == xdom
  for f in 1:L
    x = solve!(CGNR(S; reg=L2Regularization(1e-3), iterations=50), u[:, f])
    @test vec(parent(img)[:, :, :, :, f]) ≈ x
  end
  # from the normal equations alone
  normal = Blocks(:frame, L) do f, ctx
    DataTerm(AHA=S' * S, AHb=S' * u[:, f])
  end
  img2 = Tomograph.solve(LinearInverseProblem(xdom, normal; penalties=[L2(1e-3)]),
                         CGNRSpec(; iterations=50); ctx, eltype=Float64)
  @test parent(img2) ≈ parent(img)
  # the presented order is a permutation of the result
  @test Tomograms.dims(permutedims(img, (4, 1, 2, 3, 5))) == (:contrast, :x, :y, :z, :frame)
end

@testitem "Solve: in a basis" tags = [:blocks] setup = [Frames] begin
  # the orthonormal DCT (its columns are the basis functions) and the system matrix on its coefficients
  n = 48
  B = [(k == 1 ? sqrt(1 / n) : sqrt(2 / n)) * cos(pi * (2j - 1) * (k - 1) / (2n)) for j in 1:n, k in 1:n]
  @test B' * B ≈ [j == k for j in 1:n, k in 1:n]
  SB = S * B
  @test_throws DimensionMismatch DataTerm(A=SB[:, 1:40], b=u[:, 1], basis=B)
  inbasis = Blocks(:frame, L) do f, ctx
    DataTerm(A=SB, b=u[:, f], basis=B)
  end
  plain = Blocks(:frame, L) do f, ctx
    DataTerm(A=S, b=u[:, f])
  end
  solveit(blocks) = Tomograph.solve(LinearInverseProblem(xdom, blocks; penalties=[L2(1e-3)]),
                                    CGNRSpec(; iterations=50); ctx, eltype=Float64)
  img = solveit(inbasis)
  # what RegularizedLeastSquares gives for the coefficients, mapped to the image
  c = solve!(CGNR(SB; reg=TransformedRegularization(L2Regularization(1e-3), B), iterations=50), u[:, 2])
  @test vec(parent(img)[:, :, :, :, 2]) ≈ B * c
  # with an orthogonal basis the same image as without (equal in exact arithmetic; the CG iterates round differently)
  @test parent(img) ≈ parent(solveit(plain)) rtol = 1e-3
end

@testitem "Blocks: a data term is not a penalty" tags = [:blocks] setup = [Frames] begin
  @test_throws "is not a penalty" LinearInverseProblem(xdom, Blocks(:frame, DataTerm(A=S, b=u[:, 1]), L);
                                                       penalties=[DataTerm(A=S, b=u[:, 1])])
end

@testitem "Blocks: the problem as text" tags = [:blocks] setup = [Frames] begin
  term = DataTerm(A=S, b=u[:, 1])
  text(p) = sprint(show, MIME("text/plain"), p)
  # shared blocks are known without a block function: all axes, the block's unknown and its data term
  shared = LinearInverseProblem(xdom, Blocks(:frame => :repetition, term, L); penalties=[L2(1.0)])
  @test text(shared) == """
    LinearInverseProblem
      unknown:     4\u00d73\u00d72\u00d72\u00d75 on (x, y, z, contrast, frame)
      blocks:      frame (5, repetition in the data)
      per block:   4\u00d73\u00d72\u00d72 on (x, y, z, contrast)
      data term:   A 60\u00d748, b 60
      penalties:   L2(1.0)"""
  # a block function may split further: neither its inner axes nor its data term are known
  built = LinearInverseProblem(xdom, Blocks((f, ctx) -> term, :frame, L))
  @test occursin("unless the block function of frame splits further", text(built))
  @test !occursin("data term", text(built))
  @test repr(shared) ==
    "LinearInverseProblem(4\u00d73\u00d72\u00d72\u00d75 on (x, y, z, contrast, frame); blocks frame (5, repetition in the data))"
  @test repr(LinearInverseProblem(xdom[frame=1], term)) ==
    "LinearInverseProblem(4\u00d73\u00d72\u00d72 on (x, y, z, contrast); DataTerm(A 60\u00d748, b 60))"
end
