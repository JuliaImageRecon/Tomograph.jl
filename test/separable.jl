@testsnippet Frames begin
  using Tomograms, RegularizedLeastSquares
  using Tomograph: Context, Separable, DataTerm, TomographicProblem, L2, CGNRSpec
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

@testitem "Separable: construction" tags = [:separable] setup = [Frames] begin
  filled = Separable(:frame, DataTerm(A=S, b=u[:, 1]), L)
  generated = Separable(:frame, L) do f, ctx
    DataTerm(A=S, b=u[:, f])
  end
  stored = Separable(:frame, [DataTerm(A=S, b=u[:, f]) for f in 1:L])
  for b in (filled, generated, stored)
    @test Tomograph.separabledims(b, ctx) == (frame=L,)
  end
  nested = Separable(:z => :slice, 2) do z, ctx
    Separable(:repetition, 3) do r, ctx
      DataTerm(A=S, b=u[:, 1])
    end
  end
  @test Tomograph.separabledims(nested, ctx) == (z=2, repetition=3)
  @test sprint(show, nested) == "Separable: z (2, slice in the data)"
  @test_throws ArgumentError Separable(:frame, [DataTerm(A=S, b=u[:, 1])], 2)
  @test_throws ArgumentError Separable(:frame, DataTerm(A=S, b=u[:, 1]), 0)
  @test_throws ArgumentError DataTerm(b=u[:, 1])
  @test_throws ArgumentError DataTerm(A=S)
  @test_throws ArgumentError DataTerm(AHA=S' * S, b=u[:, 1])
end

@testitem "Problem: checks against the domain" tags = [:separable] setup = [Frames] begin
  subproblems(A, n) = Separable(:frame, n) do f, ctx
    DataTerm(A=A, b=u[:, 1])
  end
  @test TomographicProblem(xdom, subproblems(S, L); storage=Vector{Float64}) isa TomographicProblem
  # the dimensions and terms known without building are checked at once, the rest when solving
  @test_throws DimensionMismatch TomographicProblem(xdom, subproblems(S, L - 1); storage=Vector{Float64})
  @test_throws ArgumentError TomographicProblem(xdom, Separable(:time, DataTerm(A=S, b=u[:, 1]), L))
  @test_throws DimensionMismatch TomographicProblem(xdom, Separable(:frame, DataTerm(A=S[:, 1:24], b=u[:, 1]), L))
  small = TomographicProblem(xdom, subproblems(S[:, 1:24], L); storage=Vector{Float64})
  @test_throws DimensionMismatch Tomograph.solve(small, CGNRSpec())
  # a dimension the problem separates along twice
  twice = TomographicProblem(xdom, Separable(:frame, L) do f, ctx
    Separable(:frame, DataTerm(A=S, b=u[:, 1]), L)
  end; storage=Vector{Float64})
  @test_throws ArgumentError Tomograph.solve(twice, CGNRSpec())
  # building the problem calls none of its functions; solving calls each once per subproblem
  calls = Ref(0)
  counted = Separable(:frame, L) do f, ctx
    calls[] += 1
    DataTerm(A=S, b=u[:, f])
  end
  prob = TomographicProblem(xdom, counted; storage=Vector{Float64})
  @test calls[] == 0
  Tomograph.solve(prob, CGNRSpec())
  @test calls[] == L
end

@testitem "Solve: subproblem by subproblem" tags = [:separable] setup = [Frames] begin
  subproblems = Separable(:frame, L) do f, ctx
    DataTerm(A=S, b=u[:, f])
  end
  prob = TomographicProblem(xdom, subproblems; storage=Vector{Float64}, penalties=[L2(1e-3)])
  img = Tomograph.solve(prob, CGNRSpec(; iterations=50))
  @test img isa Tomogram && Tomograms.domain(img) == xdom
  for f in 1:L
    x = solve!(CGNR(S; reg=L2Regularization(1e-3), iterations=50), u[:, f])
    @test vec(parent(img)[:, :, :, :, f]) ≈ x
  end
  # from the normal equations alone
  normal = Separable(:frame, L) do f, ctx
    DataTerm(AHA=S' * S, AHb=S' * u[:, f])
  end
  img2 = Tomograph.solve(TomographicProblem(xdom, normal; storage=Vector{Float64}, penalties=[L2(1e-3)]),
                         CGNRSpec(; iterations=50))
  @test parent(img2) ≈ parent(img)
  # the presented order is a permutation of the result
  @test Tomograms.dims(permutedims(img, (4, 1, 2, 3, 5))) == (:contrast, :x, :y, :z, :frame)
end

@testitem "Solve: in a basis" tags = [:separable] setup = [Frames] begin
  # the orthonormal DCT (its columns are the basis functions) and the system matrix on its coefficients
  n = 48
  B = [(k == 1 ? sqrt(1 / n) : sqrt(2 / n)) * cos(pi * (2j - 1) * (k - 1) / (2n)) for j in 1:n, k in 1:n]
  @test B' * B ≈ [j == k for j in 1:n, k in 1:n]
  SB = S * B
  @test_throws DimensionMismatch DataTerm(A=SB[:, 1:40], b=u[:, 1], basis=B)
  inbasis = Separable(:frame, L) do f, ctx
    DataTerm(A=SB, b=u[:, f], basis=B)
  end
  plain = Separable(:frame, L) do f, ctx
    DataTerm(A=S, b=u[:, f])
  end
  solveit(subproblems) =
    Tomograph.solve(TomographicProblem(xdom, subproblems; storage=Vector{Float64}, penalties=[L2(1e-3)]),
                    CGNRSpec(; iterations=50))
  img = solveit(inbasis)
  # what RegularizedLeastSquares gives for the coefficients, mapped to the image
  c = solve!(CGNR(SB; reg=TransformedRegularization(L2Regularization(1e-3), B), iterations=50), u[:, 2])
  @test vec(parent(img)[:, :, :, :, 2]) ≈ B * c
  # with an orthogonal basis the same image as without (equal in exact arithmetic; the CG iterates round differently)
  @test parent(img) ≈ parent(solveit(plain)) rtol = 1e-3
end

@testitem "Separable: a data term is not a penalty" tags = [:separable] setup = [Frames] begin
  @test_throws "is not a penalty" TomographicProblem(xdom, Separable(:frame, DataTerm(A=S, b=u[:, 1]), L);
                                                       penalties=[DataTerm(A=S, b=u[:, 1])])
end

@testitem "Separable: the problem as text" tags = [:separable] setup = [Frames] begin
  term = DataTerm(A=S, b=u[:, 1])
  text(p) = sprint(show, MIME("text/plain"), p)
  # filled subproblems are known without calling a function: all dimensions, the unknown and the data term
  filled = TomographicProblem(xdom, Separable(:frame => :repetition, term, L); penalties=[L2(1.0)])
  @test text(filled) == """
    TomographicProblem
      unknown:        4\u00d73\u00d72\u00d72\u00d75 on (x, y, z, contrast, frame)
      storage:        Vector{Float64}
      separable:      frame (5, repetition in the data)
      per subproblem: 4\u00d73\u00d72\u00d72 on (x, y, z, contrast)
      data term:      A 60\u00d748, b 60
      penalties:      L2(1.0)"""
  # a function may separate further: neither its inner dimensions nor its data term are known
  generated = TomographicProblem(xdom, Separable((f, ctx) -> term, :frame, L); storage=Vector{Float64})
  @test occursin("unless the function of frame separates further", text(generated))
  @test !occursin("data term", text(generated))
  @test repr(filled) ==
    "TomographicProblem(4\u00d73\u00d72\u00d72\u00d75 on (x, y, z, contrast, frame); " *
    "separable frame (5, repetition in the data))"
  @test repr(TomographicProblem(xdom[frame=1], term)) ==
    "TomographicProblem(4\u00d73\u00d72\u00d72 on (x, y, z, contrast); DataTerm(A 60\u00d748, b 60))"
end
