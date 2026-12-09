# Extending

A modality package defines domains for unknowns without a grid as subtypes of
`Tomograms.AbstractDomain` with methods of `Tomograms.dims` and `Base.size`, and may choose the
array its solution is written to:

```@docs
Tomograph.allocate
```
