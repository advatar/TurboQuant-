# TurboQuant

This repository is an implementation of the paper [*TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate*](https://arxiv.org/pdf/2504.19874) in both Python and Lean 4.

The codebase currently focuses on the paper's core quantization ideas:

- `TurboQuantMSE`: random rotation plus a per-coordinate Lloyd-Max scalar quantizer for low MSE reconstruction.
- `TurboQuantProd`: the two-stage inner-product-preserving variant that adds a 1-bit QJL residual stage on top of the MSE path.

## Repository Layout

- `python/turboquant_reference.py`: reference PyTorch implementation of `TurboQuantMSE` and `TurboQuantProd`
- `python/turboquant_kv_example.py`: small KV-cache style example using compressed keys and values
- `lakefile.toml` / `lean-toolchain`: Lean 4 Lake package metadata
- `Main.lean`: runnable Lean example entrypoint
- `lean4/TurboQuant.lean`: Lean library root module
- `lean4/TurboQuantReference.lean`: pure Lean 4 reference implementation of the same core algorithms
- `lean4/TurboQuantFFI.lean`: Lean 4 FFI surface for a production-oriented packed-cache implementation
- `lean4/TurboQuantExample.lean`: small Lean 4 example
- `lean4/TurboQuantLean4.md`: notes on the intended Lean 4 architecture

## Python

The Python side is a readable PyTorch reference implementation intended for experimentation and validation rather than fused-kernel performance.

It includes:

- random orthogonal rotations
- Lloyd-Max codebook construction for the sphere-coordinate distribution
- low-bit packing and unpacking helpers
- direct scoring from compressed keys
- direct weighted sums from compressed values

If you have PyTorch installed, the example can be run from the `python/` directory:

```bash
cd python
python turboquant_kv_example.py
```

## Lean 4

The Lean 4 side mirrors the same algorithmic structure:

- a pure reference implementation in `lean4/TurboQuantReference.lean`
- a small example in `lean4/TurboQuantExample.lean`
- an FFI-oriented design in `lean4/TurboQuantFFI.lean` for moving hot loops and packed-cache kernels behind `@[extern]`
- a standard Lake package at the repository root so the Lean code can be built with `lake build`

To build and run the Lean example:

```bash
lake build
lake exe turboquant-example
```

## Scope

This repository is best understood as a reference implementation of the paper's main ideas in two languages:

- Python/PyTorch for executable experimentation
- Lean 4 for a clear, inspectable reference model and future systems integration

It is not a formal proof of the paper, and it is not yet a production-optimized package.
