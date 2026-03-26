# Lean 4 Project Notes

This directory contains the Lean 4 side of the TurboQuant repository.

The package is now wired up as a standard Lake project from the repository root:

```bash
lake build
lake exe turboquant-example
```

## Modules

- `TurboQuant.lean`: library root module
- `TurboQuantReference.lean`: pure Lean 4 reference implementation
- `TurboQuantFFI.lean`: FFI-oriented packed-cache interface for future native kernels
- `TurboQuantExample.lean`: small example dataset and derived outputs
- `TurboQuantLean4.md`: design notes for a larger Lean 4 integration

## Intent

The Lean code is organized as a correctness-oriented reference model first, with
an FFI surface for moving hot loops and packed-cache kernels into native code
later.
