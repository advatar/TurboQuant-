# TurboQuant for a Lean 4 LLM

This note is the Lean-oriented implementation plan that goes with:

- `TurboQuantReference.lean` — pure Lean reference implementation
- `TurboQuantFFI.lean` — production FFI surface for packed caches and kernels
- `TurboQuantExample.lean` — tiny sanity-check example

## What to quantize

For a transformer KV cache:

- **keys** should use the inner-product optimized path (`TurboQuantProd`)
- **values** should use the reconstruction-optimized path (`TurboQuantMSE`)

That split matches attention math:

- attention logits depend on query-key dot products
- attention outputs depend on weighted sums of values

## Core formulas to preserve in Lean

### MSE path

For a vector `x`:

1. normalize: `u = x / ||x||`
2. rotate: `y = Π u`
3. quantize each coordinate to the nearest codebook centroid
4. dequantize with

```text
x_hat = ||x|| · Π^T c[idx]
```

For attention values, do **not** reconstruct every cached value first. Compute

```text
sum_t a_t v_hat_t = Π^T sum_t a_t ||v_t|| c[idx_t]
```

That is what `weightedSumMSE` implements.

### Product path

For a key vector `k`:

1. run the MSE stage with `bits - 1`
2. compute residual `r = u - u_hat_mse`
3. store sign bits of `S r`
4. store `gamma = ||k|| · ||r||`

Then score compressed keys directly:

```text
q · k_hat = ||k|| <Π q, c[idx]> + (sqrt(pi/2)/d) gamma <S q, sign>
```

That is what `scoreProd` implements.

## Recommended Lean architecture

### 1. Keep a small pure Lean reference

Use `TurboQuantReference.lean` to validate:

- quantization and dequantization logic
- direct score path for keys
- direct weighted-sum path for values
- cache append logic before introducing packing

This is the right place to test invariants and to compare against an
unquantized baseline.

### 2. Use `ByteArray` for packed cache storage

Once the math is stable, store packed token-major cache data in `ByteArray`:

- key MSE indices
- key QJL sign bits
- value indices

and keep scalar side data in parallel arrays:

- `norms`
- `gammas`

This is the layout in `TurboQuantFFI.lean`.

### 3. Move hot loops behind `@[extern]`

The expensive parts are:

- bit packing / unpacking
- row-wise nearest-centroid search
- direct key scoring over all cached tokens
- direct value weighted-sum over all cached tokens

Keep the API in Lean, but implement those kernels in C/C++ or CUDA and bind
through `@[extern]`.

### 4. Precompute global parameters offline

Do not make Lean solve QR decompositions or Lloyd-Max codebooks first.
Precompute and load:

- rotation matrix `Π`
- projection matrix `S`
- codebooks for each head dimension and bit-width you care about

That keeps the Lean runtime simple and makes results reproducible.

## Suggested cache layout

For each `(layer, head)` maintain parallel structures.

### Keys (`TurboQuantProd`)

- `idxBytes   : ByteArray`
- `signBytes  : ByteArray`
- `norms      : Array Float`
- `gammas     : Array Float`

### Values (`TurboQuantMSE`)

- `idxBytes   : ByteArray`
- `norms      : Array Float`

Store everything token-major so decode-time appends are cheap.

## Decode loop sketch

For each new token:

1. compute fresh `k_t, v_t`
2. quantize `k_t` with `quantizeProd`
3. quantize `v_t` with `quantizeMSE`
4. append them to the per-head packed caches
5. for the current query `q_t`, compute logits from compressed keys
6. softmax the logits
7. compute the attention output from compressed values

## Roadmap I would follow

1. Start with the pure Lean reference.
2. Verify `scoreProd` and `weightedSumMSE` against explicit reconstruction.
3. Introduce packed caches with `ByteArray`.
4. Add `@[extern]` pack/unpack kernels.
5. Add `@[extern]` direct score and weighted-sum block kernels.
6. Only then optimize memory layout further.
7. Add mixed precision / outlier channels last.

## Practical notes

- The reference file uses `Array Float` for clarity.
- Production code should switch hot data paths to packed buffers and FFI kernels.
- The toy example uses identity matrices and toy codebooks only to make the API
  easy to inspect.
- Real codebooks and random matrices should be generated offline.

