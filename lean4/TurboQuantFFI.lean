import Std
import TurboQuantReference

/-!
Lean-side FFI surface for a production TurboQuant implementation.

The idea is to keep the reference algorithm in Lean, but move the parts that
need raw throughput into `@[extern]` kernels:
- low-bit packing/unpacking,
- block scoring against packed keys,
- block weighted-sum against packed values.

This mirrors Lean's FFI design: primitive scalars such as `Float`, `UInt8`,
`UInt32` cross the boundary as C scalars, while compound Lean objects such as
`Array Float` and `ByteArray` cross as Lean runtime objects.
-/

namespace TurboQuant
namespace FFI

open TurboQuant

/--
Packed token-major storage for MSE-quantized values.

`idxBytes` concatenates the packed codebook indices for every token.
Each token contributes `ceil(dim * bits / 8)` bytes.
-/
structure PackedMSECache where
  dim : Nat
  bits : Nat
  idxBytes : ByteArray
  norms : Array Float

/--
Packed token-major storage for Prod-quantized keys.

`idxBytes` stores the MSE-stage indices (`bits - 1` bits each when `bits > 1`).
`signBytes` stores the QJL residual sign bits (one bit per channel).
-/
structure PackedProdCache where
  dim : Nat
  bits : Nat
  idxBytes : ByteArray
  signBytes : ByteArray
  norms : Array Float
  gammas : Array Float

/-- Number of bytes required to pack `len` symbols of width `bits`. -/
def packedBytes (len bits : Nat) : Nat :=
  (len * bits + 7) / 8

/-- Number of bytes per token for the MSE stage. -/
def mseBytesPerToken (dim bits : Nat) : Nat :=
  packedBytes dim bits

/-- Number of bytes per token for the Prod MSE substage. -/
def prodIdxBytesPerToken (dim bits : Nat) : Nat :=
  if bits = 1 then 0 else packedBytes dim (bits - 1)

/-- Number of bytes per token for the QJL signs. -/
def signBytesPerToken (dim : Nat) : Nat :=
  packedBytes dim 1

/-- Low-bit packer for arrays of codebook indices. -/
@[extern "tq_pack_lowbits"]
opaque packLowBits (bits : UInt32) (vals : @& Array UInt8) : ByteArray

/-- Low-bit unpacker for arrays of codebook indices. -/
@[extern "tq_unpack_lowbits"]
opaque unpackLowBits (bits : UInt32) (len : UInt32) (bytes : @& ByteArray) : Array UInt8

/-- Pack `{ -1, +1 }` sign values as single bits. -/
@[extern "tq_pack_signs_pm1"]
opaque packSignsPM1 (signs : @& Array Float) : ByteArray

/-- Unpack single-bit signs into `{ -1, +1 }` floating-point values. -/
@[extern "tq_unpack_signs_pm1"]
opaque unpackSignsPM1 (len : UInt32) (bytes : @& ByteArray) : Array Float

/--
Fast direct scoring against a packed key block.

Expected output: one score per cached token, using the paper's formula
without explicitly reconstructing all keys.
-/
@[extern "tq_score_prod_block"]
opaque scoreProdBlock
  (dim : UInt32)
  (bits : UInt32)
  (q : @& Array Float)
  (rotation : @& Array Float)
  (projection : @& Array Float)
  (codebook : @& Array Float)
  (idxBytes : @& ByteArray)
  (signBytes : @& ByteArray)
  (norms : @& Array Float)
  (gammas : @& Array Float) : Array Float

/--
Fast direct weighted-sum against a packed value block.

Expected output: the attention value output for the provided weight vector,
again without explicitly reconstructing all values token-by-token.
-/
@[extern "tq_weighted_sum_mse_block"]
opaque weightedSumMSEBlock
  (dim : UInt32)
  (bits : UInt32)
  (weights : @& Array Float)
  (rotation : @& Array Float)
  (codebook : @& Array Float)
  (idxBytes : @& ByteArray)
  (norms : @& Array Float) : Array Float

/--
Append one MSE code to a packed value cache.

This stays in Lean because appending byte buffers and side arrays is cheap; the
heavy math remains in the kernels.
-/
def appendMSE (cache : PackedMSECache) (code : TurboQuant.MSECode) : PackedMSECache :=
  let bytes := packLowBits (UInt32.ofNat cache.bits) code.idx
  { cache with
    idxBytes := cache.idxBytes.append bytes
    norms := cache.norms.push code.norm }

/-- Append one Prod code to a packed key cache. -/
def appendProd (cache : PackedProdCache) (code : TurboQuant.ProdCode) : PackedProdCache :=
  let idxBytes :=
    if cache.bits = 1 then
      ByteArray.empty
    else
      packLowBits (UInt32.ofNat (cache.bits - 1)) code.idx
  let signBytes := packSignsPM1 code.signs
  { cache with
    idxBytes := cache.idxBytes.append idxBytes
    signBytes := cache.signBytes.append signBytes
    norms := cache.norms.push code.norm
    gammas := cache.gammas.push code.gamma }

/--
Create an empty packed value cache for a fixed head dimension and bit-width.
-/
def emptyMSECache (dim bits : Nat) : PackedMSECache :=
  { dim := dim
    bits := bits
    idxBytes := ByteArray.empty
    norms := #[] }

/-- Create an empty packed key cache for a fixed head dimension and bit-width. -/
def emptyProdCache (dim bits : Nat) : PackedProdCache :=
  { dim := dim
    bits := bits
    idxBytes := ByteArray.empty
    signBytes := ByteArray.empty
    norms := #[]
    gammas := #[] }

/--
C ABI sketch for the corresponding kernels.

Because Lean's FFI does not pass C structs by value, keep the boundary flat and
use parallel arrays / byte buffers instead of a packed C struct.

```c
lean_obj_arg tq_pack_lowbits(uint32_t bits, b_lean_obj_arg vals);
lean_obj_arg tq_unpack_lowbits(uint32_t bits, uint32_t len, b_lean_obj_arg bytes);
lean_obj_arg tq_pack_signs_pm1(b_lean_obj_arg signs);
lean_obj_arg tq_unpack_signs_pm1(uint32_t len, b_lean_obj_arg bytes);
lean_obj_arg tq_score_prod_block(
    uint32_t dim, uint32_t bits,
    b_lean_obj_arg q,
    b_lean_obj_arg rotation,
    b_lean_obj_arg projection,
    b_lean_obj_arg codebook,
    b_lean_obj_arg idxBytes,
    b_lean_obj_arg signBytes,
    b_lean_obj_arg norms,
    b_lean_obj_arg gammas);
lean_obj_arg tq_weighted_sum_mse_block(
    uint32_t dim, uint32_t bits,
    b_lean_obj_arg weights,
    b_lean_obj_arg rotation,
    b_lean_obj_arg codebook,
    b_lean_obj_arg idxBytes,
    b_lean_obj_arg norms);
```
-/
def cAbiNote : String :=
  "See the module docstring and comments for the expected extern signatures."

end FFI
end TurboQuant
