import Std

/-!
Reference Lean 4 implementation of the core TurboQuant ideas.

This file is intentionally written for clarity first:
- vectors are `Array Float`
- matrices are row-major `Array Float`
- code indices are stored as `Array UInt8`
- the paper's direct-score and direct-weighted-sum formulas are implemented

For a real LLM, use this as the correctness model and move the heavy kernels
and bit packing into `@[extern]` functions backed by C/C++/CUDA.
-/

namespace TurboQuant

abbrev Vec := Array Float

structure Matrix where
  rows : Nat
  cols : Nat
  data : Array Float
  deriving Repr

namespace Matrix

/-- Row-major element access. -/
def get! (m : Matrix) (i j : Nat) : Float :=
  m.data[i * m.cols + j]!

/-- Build a matrix from an array of equally-sized rows. -/
def ofRows (rows : Array Vec) : Matrix :=
  let r := rows.size
  let c := if r = 0 then 0 else rows[0]!.size
  let data := Id.run do
    let mut out := Array.emptyWithCapacity (r * c)
    for row in rows do
      for x in row do
        out := out.push x
    return out
  { rows := r, cols := c, data := data }

/-- Identity matrix. -/
def identity (n : Nat) : Matrix :=
  let data := Id.run do
    let mut out := Array.emptyWithCapacity (n * n)
    for i in Array.range n do
      for j in Array.range n do
        out := out.push (if i = j then 1.0 else 0.0)
    return out
  { rows := n, cols := n, data := data }

/-- `x @ mᵀ`: output size is `m.rows`. -/
def vecMulTranspose (x : Vec) (m : Matrix) : Vec :=
  Id.run do
    let mut out := Array.emptyWithCapacity m.rows
    for i in Array.range m.rows do
      let mut acc := 0.0
      for j in Array.range (Nat.min m.cols x.size) do
        acc := acc + x[j]! * m.get! i j
      out := out.push acc
    return out

/-- `x @ m`: output size is `m.cols`. -/
def vecMul (x : Vec) (m : Matrix) : Vec :=
  Id.run do
    let mut out := Array.replicate m.cols 0.0
    for j in Array.range m.cols do
      let mut acc := 0.0
      for i in Array.range (Nat.min m.rows x.size) do
        acc := acc + x[i]! * m.get! i j
      out := out.set! j acc
    return out

end Matrix

namespace Vec

/-- Zero vector. -/
def zeros (n : Nat) : Vec :=
  Array.replicate n 0.0

/-- Dot product. -/
def dot (x y : Vec) : Float :=
  Id.run do
    let n := Nat.min x.size y.size
    let mut acc := 0.0
    for i in Array.range n do
      acc := acc + x[i]! * y[i]!
    return acc

/-- Euclidean norm. -/
def l2 (x : Vec) : Float :=
  Float.sqrt (dot x x)

/-- Elementwise map with a scalar multiplier. -/
def scale (a : Float) (x : Vec) : Vec :=
  x.map (fun v => a * v)

/-- Elementwise addition. -/
def add (x y : Vec) : Vec :=
  Id.run do
    let n := Nat.min x.size y.size
    let mut out := Array.emptyWithCapacity n
    for i in Array.range n do
      out := out.push (x[i]! + y[i]!)
    return out

/-- Elementwise subtraction. -/
def sub (x y : Vec) : Vec :=
  Id.run do
    let n := Nat.min x.size y.size
    let mut out := Array.emptyWithCapacity n
    for i in Array.range n do
      out := out.push (x[i]! - y[i]!)
    return out

/-- Safe normalization returning `(norm, unit)` with epsilon protection. -/
def normalize (eps : Float) (x : Vec) : Float × Vec :=
  let n := l2 x
  let denom := if n < eps then eps else n
  (n, scale (1.0 / denom) x)

end Vec

/-- Treat zero as `+1`, matching the paper's QJL sign convention in code. -/
def signPM1 (x : Float) : Float :=
  if x < 0.0 then -1.0 else 1.0

/-- Gather codebook values from indices. -/
def decodeCoords (codebook : Array Float) (idx : Array UInt8) : Vec :=
  idx.map (fun i => codebook[i.toNat]!)

/-- Nearest centroid under absolute error. -/
def nearestCentroidIdx (codebook : Array Float) (x : Float) : UInt8 :=
  Id.run do
    let mut bestIdx := 0
    let mut bestDist := Float.abs (x - codebook[0]!)
    for i in Array.range codebook.size do
      let dist := Float.abs (x - codebook[i]!)
      if dist < bestDist then
        bestDist := dist
        bestIdx := i
    return UInt8.ofNat bestIdx

/-- Quantize every rotated coordinate to the nearest codebook value. -/
def quantizeCoords (codebook : Array Float) (rotated : Vec) : Array UInt8 :=
  rotated.map (nearestCentroidIdx codebook)

structure MSEParams where
  dim : Nat
  rotation : Matrix
  codebook : Array Float
  eps : Float := 1.0e-12
  deriving Repr

structure MSECode where
  idx : Array UInt8
  norm : Float
  deriving Repr, Inhabited

/--
TurboQuantMSE:
1. normalize the vector,
2. rotate with `Π`,
3. quantize each coordinate to the nearest Lloyd-Max centroid.
-/
def quantizeMSE (p : MSEParams) (x : Vec) : MSECode :=
  let (norm, unit) := Vec.normalize p.eps x
  let rotated := Matrix.vecMulTranspose unit p.rotation
  let idx := quantizeCoords p.codebook rotated
  { idx := idx, norm := norm }

/--
Dequantize by gathering codebook values in the rotated basis, then multiplying
by `Π`, and finally restoring the original norm.
-/
def dequantizeMSE (p : MSEParams) (c : MSECode) : Vec :=
  let rotatedHat := decodeCoords p.codebook c.idx
  let unitHat := Matrix.vecMul rotatedHat p.rotation
  Vec.scale c.norm unitHat

/--
Direct dot-product evaluation without reconstructing every cached vector first:
`q · x̂ = ||x|| * <Π q, c[idx]>`.
-/
def scoreMSE (p : MSEParams) (q : Vec) (c : MSECode) : Float :=
  let qRot := Matrix.vecMulTranspose q p.rotation
  let rotatedHat := decodeCoords p.codebook c.idx
  c.norm * Vec.dot qRot rotatedHat

/--
Direct value aggregation for MSE-quantized values:
`Σ_t a_t v̂_t = Πᵀ Σ_t a_t ||v_t|| c[idx_t]`.
-/
def weightedSumMSE (p : MSEParams) (weights : Array Float) (codes : Array MSECode) : Vec :=
  let nTok := Nat.min weights.size codes.size
  let accRot := Id.run do
    let mut acc := Array.replicate p.dim 0.0
    for t in Array.range nTok do
      let w := weights[t]!
      let code := codes[t]!
      let rot := decodeCoords p.codebook code.idx
      for j in Array.range (Nat.min p.dim rot.size) do
        let cur := acc[j]!
        let nxt := cur + w * code.norm * rot[j]!
        acc := acc.set! j nxt
    return acc
  Matrix.vecMul accRot p.rotation

structure ProdParams where
  dim : Nat
  bits : Nat
  rotation : Matrix
  /-- Codebook for the MSE stage, i.e. `bits - 1` bits. Empty when `bits = 1`. -/
  codebook : Array Float
  projection : Matrix
  eps : Float := 1.0e-12
  deriving Repr

structure ProdCode where
  idx : Array UInt8
  signs : Array Float
  norm : Float
  gamma : Float
  deriving Repr, Inhabited

/-- `sqrt(pi / 2)` as a literal to avoid depending on a `pi` constant. -/
def sqrtPiOverTwo : Float :=
  1.2533141373155001

/-- QJL scale from the paper. -/
def qjlScale (dim : Nat) : Float :=
  sqrtPiOverTwo / dim.toFloat

/--
TurboQuantProd:
1. run the MSE stage using `bits - 1` bits,
2. compute the residual,
3. store `sign(S r)` and `γ = ||x|| * ||r||`.
-/
def quantizeProd (p : ProdParams) (x : Vec) : ProdCode :=
  let (norm, unit) := Vec.normalize p.eps x
  let (mseIdx, unitMSEHat) :=
    if p.bits = 1 then
      (Array.replicate p.dim (0 : UInt8), Vec.zeros p.dim)
    else
      let rotated := Matrix.vecMulTranspose unit p.rotation
      let idx := quantizeCoords p.codebook rotated
      let rotatedHat := decodeCoords p.codebook idx
      let unitHat := Matrix.vecMul rotatedHat p.rotation
      (idx, unitHat)
  let residual := Vec.sub unit unitMSEHat
  let qjlProj := Matrix.vecMulTranspose residual p.projection
  let signs := qjlProj.map signPM1
  let gamma := norm * Vec.l2 residual
  { idx := mseIdx, signs := signs, norm := norm, gamma := gamma }

/--
Full vector reconstruction for the product-optimal variant. This is mainly for
validation; real attention should prefer `scoreProd` below.
-/
def dequantizeProd (p : ProdParams) (c : ProdCode) : Vec :=
  let msePart :=
    if p.bits = 1 then
      Vec.zeros p.dim
    else
      let rotatedHat := decodeCoords p.codebook c.idx
      let unitHat := Matrix.vecMul rotatedHat p.rotation
      Vec.scale c.norm unitHat
  let qjlPart :=
    let projectedBack := Matrix.vecMul c.signs p.projection
    Vec.scale (qjlScale p.dim * c.gamma) projectedBack
  Vec.add msePart qjlPart

/--
Direct key scoring from the compressed code:
`q · k̂ = ||k|| <Π q, c[idx]> + (sqrt(pi/2)/d) γ <S q, sign>`.
-/
def scoreProd (p : ProdParams) (q : Vec) (c : ProdCode) : Float :=
  let qRot := Matrix.vecMulTranspose q p.rotation
  let qProj := Matrix.vecMulTranspose q p.projection
  let mseScore :=
    if p.bits = 1 then
      0.0
    else
      let rotatedHat := decodeCoords p.codebook c.idx
      c.norm * Vec.dot qRot rotatedHat
  let qjlScore :=
    qjlScale p.dim * c.gamma * Vec.dot qProj c.signs
  mseScore + qjlScore

/-- Convenience helper for attention logits on a whole key cache. -/
def scoreAllProd (p : ProdParams) (q : Vec) (codes : Array ProdCode) : Array Float :=
  codes.map (scoreProd p q)

/-- Convenience helper for value aggregation on a whole value cache. -/
def valueOutMSE (p : MSEParams) (weights : Array Float) (codes : Array MSECode) : Vec :=
  weightedSumMSE p weights codes

end TurboQuant
