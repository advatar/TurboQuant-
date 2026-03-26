import TurboQuantReference

open TurboQuant

/-!
Tiny end-to-end example using toy matrices and toy codebooks.

This example keeps `rotation = I` and `projection = I` so that the numbers are
very easy to inspect. That is not paper-optimal; it is just a sanity check for
how the Lean API hangs together.
-/

namespace TurboQuantExample

abbrev Vec := TurboQuant.Vec

/-- Four-dimensional identity matrices for an easy demo. -/
def rot : Matrix := Matrix.identity 4
def proj : Matrix := Matrix.identity 4

/-- Toy codebooks for the example. -/
def codebook2 : Array Float := #[-0.75, -0.25, 0.25, 0.75]
/-- `bits = 2` MSE quantizer for values. -/
def valueParams : MSEParams :=
  { dim := 4
    rotation := rot
    codebook := codebook2 }

/-- `bits = 3` Prod quantizer for keys, so the MSE stage gets 2 bits. -/
def keyParams : ProdParams :=
  { dim := 4
    bits := 3
    rotation := rot
    codebook := codebook2
    projection := proj }

/-- Current query. -/
def q : Vec := #[0.7, -0.3, 0.2, 0.5]

/-- Cached keys. -/
def keys : Array Vec :=
  #[ #[0.9, -0.2, 0.1, 0.4]
   , #[0.1,  0.8, 0.2, -0.4]
   ]

/-- Cached values. -/
def values : Array Vec :=
  #[ #[0.3, 0.1, 0.0, 0.9]
   , #[0.8, -0.2, 0.4, 0.1]
   ]

/-- Quantized key cache. -/
def keyCodes : Array ProdCode :=
  keys.map (quantizeProd keyParams)

/-- Quantized value cache. -/
def valueCodes : Array MSECode :=
  values.map (quantizeMSE valueParams)

/-- Direct key scoring from compressed keys. -/
def logits : Array Float :=
  keyCodes.map (fun c => scoreProd keyParams q c / Float.sqrt 4.0)

/-- Example attention weights. -/
def attn : Array Float := #[0.6, 0.4]

/-- Direct value aggregation from compressed values. -/
def out : Vec :=
  weightedSumMSE valueParams attn valueCodes

end TurboQuantExample
