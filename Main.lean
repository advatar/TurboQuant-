import TurboQuant

open TurboQuantExample

def main : IO Unit := do
  IO.println "TurboQuant Lean 4 example"
  IO.println s!"keyCodes: {repr keyCodes}"
  IO.println s!"valueCodes: {repr valueCodes}"
  IO.println s!"logits: {repr logits}"
  IO.println s!"out: {repr out}"
