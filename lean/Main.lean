import CadPegSafety

/-
# Compiled Lean 4 Differential Shield Oracle (`shield_oracle`)

Reads whitespace-separated exact rational queries from standard input:
`mu R L fzMin fzMax fxMax mMax fx fz mTheta`
where each rational is formatted as `num/den` (or integer `num`).
Outputs reduced exact rationals `fxHat fzHat mHat` per line so Python
differential tests can verify `shield.py` directly against compiled Lean 4 code.
-/

namespace ShieldOracle

def parseRatToken (tok : String) : Option CadPegSafety.QRat := do
  match tok.splitOn "/" with
  | [nStr] =>
    let n ← nStr.toInt?
    some (CadPegSafety.QRat.ofInt n)
  | [nStr, dStr] =>
    let n ← nStr.toInt?
    let d ← dStr.toNat?
    if hd : 0 < d then
      some ⟨n, d, hd⟩
    else
      none
  | _ => none

def formatReduced (q : CadPegSafety.QRat) : String :=
  let g := Nat.gcd q.num.natAbs q.den
  if g == 0 then
    "0/1"
  else
    let n := q.num / (g : Int)
    let d := q.den / g
    toString n ++ "/" ++ toString d

def processLine (line : String) : Option String := do
  let tokens := line.trimAscii.toString.splitOn " " |>.filter (fun s => ¬ s.isEmpty)
  match tokens with
  | [muS, rS, lS, fzMinS, fzMaxS, fxMaxS, mMaxS, fxS, fzS, mS] =>
    let mu ← parseRatToken muS
    let r ← parseRatToken rS
    let l ← parseRatToken lS
    let fzMin ← parseRatToken fzMinS
    let fzMax ← parseRatToken fzMaxS
    let fxMax ← parseRatToken fxMaxS
    let mMax ← parseRatToken mMaxS
    let fx ← parseRatToken fxS
    let fz ← parseRatToken fzS
    let m ← parseRatToken mS
    if hmu : CadPegSafety.QRat.zero < mu then
      if hr : CadPegSafety.QRat.zero < r then
        if hw : CadPegSafety.QRat.two * r * mu < l then
          if hfz0 : CadPegSafety.QRat.zero ≤ fzMin then
            if hfzOrd : fzMin ≤ fzMax then
              if hfx0 : CadPegSafety.QRat.zero ≤ fxMax then
                if hm0 : CadPegSafety.QRat.zero ≤ mMax then
                  let spec : CadPegSafety.ShieldSpec := {
                    mu := mu
                    radius := r
                    depth := l
                    fzMin := fzMin
                    fzMax := fzMax
                    fxMax := fxMax
                    mMax := mMax
                    mu_pos := hmu
                    radius_pos := hr
                    wedge_free_depth := hw
                    fzMin_nonneg := hfz0
                    fz_bounds_ordered := hfzOrd
                    fxMax_nonneg := hfx0
                    mMax_nonneg := hm0
                  }
                  let out := CadPegSafety.projectShield spec ⟨fx, fz, m⟩
                  some (formatReduced out.fx ++ " " ++ formatReduced out.fz ++ " " ++ formatReduced out.mTheta)
                else none
              else none
            else none
          else none
        else none
      else none
    else none
  | _ => none

partial def loop (stdin : IO.FS.Stream) (stdout : IO.FS.Stream) : IO Unit := do
  let line ← stdin.getLine
  if line.isEmpty then
    return ()
  if ¬ line.trimAscii.toString.isEmpty then
    match processLine line with
    | some out => stdout.putStrLn out
    | none => stdout.putStrLn "ERROR"
  loop stdin stdout

end ShieldOracle

def main : IO Unit := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  ShieldOracle.loop stdin stdout
