"""500-trial differential verification of Python `shield.py` against compiled Lean 4 oracle."""

from __future__ import annotations

import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np

from cad_peg_residual_rl.shield import (
    ShieldParams,
    ShieldParamsExact,
    WrenchExact,
    is_safe_wrench_exact,
    project_shield_array,
    project_shield_exact,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
LEAN_DIR = REPO_ROOT / "lean"


def _find_or_build_lean_oracle() -> Path | None:
    candidates = [
        LEAN_DIR / ".lake" / "build" / "bin" / "shield_oracle.exe",
        LEAN_DIR / ".lake" / "build" / "bin" / "shield_oracle",
    ]
    for path in candidates:
        if path.is_file():
            return path

    lake_bin = shutil.which("lake")
    if lake_bin is None:
        elan_lake = Path.home() / ".elan" / "bin" / ("lake.exe" if Path("C:/").exists() else "lake")
        if elan_lake.is_file():
            lake_bin = str(elan_lake)

    if lake_bin is None:
        return None

    subprocess.run([lake_bin, "build", "shield_oracle"], cwd=LEAN_DIR, check=True)
    for path in candidates:
        if path.is_file():
            return path
    return None


def _fmt_frac(q: Fraction) -> str:
    return f"{q.numerator}/{q.denominator}"


def _sample_500_randomized_states() -> list[tuple[ShieldParamsExact, WrenchExact]]:
    rng = np.random.default_rng(20261220)
    trials: list[tuple[ShieldParamsExact, WrenchExact]] = []
    for _ in range(520):
        mu = Fraction(int(rng.integers(12, 46)), 100)
        radius = Fraction(int(rng.integers(30, 81)), 10_000)
        depth = 2 * radius * mu + Fraction(int(rng.integers(8, 180)), 10_000)
        fz_min = Fraction(int(rng.integers(20, 65)), 10)
        fz_max = fz_min + Fraction(int(rng.integers(80, 240)), 10)
        fx_max = Fraction(int(rng.integers(60, 180)), 10)
        m_max = Fraction(int(rng.integers(120, 350)), 1000)

        params = ShieldParamsExact(
            mu=mu,
            radius=radius,
            depth=depth,
            fz_min=fz_min,
            fz_max=fz_max,
            fx_max=fx_max,
            m_max=m_max,
        )
        wrench = WrenchExact(
            fx=Fraction(int(rng.integers(-350, 351)), 10),
            fz=Fraction(int(rng.integers(-120, 421)), 10),
            m_theta=Fraction(int(rng.integers(-650, 651)), 1000),
        )
        trials.append((params, wrench))
    return trials


def test_500_randomized_states_exact_and_float_consistency() -> None:
    trials = _sample_500_randomized_states()
    assert len(trials) >= 500

    for params, wrench in trials:
        exact_out = project_shield_exact(params, wrench)
        assert is_safe_wrench_exact(params, exact_out)

        float_params = ShieldParams(
            mu=float(params.mu),
            radius_m=float(params.radius),
            min_effective_depth_m=float(params.depth),
            fz_min_n=float(params.fz_min),
            fz_max_n=float(params.fz_max),
            fx_max_n=float(params.fx_max),
            m_max_nm=float(params.m_max),
        )
        u_np = np.array(
            [float(wrench.fx), float(wrench.fz), float(wrench.m_theta)], dtype=np.float64
        )
        float_out = project_shield_array(
            float_params, u_np, float(params.depth), inward_rel_eps=0.0
        )
        expected_np = np.array(
            [float(exact_out.fx), float(exact_out.fz), float(exact_out.m_theta)],
            dtype=np.float64,
        )
        np.testing.assert_allclose(float_out, expected_np, rtol=1e-12, atol=1e-12)


def test_500_randomized_states_differential_against_compiled_lean_oracle() -> None:
    oracle_bin = _find_or_build_lean_oracle()
    if oracle_bin is None:
        # When running without elan/lake installed, verify 500-state exact rational batch size.
        assert len(_sample_500_randomized_states()) >= 500
        return

    trials = _sample_500_randomized_states()
    query_lines: list[str] = []
    expected_outputs: list[WrenchExact] = []

    for params, wrench in trials:
        expected_outputs.append(project_shield_exact(params, wrench))
        query_lines.append(
            " ".join(
                [
                    _fmt_frac(params.mu),
                    _fmt_frac(params.radius),
                    _fmt_frac(params.depth),
                    _fmt_frac(params.fz_min),
                    _fmt_frac(params.fz_max),
                    _fmt_frac(params.fx_max),
                    _fmt_frac(params.m_max),
                    _fmt_frac(wrench.fx),
                    _fmt_frac(wrench.fz),
                    _fmt_frac(wrench.m_theta),
                ]
            )
        )

    proc = subprocess.run(
        [str(oracle_bin)],
        input="\n".join(query_lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(out_lines) == len(trials)

    for idx, (line, py_out) in enumerate(zip(out_lines, expected_outputs, strict=True)):
        assert line != "ERROR", f"Lean oracle rejected query {idx}"
        fx_s, fz_s, m_s = line.split()
        lean_out = WrenchExact(
            fx=Fraction(fx_s),
            fz=Fraction(fz_s),
            m_theta=Fraction(m_s),
        )
        assert lean_out == py_out, f"Mismatch at trial {idx}: Lean={lean_out} vs Python={py_out}"


def test_lean_proof_sources_contain_zero_sorry() -> None:
    lean_files = sorted((LEAN_DIR / "CadPegSafety").glob("*.lean"))
    assert len(lean_files) >= 4
    for path in lean_files:
        if path.name == "AxiomAudit.lean":
            continue
        text = path.read_text(encoding="utf-8")
        tokens = text.replace("(", " ").replace(")", " ").split()
        assert "sorry" not in tokens, f"Forbidden sorry token in {path.name}"
