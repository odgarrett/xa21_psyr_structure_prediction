"""Engine-agnostic loader for Kourelis et al. Colab folding outputs (CIF/PDB + ipSAE_batch CSVs)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import gemmi
import pandas as pd

KNOWN_ENGINE_HINTS = {
    "boltz2": "boltz2",
    "boltz": "boltz2",
    "openfold3": "openfold3",
    "openfold": "openfold3",
    "protenix": "protenix",
    "intellifold": "intellifold",
    "opendde": "opendde",
    "esmfold2": "esmfold2",
    "chai1": "chai1",
    "chai": "chai1",
}


def infer_engine_name(folder: Path) -> str:
    """Infer standardized engine label from a Drive output directory name."""
    low = folder.name.lower()
    for hint, canonical in KNOWN_ENGINE_HINTS.items():
        if hint in low:
            return canonical
    return folder.name


def verify_tys_in_structure(cif_path: Path, expected_positions: list[int] | None = None) -> dict[str, Any]:
    """Check whether sulfotyrosine (TYS) atoms are actually present in a predicted mmCIF/PDB file.
    Catches silent fallback to unmodified TYR in all-atom engines."""
    st = gemmi.read_structure(str(cif_path))
    tys_hits: list[dict[str, Any]] = []
    for ch in st[0]:
        for res in ch:
            if res.name.upper() == "TYS":
                atom_names = [a.name for a in res]
                has_sulfur = any(a.element.name == "S" for a in res)
                tys_hits.append(
                    {
                        "chain": ch.name,
                        "resnum": res.seqid.num,
                        "has_sulfur": has_sulfur,
                        "n_atoms": len(atom_names),
                    }
                )
    positions_found = [h["resnum"] for h in tys_hits]
    all_expected_found = True
    if expected_positions:
        all_expected_found = all(p in positions_found for p in expected_positions)
    return {
        "has_tys": len(tys_hits) > 0,
        "all_sulfur_present": all(h["has_sulfur"] for h in tys_hits) if tys_hits else False,
        "all_expected_positions_found": all_expected_found,
        "tys_residues": tys_hits,
    }


def _find_col(df: pd.DataFrame, candidates: list[str]) -> str | None:
    lower_map = {c.lower().strip(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    for col in df.columns:
        cl = col.lower()
        for cand in candidates:
            if cand.lower() in cl:
                return col
    return None


def load_ipsae_tables(engine_dir: Path, engine_name: str | None = None) -> pd.DataFrame:
    """Recursively locate and standardize ipSAE_batch summary CSVs inside an engine output directory."""
    engine = engine_name or infer_engine_name(engine_dir)
    csv_files = [
        p
        for p in sorted(engine_dir.rglob("*.csv"))
        if any(tok in p.name.lower() for tok in ("ipsae", "summary", "scores", "metrics"))
        and "per_contact" not in p.name.lower()
        and "per_residue" not in p.name.lower()
    ]
    frames: list[pd.DataFrame] = []
    for cp in csv_files:
        try:
            df = pd.read_csv(cp)
        except Exception:
            continue
        if df.empty:
            continue
        ipsae_col = _find_col(df, ["ipSAE", "ipsae", "ipsae_max", "ipsae_d0res"])
        if ipsae_col is None:
            continue
        job_col = _find_col(df, ["jobname", "job", "complex", "target", "name", "model_name", "file"])
        iptm_col = _find_col(df, ["ipTM", "iptm", "iptm_af", "iptm_d0chn"])
        pdockq2_col = _find_col(df, ["pDockQ2", "pdockq2"])
        lis_col = _find_col(df, ["LIS", "lis"])
        model_col = _find_col(df, ["model", "sample", "seed", "rank", "structure"])

        out = pd.DataFrame()
        out["engine"] = engine
        out["jobname"] = df[job_col].astype(str) if job_col else cp.parent.name
        out["model_id"] = df[model_col].astype(str) if model_col else [f"m{i}" for i in range(len(df))]
        out["ipSAE"] = pd.to_numeric(df[ipsae_col], errors="coerce")
        out["ipTM"] = pd.to_numeric(df[iptm_col], errors="coerce") if iptm_col else float("nan")
        out["pDockQ2"] = pd.to_numeric(df[pdockq2_col], errors="coerce") if pdockq2_col else float("nan")
        out["LIS"] = pd.to_numeric(df[lis_col], errors="coerce") if lis_col else float("nan")
        out["source_csv"] = str(cp)
        frames.append(out)

    if not frames:
        return pd.DataFrame(columns=["engine", "jobname", "model_id", "ipSAE", "ipTM", "pDockQ2", "LIS", "source_csv"])
    combined = pd.concat(frames, ignore_index=True).dropna(subset=["ipSAE"])
    # Normalize jobnames by stripping common model/seed suffixes if job_col held filenames
    combined["jobname"] = combined["jobname"].apply(
        lambda s: re.sub(r"(_model_\d+|_seed_?\d+|_sample_?\d+|\.cif|\.pdb)+$", "", s.strip())
    )
    return combined


def discover_structure_files(engine_dir: Path, known_jobnames: list[str]) -> dict[str, list[Path]]:
    """Map known jobnames to all predicted .cif/.pdb files found inside engine_dir."""
    all_structs = sorted(
        list(engine_dir.rglob("*.cif")) + list(engine_dir.rglob("*.pdb"))
    )
    # Match longest jobnames first to avoid prefix collisions
    ordered_jobs = sorted(known_jobnames, key=len, reverse=True)
    mapping: dict[str, list[Path]] = {j: [] for j in known_jobnames}
    for sp in all_structs:
        rel = str(sp.relative_to(engine_dir))
        for j in ordered_jobs:
            if j in rel:
                mapping[j].append(sp)
                break
    return mapping
