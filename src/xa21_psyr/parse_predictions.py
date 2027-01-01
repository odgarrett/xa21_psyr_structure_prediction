"""Engine-agnostic loader for Kourelis et al. Colab folding outputs (CIF/PDB + ipSAE_batch CSVs)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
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


def _compute_ipsae_from_pae_arrays(
    pae: np.ndarray,
    idx0: np.ndarray,
    idx1: np.ndarray,
    pae_cutoff: float = 10.0,
) -> dict[str, float]:
    """Compute Dunbrack (2025) residue-level ipSAE (d0res and d0chn) from a residue×residue PAE matrix."""
    def _dir_ipsae_d0res(src: np.ndarray, dst: np.ndarray) -> float:
        sub = pae[np.ix_(src, dst)]
        best = 0.0
        for row in sub:
            valid = row[row < pae_cutoff]
            n = len(valid)
            if n == 0:
                continue
            d0 = 1.0 if n < 27 else max(1.0, 1.24 * ((n - 15) ** (1.0 / 3.0)) - 1.8)
            val = float(np.mean(1.0 / (1.0 + (valid / d0) ** 2)))
            if val > best:
                best = val
        return best

    l_pair = len(idx0) + len(idx1)
    d0_chn = 1.0 if l_pair < 27 else max(1.0, 1.24 * ((l_pair - 15) ** (1.0 / 3.0)) - 1.8)

    def _dir_ipsae_d0chn(src: np.ndarray, dst: np.ndarray) -> float:
        sub = pae[np.ix_(src, dst)]
        best = 0.0
        for row in sub:
            valid = row[row < pae_cutoff]
            if len(valid) == 0:
                continue
            val = float(np.mean(1.0 / (1.0 + (valid / d0_chn) ** 2)))
            if val > best:
                best = val
        return best

    a2b = _dir_ipsae_d0res(idx0, idx1)
    b2a = _dir_ipsae_d0res(idx1, idx0)
    a2b_chn = _dir_ipsae_d0chn(idx0, idx1)
    b2a_chn = _dir_ipsae_d0chn(idx1, idx0)

    return {
        "ipSAE": round(max(a2b, b2a), 5),
        "ipSAE_a2b": round(a2b, 5),
        "ipSAE_b2a": round(b2a, 5),
        "ipSAE_d0chn": round(max(a2b_chn, b2a_chn), 5),
        "min_pae_a2b": round(float(pae[np.ix_(idx0, idx1)].min()), 4),
        "min_pae_b2a": round(float(pae[np.ix_(idx1, idx0)].min()), 4),
    }


def compute_ipsae_from_full_data(
    cif_path: Path,
    full_data_path: Path,
    pae_cutoff: float = 10.0,
) -> dict[str, float]:
    """Compute Dunbrack (2025) residue-level ipSAE (both d0res and d0chn) directly from
    OpenDDE/Protenix full_data_sample_*.json + mmCIF.

    Maps each polymer residue—including atom-tokenized modified residues like TYS/PTR/HYP—to its
    single CA token via `atom_to_token_idx`, avoiding the token/residue mismatch that causes
    `ipsae-batch --backend protenix` to skip modified-peptide models.
    """
    st = gemmi.read_structure(str(cif_path))
    fd = json.loads(full_data_path.read_text(encoding="utf-8"))
    pae_key = "token_pair_pae" if "token_pair_pae" in fd else "pae"
    pae = np.asarray(fd[pae_key], dtype=float)
    atom_to_tok = np.asarray(fd["atom_to_token_idx"], dtype=int)

    chain_toks: dict[str, np.ndarray] = {}
    atom_idx = 0
    for ch in st[0]:
        toks: list[int] = []
        for res in ch:
            ca_tok = None
            first_tok = None
            for atom in res:
                if atom.element.name == "H":
                    continue
                if atom_idx < len(atom_to_tok):
                    t = int(atom_to_tok[atom_idx])
                    if first_tok is None:
                        first_tok = t
                    if atom.name == "CA":
                        ca_tok = t
                atom_idx += 1
            if ca_tok is not None:
                toks.append(ca_tok)
            elif first_tok is not None:
                toks.append(first_tok)
        if toks:
            chain_toks[ch.name] = np.asarray(toks, dtype=int)

    if len(chain_toks) < 2:
        raise ValueError(f"Expected >=2 chains in {cif_path}, found {len(chain_toks)}")

    ordered = sorted(chain_toks.items(), key=lambda kv: len(kv[1]), reverse=True)
    idx0, idx1 = ordered[0][1], ordered[-1][1]
    return _compute_ipsae_from_pae_arrays(pae, idx0, idx1, pae_cutoff=pae_cutoff)


def compute_ipsae_from_boltz2_npz(
    cif_path: Path,
    pae_npz_path: Path,
    pae_cutoff: float = 10.0,
) -> dict[str, float]:
    """Compute Dunbrack (2025) residue-level ipSAE (d0res and d0chn) directly from
    Boltz-2 `pae_<job>_model_*.npz` + `<job>_model_*.cif`."""
    st = gemmi.read_structure(str(cif_path))
    npz = np.load(pae_npz_path)
    pae = np.asarray(npz["pae"], dtype=float)

    chain_ranges: list[tuple[str, np.ndarray]] = []
    offset = 0
    for ch in st[0]:
        n_res = len([r for r in ch.get_polymer()])
        if n_res == 0:
            n_res = len(ch)
        if n_res > 0:
            chain_ranges.append((ch.name, np.arange(offset, offset + n_res, dtype=int)))
            offset += n_res
    if len(chain_ranges) < 2 or offset != pae.shape[0]:
        raise ValueError(f"Boltz-2 PAE shape {pae.shape} != residue count {offset} in {cif_path}")
    ordered = sorted(chain_ranges, key=lambda kv: len(kv[1]), reverse=True)
    idx0, idx1 = ordered[0][1], ordered[-1][1]
    return _compute_ipsae_from_pae_arrays(pae, idx0, idx1, pae_cutoff=pae_cutoff)


_STANDARD_POLYMER_RES = {
    "ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
    "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL",
    "UNK", "DA", "DC", "DG", "DT", "A", "C", "G", "U",
}


def compute_ipsae_from_openfold3_json(
    cif_path: Path,
    conf_json_path: Path,
    pae_cutoff: float = 10.0,
) -> dict[str, float]:
    """Compute Dunbrack (2025) residue-level ipSAE (d0res and d0chn) directly from
    OpenFold3 0.5.1 `<job>_seed_*_sample_*_confidences.json` + `_model.cif`.

    OpenFold3 tokenizes standard residues as 1 token and non-canonical residues
    (e.g., TYS = 16 heavy atoms, HYP = 8 heavy atoms) as 1 token per heavy atom.
    We map each residue to its single CA token (or first heavy-atom token if no CA).
    """
    data = json.loads(conf_json_path.read_text(encoding="utf-8"))
    pae = np.asarray(data["pae"], dtype=float)
    st = gemmi.read_structure(str(cif_path))

    chain_toks: dict[str, np.ndarray] = {}
    tok_cursor = 0
    for ch in st[0]:
        toks: list[int] = []
        for res in ch:
            heavy = [a for a in res if a.element.name != "H"]
            if not heavy:
                continue
            if res.name.strip().upper() in _STANDARD_POLYMER_RES:
                toks.append(tok_cursor)
                tok_cursor += 1
            else:
                ca_off = next((i for i, a in enumerate(heavy) if a.name == "CA"), 0)
                toks.append(tok_cursor + ca_off)
                tok_cursor += len(heavy)
        if toks:
            chain_toks[ch.name] = np.asarray(toks, dtype=int)

    if len(chain_toks) < 2 or tok_cursor != pae.shape[0]:
        raise ValueError(f"OpenFold3 PAE shape {pae.shape} != token count {tok_cursor} in {cif_path}")
    ordered = sorted(chain_toks.items(), key=lambda kv: len(kv[1]), reverse=True)
    idx0, idx1 = ordered[0][1], ordered[-1][1]
    return _compute_ipsae_from_pae_arrays(pae, idx0, idx1, pae_cutoff=pae_cutoff)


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


def _load_protenix_like_full_data(engine_dir: Path, engine: str, existing_jobs: set[str]) -> pd.DataFrame:
    """Fallback loader computing exact CA-token ipSAE directly from OpenDDE/Protenix
    `*_full_data_sample_*.json` + `.cif` + `*_summary_confidence_sample_*.json` files."""
    rows: list[dict[str, Any]] = []
    for fd_path in sorted(engine_dir.rglob("*_full_data_sample_*.json")):
        m = re.match(r"^(.*)_full_data_sample_(\d+)\.json$", fd_path.name)
        if not m:
            continue
        jobname, sample_idx = m.group(1), m.group(2)
        if jobname in existing_jobs:
            continue
        cif_path = fd_path.with_name(f"{jobname}_sample_{sample_idx}.cif")
        if not cif_path.exists():
            continue
        try:
            ip = compute_ipsae_from_full_data(cif_path, fd_path)
        except Exception:
            continue
        sc_path = fd_path.with_name(f"{jobname}_summary_confidence_sample_{sample_idx}.json")
        iptm = float("nan")
        if sc_path.exists():
            try:
                sc = json.loads(sc_path.read_text(encoding="utf-8"))
                iptm = float(sc.get("iptm", float("nan")))
            except Exception:
                pass
        rows.append(
            {
                "engine": engine,
                "jobname": jobname,
                "model_id": f"sample_{sample_idx}",
                "ipSAE": ip["ipSAE"],
                "ipSAE_d0chn": ip["ipSAE_d0chn"],
                "min_pae_a2b": ip["min_pae_a2b"],
                "ipTM": iptm,
                "pDockQ2": float("nan"),
                "LIS": float("nan"),
                "source_csv": str(fd_path),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _load_boltz2_npz_scores(engine_dir: Path, engine: str, existing_jobs: set[str]) -> pd.DataFrame:
    """Direct loader computing exact Dunbrack ipSAE from Boltz-2 `pae_<job>_model_*.npz` +
    `confidence_<job>_model_*.json` + `<job>_model_*.cif` (avoids ipsae-batch collapsing multi-job
    Boltz-2 directories into a single `boltz_results_inputs_precomp` entry)."""
    rows: list[dict[str, Any]] = []
    for npz_path in sorted(engine_dir.rglob("pae_*_model_*.npz")):
        m = re.match(r"^pae_(.*)_model_(\d+)\.npz$", npz_path.name)
        if not m:
            continue
        jobname, model_idx = m.group(1), m.group(2)
        if jobname in existing_jobs:
            continue
        cif_path = npz_path.with_name(f"{jobname}_model_{model_idx}.cif")
        if not cif_path.exists():
            continue
        try:
            ip = compute_ipsae_from_boltz2_npz(cif_path, npz_path)
        except Exception:
            continue
        conf_path = npz_path.with_name(f"confidence_{jobname}_model_{model_idx}.json")
        iptm = float("nan")
        ptm = float("nan")
        conf_score = float("nan")
        if conf_path.exists():
            try:
                conf = json.loads(conf_path.read_text(encoding="utf-8"))
                iptm = float(conf.get("iptm", float("nan")))
                ptm = float(conf.get("ptm", float("nan")))
                conf_score = float(conf.get("confidence_score", float("nan")))
            except Exception:
                pass
        rows.append(
            {
                "engine": engine,
                "jobname": jobname,
                "model_id": f"model_{model_idx}",
                "ipSAE": ip["ipSAE"],
                "ipSAE_a2b": ip["ipSAE_a2b"],
                "ipSAE_b2a": ip["ipSAE_b2a"],
                "ipSAE_d0chn": ip["ipSAE_d0chn"],
                "min_pae_a2b": ip["min_pae_a2b"],
                "min_pae_b2a": ip["min_pae_b2a"],
                "ipTM": iptm,
                "pTM": ptm,
                "confidence_score": conf_score,
                "pDockQ2": float("nan"),
                "LIS": float("nan"),
                "source_csv": str(npz_path),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def load_ipsae_tables(engine_dir: Path, engine_name: str | None = None) -> pd.DataFrame:
    """Recursively locate and standardize ipSAE_batch summary CSVs inside an engine output directory,
    with automatic direct Dunbrack ipSAE computation from Boltz-2 `.npz` and OpenDDE/Protenix
    `full_data` JSONs whenever per-job CSV entries are missing."""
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
        if "type" in df.columns and (df["type"].astype(str).str.lower() == "max").any():
            df = df[df["type"].astype(str).str.lower() == "max"].copy()
        job_col = _find_col(df, ["jobname", "job", "complex", "target", "name", "model_name", "file"])
        iptm_col = _find_col(df, ["ipTM", "iptm", "iptm_af", "iptm_d0chn"])
        pdockq2_col = _find_col(df, ["pDockQ2", "pdockq2"])
        lis_col = _find_col(df, ["LIS", "lis"])
        model_col = _find_col(df, ["model", "sample", "seed", "rank", "structure"])

        out = pd.DataFrame(index=df.index)
        out["engine"] = engine
        out["jobname"] = df[job_col].astype(str) if job_col else cp.parent.name
        out["model_id"] = df[model_col].astype(str) if model_col else [f"m{i}" for i in range(len(df))]
        out["ipSAE"] = pd.to_numeric(df[ipsae_col], errors="coerce")
        out["ipTM"] = pd.to_numeric(df[iptm_col], errors="coerce") if iptm_col else float("nan")
        out["pDockQ2"] = pd.to_numeric(df[pdockq2_col], errors="coerce") if pdockq2_col else float("nan")
        out["LIS"] = pd.to_numeric(df[lis_col], errors="coerce") if lis_col else float("nan")
        out["source_csv"] = str(cp)
        # Drop collapsed Boltz-2 batch directory placeholders so per-job .npz loader scores every job cleanly
        out = out[~out["jobname"].str.startswith("boltz_results_inputs_")]
        if not out.empty:
            frames.append(out)

    existing_jobs: set[str] = set()
    if frames:
        csv_combined = pd.concat(frames, ignore_index=True).dropna(subset=["ipSAE"])
        csv_combined["jobname"] = csv_combined["jobname"].apply(
            lambda s: re.sub(r"(_model_\d+|_seed_?\d+|_sample_?\d+|\.cif|\.pdb)+$", "", s.strip())
        )
        existing_jobs = set(csv_combined["jobname"].unique())
        frames = [csv_combined]

    b2_df = _load_boltz2_npz_scores(engine_dir, engine, existing_jobs)
    if not b2_df.empty:
        frames.append(b2_df)
        existing_jobs.update(b2_df["jobname"].unique())

    fallback_df = _load_protenix_like_full_data(engine_dir, engine, existing_jobs)
    if not fallback_df.empty:
        frames.append(fallback_df)
        existing_jobs.update(fallback_df["jobname"].unique())

    of3_df = _load_openfold3_confidences(engine_dir, engine, existing_jobs)
    if not of3_df.empty:
        frames.append(of3_df)
        existing_jobs.update(of3_df["jobname"].unique())

    esm2_df = _load_esmfold2_confidences(engine_dir, engine, existing_jobs)
    if not esm2_df.empty:
        frames.append(esm2_df)

    if not frames:
        return pd.DataFrame(columns=["engine", "jobname", "model_id", "ipSAE", "ipTM", "pDockQ2", "LIS", "source_csv"])
    return pd.concat(frames, ignore_index=True).dropna(subset=["ipSAE"])


def _load_openfold3_confidences(engine_dir: Path, engine: str, existing_jobs: set[str]) -> pd.DataFrame:
    """Direct loader computing exact Dunbrack ipSAE from OpenFold3 0.5.1
    `<job>_seed_<S>_sample_<K>_confidences.json` + `_model.cif` + `_confidences_aggregated.json`."""
    rows: list[dict[str, Any]] = []
    for conf_path in sorted(engine_dir.rglob("*_confidences.json")):
        if conf_path.name.endswith("_confidences_aggregated.json") or conf_path.name.endswith("_summary_confidences.json"):
            continue
        m = re.match(r"^(.*)_seed_(\d+)_sample_(\d+)_confidences\.json$", conf_path.name)
        if not m:
            continue
        jobname, seed_id, sample_idx = m.group(1), m.group(2), m.group(3)
        if jobname in existing_jobs:
            continue
        cif_path = conf_path.with_name(f"{jobname}_seed_{seed_id}_sample_{sample_idx}_model.cif")
        if not cif_path.exists():
            continue
        try:
            ip = compute_ipsae_from_openfold3_json(cif_path, conf_path)
        except Exception:
            continue
        agg_path = conf_path.with_name(f"{jobname}_seed_{seed_id}_sample_{sample_idx}_confidences_aggregated.json")
        iptm = float("nan")
        ptm = float("nan")
        if agg_path.exists():
            try:
                agg = json.loads(agg_path.read_text(encoding="utf-8"))
                iptm = float(agg.get("iptm", float("nan")))
                ptm = float(agg.get("ptm", float("nan")))
            except Exception:
                pass
        rows.append(
            {
                "engine": engine,
                "jobname": jobname,
                "model_id": f"seed_{seed_id}_sample_{sample_idx}",
                "ipSAE": ip["ipSAE"],
                "ipSAE_a2b": ip["ipSAE_a2b"],
                "ipSAE_b2a": ip["ipSAE_b2a"],
                "ipSAE_d0chn": ip["ipSAE_d0chn"],
                "min_pae_a2b": ip["min_pae_a2b"],
                "min_pae_b2a": ip["min_pae_b2a"],
                "ipTM": iptm,
                "pTM": ptm,
                "pDockQ2": float("nan"),
                "LIS": float("nan"),
                "source_csv": str(conf_path),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def _load_esmfold2_confidences(engine_dir: Path, engine: str, existing_jobs: set[str]) -> pd.DataFrame:
    """Direct loader computing exact Dunbrack ipSAE from ESMFold2
    `<job>_seed-<S>_sample-<K>_confidences.json` + `_model.cif` + `_summary_confidences.json`."""
    rows: list[dict[str, Any]] = []
    for conf_path in sorted(engine_dir.rglob("*_confidences.json")):
        if conf_path.name.endswith("_summary_confidences.json") or conf_path.name.endswith("_confidences_aggregated.json"):
            continue
        m = re.match(r"^(.*)_seed-(\d+)_sample-(\d+)_confidences\.json$", conf_path.name)
        if not m:
            continue
        jobname, seed_id, sample_idx = m.group(1), m.group(2), m.group(3)
        if jobname in existing_jobs:
            continue
        cif_path = conf_path.with_name(f"{jobname}_seed-{seed_id}_sample-{sample_idx}_model.cif")
        if not cif_path.exists():
            continue
        try:
            ip = compute_ipsae_from_openfold3_json(cif_path, conf_path)
        except Exception:
            continue
        sum_path = conf_path.with_name(f"{jobname}_seed-{seed_id}_sample-{sample_idx}_summary_confidences.json")
        iptm = float("nan")
        ptm = float("nan")
        if sum_path.exists():
            try:
                summary = json.loads(sum_path.read_text(encoding="utf-8"))
                iptm = float(summary.get("iptm", float("nan")))
                ptm = float(summary.get("ptm", float("nan")))
            except Exception:
                pass
        rows.append(
            {
                "engine": engine,
                "jobname": jobname,
                "model_id": f"seed-{seed_id}_sample-{sample_idx}",
                "ipSAE": ip["ipSAE"],
                "ipSAE_a2b": ip["ipSAE_a2b"],
                "ipSAE_b2a": ip["ipSAE_b2a"],
                "ipSAE_d0chn": ip["ipSAE_d0chn"],
                "min_pae_a2b": ip["min_pae_a2b"],
                "min_pae_b2a": ip["min_pae_b2a"],
                "ipTM": iptm,
                "pTM": ptm,
                "pDockQ2": float("nan"),
                "LIS": float("nan"),
                "source_csv": str(conf_path),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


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
