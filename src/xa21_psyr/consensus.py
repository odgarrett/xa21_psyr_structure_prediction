"""Structural contact extraction, sTyr pocket geometry, Kabsch RMSD, per-engine empirical calibration,
and multi-model consensus / Tier 1-2-3 robustness classification.

References:
- Kourelis, Bentham, & Bozkurt (2026), New Phytologist, doi:10.1111/nph.71772
- Dunbrack (2025), bioRxiv, doi:10.1101/2025.02.10.637595 (ipSAE)
- Basu & Wallner (2016), PLOS ONE, doi:10.1371/journal.pone.0161879 (DockQ)
- Lensink et al. (2020), Proteins, doi:10.1002/prot.25870 (CAPRI criteria)
"""

from __future__ import annotations

from itertools import combinations
from pathlib import Path
from typing import Any

import gemmi
import numpy as np
import pandas as pd
from Bio.Align import PairwiseAligner

SULFATE_OXYGEN_NAMES = {"O1", "O2", "O3", "O1S", "O2S", "O3S", "OS1", "OS2", "OS3", "O1P", "O2P", "O3P", "OP1", "OP2", "OP3"}
AROMATIC_RING_ATOMS = {"CG", "CD1", "CD2", "CE1", "CE2", "CZ", "NE1", "CE3", "CZ2", "CZ3", "CH2", "ND1", "NE2"}
AROMATIC_RESNAMES = {"TYR", "PHE", "TRP", "HIS", "TYS", "PTR"}
BASIC_ATOMS = {"NH1", "NH2", "NE", "NZ", "ND1", "NE2"}

# Standard 3-letter to 1-letter map including modified residues
THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "TYS": "Y", "PTR": "Y", "HYP": "P", "HZP": "P", "SEP": "S",
    "TPO": "T", "MSE": "M", "CSO": "C",
}


def _polymer_residues(chain: gemmi.Chain) -> list[gemmi.Residue]:
    """Return ordered polymer residues (including modified residues like TYS/PTR/HYP)."""
    return [r for r in chain.get_polymer() if r.name.upper() in THREE_TO_ONE]


def identify_receptor_and_peptide_chains(
    st: gemmi.Structure,
    rec_chain: str | None = None,
    lig_chain: str | None = None,
) -> tuple[gemmi.Chain, gemmi.Chain]:
    """Select receptor (longest polymer) and peptide (shortest polymer) chains unless specified."""
    model = st[0]
    if rec_chain and lig_chain:
        return model[rec_chain], model[lig_chain]
    poly_chains = [ch for ch in model if len(_polymer_residues(ch)) > 0]
    if len(poly_chains) < 2:
        raise ValueError(f"Expected >= 2 polymer chains, found {len(poly_chains)}")
    poly_chains.sort(key=lambda ch: len(_polymer_residues(ch)), reverse=True)
    return poly_chains[0], poly_chains[-1]


def _heavy_atom_coords(res: gemmi.Residue) -> np.ndarray:
    coords = [[a.pos.x, a.pos.y, a.pos.z] for a in res if a.element.name != "H"]
    return np.asarray(coords, dtype=float) if coords else np.empty((0, 3), dtype=float)


def _ca_coord(res: gemmi.Residue) -> np.ndarray | None:
    ca = res.find_atom("CA", "*")
    if ca is None:
        return None
    return np.array([ca.pos.x, ca.pos.y, ca.pos.z], dtype=float)


def extract_interface_contacts(
    struct_path: Path,
    rec_chain: str | None = None,
    lig_chain: str | None = None,
    cutoff_angstrom: float = 4.5,
    rec_full_offset: int = 0,
) -> dict[str, Any]:
    """Compute receptor-peptide heavy-atom interface contacts and sTyr/pTyr pocket geometry.

    rec_full_offset: add to 1-based trimmed receptor residue index to recover full-length numbering
    (e.g., for OsPSYR1_ECD starting at aa 25, rec_full_offset = 24).
    """
    st = gemmi.read_structure(str(struct_path))
    rch, lch = identify_receptor_and_peptide_chains(st, rec_chain, lig_chain)
    r_res = _polymer_residues(rch)
    l_res = _polymer_residues(lch)

    r_coords = [_heavy_atom_coords(r) for r in r_res]
    l_coords = [_heavy_atom_coords(l) for l in l_res]

    contacts: list[dict[str, Any]] = []
    for ri, (rr, rc) in enumerate(zip(r_res, r_coords)):
        if len(rc) == 0:
            continue
        r_num_local = rr.seqid.num
        r_num_full = r_num_local + rec_full_offset
        for li, (lr, lc) in enumerate(zip(l_res, l_coords)):
            if len(lc) == 0:
                continue
            dists = np.linalg.norm(rc[:, None, :] - lc[None, :, :], axis=-1)
            min_d = float(dists.min())
            if min_d <= cutoff_angstrom:
                contacts.append(
                    {
                        "rec_resnum": int(r_num_full),
                        "rec_resnum_local": int(r_num_local),
                        "rec_resname": rr.name.upper(),
                        "lig_pos": int(li + 1),
                        "lig_resnum": int(lr.seqid.num),
                        "lig_resname": lr.name.upper(),
                        "min_dist": round(min_d, 3),
                    }
                )

    # Analyze sulfotyrosine (TYS) / phosphotyrosine (PTR) / Tyr2 pocket geometry
    stry_geometry: list[dict[str, Any]] = []
    for li, lr in enumerate(l_res):
        lname = lr.name.upper()
        if lname in {"TYS", "PTR"} or (li == 1 and lname == "TYR"):
            oxy_coords = np.asarray(
                [[a.pos.x, a.pos.y, a.pos.z] for a in lr if a.name.upper() in SULFATE_OXYGEN_NAMES],
                dtype=float,
            )
            ring_coords = np.asarray(
                [[a.pos.x, a.pos.y, a.pos.z] for a in lr if a.name.upper() in AROMATIC_RING_ATOMS],
                dtype=float,
            )
            ring_centroid = ring_coords.mean(axis=0) if len(ring_coords) >= 3 else None

            nearest_basic: list[dict[str, Any]] = []
            nearest_aromatic: list[dict[str, Any]] = []
            for rr in r_res:
                rname = rr.name.upper()
                r_full = int(rr.seqid.num + rec_full_offset)
                if len(oxy_coords) > 0 and rname in {"ARG", "LYS", "HIS"}:
                    bcoords = np.asarray(
                        [[a.pos.x, a.pos.y, a.pos.z] for a in rr if a.name.upper() in BASIC_ATOMS],
                        dtype=float,
                    )
                    if len(bcoords) > 0:
                        d_min = float(np.linalg.norm(oxy_coords[:, None, :] - bcoords[None, :, :], axis=-1).min())
                        if d_min <= 6.0:
                            nearest_basic.append({"res": f"{rname}{r_full}", "dist": round(d_min, 3)})
                if ring_centroid is not None and rname in AROMATIC_RESNAMES:
                    rc2 = np.asarray(
                        [[a.pos.x, a.pos.y, a.pos.z] for a in rr if a.name.upper() in AROMATIC_RING_ATOMS],
                        dtype=float,
                    )
                    if len(rc2) >= 3:
                        d_ring = float(np.linalg.norm(ring_centroid - rc2.mean(axis=0)))
                        if d_ring <= 6.5:
                            nearest_aromatic.append({"res": f"{rname}{r_full}", "centroid_dist": round(d_ring, 3)})

            nearest_basic.sort(key=lambda x: x["dist"])
            nearest_aromatic.sort(key=lambda x: x["centroid_dist"])
            stry_geometry.append(
                {
                    "lig_pos": int(li + 1),
                    "lig_resname": lname,
                    "has_sulfate_or_phosphate_oxygens": len(oxy_coords) > 0,
                    "nearest_basic_contacts": nearest_basic[:5],
                    "nearest_aromatic_stacking": nearest_aromatic[:5],
                }
            )

    return {
        "structure": str(struct_path),
        "receptor_chain": rch.name,
        "peptide_chain": lch.name,
        "n_contacts": len(contacts),
        "contacts": contacts,
        "stry_pocket_geometry": stry_geometry,
    }


def _kabsch_transform(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find rotation R and translation t minimizing ||(P @ R + t) - Q||_F."""
    cP = P.mean(axis=0)
    cQ = Q.mean(axis=0)
    P0 = P - cP
    Q0 = Q - cQ
    H = P0.T @ Q0
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1.0, 1.0, d])
    R = U @ D @ Vt
    t = cQ - cP @ R
    return R, t


def _align_residue_lists(
    res_a: list[gemmi.Residue], res_b: list[gemmi.Residue]
) -> list[tuple[gemmi.Residue, gemmi.Residue]]:
    """Pair homologous residues between two chains via sequence alignment."""
    seq_a = "".join(THREE_TO_ONE.get(r.name.upper(), "X") for r in res_a)
    seq_b = "".join(THREE_TO_ONE.get(r.name.upper(), "X") for r in res_b)
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -5.0
    aligner.extend_gap_score = -0.5
    aln = aligner.align(seq_a, seq_b)[0]
    pairs: list[tuple[gemmi.Residue, gemmi.Residue]] = []
    for (a0, a1), (b0, b1) in zip(*aln.aligned):
        for off in range(int(a1) - int(a0)):
            pairs.append((res_a[int(a0) + off], res_b[int(b0) + off]))
    return pairs


def compute_aligned_ligand_rmsd(
    ref_path: Path,
    mob_path: Path,
    ref_rec_chain: str | None = None,
    ref_lig_chain: str | None = None,
    mob_rec_chain: str | None = None,
    mob_lig_chain: str | None = None,
) -> dict[str, Any]:
    """Superimpose receptor ECD Cα atoms (Kabsch) and compute CAPRI-style ligand backbone Cα RMSD,
    sTyr anchor heavy-atom RMSD, and peptide N->C polarity cosine similarity."""
    st_ref = gemmi.read_structure(str(ref_path))
    st_mob = gemmi.read_structure(str(mob_path))
    r_ref, l_ref = identify_receptor_and_peptide_chains(st_ref, ref_rec_chain, ref_lig_chain)
    r_mob, l_mob = identify_receptor_and_peptide_chains(st_mob, mob_rec_chain, mob_lig_chain)

    rec_pairs = _align_residue_lists(_polymer_residues(r_ref), _polymer_residues(r_mob))
    Q_rec, P_mob = [], []
    for ra, rb in rec_pairs:
        ca_a, ca_b = _ca_coord(ra), _ca_coord(rb)
        if ca_a is not None and ca_b is not None:
            Q_rec.append(ca_a)
            P_mob.append(ca_b)
    if len(Q_rec) < 20:
        raise ValueError(f"Insufficient aligned receptor Cα atoms ({len(Q_rec)}) for superposition")
    Q_rec_arr = np.asarray(Q_rec, dtype=float)
    P_mob_arr = np.asarray(P_mob, dtype=float)
    R, t = _kabsch_transform(P_mob_arr, Q_rec_arr)
    rec_rmsd = float(np.sqrt(np.mean(np.sum(((P_mob_arr @ R + t) - Q_rec_arr) ** 2, axis=1))))

    # Compute ligand backbone Cα RMSD after receptor superposition
    lig_pairs = _align_residue_lists(_polymer_residues(l_ref), _polymer_residues(l_mob))
    Q_lig, P_lig = [], []
    for la, lb in lig_pairs:
        ca_a, ca_b = _ca_coord(la), _ca_coord(lb)
        if ca_a is not None and ca_b is not None:
            Q_lig.append(ca_a)
            P_lig.append(ca_b)
    Q_lig_arr = np.asarray(Q_lig, dtype=float)
    P_lig_arr = np.asarray(P_lig, dtype=float)
    P_lig_aligned = P_lig_arr @ R + t
    lig_ca_rmsd = float(np.sqrt(np.mean(np.sum((P_lig_aligned - Q_lig_arr) ** 2, axis=1))))

    # Peptide N->C polarity cosine similarity
    polarity_cos = float("nan")
    if len(Q_lig_arr) >= 2:
        v_ref = Q_lig_arr[-1] - Q_lig_arr[0]
        v_mob = P_lig_aligned[-1] - P_lig_aligned[0]
        denom = np.linalg.norm(v_ref) * np.linalg.norm(v_mob)
        if denom > 1e-6:
            polarity_cos = float(np.dot(v_ref, v_mob) / denom)

    # sTyr / Tyr anchor heavy-atom RMSD (over shared heavy atom names in first TYS/PTR/Y2 pair)
    tys_rmsd = float("nan")
    for la, lb in lig_pairs:
        if la.name.upper() in {"TYS", "PTR"} or lb.name.upper() in {"TYS", "PTR"}:
            atoms_a = {a.name.upper(): np.array([a.pos.x, a.pos.y, a.pos.z]) for a in la if a.element.name != "H"}
            atoms_b = {a.name.upper(): np.array([a.pos.x, a.pos.y, a.pos.z]) for a in lb if a.element.name != "H"}
            shared = sorted(set(atoms_a) & set(atoms_b))
            if len(shared) >= 6:
                qa = np.asarray([atoms_a[k] for k in shared], dtype=float)
                pb = np.asarray([atoms_b[k] for k in shared], dtype=float) @ R + t
                tys_rmsd = float(np.sqrt(np.mean(np.sum((pb - qa) ** 2, axis=1))))
            break

    return {
        "receptor_ca_rmsd": round(rec_rmsd, 3),
        "n_rec_aligned": len(Q_rec),
        "ligand_ca_rmsd": round(lig_ca_rmsd, 3),
        "n_lig_aligned": len(Q_lig),
        "stry_anchor_rmsd": round(tys_rmsd, 3) if np.isfinite(tys_rmsd) else float("nan"),
        "polarity_cosine": round(polarity_cos, 3) if np.isfinite(polarity_cos) else float("nan"),
        "same_polarity": bool(polarity_cos > 0.2) if np.isfinite(polarity_cos) else False,
    }


def calibrate_engines(
    scores_df: pd.DataFrame,
    pdb_rmsd_df: pd.DataFrame,
    meta_df: pd.DataFrame,
    capri_lrmsd_cutoff: float = 5.0,
) -> pd.DataFrame:
    """Empirically calibrate per-engine ipSAE operating points (Dunbrack 2025; CAPRI L-RMSD <= 5.0 A).

    Explicitly separates control evidence tiers rather than pooling unvalidated decoys or
    known weak binders into `tau_neg`:
      - `tau_pos`: min ipSAE across CAPRI-passing literature PDB positives (4Z63, 6S6Q, 5HYX).
      - `tau_neg_lit`: max ipSAE across literature-proven non-binders (XA21 + OsPSY1a_sY;
        Luu et al. 2019 PNAS Fig. 2).
      - `tau_neg`: max ipSAE across literature-proven non-binders + inferred orthogonal-family
        negatives (PSK_sY on OsPSYR1/XA21; Subfamily X island-domain ligand). Excludes
        `core_unsulfated` (unsulfated RaxX binds XA21_ECD at Kd ~200 nM) and untested D-sY
        motif-stress decoys (`RaxX_scrambled_sY`, `RGF1_sY`).
      - `tau_decoy_motif_stress`: max ipSAE across untested D-sY motif-stress decoys, tracked
        separately as a cross-engine specificity diagnostic.
      - `mean_delta_sulfation`: mean paired `ipSAE(sY) - ipSAE(unsulf)` across cognate pairs.
    """
    keep_cols = [c for c in ("jobname", "group", "expected_role", "control_evidence", "receptor", "ligand", "sulfated", "pdb_ref") if c in meta_df.columns]
    merged = scores_df.merge(meta_df[keep_cols], on="jobname", how="left")
    if not pdb_rmsd_df.empty:
        merged = merged.merge(pdb_rmsd_df[["engine", "jobname", "ligand_ca_rmsd"]], on=["engine", "jobname"], how="left")
    else:
        merged["ligand_ca_rmsd"] = float("nan")

    # Best (top-ranked) score per (engine, jobname)
    best = merged.sort_values("ipSAE", ascending=False).groupby(["engine", "jobname"], as_index=False).first()

    has_ev = "control_evidence" in best.columns and best["control_evidence"].notna().any()

    rows: list[dict[str, Any]] = []
    for eng, grp in best.groupby("engine"):
        pos_all = grp[grp["group"] == "pdb_calibration"]
        pos_valid = pos_all[(pos_all["ligand_ca_rmsd"].isna()) | (pos_all["ligand_ca_rmsd"] <= capri_lrmsd_cutoff)]

        if has_ev:
            neg_lit = grp[grp["control_evidence"] == "literature_negative_nonbinder"]
            neg_base = grp[
                grp["control_evidence"].isin(
                    ["literature_negative_nonbinder", "inferred_negative_orthogonal_family"]
                )
            ]
            decoys = grp[grp["control_evidence"] == "inferred_decoy_motif_stress"]
        else:
            neg_lit = grp[grp["jobname"] == "core_XA21_OsPSY1a_sY"]
            neg_base = grp[
                (grp["jobname"] == "core_XA21_OsPSY1a_sY")
                | (grp["jobname"].str.contains("_PSK_", na=False) & (grp["group"] == "negative_control"))
            ]
            decoys = grp[
                (grp["group"] == "negative_control") & (~grp["jobname"].str.contains("_PSK_", na=False))
            ]

        # Paired sulfation shift: ipSAE(sY) - ipSAE(unsulf) for cognate receptor x ligand pairs
        deltas: list[float] = []
        if "receptor" in grp.columns and "ligand" in grp.columns and "sulfated" in grp.columns:
            core_sub = grp[grp["group"].isin(["core_sulfated", "core_unsulfated"])]
            for (rec, lig), pair in core_sub.groupby(["receptor", "ligand"]):
                if rec == "XA21_ECD" and lig == "OsPSY1a_c":
                    continue  # proven non-binder pair
                sy = pair[pair["sulfated"] == True]["ipSAE"]  # noqa: E712
                un = pair[pair["sulfated"] == False]["ipSAE"]  # noqa: E712
                if not sy.empty and not un.empty:
                    deltas.append(float(sy.iloc[0]) - float(un.iloc[0]))

        tau_pos = float(pos_valid["ipSAE"].min()) if not pos_valid.empty else float("nan")
        tau_neg_lit = float(neg_lit["ipSAE"].max()) if not neg_lit.empty else float("nan")
        tau_neg = float(neg_base["ipSAE"].max()) if not neg_base.empty else float("nan")
        tau_decoy = float(decoys["ipSAE"].max()) if not decoys.empty else float("nan")
        mean_delta_sy = float(np.mean(deltas)) if deltas else float("nan")
        mean_pdb_rmsd = float(pos_all["ligand_ca_rmsd"].mean()) if pos_all["ligand_ca_rmsd"].notna().any() else float("nan")

        calibrated = bool(
            np.isfinite(tau_pos)
            and (not np.isfinite(tau_neg) or tau_pos > tau_neg)
            and len(pos_valid) >= 2
        )
        rows.append(
            {
                "engine": eng,
                "n_pdb_pos_total": int(len(pos_all)),
                "n_pdb_pos_capri_pass": int(len(pos_valid)),
                "mean_pdb_lrmsd": round(mean_pdb_rmsd, 3) if np.isfinite(mean_pdb_rmsd) else float("nan"),
                "tau_pos": round(tau_pos, 4) if np.isfinite(tau_pos) else float("nan"),
                "tau_neg_lit": round(tau_neg_lit, 4) if np.isfinite(tau_neg_lit) else float("nan"),
                "tau_neg": round(tau_neg, 4) if np.isfinite(tau_neg) else float("nan"),
                "tau_decoy_motif_stress": round(tau_decoy, 4) if np.isfinite(tau_decoy) else float("nan"),
                "mean_delta_sulfation": round(mean_delta_sy, 4) if np.isfinite(mean_delta_sy) else float("nan"),
                "separation_margin": round(tau_pos - tau_neg, 4) if (np.isfinite(tau_pos) and np.isfinite(tau_neg)) else float("nan"),
                "engine_calibrated": calibrated,
            }
        )
    return pd.DataFrame(rows)


def classify_consensus_tier(
    n_engines: int,
    n_pass_pos: int,
    n_pass_neg: int,
    mean_lig_rmsd: float,
    mean_tys_rmsd: float,
    all_same_polarity: bool,
) -> str:
    """Assign empirically calibrated Tier 1 / Tier 2 / Tier 3 robustness call."""
    majority = (n_engines // 2) + 1
    strong_majority = max(majority, n_engines - 1) if n_engines >= 4 else n_engines

    if (
        n_engines >= 2
        and n_pass_pos >= strong_majority
        and np.isfinite(mean_lig_rmsd)
        and mean_lig_rmsd <= 2.5
        and all_same_polarity
    ):
        return "Tier 1 (Robust Consensus Hypothesis)"
    if (
        n_engines >= 2
        and (
            (n_pass_neg >= majority and (not np.isfinite(mean_lig_rmsd) or mean_lig_rmsd <= 5.0))
            or (np.isfinite(mean_tys_rmsd) and mean_tys_rmsd <= 2.5 and n_pass_neg >= majority)
        )
    ):
        return "Tier 2 (Partial / Anchor-Only Hypothesis)"
    return "Tier 3 (Not Robust / Inconclusive)"


def compute_contact_consensus(
    contact_results: list[dict[str, Any]],
) -> tuple[pd.DataFrame, float]:
    """Compute per-contact occupancy f_ij across models and mean pairwise Jaccard overlap."""
    if not contact_results:
        return pd.DataFrame(columns=["rec_resnum", "rec_resname", "lig_pos", "lig_resname", "occupancy", "n_models"]), float("nan")

    n_models = len(contact_results)
    pair_sets: list[set[tuple[int, int]]] = []
    counts: dict[tuple[int, str, int, str], list[float]] = {}

    for cr in contact_results:
        pset: set[tuple[int, int]] = set()
        for c in cr["contacts"]:
            key = (c["rec_resnum"], c["rec_resname"], c["lig_pos"], c["lig_resname"])
            counts.setdefault(key, []).append(c["min_dist"])
            pset.add((c["rec_resnum"], c["lig_pos"]))
        pair_sets.append(pset)

    jaccards: list[float] = []
    for a, b in combinations(pair_sets, 2):
        union = a | b
        jaccards.append(len(a & b) / len(union) if union else 0.0)
    mean_jaccard = float(np.mean(jaccards)) if jaccards else float("nan")

    rows = []
    for (rnum, rname, lpos, lname), dists in counts.items():
        occ = len(dists) / n_models
        rows.append(
            {
                "rec_resnum": rnum,
                "rec_resname": rname,
                "lig_pos": lpos,
                "lig_resname": lname,
                "n_models": len(dists),
                "total_models": n_models,
                "occupancy": round(occ, 4),
                "mean_min_dist": round(float(np.mean(dists)), 3),
                "is_consensus_contact": occ >= 0.75,
            }
        )
    df = pd.DataFrame(rows).sort_values(["occupancy", "lig_pos", "rec_resnum"], ascending=[False, True, True])
    return df, (round(mean_jaccard, 4) if np.isfinite(mean_jaccard) else float("nan"))
