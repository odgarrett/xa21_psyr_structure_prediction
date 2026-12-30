#!/usr/bin/env python3
"""Step 2: Generate and pre-flight validate all Module 1 Colab unified CSV manifests
plus the deduplicated unique-chain MSA.ipynb CSV and job metadata registry.

Usage:
    python scripts/02_generate_manifests.py
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import yaml

from xa21_psyr.manifest_builder import (
    UNIFIED_PAIR_COLUMNS,
    UNIFIED_SINGLE_COLUMNS,
    build_unique_msa_rows,
    write_unified_csv,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SEQ_DIR = REPO_ROOT / "data" / "sequences"
MANIFEST_DIR = REPO_ROOT / "data" / "manifests"


def _make_pair_job(
    jobname: str,
    rec_name: str,
    rec_seq: str,
    lig_name: str,
    lig_seq: str,
    lig_mods: str,
    group: str,
    expected_role: str,
    control_evidence: str,
    pdb_ref: str = "",
) -> tuple[dict[str, Any], dict[str, Any]]:
    row = {
        "jobname": jobname,
        "seq1_name": rec_name,
        "seq1_type": "protein",
        "seq1": rec_seq,
        "seq1_copies": 1,
        "seq1_mods": "",
        "seq2_name": lig_name,
        "seq2_type": "protein",
        "seq2": lig_seq,
        "seq2_copies": 1,
        "seq2_mods": lig_mods,
    }
    meta = {
        "jobname": jobname,
        "group": group,
        "expected_role": expected_role,
        "control_evidence": control_evidence,
        "receptor": rec_name,
        "ligand": lig_name,
        "ligand_mods": lig_mods,
        "sulfated": "TYS" in lig_mods,
        "pdb_ref": pdb_ref,
    }
    return row, meta


def main() -> None:
    receptors = yaml.safe_load((SEQ_DIR / "curated_receptors.yaml").read_text(encoding="utf-8"))
    ligands = yaml.safe_load((SEQ_DIR / "curated_ligands.yaml").read_text(encoding="utf-8"))
    pdb_controls = yaml.safe_load((SEQ_DIR / "curated_pdb_controls.yaml").read_text(encoding="utf-8"))

    core_and_control_rows: list[dict[str, Any]] = []
    expansion_rows: list[dict[str, Any]] = []
    meta_rows: list[dict[str, Any]] = []

    # 1. Experimental PDB binary calibration controls (3 jobs; literature-backed crystal structures)
    pdb_job_specs = [
        ("4Z63", "calib_4Z63_AtPSKR1_PSK_sY", "AtPSKR1_4Z63_ECD", "PSK_4Z63"),
        ("6S6Q", "calib_6S6Q_AtGSO1_CIF2_sY", "AtGSO1_6S6Q_ECD", "CIF2_6S6Q"),
        ("5HYX", "calib_5HYX_AtRGI3_RGF1_sY", "AtRGI3_5HYX_ECD", "RGF1_5HYX"),
    ]
    for pid, jobname, rname, lname in pdb_job_specs:
        pc = pdb_controls[pid]
        row, meta = _make_pair_job(
            jobname=jobname,
            rec_name=rname,
            rec_seq=pc["receptor_sequence"],
            lig_name=lname,
            lig_seq=pc["peptide_sequence"],
            lig_mods=pc["fold_peptide_mods"],
            group="pdb_calibration",
            expected_role="positive_control",
            control_evidence="literature_positive_pdb",
            pdb_ref=pid,
        )
        core_and_control_rows.append(row)
        meta_rows.append(meta)

    # 2. Core sulfated vs. unsulfated receptor x ligand matrix (12 jobs)
    core_receptors = ["OsPSYR1_ECD", "OsPSYR2_ECD", "XA21_ECD"]
    core_ligands = [
        ("RaxX", "RaxX", True),
        ("RaxX", "RaxX", False),
        ("OsPSY1a_c", "OsPSY1a", True),
        ("OsPSY1a_c", "OsPSY1a", False),
    ]
    for rkey in core_receptors:
        rshort = rkey.replace("_ECD", "")
        rseq = receptors[rkey]["ecd_sequence"]
        for lkey, llabel, sulfated in core_ligands:
            lseq = ligands[lkey]["sequence"]
            lmods = ligands[lkey]["mods_sulfated"] if sulfated else ""
            suffix = "sY" if sulfated else "unsulf"
            jobname = f"core_{rshort}_{llabel}_{suffix}"
            if not sulfated:
                grp = "core_unsulfated"
                if rshort == "XA21" and llabel == "RaxX":
                    # Luu et al. 2019 PNAS Fig. 2: nonsulfated RaxX binds XA21_ECD at Kd ~200 nM (12.5x weaker than sY)
                    role = "weak_binder_unsulfated"
                    evidence = "literature_weak_binder_unsulfated"
                else:
                    role = "reduced_affinity_unsulfated"
                    evidence = "inferred_reduced_affinity_unsulfated"
            elif rshort == "XA21" and llabel == "OsPSY1a":
                # Luu et al. 2019 PNAS Fig. 2 & Pruitt et al. 2017 New Phytol: sulfated PSY1 fails to bind XA21_ECD
                role = "expected_nonbinder_selectivity"
                grp = "core_sulfated"
                evidence = "literature_negative_nonbinder"
            elif rshort == "XA21" and llabel == "RaxX":
                # Luu et al. 2019 PNAS Fig. 2: RaxX-sY binds XA21_ECD directly (Kd ~16 nM)
                role = "expected_binder"
                grp = "core_sulfated"
                evidence = "literature_positive_binding"
            else:
                # Rice OsPSYR1/2 binding inferred from Arabidopsis AtPSYR1/2/3 orthologs (Ogawa-Ohnishi et al. 2022 Science)
                role = "expected_binder"
                grp = "core_sulfated"
                evidence = "inferred_ortholog_binder"
            row, meta = _make_pair_job(
                jobname=jobname,
                rec_name=rkey,
                rec_seq=rseq,
                lig_name=lkey,
                lig_seq=lseq,
                lig_mods=lmods,
                group=grp,
                expected_role=role,
                control_evidence=evidence,
            )
            core_and_control_rows.append(row)
            meta_rows.append(meta)

    # 3. Non-cognate & decoy controls (6 jobs; explicitly distinguish orthogonal-family vs. untested D-sY decoys)
    neg_receptors = ["OsPSYR1_ECD", "XA21_ECD"]
    neg_ligands = [
        ("RaxX_scrambled", "RaxXscram", "inferred_decoy_motif_stress"),
        ("PSK_4Z63", "PSK", "inferred_negative_orthogonal_family"),
        ("RGF1_5HYX", "RGF1", "inferred_decoy_motif_stress"),
    ]
    for rkey in neg_receptors:
        rshort = rkey.replace("_ECD", "")
        rseq = receptors[rkey]["ecd_sequence"]
        for lkey, llabel, evidence in neg_ligands:
            lseq = ligands[lkey]["sequence"]
            lmods = ligands[lkey]["mods_sulfated"]
            jobname = f"neg_{rshort}_{llabel}_sY"
            row, meta = _make_pair_job(
                jobname=jobname,
                rec_name=rkey,
                rec_seq=rseq,
                lig_name=lkey,
                lig_seq=lseq,
                lig_mods=lmods,
                group="negative_control",
                expected_role="negative_control",
                control_evidence=evidence,
            )
            core_and_control_rows.append(row)
            meta_rows.append(meta)

    # 4. Full Rice OsPSY family expansion (20 jobs)
    other_ospsys = [
        "OsPSY1b",
        "OsPSY1d",
        "OsPSY2",
        "OsPSY3",
        "OsPSY4",
        "OsPSY5",
        "OsPSY6",
        "OsPSY7",
        "OsPSY8",
    ]
    for rkey in ["OsPSYR1_ECD", "OsPSYR2_ECD"]:
        rshort = rkey.replace("_ECD", "")
        rseq = receptors[rkey]["ecd_sequence"]
        for lkey in other_ospsys:
            row, meta = _make_pair_job(
                jobname=f"exp_{rshort}_{lkey}_sY",
                rec_name=rkey,
                rec_seq=rseq,
                lig_name=lkey,
                lig_seq=ligands[lkey]["sequence"],
                lig_mods=ligands[lkey]["mods_sulfated"],
                group="ospsy_expansion",
                expected_role="test_pair",
                control_evidence="untested_hypothesis",
            )
            expansion_rows.append(row)
            meta_rows.append(meta)

    # XA21 tested against OsPSY2 (D12-containing endogenous rice PSY) and OsPSY8 (root-abundant)
    for lkey in ["OsPSY2", "OsPSY8"]:
        row, meta = _make_pair_job(
            jobname=f"exp_XA21_{lkey}_sY",
            rec_name="XA21_ECD",
            rec_seq=receptors["XA21_ECD"]["ecd_sequence"],
            lig_name=lkey,
            lig_seq=ligands[lkey]["sequence"],
            lig_mods=ligands[lkey]["mods_sulfated"],
            group="ospsy_expansion",
            expected_role="expected_nonbinder_selectivity",
            control_evidence="inferred_nonbinder_selectivity",
        )
        expansion_rows.append(row)
        meta_rows.append(meta)

    all_module1_rows = core_and_control_rows + expansion_rows

    # 5. 2-job pre-flight smoke test (4Z63 positive control + OsPSYR1_ECD + RaxX_sY)
    smoke_names = {"calib_4Z63_AtPSKR1_PSK_sY", "core_OsPSYR1_RaxX_sY"}
    smoke_rows = [r for r in all_module1_rows if r["jobname"] in smoke_names]
    assert len(smoke_rows) == 2

    # 6. Deduplicated unique protein chains for one-time MSA.ipynb precomputation
    msa_rows = build_unique_msa_rows(all_module1_rows)

    write_unified_csv(msa_rows, MANIFEST_DIR / "module0_msa_unique_chains.csv", UNIFIED_SINGLE_COLUMNS)
    write_unified_csv(smoke_rows, MANIFEST_DIR / "smoke_test_2jobs.csv", UNIFIED_PAIR_COLUMNS)
    write_unified_csv(
        core_and_control_rows,
        MANIFEST_DIR / "module1_core_and_controls.csv",
        UNIFIED_PAIR_COLUMNS,
    )
    write_unified_csv(
        expansion_rows,
        MANIFEST_DIR / "module1_ospsy_expansion.csv",
        UNIFIED_PAIR_COLUMNS,
    )
    write_unified_csv(all_module1_rows, MANIFEST_DIR / "module1_all.csv", UNIFIED_PAIR_COLUMNS)

    # Write job metadata table
    meta_path = MANIFEST_DIR / "module1_job_metadata.csv"
    meta_cols = [
        "jobname",
        "group",
        "expected_role",
        "control_evidence",
        "receptor",
        "ligand",
        "ligand_mods",
        "sulfated",
        "pdb_ref",
    ]
    with open(meta_path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=meta_cols)
        w.writeheader()
        w.writerows(meta_rows)

    print("Generated and validated Module 1 Colab CSV manifests:")
    print(f"  - module0_msa_unique_chains.csv : {len(msa_rows)} unique chains (for CPU MSA.ipynb)")
    print(f"  - smoke_test_2jobs.csv          : {len(smoke_rows)} jobs (2-job pre-flight test)")
    print(f"  - module1_core_and_controls.csv : {len(core_and_control_rows)} jobs (3 PDB + 12 core + 6 neg)")
    print(f"  - module1_ospsy_expansion.csv   : {len(expansion_rows)} jobs (OsPSY family expansion)")
    print(f"  - module1_all.csv               : {len(all_module1_rows)} jobs (complete Module 1)")
    print(f"  - module1_job_metadata.csv      : {len(meta_rows)} job metadata records")


if __name__ == "__main__":
    main()
