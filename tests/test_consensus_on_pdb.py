"""Ground-truth verification of consensus, contact extraction, sTyr geometry, calibration,
and plotting directly against downloaded experimental RCSB PDB structures (4Z63, 6S6Q, 5HYX)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from xa21_psyr.consensus import (
    calibrate_engines,
    classify_consensus_tier,
    compute_aligned_ligand_rmsd,
    compute_contact_consensus,
    extract_interface_contacts,
)
from xa21_psyr.parse_predictions import verify_tys_in_structure
from xa21_psyr.plotting import (
    plot_calibration_strip,
    plot_consensus_heatmap,
    plot_contact_barcode,
    write_chimerax_overlay,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PDB_DIR = REPO_ROOT / "data" / "pdb_refs"
SEQ_DIR = REPO_ROOT / "data" / "sequences"
MANIFEST_DIR = REPO_ROOT / "data" / "manifests"


def test_pdb_4z63_and_6s6q_contain_authentic_tys_with_sulfur() -> None:
    chk_4z63 = verify_tys_in_structure(PDB_DIR / "4Z63.cif")
    assert chk_4z63["has_tys"] is True
    assert chk_4z63["all_sulfur_present"] is True
    assert len(chk_4z63["tys_residues"]) == 2  # PSK has 2 sulfotyrosines

    chk_6s6q = verify_tys_in_structure(PDB_DIR / "6S6Q.cif")
    assert chk_6s6q["has_tys"] is True
    assert chk_6s6q["all_sulfur_present"] is True


def test_pdb_5hyx_recovers_canonical_rgfr1_rxgg_and_f173_pocket() -> None:
    """Verify our contact & pocket geometry extractor recovers the exact AtRGI3 sTyr pocket
    residues (Arg-195 and Phe-173) cited in Song et al. (2016) and MIRA draft Figure 2E."""
    pdb_controls = yaml.safe_load((SEQ_DIR / "curated_pdb_controls.yaml").read_text(encoding="utf-8"))
    pc = pdb_controls["5HYX"]
    res = extract_interface_contacts(
        PDB_DIR / "5HYX.cif",
        rec_chain=pc["receptor_chain"],
        lig_chain=pc["peptide_chain"],
        cutoff_angstrom=4.5,
    )
    assert res["n_contacts"] >= 15
    assert len(res["stry_pocket_geometry"]) >= 1
    geom = res["stry_pocket_geometry"][0]
    assert geom["has_sulfate_or_phosphate_oxygens"] is True

    basic_res = {x["res"] for x in geom["nearest_basic_contacts"]}
    arom_res = {x["res"] for x in geom["nearest_aromatic_stacking"]}
    # Song et al. 2016 / MIRA Fig 2E: Arg195 (RxGG) coordinates oxygens; Phe173 stacks against Tyr ring
    assert "ARG195" in basic_res, f"Expected ARG195 in basic contacts, got {basic_res}"
    assert "PHE173" in arom_res, f"Expected PHE173 in aromatic stacking, got {arom_res}"


def test_self_rmsd_and_contact_consensus_on_crystal_structures() -> None:
    pdb_controls = yaml.safe_load((SEQ_DIR / "curated_pdb_controls.yaml").read_text(encoding="utf-8"))
    for pid in ("4Z63", "6S6Q", "5HYX"):
        pc = pdb_controls[pid]
        cif = PDB_DIR / f"{pid}.cif"
        rmsd = compute_aligned_ligand_rmsd(
            ref_path=cif,
            mob_path=cif,
            ref_rec_chain=pc["receptor_chain"],
            ref_lig_chain=pc["peptide_chain"],
            mob_rec_chain=pc["receptor_chain"],
            mob_lig_chain=pc["peptide_chain"],
        )
        assert rmsd["receptor_ca_rmsd"] == 0.0
        assert rmsd["ligand_ca_rmsd"] == 0.0
        assert rmsd["same_polarity"] is True

        c1 = extract_interface_contacts(cif, pc["receptor_chain"], pc["peptide_chain"])
        c2 = extract_interface_contacts(cif, pc["receptor_chain"], pc["peptide_chain"])
        cdf, jacc = compute_contact_consensus([c1, c2])
        assert jacc == 1.0
        assert (cdf["occupancy"] == 1.0).all()


def test_calibration_tier_classification_and_plotting_smoke(tmp_path: Path) -> None:
    meta_df = pd.read_csv(MANIFEST_DIR / "module1_job_metadata.csv")
    # Synthetic multi-engine scores exercising empirical calibration & Tier 1/2/3 calls
    rows = []
    pdb_rmsd_rows = []
    for eng, shift in [("boltz2", 0.05), ("openfold3", 0.0), ("protenix", 0.02), ("intellifold", -0.02), ("opendde", 0.04)]:
        for _, m in meta_df.iterrows():
            j = m["jobname"]
            ev = str(m.get("control_evidence", ""))
            if m["group"] == "pdb_calibration":
                score = min(0.95, 0.78 + shift)
                pdb_rmsd_rows.append({"engine": eng, "jobname": j, "ligand_ca_rmsd": 1.4})
            elif ev in ("literature_negative_nonbinder", "inferred_negative_orthogonal_family"):
                score = max(0.05, 0.25 + shift)
            elif ev == "inferred_decoy_motif_stress":
                # Simulate Boltz-2-like high decoy score; must NOT falsely disqualify engine
                score = min(0.95, 0.72 + shift)
            elif m["group"] == "core_unsulfated":
                # Simulate known weak binder (e.g., XA21+RaxX unsulfated Kd ~200 nM)
                score = min(0.95, 0.65 + shift)
            elif "OsPSYR" in j or j == "core_XA21_RaxX_sY":
                score = min(0.95, 0.84 + shift)
            else:
                score = 0.35
            rows.append({"engine": eng, "jobname": j, "model_id": "m0", "ipSAE": score})

    scores_df = pd.DataFrame(rows)
    pdb_rmsd_df = pd.DataFrame(pdb_rmsd_rows)
    calib_df = calibrate_engines(scores_df, pdb_rmsd_df, meta_df)
    assert len(calib_df) == 5
    assert calib_df["engine_calibrated"].all()
    assert (calib_df["separation_margin"] > 0.4).all()
    assert (calib_df["tau_neg_lit"] <= calib_df["tau_neg"]).all()
    assert (calib_df["tau_decoy_motif_stress"] > 0.65).all()
    assert (calib_df["mean_delta_sulfation"] > 0.0).all()

    assert classify_consensus_tier(5, 5, 5, 1.2, 0.9, True).startswith("Tier 1")
    assert classify_consensus_tier(5, 1, 4, 3.8, 1.5, True).startswith("Tier 2")
    assert classify_consensus_tier(5, 0, 1, 7.2, 6.5, False).startswith("Tier 3")

    # Smoke-test all plotting and ChimeraX generators
    best = scores_df.merge(meta_df, on="jobname", how="left")
    plot_calibration_strip(best, calib_df, tmp_path / "calib.png")
    assert (tmp_path / "calib.png").stat().st_size > 1000

    cons_mock = meta_df[meta_df["group"].isin(["core_sulfated", "core_unsulfated"])].copy()
    cons_mock["mean_ipSAE"] = cons_mock["sulfated"].apply(lambda s: 0.82 if s else 0.25)
    cons_mock["cell_annotation"] = cons_mock["sulfated"].apply(lambda s: "0.82±0.03\n5/5 Tier 1" if s else "0.25±0.04\n0/5 Tier 3")
    plot_consensus_heatmap(cons_mock, tmp_path / "heatmap.png")
    assert (tmp_path / "heatmap.png").stat().st_size > 1000

    c5 = extract_interface_contacts(PDB_DIR / "5HYX.cif", "B", "A")
    cdf, _ = compute_contact_consensus([c5, c5])
    plot_contact_barcode(cdf, "5HYX Crystal Contact Verification", tmp_path / "barcode.png")
    assert (tmp_path / "barcode.png").stat().st_size > 1000

    write_chimerax_overlay(
        "smoke_overlay",
        {"boltz2": PDB_DIR / "5HYX.cif", "opendde": PDB_DIR / "5HYX.cif"},
        tmp_path / "overlay.cxc",
        highlight_receptor_res=[173, 195],
    )
    cxc_txt = (tmp_path / "overlay.cxc").read_text(encoding="utf-8")
    assert "matchmaker #2/A to #1/A" in cxc_txt
    assert "show #1/A:173,195 atoms" in cxc_txt


def test_pdb_4z63_tys_sulfate_oxygens_detected() -> None:
    """Verify PDB CCD TYS sulfate oxygens (O1/O2/O3) are detected on experimental 4Z63."""
    res = extract_interface_contacts(PDB_DIR / "4Z63.cif", rec_chain="A", lig_chain="P")
    assert len(res["stry_pocket_geometry"]) == 2
    assert all(g["has_sulfate_or_phosphate_oxygens"] for g in res["stry_pocket_geometry"])


def test_full_data_ca_token_ipsae_fallback(tmp_path: Path) -> None:
    """Verify load_ipsae_tables computes exact CA-token ipSAE directly from full_data_sample JSON
    when TYS atom-tokenization causes ipsae-batch to emit 0 rows."""
    import json
    import shutil
    import gemmi
    import numpy as np
    from xa21_psyr.parse_predictions import load_ipsae_tables

    eng_dir = tmp_path / "OpenDDE_Results" / "calib_4Z63_AtPSKR1_PSK_sY" / "seed_101" / "predictions"
    eng_dir.mkdir(parents=True)
    cif_dst = eng_dir / "calib_4Z63_AtPSKR1_PSK_sY_sample_0.cif"
    shutil.copy2(PDB_DIR / "4Z63.cif", cif_dst)

    # Build a synthetic atom_to_token_idx expanding TYS residues into per-atom tokens
    st = gemmi.read_structure(str(cif_dst))
    atom_to_tok = []
    tok = 0
    for ch in st[0]:
        for res in ch:
            heavy = [a for a in res if a.element.name != "H"]
            if not heavy:
                continue
            if res.name.upper() == "TYS":
                for _ in heavy:
                    atom_to_tok.append(tok)
                    tok += 1
            else:
                for _ in heavy:
                    atom_to_tok.append(tok)
                tok += 1
    n_tok = tok
    pae = np.full((n_tok, n_tok), 2.0, dtype=float)
    (eng_dir / "calib_4Z63_AtPSKR1_PSK_sY_full_data_sample_0.json").write_text(
        json.dumps({"token_pair_pae": pae.tolist(), "atom_to_token_idx": atom_to_tok}),
        encoding="utf-8",
    )
    (eng_dir / "calib_4Z63_AtPSKR1_PSK_sY_summary_confidence_sample_0.json").write_text(
        json.dumps({"iptm": 0.95}),
        encoding="utf-8",
    )

    df = load_ipsae_tables(tmp_path / "OpenDDE_Results", engine_name="opendde")
    assert len(df) == 1
    assert df.loc[0, "jobname"] == "calib_4Z63_AtPSKR1_PSK_sY"
    assert df.loc[0, "ipTM"] == 0.95
    assert df.loc[0, "ipSAE"] > 0.85
    assert df.loc[0, "ipSAE_d0chn"] > 0.90


def test_boltz2_npz_ipsae_loader(tmp_path: Path) -> None:
    """Verify load_ipsae_tables computes exact ipSAE directly from Boltz-2 pae_*.npz + confidence_*.json."""
    import json
    import shutil
    import gemmi
    import numpy as np
    from xa21_psyr.parse_predictions import load_ipsae_tables

    eng_dir = tmp_path / "Boltz2_Results" / "calib_4Z63_AtPSKR1_PSK_sY"
    eng_dir.mkdir(parents=True)
    cif_dst = eng_dir / "calib_4Z63_AtPSKR1_PSK_sY_model_0.cif"
    shutil.copy2(PDB_DIR / "4Z63.cif", cif_dst)
    st = gemmi.read_structure(str(cif_dst))
    n_res = sum(len(list(ch.get_polymer())) for ch in st[0])
    np.savez(eng_dir / "pae_calib_4Z63_AtPSKR1_PSK_sY_model_0.npz", pae=np.full((n_res, n_res), 1.5, dtype=float))
    (eng_dir / "confidence_calib_4Z63_AtPSKR1_PSK_sY_model_0.json").write_text(
        json.dumps({"iptm": 0.97, "ptm": 0.91, "confidence_score": 0.94}),
        encoding="utf-8",
    )

    df = load_ipsae_tables(tmp_path / "Boltz2_Results", engine_name="boltz2")
    assert len(df) == 1
    assert df.loc[0, "engine"] == "boltz2"
    assert df.loc[0, "jobname"] == "calib_4Z63_AtPSKR1_PSK_sY"
    assert df.loc[0, "ipTM"] == 0.97
    assert df.loc[0, "ipSAE"] > 0.90


