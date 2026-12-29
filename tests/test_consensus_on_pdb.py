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
            if m["group"] == "pdb_calibration":
                score = min(0.95, 0.78 + shift)
                pdb_rmsd_rows.append({"engine": eng, "jobname": j, "ligand_ca_rmsd": 1.4})
            elif m["group"] in ("negative_control", "core_unsulfated"):
                score = max(0.05, 0.25 + shift)
            elif "OsPSYR1" in j:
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
