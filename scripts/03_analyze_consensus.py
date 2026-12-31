#!/usr/bin/env python3
"""Step 3 (Post-Colab): Ingest multi-engine Colab Drive result directories, perform per-engine
empirical PDB calibration, compute cross-engine RMSD and contact-occupancy consensus, classify
Tier 1/2/3 robustness, and export summary tables, figures, and ChimeraX overlay scripts.

Usage:
    python scripts/03_analyze_consensus.py --results-dir results/raw_predictions
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from xa21_psyr.consensus import (
    calibrate_engines,
    classify_consensus_tier,
    compute_aligned_ligand_rmsd,
    compute_contact_consensus,
    extract_interface_contacts,
)
from xa21_psyr.parse_predictions import (
    discover_structure_files,
    infer_engine_name,
    load_ipsae_tables,
    verify_tys_in_structure,
)
from xa21_psyr.plotting import (
    plot_calibration_strip,
    plot_consensus_heatmap,
    plot_contact_barcode,
    write_chimerax_overlay,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze multi-engine Colab structure predictions for Module 1.")
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results" / "raw_predictions",
        help="Directory containing one subfolder per engine (e.g., Boltz2_Results, OpenDDE_Results, ...).",
    )
    parser.add_argument(
        "--metadata-csv",
        type=Path,
        default=REPO_ROOT / "data" / "manifests" / "module1_job_metadata.csv",
    )
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "results")
    args = parser.parse_args()

    meta_df = pd.read_csv(args.metadata_csv)
    receptors = yaml.safe_load((REPO_ROOT / "data" / "sequences" / "curated_receptors.yaml").read_text(encoding="utf-8"))
    pdb_controls = yaml.safe_load((REPO_ROOT / "data" / "sequences" / "curated_pdb_controls.yaml").read_text(encoding="utf-8"))

    engine_dirs = [p for p in sorted(args.results_dir.iterdir()) if p.is_dir()] if args.results_dir.exists() else []
    if not engine_dirs:
        raise SystemExit(
            f"No engine subdirectories found under {args.results_dir}. "
            "Sync your Colab Drive folders (e.g. Boltz2_Results, OpenDDE_Results) here first."
        )

    score_frames: list[pd.DataFrame] = []
    struct_map: dict[str, dict[str, list[Path]]] = {}
    known_jobs = meta_df["jobname"].tolist()

    for edir in engine_dirs:
        eng = infer_engine_name(edir)
        sdf = load_ipsae_tables(edir, engine_name=eng)
        if not sdf.empty:
            score_frames.append(sdf)
        struct_map[eng] = discover_structure_files(edir, known_jobs)
        print(f"Loaded engine '{eng}' from {edir.name}: {len(sdf)} scored rows")

    if not score_frames:
        raise SystemExit("No ipSAE_batch summary CSVs found in any engine directory.")
    scores_df = pd.concat(score_frames, ignore_index=True)

    # 1. Benchmark PDB crystal L-RMSD for every engine's top model on calibration jobs
    pdb_rmsd_rows: list[dict[str, Any]] = []
    for _, mrow in meta_df[meta_df["group"] == "pdb_calibration"].iterrows():
        job = mrow["jobname"]
        pid = str(mrow["pdb_ref"])
        ref_cif = REPO_ROOT / pdb_controls[pid]["cif_path"]
        for eng, jmap in struct_map.items():
            cifs = jmap.get(job, [])
            if not cifs:
                continue
            try:
                res = compute_aligned_ligand_rmsd(
                    ref_path=ref_cif,
                    mob_path=cifs[0],
                    ref_rec_chain=pdb_controls[pid]["receptor_chain"],
                    ref_lig_chain=pdb_controls[pid]["peptide_chain"],
                )
                pdb_rmsd_rows.append({"engine": eng, "jobname": job, "pdb_id": pid, **res})
            except Exception as ex:
                print(f"  [warn] PDB RMSD failed for {eng}/{job}: {ex}")
    pdb_rmsd_df = pd.DataFrame(pdb_rmsd_rows)

    # 2. Per-engine empirical calibration
    calib_df = calibrate_engines(scores_df, pdb_rmsd_df, meta_df)
    tables_dir = args.out_dir / "tables"
    figs_dir = args.out_dir / "figures"
    cxc_dir = args.out_dir / "chimerax"
    tables_dir.mkdir(parents=True, exist_ok=True)
    calib_df.to_csv(tables_dir / "engine_calibration.csv", index=False)
    if not pdb_rmsd_df.empty:
        pdb_rmsd_df.to_csv(tables_dir / "pdb_benchmark_rmsds.csv", index=False)

    # 3. Cross-engine consensus per job
    best_scores = (
        scores_df.sort_values("ipSAE", ascending=False)
        .groupby(["engine", "jobname"], as_index=False)
        .first()
        .merge(meta_df, on="jobname", how="left")
    )
    calib_lookup = calib_df.set_index("engine").to_dict(orient="index")

    consensus_rows: list[dict[str, Any]] = []
    for _, mrow in meta_df.iterrows():
        job = mrow["jobname"]
        sub = best_scores[best_scores["jobname"] == job]
        if sub.empty:
            continue

        n_eng = len(sub)
        n_pass_pos = 0
        n_pass_neg = 0
        for _, srow in sub.iterrows():
            cal = calib_lookup.get(srow["engine"], {})
            tp = cal.get("tau_pos", float("nan"))
            tn = cal.get("tau_neg", float("nan"))
            if np.isfinite(tp) and srow["ipSAE"] >= tp - 1e-4:
                n_pass_pos += 1
            if np.isfinite(tn) and srow["ipSAE"] > tn + 1e-4:
                n_pass_neg += 1

        # Top structure per engine for inter-engine RMSD, TYS check, and contact occupancy
        top_cifs: dict[str, Path] = {}
        tys_ok_count = 0
        for eng in sorted(sub["engine"].unique()):
            cifs = struct_map.get(eng, {}).get(job, [])
            if cifs:
                top_cifs[eng] = cifs[0]
                if mrow["sulfated"]:
                    tchk = verify_tys_in_structure(cifs[0])
                    if tchk["has_tys"] and tchk["all_sulfur_present"]:
                        tys_ok_count += 1

        pair_lrmsds, pair_trmsds, polarities = [], [], []
        for (_, p1), (_, p2) in combinations(sorted(top_cifs.items()), 2):
            try:
                r = compute_aligned_ligand_rmsd(p1, p2)
                pair_lrmsds.append(r["ligand_ca_rmsd"])
                if np.isfinite(r["stry_anchor_rmsd"]):
                    pair_trmsds.append(r["stry_anchor_rmsd"])
                polarities.append(r["same_polarity"])
            except Exception:
                pass

        mean_lrmsd = float(np.mean(pair_lrmsds)) if pair_lrmsds else float("nan")
        mean_trmsd = float(np.mean(pair_trmsds)) if pair_trmsds else float("nan")
        all_same_pol = all(polarities) if polarities else False

        rec_key = mrow["receptor"]
        rec_offset = (receptors[rec_key]["ecd_range"][0] - 1) if rec_key in receptors else 0
        contact_results = []
        for eng, cpath in top_cifs.items():
            try:
                contact_results.append(extract_interface_contacts(cpath, rec_full_offset=rec_offset))
            except Exception:
                pass
        cdf, mean_jacc = compute_contact_consensus(contact_results)
        if not cdf.empty and mrow["group"] in ("core_sulfated", "ospsy_expansion"):
            cdf.to_csv(tables_dir / f"contacts_{job}.csv", index=False)
            plot_contact_barcode(cdf, f"Contact Occupancy: {job}", figs_dir / f"barcode_{job}.png")

        tier = classify_consensus_tier(
            n_engines=n_eng,
            n_pass_pos=n_pass_pos,
            n_pass_neg=n_pass_neg,
            mean_lig_rmsd=mean_lrmsd,
            mean_tys_rmsd=mean_trmsd,
            all_same_polarity=all_same_pol,
        )
        tier_short = tier.split(" (")[0]
        mean_ipsae = float(sub["ipSAE"].mean())
        sd_ipsae = float(sub["ipSAE"].std(ddof=0)) if n_eng > 1 else 0.0
        annot = f"{mean_ipsae:.2f}±{sd_ipsae:.2f}\n{n_pass_pos}/{n_eng} {tier_short}"

        consensus_rows.append(
            {
                **mrow.to_dict(),
                "n_engines": n_eng,
                "mean_ipSAE": round(mean_ipsae, 4),
                "sd_ipSAE": round(sd_ipsae, 4),
                "min_ipSAE": round(float(sub["ipSAE"].min()), 4),
                "max_ipSAE": round(float(sub["ipSAE"].max()), 4),
                "n_pass_tau_pos": n_pass_pos,
                "n_pass_tau_neg": n_pass_neg,
                "mean_inter_engine_lig_rmsd": round(mean_lrmsd, 3) if np.isfinite(mean_lrmsd) else float("nan"),
                "mean_inter_engine_tys_rmsd": round(mean_trmsd, 3) if np.isfinite(mean_trmsd) else float("nan"),
                "all_same_polarity": all_same_pol,
                "mean_contact_jaccard": mean_jacc,
                "n_consensus_contacts": int(cdf["is_consensus_contact"].sum()) if not cdf.empty else 0,
                "tys_verified_engines": tys_ok_count,
                "robustness_tier": tier,
                "cell_annotation": annot,
            }
        )

        # Write ChimeraX overlay script for core sulfated complexes
        if top_cifs and mrow["group"] == "core_sulfated":
            hl = [179 - rec_offset, 201 - rec_offset, 228 - rec_offset] if "OsPSYR" in rec_key else None
            write_chimerax_overlay(job, top_cifs, cxc_dir / f"{job}_overlay.cxc", highlight_receptor_res=hl)

    cons_df = pd.DataFrame(consensus_rows)
    cons_df.to_csv(tables_dir / "module1_consensus_summary.csv", index=False)

    plot_calibration_strip(best_scores, calib_df, figs_dir / "module1_engine_calibration.png")
    plot_consensus_heatmap(cons_df, figs_dir / "module1_consensus_heatmap.png")
    print(f"Analysis complete! Wrote tables to {tables_dir} and figures to {figs_dir}.")


if __name__ == "__main__":
    main()
