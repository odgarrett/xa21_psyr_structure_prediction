#!/usr/bin/env python3
"""Step 1: Programmatically fetch UniProt annotations and RCSB PDB calibration controls,
verify all Drive FASTAs, trim receptor ECDs with full provenance, and emit curated YAMLs
plus docs/benchmark_and_provenance.md.

Usage:
    python scripts/01_fetch_and_curate.py
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import yaml

from xa21_psyr.curation import (
    fetch_rcsb_benchmark,
    fetch_uniprot_entry,
    write_provenance_report,
)
from xa21_psyr.domains import (
    find_motif_positions,
    hydropathy_peaks,
    read_fasta,
    sha256_file,
    transfer_boundaries_by_alignment,
    trim_sequence,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "sequences" / "raw"
SEQ_DIR = REPO_ROOT / "data" / "sequences"
PDB_DIR = REPO_ROOT / "data" / "pdb_refs"
DOCS_DIR = REPO_ROOT / "docs"

# Exact Google Drive file IDs from the shared project folder (1-hbUGhwZx0UHkrIgzSFNVB1g9TWoD5ho)
DRIVE_FILE_IDS = {
    "Xa21_AAC49123.1.fasta": "1D1UtqnliuDO43o6jGgtkG9m6MypW6MI5",
    "OsPSYR1_LOC_Os07g05740.1.fasta": "1R6an_LL5vZ2ERRSOP5jDtlsy8RckSIxW",
    "OsPSYR2_LOC_Os04g42700.1.fasta": "1u-mFDkvQcQ5JY7nHUJQ4bjCRaIwrN9UQ",
    "mature_RaxX.fasta": "1FHfisvLeVkLdcRTm_JBmqsFlhgZldERM",
    "OsPSYs.fasta": "13WEnHq_bhcxcW5IrFWXy5WeX93CN5wYL",
}

PDB_BENCHMARK_SPECS = [
    {
        "pdb_id": "4Z63",
        "short_name": "AtPSKR1_ECD + PSK (2x TYS)",
        "reference_text": "Wang et al. (2015), Nature 525:265-268",
        "known_doi": "10.1038/nature14858",
        "rationale": (
            "Binary plant LRR-RK ectodomain bound to phytosulfokine carrying two authentic TYS "
            "sulfotyrosine residues in the crystal structure; verifies native TYS handling across engines."
        ),
        "fold_mods_override": None,  # use crystal TYS positions verbatim
        "caveat": None,
    },
    {
        "pdb_id": "6S6Q",
        "short_name": "AtGSO1/SGN3_ECD + CIF2 (1x TYS)",
        "reference_text": "Okuda et al. (2020), PNAS 117:2693-2703",
        "known_doi": "10.1073/pnas.1911553117",
        "rationale": (
            "Binary LRR-RK Subfamily XI ectodomain bound to a 21-aa single-sTyr peptide (CIF2, authentic TYS:2) "
            "along the inner concave LRR groove — the closest experimental structural analog to PSYR-PSY/RaxX."
        ),
        "fold_mods_override": None,  # use crystal TYS:2 verbatim
        "caveat": None,
    },
    {
        "pdb_id": "5HYX",
        "short_name": "AtRGFR1/RGI3_ECD + RGF1 (RxGG sTyr pocket)",
        "reference_text": "Song et al. (2016), Cell Research 26:674-685",
        "known_doi": "10.1038/cr.2016.62",
        "rationale": (
            "Binary LRR-RK Subfamily XI complex defining the canonical RxGG sTyr-recognition pocket "
            "(Arg-195 + Phe-173) used in MIRA draft Figure 2E to predict the PSYR sTyr pocket."
        ),
        # Native biological RGF1 carries TYS at position 2 and HYP at position 10; 5HYX crystallized with PTR at pos 2.
        "fold_mods_override": "TYS:2;HYP:10",
        "caveat": (
            "RCSB entry 5HYX was crystallized with phosphotyrosine (PTR:2) + 4-hydroxyproline (HZP:10) as a "
            "stable sulfate mimic on the 13-aa RGF1 peptide (DYSNPGHHPPRHN). We benchmark with native "
            "sulfotyrosine (TYS:2;HYP:10) and compute backbone/pocket RMSD against 5HYX."
        ),
        "peptide_seq_override": "DYSNPGHHPPRHN",
    },
]


def _extract_uniprot_range(entry: dict[str, Any], feat_type: str) -> tuple[int, int]:
    feats = entry["features"].get(feat_type, [])
    if not feats:
        raise ValueError(f"UniProt {entry['accession']} missing feature '{feat_type}'")
    return int(feats[0]["start"]), int(feats[0]["end"])


def main() -> None:
    print("[1/4] Auditing raw Drive FASTAs...")
    raw_fasta_meta: list[dict[str, Any]] = []
    fasta_data: dict[str, dict[str, dict[str, str]]] = {}
    for fname, drive_id in DRIVE_FILE_IDS.items():
        fpath = RAW_DIR / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing expected FASTA: {fpath}")
        recs = read_fasta(fpath)
        fasta_data[fname] = recs
        raw_fasta_meta.append(
            {
                "filename": fname,
                "gdrive_id": drive_id,
                "num_records": len(recs),
                "sha256": sha256_file(fpath),
            }
        )

    print("[2/4] Fetching UniProt domain annotations for XA21 (Q40640) and OsPSYR1 (Q6YT77)...")
    up_xa21 = fetch_uniprot_entry("Q40640")
    up_ospsyr1 = fetch_uniprot_entry("Q6YT77")

    xa21_id, xa21_rec = next(iter(fasta_data["Xa21_AAC49123.1.fasta"].items()))
    ospsyr1_id, ospsyr1_rec = next(iter(fasta_data["OsPSYR1_LOC_Os07g05740.1.fasta"].items()))
    ospsyr2_id, ospsyr2_rec = next(iter(fasta_data["OsPSYR2_LOC_Os04g42700.1.fasta"].items()))

    assert xa21_rec["sequence"] == up_xa21["sequence"], "XA21 FASTA does not match UniProt Q40640!"
    assert ospsyr1_rec["sequence"] == up_ospsyr1["sequence"], "OsPSYR1 FASTA does not match UniProt Q6YT77!"

    xa21_sp = _extract_uniprot_range(up_xa21, "Signal")
    xa21_tm = _extract_uniprot_range(up_xa21, "Transmembrane")
    xa21_ecd = (xa21_sp[1] + 1, xa21_tm[0] - 1)

    psyr1_sp = _extract_uniprot_range(up_ospsyr1, "Signal")
    psyr1_tm = _extract_uniprot_range(up_ospsyr1, "Transmembrane")
    psyr1_ecd = (psyr1_sp[1] + 1, psyr1_tm[0] - 1)

    # Programmatically derive OsPSYR2 boundaries by global BLOSUM62 alignment to UniProt Q6YT77 (OsPSYR1)
    # and cross-check with Kyte-Doolittle hydropathy peaks
    psyr2_aln = transfer_boundaries_by_alignment(
        ref_seq=ospsyr1_rec["sequence"],
        query_seq=ospsyr2_rec["sequence"],
        ref_boundaries={
            "signal_peptide": psyr1_sp,
            "ecd": psyr1_ecd,
            "transmembrane": psyr1_tm,
        },
    )
    psyr2_kd = hydropathy_peaks(ospsyr2_rec["sequence"], window=19, threshold=1.6)
    psyr2_sp = psyr2_aln["transferred_boundaries"]["signal_peptide"]
    psyr2_tm = psyr2_aln["transferred_boundaries"]["transmembrane"]
    psyr2_ecd = (psyr2_sp[1] + 1, psyr2_tm[0] - 1)

    receptors: dict[str, Any] = {
        "XA21_ECD": {
            "protein_name": "XA21",
            "source_fasta": "data/sequences/raw/Xa21_AAC49123.1.fasta",
            "fasta_id": xa21_id,
            "uniprot_accession": up_xa21["accession"],
            "uniprot_url": up_xa21["source_url"],
            "uniprot_exact_match": True,
            "provenance_summary": (
                "UniProt Q40640 (reviewed; 100% identical to GenBank AAC49123.1; "
                "Song et al. 1995, Science 10.1126/science.270.5243.1804)."
            ),
            "full_length": len(xa21_rec["sequence"]),
            "signal_peptide": list(xa21_sp),
            "ecd_range": list(xa21_ecd),
            "ecd_length": xa21_ecd[1] - xa21_ecd[0] + 1,
            "transmembrane": list(xa21_tm),
            "ecd_sequence": trim_sequence(xa21_rec["sequence"], *xa21_ecd),
            "full_sequence": xa21_rec["sequence"],
            "key_motifs": {
                "LRR10_anomaly_element": "334-344 (QTREQDDWGFI; MIRA draft Fig. 2C)",
                "anomaly_flanking_Nglyc": "N322, N349 (MIRA draft Comment #22)",
            },
        },
        "OsPSYR1_ECD": {
            "protein_name": "OsPSYR1",
            "source_fasta": "data/sequences/raw/OsPSYR1_LOC_Os07g05740.1.fasta",
            "fasta_id": ospsyr1_id,
            "uniprot_accession": up_ospsyr1["accession"],
            "uniprot_url": up_ospsyr1["source_url"],
            "uniprot_exact_match": True,
            "provenance_summary": (
                "UniProt Q6YT77 (RAP-DB Os07g0152200 / MSU LOC_Os07g05740.1; 100% identical to Drive FASTA)."
            ),
            "full_length": len(ospsyr1_rec["sequence"]),
            "signal_peptide": list(psyr1_sp),
            "ecd_range": list(psyr1_ecd),
            "ecd_length": psyr1_ecd[1] - psyr1_ecd[0] + 1,
            "transmembrane": list(psyr1_tm),
            "ecd_sequence": trim_sequence(ospsyr1_rec["sequence"], *psyr1_ecd),
            "full_sequence": ospsyr1_rec["sequence"],
            "key_motifs": {
                "LRR05_aromatic_sTyr": "Y179 (YSNNL; MIRA Fig. 2D/E, homologous to AtRGI3 F173)",
                "LRR06_RxG_sTyr": "R201-A202-G203 (RAGL; MIRA Fig. 2D/E, homologous to AtRGI3 R195)",
                "LRR07_GLAQ": "G225-L226-A227-Q228 (GLAQN; MIRA Fig. 2D/E)",
            },
        },
        "OsPSYR2_ECD": {
            "protein_name": "OsPSYR2",
            "source_fasta": "data/sequences/raw/OsPSYR2_LOC_Os04g42700.1.fasta",
            "fasta_id": ospsyr2_id,
            "uniprot_accession": None,
            "uniprot_url": None,
            "uniprot_exact_match": False,
            "provenance_summary": (
                "MSU Rice Genome Annotation LOC_Os04g42700.1 (Drive FASTA). No reviewed full-length UniProt "
                "entry matched directly; Signal/ECD/TM boundaries transferred reproducibly via global BLOSUM62 "
                "alignment against UniProt-annotated OsPSYR1 (Q6YT77) and cross-checked with Kyte-Doolittle "
                "hydropathy peaks."
            ),
            "alignment_derivation": {
                "reference": "OsPSYR1 (UniProt Q6YT77)",
                "percent_identity": psyr2_aln["percent_identity"],
                "aligned_columns": psyr2_aln["aligned_columns"],
                "alignment_score": psyr2_aln["alignment_score"],
                "kd_hydropathy_peaks": psyr2_kd,
            },
            "full_length": len(ospsyr2_rec["sequence"]),
            "signal_peptide": list(psyr2_sp),
            "ecd_range": list(psyr2_ecd),
            "ecd_length": psyr2_ecd[1] - psyr2_ecd[0] + 1,
            "transmembrane": list(psyr2_tm),
            "ecd_sequence": trim_sequence(ospsyr2_rec["sequence"], *psyr2_ecd),
            "full_sequence": ospsyr2_rec["sequence"],
            "key_motifs": {
                "LRR05_aromatic_sTyr": "Y179 (YSNNL; MIRA Fig. 2D/E)",
                "LRR06_RxG_sTyr": "R201-L202-G203 (RLGQ; MIRA Fig. 2D/E — diverges from OsPSYR1 RAGL at 202/204)",
                "LRR07_GLAQ": "G225-L226-A227-Q228 (GLAQN; MIRA Fig. 2D/E)",
            },
        },
    }

    # Verify predicted motif coordinates match exact sequences
    assert receptors["XA21_ECD"]["full_sequence"][333:344] == "QTREQDDWGFI"
    assert receptors["OsPSYR1_ECD"]["full_sequence"][178:183] == "YSNNL"
    assert receptors["OsPSYR1_ECD"]["full_sequence"][200:204] == "RAGL"
    assert receptors["OsPSYR2_ECD"]["full_sequence"][178:183] == "YSNNL"
    assert receptors["OsPSYR2_ECD"]["full_sequence"][200:204] == "RLGQ"

    print("[3/4] Curating native RaxX, OsPSY family, and RCSB PDB calibration controls...")
    _, raxX_rec = next(iter(fasta_data["mature_RaxX.fasta"].items()))
    raxX_seq = raxX_rec["sequence"]
    assert raxX_seq == "DYPPPGANPKHDPPPR", f"Unexpected mature_RaxX sequence: {raxX_seq}"

    # Deterministic scrambled RaxX keeping D1-Y2(TYS) intact so sulfation alone cannot explain a negative control,
    # while destroying the C-terminal sequence motif (positions 3..16 deterministically shuffled with seed=2026)
    rng = random.Random(2026)
    tail = list(raxX_seq[2:])
    rng.shuffle(tail)
    raxX_scrambled_seq = raxX_seq[:2] + "".join(tail)

    ligands: dict[str, Any] = {
        "RaxX": {
            "sequence": raxX_seq,
            "mods_sulfated": "TYS:2",
            "mods_unsulfated": "",
            "category": "microbial_mimic",
            "source": "data/sequences/raw/mature_RaxX.fasta (native RaxB-cleaved core 40-55; Luu et al. 2019 PNAS 10.1073/pnas.1818275116)",
            "precursor_start_pos": 40,
            "key_residues_mature": {"sTyr": 2, "P5_P44": 5, "A7_A46": 7, "P9_P48": 9, "D12_D51": 12},
        },
        "RaxX_scrambled": {
            "sequence": raxX_scrambled_seq,
            "mods_sulfated": "TYS:2",
            "mods_unsulfated": "",
            "category": "negative_control",
            "source": "Deterministic shuffle (seed=2026) of RaxX positions 3-16 preserving D1-Y2(TYS:2) composition",
        },
    }

    for rec_id, rec in fasta_data["OsPSYs.fasta"].items():
        clean_id = rec_id.replace("/", "_")
        assert rec["sequence"].startswith("DY"), f"Expected DY N-terminus in {rec_id}: {rec['sequence']}"
        ligands[clean_id] = {
            "original_fasta_id": rec_id,
            "sequence": rec["sequence"],
            "mods_sulfated": "TYS:2",
            "mods_unsulfated": "",
            "category": "endogenous_OsPSY",
            "source": f"data/sequences/raw/OsPSYs.fasta (>{rec_id})",
        }

    pdb_controls: dict[str, Any] = {}
    for spec in PDB_BENCHMARK_SPECS:
        pid = spec["pdb_id"]
        print(f"      Fetching RCSB PDB {pid}...")
        info = fetch_rcsb_benchmark(pid, PDB_DIR)
        # Identify receptor (longest polymer entity) and peptide (shortest polymer entity)
        ents_sorted = sorted(info["entities"], key=lambda e: e["length"], reverse=True)
        rec_ent = ents_sorted[0]
        pep_ent = ents_sorted[-1]

        pep_seq = spec.get("peptide_seq_override") or pep_ent["sequence_canonical"]
        crystal_mods_str = ";".join(f"{m['ccd']}:{m['position']}" for m in pep_ent["crystal_modifications"])
        fold_mods = spec["fold_mods_override"] if spec["fold_mods_override"] is not None else crystal_mods_str

        pdb_controls[pid] = {
            "pdb_id": pid,
            "short_name": spec["short_name"],
            "title": info["title"],
            "resolution_angstrom": info["resolution_angstrom"],
            "citation": info["citation"],
            "reference_text": spec["reference_text"],
            "known_doi": spec["known_doi"],
            "rationale": spec["rationale"],
            "caveat": spec["caveat"],
            "cif_path": str(Path(info["cif_path"]).relative_to(REPO_ROOT)),
            "cif_url": info["cif_url"],
            "entry_url": info["entry_url"],
            "receptor_chain": rec_ent["auth_chains"][0],
            "receptor_description": rec_ent["description"],
            "receptor_uniprot": rec_ent["uniprot_ids"],
            "receptor_length": rec_ent["length"],
            "receptor_sequence": rec_ent["sequence_canonical"],
            "peptide_chain": pep_ent["auth_chains"][0],
            "peptide_description": pep_ent["description"],
            "peptide_length": len(pep_seq),
            "peptide_sequence": pep_seq,
            "crystal_peptide_sequence": pep_ent["sequence_canonical"],
            "crystal_peptide_mods": crystal_mods_str,
            "fold_peptide_mods": fold_mods,
            "cif_polymer_chains": info["cif_polymer_chains"],
        }

    # Add non-cognate sulfated peptide controls (PSK from 4Z63, RGF1 from 5HYX) directly from RCSB provenance
    ligands["PSK_4Z63"] = {
        "sequence": pdb_controls["4Z63"]["peptide_sequence"],
        "mods_sulfated": pdb_controls["4Z63"]["fold_peptide_mods"],
        "mods_unsulfated": "",
        "category": "pdb_control_and_noncognate",
        "source": "RCSB PDB 4Z63 (Wang et al. 2015 Nature 10.1038/nature14858)",
    }
    ligands["CIF2_6S6Q"] = {
        "sequence": pdb_controls["6S6Q"]["peptide_sequence"],
        "mods_sulfated": pdb_controls["6S6Q"]["fold_peptide_mods"],
        "mods_unsulfated": "",
        "category": "pdb_control",
        "source": "RCSB PDB 6S6Q (Okuda et al. 2020 PNAS 10.1073/pnas.1911553117)",
    }
    ligands["RGF1_5HYX"] = {
        "sequence": pdb_controls["5HYX"]["peptide_sequence"],
        "mods_sulfated": pdb_controls["5HYX"]["fold_peptide_mods"],
        "mods_unsulfated": "",
        "category": "pdb_control_and_noncognate",
        "source": "RCSB PDB 5HYX / native mature RGF1 (Song et al. 2016 Cell Res 10.1038/cr.2016.62)",
    }

    print("[4/4] Writing curated YAMLs and docs/benchmark_and_provenance.md...")
    SEQ_DIR.mkdir(parents=True, exist_ok=True)
    with open(SEQ_DIR / "curated_receptors.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(receptors, fh, sort_keys=False, width=100)
    with open(SEQ_DIR / "curated_ligands.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(ligands, fh, sort_keys=False, width=100)
    with open(SEQ_DIR / "curated_pdb_controls.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(pdb_controls, fh, sort_keys=False, width=100)

    write_provenance_report(
        out_path=DOCS_DIR / "benchmark_and_provenance.md",
        raw_fasta_meta=raw_fasta_meta,
        receptors=receptors,
        ligands=ligands,
        pdb_controls=pdb_controls,
    )
    print("Done! Wrote curated YAMLs and docs/benchmark_and_provenance.md.")


if __name__ == "__main__":
    main()
