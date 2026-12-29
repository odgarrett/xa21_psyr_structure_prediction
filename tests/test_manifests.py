"""Automated verification of curated sequences, domain coordinates, and Module 1 Colab CSV manifests."""

from __future__ import annotations

import csv
from pathlib import Path

import yaml

from xa21_psyr.domains import (
    full_to_trimmed_pos,
    raxX_mature_to_precursor,
    raxX_precursor_to_mature,
    read_fasta,
    sha256_seq,
    trimmed_to_full_pos,
)
from xa21_psyr.manifest_builder import validate_unified_csv

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = REPO_ROOT / "data" / "manifests"
SEQ_DIR = REPO_ROOT / "data" / "sequences"


def _read_rows(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def test_all_manifests_pass_kourelis_validation() -> None:
    expected_counts = {
        "module0_msa_unique_chains.csv": 21,
        "smoke_test_2jobs.csv": 2,
        "module1_core_and_controls.csv": 21,
        "module1_ospsy_expansion.csv": 20,
        "module1_all.csv": 41,
    }
    for fname, count in expected_counts.items():
        path = MANIFEST_DIR / fname
        assert path.exists(), f"Missing manifest {path}"
        errs = validate_unified_csv(path)
        assert errs == [], f"Validation errors in {fname}: {errs}"
        rows = _read_rows(path)
        assert len(rows) == count, f"{fname}: expected {count} rows, got {len(rows)}"


def test_all_module1_sequences_covered_by_msa_manifest() -> None:
    msa_rows = _read_rows(MANIFEST_DIR / "module0_msa_unique_chains.csv")
    msa_hashes = {sha256_seq(r["seq1"]) for r in msa_rows}
    assert len(msa_hashes) == len(msa_rows), "Duplicate sequence in module0_msa_unique_chains.csv"

    for fname in ("smoke_test_2jobs.csv", "module1_core_and_controls.csv", "module1_ospsy_expansion.csv", "module1_all.csv"):
        for r in _read_rows(MANIFEST_DIR / fname):
            assert sha256_seq(r["seq1"]) in msa_hashes, f"{fname}:{r['jobname']} seq1 missing from MSA manifest"
            assert sha256_seq(r["seq2"]) in msa_hashes, f"{fname}:{r['jobname']} seq2 missing from MSA manifest"


def test_trimmed_ecds_match_raw_fastas_and_key_motifs() -> None:
    receptors = yaml.safe_load((SEQ_DIR / "curated_receptors.yaml").read_text(encoding="utf-8"))
    for rkey, r in receptors.items():
        raw_path = REPO_ROOT / r["source_fasta"]
        raw_recs = read_fasta(raw_path)
        raw_seq = next(iter(raw_recs.values()))["sequence"]
        start, end = r["ecd_range"]
        assert r["ecd_sequence"] == raw_seq[start - 1 : end], f"{rkey} ECD is not exact slice of raw FASTA"
        assert len(r["ecd_sequence"]) == r["ecd_length"]

    # Check full-length <-> ECD roundtrip on OsPSYR1 Y179 & R201 and XA21 anomaly 334-344
    psyr1_start = receptors["OsPSYR1_ECD"]["ecd_range"][0]
    y_trim = full_to_trimmed_pos(179, psyr1_start)
    r_trim = full_to_trimmed_pos(201, psyr1_start)
    assert receptors["OsPSYR1_ECD"]["ecd_sequence"][y_trim - 1] == "Y"
    assert receptors["OsPSYR1_ECD"]["ecd_sequence"][r_trim - 1] == "R"
    assert trimmed_to_full_pos(r_trim, psyr1_start) == 201

    xa21_start = receptors["XA21_ECD"]["ecd_range"][0]
    a_trim = full_to_trimmed_pos(334, xa21_start)
    assert receptors["XA21_ECD"]["ecd_sequence"][a_trim - 1 : a_trim - 1 + 11] == "QTREQDDWGFI"


def test_native_raxx_and_no_ptr_or_osserk2() -> None:
    all_rows = _read_rows(MANIFEST_DIR / "module1_all.csv")
    # Native cleaved RaxX matches mature_RaxX.fasta verbatim
    raw_raxx = next(iter(read_fasta(SEQ_DIR / "raw" / "mature_RaxX.fasta").values()))["sequence"]
    raxx_jobs = [r for r in all_rows if r["seq2_name"] == "RaxX"]
    assert len(raxx_jobs) == 6
    for r in raxx_jobs:
        assert r["seq2"] == raw_raxx == "DYPPPGANPKHDPPPR"

    # Precursor <-> mature mapping checks (Luu et al. 2019: cleavage after G39 -> D1 = D40, Y2 = Y41, D12 = D51)
    assert raxX_mature_to_precursor(1) == 40
    assert raxX_mature_to_precursor(2) == 41
    assert raxX_mature_to_precursor(12) == 51
    assert raxX_precursor_to_mature(48) == 9

    # Scope adherence: no PTR controls and no OsSERK2 in Module 1 manifests
    for r in all_rows:
        assert "PTR" not in (r.get("seq2_mods") or "")
        assert "SERK2" not in r["jobname"].upper()
