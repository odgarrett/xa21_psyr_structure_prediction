"""Kourelis et al. (Colab-AllAtom-ProteinFolding) unified CSV manifest builder and validator."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any

from xa21_psyr.domains import sha256_seq

VALID_PROTEIN_AA = set("ACDEFGHIKLMNPQRSTVWY")
CCD_EXPECTED_PARENT_AA = {
    "TYS": "Y",
    "PTR": "Y",
    "HYP": "P",
    "HZP": "P",
    "SEP": "S",
    "TPO": "T",
}

UNIFIED_SINGLE_COLUMNS = [
    "jobname",
    "seq1_name",
    "seq1_type",
    "seq1",
    "seq1_copies",
    "seq1_mods",
]

UNIFIED_PAIR_COLUMNS = UNIFIED_SINGLE_COLUMNS + [
    "seq2_name",
    "seq2_type",
    "seq2",
    "seq2_copies",
    "seq2_mods",
]


def parse_modifications_kourelis(
    raw_mods: str, seq_len: int
) -> tuple[list[dict[str, Any]], list[str]]:
    """Mirror the exact Cell 3 _parse_modifications() validation rules from
    Kourelis et al. (Colab-AllAtom-ProteinFolding) notebooks."""
    mods: list[dict[str, Any]] = []
    errors: list[str] = []
    raw = str(raw_mods or "").strip()
    if not raw:
        return mods, errors

    for token in re.split(r"[;,]", raw):
        token = token.strip()
        if not token:
            continue
        parts = [p.strip() for p in token.split(":")]
        ccd: str | None = None
        pos_str: str | None = None
        if len(parts) == 2:
            a, b = parts
            if a.isdigit() and not b.isdigit():
                pos_str, ccd = a, b
            elif b.isdigit() and not a.isdigit():
                ccd, pos_str = a, b
            else:
                errors.append(f"Cannot parse modification '{token}' (expected CCD:POS)")
                continue
        else:
            errors.append(f"Expected CCD:POS token, got '{token}'")
            continue

        assert ccd is not None and pos_str is not None
        ccd = re.sub(r"^CCD_", "", ccd.upper())
        pos = int(pos_str)
        if pos < 1 or pos > seq_len:
            errors.append(f"Modification {ccd}:{pos} out of range (1..{seq_len})")
            continue
        mods.append({"ccd": ccd, "position": pos})
    return mods, errors


def validate_unified_csv(csv_path: Path) -> list[str]:
    """Validate a unified Colab CSV against Kourelis et al. Cell 3 rules plus chemical/residue checks.
    Returns a list of error strings (empty list means valid)."""
    errors: list[str] = []
    seen_jobs: set[str] = set()

    with open(csv_path, "r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            return [f"{csv_path}: missing header row"]
        for req in ("jobname", "seq1_name", "seq1_type", "seq1"):
            if req not in reader.fieldnames:
                errors.append(f"{csv_path}: missing required column '{req}'")
        if errors:
            return errors

        for row_idx, row in enumerate(reader, start=2):
            job = (row.get("jobname") or "").strip()
            if not job:
                errors.append(f"{csv_path}:{row_idx}: empty jobname")
                continue
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", job):
                errors.append(f"{csv_path}:{row_idx}: unsafe characters in jobname '{job}'")
            if job in seen_jobs:
                errors.append(f"{csv_path}:{row_idx}: duplicate jobname '{job}'")
            seen_jobs.add(job)

            for slot in (1, 2, 3):
                sname = (row.get(f"seq{slot}_name") or "").strip()
                stype = (row.get(f"seq{slot}_type") or "").strip().lower()
                sval = (row.get(f"seq{slot}") or "").strip()
                copies = (row.get(f"seq{slot}_copies") or "1").strip()
                mods_str = (row.get(f"seq{slot}_mods") or "").strip()

                if not sname and not sval:
                    continue
                if not sname or not sval or not stype:
                    errors.append(f"{csv_path}:{row_idx} ({job}): incomplete seq{slot} entry")
                    continue
                if not copies.isdigit() or int(copies) < 1:
                    errors.append(f"{csv_path}:{row_idx} ({job}): invalid seq{slot}_copies '{copies}'")
                if stype == "protein":
                    if re.search(r"\s", sval):
                        errors.append(f"{csv_path}:{row_idx} ({job}): whitespace in seq{slot}")
                    bad = set(sval.upper()) - VALID_PROTEIN_AA
                    if bad:
                        errors.append(f"{csv_path}:{row_idx} ({job}): invalid AAs {sorted(bad)} in seq{slot}")
                    mods, mod_errs = parse_modifications_kourelis(mods_str, len(sval))
                    for me in mod_errs:
                        errors.append(f"{csv_path}:{row_idx} ({job}): seq{slot} {me}")
                    for m in mods:
                        expected_aa = CCD_EXPECTED_PARENT_AA.get(m["ccd"])
                        actual_aa = sval[m["position"] - 1].upper()
                        if expected_aa and actual_aa != expected_aa:
                            errors.append(
                                f"{csv_path}:{row_idx} ({job}): seq{slot} {m['ccd']}:{m['position']} "
                                f"targets '{actual_aa}', expected '{expected_aa}'"
                            )
    if not seen_jobs:
        errors.append(f"{csv_path}: contains zero job rows")
    return errors


def write_unified_csv(rows: list[dict[str, Any]], out_path: Path, columns: list[str]) -> None:
    """Write rows to CSV with exact columns and immediately validate."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({col: r.get(col, "") for col in columns})

    errs = validate_unified_csv(out_path)
    if errs:
        raise ValueError(f"Validation failed for {out_path}:\n" + "\n".join(errs))


def build_unique_msa_rows(job_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract deduplicated protein chains (by exact sequence SHA-256) for one-time MSA.ipynb precomputation."""
    by_hash: dict[str, dict[str, Any]] = {}
    for row in job_rows:
        for slot in (1, 2, 3):
            stype = (row.get(f"seq{slot}_type") or "").strip().lower()
            seq = (row.get(f"seq{slot}") or "").strip().upper()
            name = (row.get(f"seq{slot}_name") or "").strip()
            if stype != "protein" or not seq:
                continue
            h = sha256_seq(seq)
            if h not in by_hash:
                by_hash[h] = {
                    "jobname": f"msa_{name}",
                    "seq1_name": name,
                    "seq1_type": "protein",
                    "seq1": seq,
                    "seq1_copies": 1,
                    "seq1_mods": "",
                    "_len": len(seq),
                }
    # Sort receptors (long chains) first, then peptides alphabetically
    ordered = sorted(by_hash.values(), key=lambda r: (-r["_len"], r["seq1_name"]))
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in ordered]
