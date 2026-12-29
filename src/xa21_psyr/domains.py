"""Sequence parsing, domain trimming, coordinate mapping, and alignment-based boundary transfer."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from Bio.Align import PairwiseAligner, substitution_matrices

# Kyte-Doolittle hydropathy index (Kyte & Doolittle 1982, J Mol Biol 157:105-132)
KYTE_DOOLITTLE: dict[str, float] = {
    "I": 4.5, "V": 4.2, "L": 3.8, "F": 2.8, "C": 2.5,
    "M": 1.9, "A": 1.8, "G": -0.4, "T": -0.7, "S": -0.8,
    "W": -0.9, "Y": -1.3, "P": -1.6, "H": -3.2, "E": -3.5,
    "Q": -3.5, "D": -3.5, "N": -3.5, "K": -3.9, "R": -4.5,
}

# Precursor-to-mature coordinate offset for Xoo PXO99A RaxX (Luu et al. 2019, PNAS 10.1073/pnas.1818275116):
# RaxB cleaves proRaxX (60 aa) immediately after Gly38-Gly39, releasing mature RaxX starting at Asp40.
RAXX_PRECURSOR_OFFSET = 39


def read_fasta(path: Path) -> dict[str, dict[str, str]]:
    """Read a FASTA file into {record_id: {'header': ..., 'sequence': ...}}."""
    records: dict[str, dict[str, str]] = {}
    current_id: str | None = None
    current_header = ""
    chunks: list[str] = []

    with open(path, "r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_id is not None:
                    records[current_id] = {
                        "header": current_header,
                        "sequence": "".join(chunks).rstrip("*").upper(),
                    }
                current_header = line[1:].strip()
                current_id = current_header.split()[0]
                chunks = []
            else:
                chunks.append(re.sub(r"\s+", "", line))
    if current_id is not None:
        records[current_id] = {
            "header": current_header,
            "sequence": "".join(chunks).rstrip("*").upper(),
        }
    return records


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 checksum for a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def sha256_seq(seq: str) -> str:
    """Return hex SHA-256 checksum for a normalized uppercase sequence."""
    return hashlib.sha256(seq.strip().upper().encode("utf-8")).hexdigest()


def trim_sequence(full_seq: str, start_1based: int, end_1based: int) -> str:
    """Extract a 1-based inclusive slice [start_1based, end_1based] from full_seq."""
    if start_1based < 1 or end_1based > len(full_seq) or start_1based > end_1based:
        raise ValueError(
            f"Invalid 1-based trim coordinates {start_1based}-{end_1based} for length {len(full_seq)}"
        )
    return full_seq[start_1based - 1 : end_1based]


def full_to_trimmed_pos(full_pos: int, trim_start_1based: int) -> int:
    """Convert a 1-based full-length residue position to 1-based trimmed ECD position."""
    pos = full_pos - trim_start_1based + 1
    if pos < 1:
        raise ValueError(f"Position {full_pos} lies upstream of trim start {trim_start_1based}")
    return pos


def trimmed_to_full_pos(trimmed_pos: int, trim_start_1based: int) -> int:
    """Convert a 1-based trimmed ECD residue position back to full-length numbering."""
    return trimmed_pos + trim_start_1based - 1


def raxX_mature_to_precursor(mature_pos: int) -> int:
    """Convert 1-based mature RaxX position (D1=D40, Y2=Y41) to proRaxX precursor numbering."""
    return mature_pos + RAXX_PRECURSOR_OFFSET


def raxX_precursor_to_mature(precursor_pos: int) -> int:
    """Convert 1-based proRaxX precursor position (40..55) to mature RaxX numbering (1..16)."""
    pos = precursor_pos - RAXX_PRECURSOR_OFFSET
    if pos < 1:
        raise ValueError(f"Precursor position {precursor_pos} is inside the 39-aa leader peptide")
    return pos


def hydropathy_peaks(seq: str, window: int = 19, threshold: float = 1.6) -> list[dict[str, Any]]:
    """Identify hydrophobic stretches (candidate signal peptides / TM helices) via Kyte-Doolittle window."""
    if len(seq) < window:
        return []
    scores: list[tuple[int, float]] = []
    for i in range(len(seq) - window + 1):
        w = seq[i : i + window]
        avg = sum(KYTE_DOOLITTLE.get(aa, 0.0) for aa in w) / window
        if avg >= threshold:
            scores.append((i + 1, avg))
    # Merge overlapping/adjacent windows
    peaks: list[dict[str, Any]] = []
    for start, avg in scores:
        end = start + window - 1
        if peaks and start <= peaks[-1]["end"] + 3:
            peaks[-1]["end"] = max(peaks[-1]["end"], end)
            if avg > peaks[-1]["max_mean_kd"]:
                peaks[-1]["max_mean_kd"] = round(avg, 3)
        else:
            peaks.append({"start": start, "end": end, "max_mean_kd": round(avg, 3)})
    return peaks


def transfer_boundaries_by_alignment(
    ref_seq: str,
    query_seq: str,
    ref_boundaries: dict[str, tuple[int, int]],
) -> dict[str, Any]:
    """Transfer 1-based inclusive domain boundaries from an annotated reference protein
    to a homologous query protein via global BLOSUM62 pairwise alignment.

    Used transparently to derive OsPSYR2 ECD/SP/TM boundaries from UniProt-annotated OsPSYR1 (Q6YT77).
    """
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5

    aln = aligner.align(ref_seq, query_seq)[0]
    # Build ref_1based -> query_1based mapping (nearest aligned residue if gapped)
    ref_blocks, qry_blocks = aln.aligned
    ref_to_qry: dict[int, int] = {}
    matches = 0
    aligned_cols = 0
    for (r0, r1), (q0, q1) in zip(ref_blocks, qry_blocks):
        for offset in range(int(r1) - int(r0)):
            rp = int(r0) + offset + 1
            qp = int(q0) + offset + 1
            ref_to_qry[rp] = qp
            aligned_cols += 1
            if ref_seq[rp - 1] == query_seq[qp - 1]:
                matches += 1

    def map_pos(rp: int, direction: int) -> int:
        if rp in ref_to_qry:
            return int(ref_to_qry[rp])
        step = 1 if direction >= 0 else -1
        cur = rp
        while 1 <= cur <= len(ref_seq):
            if cur in ref_to_qry:
                return int(ref_to_qry[cur])
            cur += step
        return 1 if direction < 0 else len(query_seq)

    transferred: dict[str, tuple[int, int]] = {}
    for label, (r_start, r_end) in ref_boundaries.items():
        q_start = int(map_pos(r_start, +1))
        q_end = int(map_pos(r_end, -1))
        transferred[label] = (q_start, q_end)

    pct_identity = round(100.0 * matches / max(aligned_cols, 1), 2)
    return {
        "alignment_score": float(aln.score),
        "aligned_columns": aligned_cols,
        "percent_identity": pct_identity,
        "transferred_boundaries": transferred,
    }


def find_motif_positions(seq: str, patterns: dict[str, str]) -> dict[str, list[dict[str, Any]]]:
    """Locate regex motifs on a 1-based sequence coordinate system."""
    hits: dict[str, list[dict[str, Any]]] = {}
    for label, pat in patterns.items():
        hits[label] = [
            {"match": m.group(0), "start": m.start() + 1, "end": m.end()}
            for m in re.finditer(pat, seq)
        ]
    return hits
