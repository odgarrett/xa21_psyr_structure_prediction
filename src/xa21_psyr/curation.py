"""Programmatic UniProt and RCSB PDB curation clients and provenance report generator."""

from __future__ import annotations

import json
import re
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gemmi

USER_AGENT = "xa21-psyr-structure-prediction/0.1.0 (NIH MIRA computational pipeline)"


def _http_get_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_get_json(url: str, timeout: int = 30) -> dict[str, Any]:
    return json.loads(_http_get_bytes(url, timeout=timeout).decode("utf-8"))


def fetch_uniprot_entry(accession: str) -> dict[str, Any]:
    """Fetch a UniProtKB entry JSON and extract domain/topology features with exact provenance."""
    url = f"https://rest.uniprot.org/uniprotkb/{accession}.json"
    raw = _http_get_json(url)
    seq = raw["sequence"]["value"]
    features_out: dict[str, list[dict[str, Any]]] = {}
    wanted = {"Signal", "Chain", "Transmembrane", "Domain", "Active site", "Binding site"}
    for feat in raw.get("features", []):
        ftype = feat.get("type", "")
        if ftype in wanted:
            loc = feat.get("location", {})
            start = loc.get("start", {}).get("value")
            end = loc.get("end", {}).get("value")
            features_out.setdefault(ftype, []).append(
                {
                    "start": start,
                    "end": end,
                    "description": feat.get("description", ""),
                }
            )
    genes = []
    for g in raw.get("genes", []):
        if g.get("geneName"):
            genes.append(g["geneName"]["value"])
        for oln in g.get("orderedLocusNames", []):
            genes.append(oln["value"])

    return {
        "accession": raw["primaryAccession"],
        "entry_type": raw.get("entryType", ""),
        "organism": raw.get("organism", {}).get("scientificName", ""),
        "genes": genes,
        "length": len(seq),
        "sequence": seq,
        "features": features_out,
        "source_url": url,
    }


def _parse_entity_modifications(seq_with_mods: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse RCSB pdbx_seq_one_letter_code containing parenthesized CCD codes such as (TYS) or (PTR)
    into (canonical_1letter_seq, [{'ccd': ..., 'position': 1based_pos}, ...])."""
    ccd_to_canonical = {
        "TYS": "Y",
        "PTR": "Y",
        "HYP": "P",
        "SEP": "S",
        "TPO": "T",
        "MSE": "M",
        "CSO": "C",
    }
    clean = re.sub(r"\s+", "", seq_with_mods)
    tokens = re.findall(r"\([A-Z0-9]{1,5}\)|[A-Z]", clean)
    canonical_chars: list[str] = []
    mods: list[dict[str, Any]] = []
    for idx, tok in enumerate(tokens, start=1):
        if tok.startswith("(") and tok.endswith(")"):
            ccd = tok[1:-1]
            canonical_chars.append(ccd_to_canonical.get(ccd, "X"))
            mods.append({"ccd": ccd, "position": idx})
        else:
            canonical_chars.append(tok)
    return "".join(canonical_chars), mods


def fetch_rcsb_benchmark(pdb_id: str, pdb_dir: Path) -> dict[str, Any]:
    """Download an experimental PDB mmCIF + RCSB polymer entity metadata for calibration benchmarking."""
    pdb_id = pdb_id.upper()
    pdb_dir.mkdir(parents=True, exist_ok=True)
    entry_url = f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}"
    entry = _http_get_json(entry_url)

    cif_url = f"https://files.rcsb.org/download/{pdb_id}.cif"
    cif_path = pdb_dir / f"{pdb_id}.cif"
    if not cif_path.exists():
        cif_path.write_bytes(_http_get_bytes(cif_url))

    n_poly = int(entry.get("rcsb_entry_info", {}).get("polymer_entity_count", 0))
    entities: list[dict[str, Any]] = []
    for eid in range(1, n_poly + 1):
        ent_url = f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pdb_id}/{eid}"
        pe = _http_get_json(ent_url)
        desc = pe.get("rcsb_polymer_entity", {}).get("pdbx_description", "")
        seq_can = re.sub(r"\s+", "", pe.get("entity_poly", {}).get("pdbx_seq_one_letter_code_can", ""))
        seq_raw = re.sub(r"\s+", "", pe.get("entity_poly", {}).get("pdbx_seq_one_letter_code", ""))
        parsed_can, mods = _parse_entity_modifications(seq_raw)
        chains = pe.get("rcsb_polymer_entity_container_identifiers", {}).get("auth_asym_ids", [])
        uniprots = pe.get("rcsb_polymer_entity_container_identifiers", {}).get("uniprot_ids", [])
        entities.append(
            {
                "entity_id": eid,
                "description": desc,
                "auth_chains": chains,
                "uniprot_ids": uniprots,
                "length": len(seq_can),
                "sequence_canonical": seq_can,
                "sequence_raw_ccd": seq_raw,
                "crystal_modifications": mods,
                "parsed_canonical_matches_rcsb": parsed_can == seq_can,
                "source_url": ent_url,
            }
        )

    # Verify coordinate structure parses cleanly via gemmi
    st = gemmi.read_structure(str(cif_path))
    model0 = st[0]
    cif_chains = {
        ch.name: {
            "polymer_length": len(ch.get_polymer()),
            "nonstd_residues": sorted(
                {
                    f"{res.name}:{res.seqid.num}"
                    for res in ch.get_polymer()
                    if res.name in {"TYS", "PTR", "HYP", "SEP", "TPO"}
                }
            ),
        }
        for ch in model0
        if len(ch.get_polymer()) > 0
    }

    cit = entry.get("rcsb_primary_citation", {})
    resolution = entry.get("rcsb_entry_info", {}).get("resolution_combined", [None])[0]
    return {
        "pdb_id": pdb_id,
        "title": entry.get("struct", {}).get("title", ""),
        "resolution_angstrom": resolution,
        "citation": {
            "title": cit.get("title", ""),
            "journal": cit.get("journal_abbrev", ""),
            "year": cit.get("year", ""),
            "doi": cit.get("pdbx_database_id_doi", ""),
        },
        "cif_path": str(cif_path),
        "cif_url": cif_url,
        "entry_url": entry_url,
        "entities": entities,
        "cif_polymer_chains": cif_chains,
    }


def write_provenance_report(
    out_path: Path,
    raw_fasta_meta: list[dict[str, Any]],
    receptors: dict[str, Any],
    ligands: dict[str, Any],
    pdb_controls: dict[str, Any],
) -> None:
    """Write docs/benchmark_and_provenance.md documenting every retrieved asset, URL, and assumption."""
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines: list[str] = [
        "# Benchmark Calibration Controls & Sequence Provenance Report (Module 1)",
        "",
        f"*Auto-generated by `scripts/01_fetch_and_curate.py` on {ts}.*",
        "",
        "This document records the exact source file, database accession, API query URL, domain-trimming",
        "derivation, and literature citation for every sequence used in Module 1 so collaborators can",
        "trace and reproduce every input without undocumented assumptions.",
        "",
        "---",
        "",
        "## 1. Raw Drive FASTA Checksums",
        "",
        "| File (`data/sequences/raw/`) | Google Drive File ID | Records | SHA-256 (first 16 hex) |",
        "|---|---|---|---|",
    ]
    for item in raw_fasta_meta:
        lines.append(
            f"| `{item['filename']}` | `{item['gdrive_id']}` | {item['num_records']} | `{item['sha256'][:16]}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Curated Receptors & Ectodomain (ECD) Trimming Provenance",
        "",
        "Receptors are trimmed to their apoplastic LRR ectodomains (`Signal_end + 1` through `TM_start - 1`),",
        "matching crystallographic receptor constructs (`4Z63`, `6S6Q`, `5HYX`) and MST binding constructs (Goal 1A).",
        "All downstream analysis scripts map trimmed ECD positions back to **full-length numbering**.",
        "",
    ])
    for rname, r in receptors.items():
        lines.append(f"### `{rname}`")
        lines.append(f"- **Source FASTA**: `{r['source_fasta']}` (`{r['fasta_id']}`, full length **{r['full_length']} aa**)")
        lines.append(f"- **Database Provenance**: {r['provenance_summary']}")
        if r.get("uniprot_url"):
            lines.append(f"- **UniProt REST Query**: `{r['uniprot_url']}` (exact sequence match: `{r['uniprot_exact_match']}`)")
        if r.get("alignment_derivation"):
            ad = r["alignment_derivation"]
            lines.append(
                f"- **Alignment-Based Boundary Derivation**: Global BLOSUM62 alignment against `{ad['reference']}` "
                f"(identity **{ad['percent_identity']}%** over {ad['aligned_columns']} aligned columns; "
                f"cross-checked with Kyte-Doolittle 19-aa hydropathy peaks: `{ad['kd_hydropathy_peaks']}`)."
            )
        lines.append(
            f"- **Domain Boundaries (1-based full-length)**: "
            f"Signal `{r['signal_peptide'][0]}–{r['signal_peptide'][1]}`, "
            f"**ECD `{r['ecd_range'][0]}–{r['ecd_range'][1]}` ({r['ecd_length']} aa)**, "
            f"TM `{r['transmembrane'][0]}–{r['transmembrane'][1]}`."
        )
        if r.get("key_motifs"):
            motif_bits = [f"`{k}`: {v}" for k, v in r["key_motifs"].items()]
            lines.append(f"- **Key Annotated Motifs (full-length coords)**: {'; '.join(motif_bits)}")
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 3. Curated Peptide Ligands & Native `RaxX` Verification",
        "",
        "- **Native `RaxX` (`mature_RaxX.fasta`)**: `DYPPPGANPKHDPPPR` (16 aa). Verified against **Luu et al. (2019)** "
        "(*PNAS*, `10.1073/pnas.1818275116`, `PMC6486716`), which proved via mutagenesis and SRM-MS that RaxB cleaves "
        "60-aa proRaxX immediately after `Gly38–Gly39`, releasing mature RaxX beginning at `Asp40–sTyr41` (`DY...`). "
        "This avoids the 5-aa cleaved leader stub (`HVGGG`) present in synthetic `RaxX21` (`HVGGGDYPPPGANPKHDPPPR`). "
        "*(Caveat noted verbatim in Luu et al. 2019: the exact native C-terminal boundary beyond Arg55 has not yet been confirmed by MS.)*",
        "- **Sulfation PTM**: Native `TYS:2` (PDB CCD `TYS`, O-sulfotyrosine at position 2 of every `DY...` mature peptide).",
        "- **Non-Cognate, Decoy & Sulfation-Shift Controls**: Explicitly stratified by experimental evidence in Section 5 below — distinguishing literature-proven non-binders (`XA21 + OsPSY1a_sY`), literature-proven weak binders (`XA21 + RaxX_unsulf`), inferred orthogonal-family negatives (`PSK`), and untested `D-sY` motif-stress decoys (`RaxX_scrambled`, `RGF1`).",
        "",
        "| Ligand ID | Length | Sequence | Native PTM(s) | Source |",
        "|---|---|---|---|---|",
    ])
    for lname, lg in ligands.items():
        mods = lg.get("mods_sulfated", "") or "none"
        lines.append(f"| `{lname}` | {len(lg['sequence'])} | `{lg['sequence']}` | `{mods}` | {lg['source']} |")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Experimental PDB Calibration Controls (Programmatically Fetched from RCSB)",
        "",
        "Each benchmark structure is fetched directly from RCSB PDB (`https://files.rcsb.org/download/<PDB>.cif` and",
        "`https://data.rcsb.org/rest/v1/core/polymer_entity/<PDB>/<ID>`) and folded **without PDB/AFDB templates**",
        "(`fetch_pdb_templates = False`, `fetch_afdb_templates = False` in `MSA.ipynb`) to calibrate per-engine `ipSAE`",
        "thresholds (`τ_e^pos`, `τ_e^neg`) and crystal `L-RMSD` / pocket `i-RMSD` accuracy.",
        "",
    ])
    for pid, pc in pdb_controls.items():
        cit = pc["citation"]
        doi = cit.get("doi") or pc.get("known_doi", "")
        lines.append(f"### PDB `{pid}` — {pc['short_name']} ({pc['resolution_angstrom']} Å)")
        lines.append(f"- **RCSB Title**: {pc['title']}")
        lines.append(f"- **Citation**: {pc['reference_text']} (DOI: `{doi}`)")
        lines.append(f"- **RCSB URLs**: Entry `{pc['entry_url']}`; mmCIF `{pc['cif_url']}`")
        lines.append(f"- **Why Included**: {pc['rationale']}")
        lines.append(
            f"- **Receptor Chain (`{pc['receptor_chain']}`)**: {pc['receptor_length']} aa (`{pc['receptor_description']}`)"
        )
        lines.append(
            f"- **Peptide Chain (`{pc['peptide_chain']}`)**: `{pc['peptide_sequence']}` ({len(pc['peptide_sequence'])} aa); "
            f"crystal CCD modifications: `{pc['crystal_peptide_mods']}`; folding input `seq2_mods`: `{pc['fold_peptide_mods']}`."
        )
        if pc.get("caveat"):
            lines.append(f"- **Important Provenance Caveat**: {pc['caveat']}")
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 5. Evidence Classification of Controls (Literature-Backed vs. Inferred / Untested)",
        "",
        "To prevent over-interpreting computational decoys or treating known weak binders as zero-binding negatives,",
        "`data/manifests/module1_job_metadata.csv` and `calibrate_engines()` (`src/xa21_psyr/consensus.py`) explicitly",
        "separate every control by its experimental evidence basis:",
        "",
        "| Control Category (`control_evidence`) | Jobs | Evidence Basis & Primary Citations | How Used in `calibrate_engines()` |",
        "|---|---|---|---|",
        "| **Literature-backed positive (PDB crystal)** (`literature_positive_pdb`) | `calib_4Z63_AtPSKR1_PSK_sY`, `calib_6S6Q_AtGSO1_CIF2_sY`, `calib_5HYX_AtRGI3_RGF1_sY` | Experimentally solved binary plant LRR-RK–sulfopeptide crystal complexes: Wang et al. (2015, *Nature* `10.1038/nature14858`), Okuda et al. (2020, *PNAS* `10.1073/pnas.1911553117`), Song et al. (2016, *Cell Res.* `10.1038/cr.2016.62`). | Defines **`tau_pos`** (minimum `ipSAE` across CAPRI-passing structures with `L-RMSD <= 5.0 Å`). |",
        "| **Literature-backed positive (direct binding)** (`literature_positive_binding`) | `core_XA21_RaxX_sY` | Direct binding of sulfated RaxX to `XA21_ECD` measured at **`Kd ≈ 16 nM`** (Luu et al. 2019, *PNAS* `10.1073/pnas.1818275116`, Fig. 2; Pruitt et al. 2015 *Sci. Adv.*). | Core biological target (not used to fit `tau_pos`). |",
        "| **Inferred positive (ortholog)** (`inferred_ortholog_binder`) | `core_OsPSYR1/2_RaxX_sY`, `core_OsPSYR1/2_OsPSY1a_sY` | Inferred from *Arabidopsis* `AtPSYR1/2/3` photoaffinity labeling & competitive binding with PSY peptides and RaxX16/21 (Ogawa-Ohnishi et al. 2022, *Science* `10.1126/science.abq5735`, Fig. 1C–E); direct rice `OsPSYR1/2` MST binding is planned in Goal 1A. | Core biological targets (not used to fit `tau_pos`). |",
        "| **Literature-backed negative (non-binder)** (`literature_negative_nonbinder`) | `core_XA21_OsPSY1a_sY` | **Directly proven non-binder**: synthetic sulfated Arabidopsis and rice PSY1 fail to specifically bind `XA21_ECD` (Luu et al. 2019, *PNAS* Fig. 2) and fail to activate XA21 immunity (Pruitt et al. 2017, *New Phytol.* `10.1111/nph.14609`). | Defines **`tau_neg_lit`** and contributes to **`tau_neg`**. |",
        "| **Inferred negative (orthogonal family)** (`inferred_negative_orthogonal_family`) | `neg_OsPSYR1_PSK_sY`, `neg_XA21_PSK_sY` | **Inferred** (not directly binding-tested against `OsPSYR1`/`XA21`): 5-aa dual-sTyr `PSK` (`YIYTQ`) is recognized by LRR-RK Subfamily X island-domain receptors (`PSKR1/2`, `4Z63`), structurally unrelated to Subfamily XI (`PSYR`) and XII (`XA21`) concave grooves. | Contributes to **`tau_neg`** alongside `literature_negative_nonbinder`. |",
        "| **Literature-backed weak binder (unsulfated)** (`literature_weak_binder_unsulfated`) | `core_XA21_RaxX_unsulf` | **Proven *binder*, NOT a non-binder**: Luu et al. (2019, *PNAS* Fig. 2) measured **`Kd ≈ 200 nM`** for nonsulfated `RaxX21` on `XA21_ECD` (12.5-fold weaker than sulfated `RaxX21-sY`). | **Excluded from `tau_neg`**; tracked in **`mean_delta_sulfation`** (`ipSAE(sY) - ipSAE(unsulf)`) and pose-stability diagnostics. |",
        "| **Inferred reduced-affinity (unsulfated)** (`inferred_reduced_affinity_unsulfated`) | `core_OsPSYR1/2_RaxX/OsPSY1a_unsulf`, `core_XA21_OsPSY1a_unsulf` | Sulfation is required for physiological PSY/RaxX root-growth activity in `tpst-1` (Ogawa-Ohnishi et al. 2022), but weak µM in vitro binding of unsulfated peptide to rice `OsPSYR1/2` has not been ruled out. | **Excluded from `tau_neg`**; tracked in **`mean_delta_sulfation`** and pose-stability diagnostics. |",
        "| **Untested `D-sY` motif-stress decoys** (`inferred_decoy_motif_stress`) | `neg_OsPSYR1/XA21_RaxXscram_sY`, `neg_OsPSYR1/XA21_RGF1_sY` | **Never directly tested for binding to `OsPSYR1` or `XA21`.** `RGF1` (`DYSNPGHHPPRHN`) shares `D1-sY2`, `P5-G6`, `P9`, `H11` with PSY/RaxX and binds Subfamily XI `RGI3` (`5HYX`) via the same RxG sTyr pocket present in `OsPSYR1`; `RaxX_scrambled` (`DYPDPPPAKPGRPHNP`) preserves `D1-sY2-P3` plus Pro/Gly/Basic composition. | **Excluded from `tau_neg`**; tracked separately in **`tau_decoy_motif_stress`** to flag per-engine over-docking of non-cognate `D-sY` peptides (or surface genuine cross-binding hypotheses for Goal 1A MST). |",
        "",
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
