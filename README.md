# XA21 / PSYR / PSY / RaxX Structure Prediction Pipeline (Module 1)

Reproducible, multi-engine all-atom structure prediction, experimental PDB calibration, and consensus interface analysis supporting the NIH MIRA proposal on sulfated peptide recognition by plant LRR receptor kinases (`XA21`, `OsPSYR1`, `OsPSYR2`) and their endogenous (`OsPSY1–8`) and bacterial (`RaxX`) ligands.

All structural predictions are treated as **testable structural hypotheses** gated by per-engine empirical calibration against experimental crystal structures (`4Z63`, `6S6Q`, `5HYX`) and cross-engine geometric/contact convergence (**Tier 1 / Tier 2 / Tier 3** robustness calls).

---

## Repository Structure

```text
xa21_psyr_structure_prediction/
├── README.md
├── pyproject.toml
├── docs/
│   ├── benchmark_and_provenance.md        # Auto-generated UniProt, RCSB PDB, FASTA SHA-256, & DOI log
│   └── colab_workflow_guide.md            # Step-by-step Google Colab runbook (MSA -> Smoke Test -> 5 Engines)
├── notebooks/
│   └── 01_module1_sequence_and_job_prep.ipynb  # Interactive Colab/Jupyter walkthrough importing curation & manifest scripts
├── data/
│   ├── sequences/
│   │   ├── raw/                           # Verbatim FASTAs from Google Drive
│   │   ├── curated_receptors.yaml         # XA21, OsPSYR1, OsPSYR2 trimmed ECDs + provenance
│   │   ├── curated_ligands.yaml           # Native cleaved RaxX, OsPSY1–8, negative & PDB control peptides
│   │   └── curated_pdb_controls.yaml      # RCSB PDB calibration controls (4Z63, 6S6Q, 5HYX)
│   ├── pdb_refs/                          # Downloaded experimental mmCIF structures
│   └── manifests/                         # Kourelis-compatible unified CSVs ready for Google Colab
│       ├── module0_msa_unique_chains.csv  # 21 unique protein chains (run once in CPU MSA.ipynb)
│       ├── smoke_test_2jobs.csv           # 2-job pre-flight check before full GPU runs
│       ├── module1_core_and_controls.csv  # 21 jobs: 3 PDB controls + 12 core sY/Y pairs + 6 neg controls
│       ├── module1_ospsy_expansion.csv    # 20 jobs: OsPSY1b–OsPSY8 paralog panel
│       ├── module1_all.csv                # 41 jobs: combined Module 1 batch
│       └── module1_job_metadata.csv       # Job role/group registry used by analysis scripts
├── src/xa21_psyr/                         # Curation, domain trimming, manifest validation, consensus & plotting
├── scripts/
│   ├── 01_fetch_and_curate.py             # Fetch UniProt/RCSB data, verify FASTAs, write provenance docs
│   ├── 02_generate_manifests.py           # Build & validate all Module 1 Colab CSV manifests
│   └── 03_analyze_consensus.py            # Ingest Colab outputs -> empirical calibration, Tier calls & figures
└── tests/
    ├── test_manifests.py                  # Validates all Colab CSVs against Kourelis Cell 3 rules
    └── test_consensus_on_pdb.py           # Verifies RMSD, contact extraction & sTyr geometry on 4Z63/6S6Q/5HYX
```

---

## Quick Start

### 1. Local Setup & Verification (or Interactive Walkthrough)
For an interactive, collaborator-friendly walkthrough of every sequence, hydropathy/ECD trim boundary, PDB calibration control, and Colab CSV manifest, open [`notebooks/01_module1_sequence_and_job_prep.ipynb`](notebooks/01_module1_sequence_and_job_prep.ipynb) (works in both Google Colab and local Jupyter).

To run directly from the CLI:
```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Reproduce UniProt/RCSB curation & provenance log
.venv/bin/python scripts/01_fetch_and_curate.py

# Regenerate & pre-flight validate all Module 1 Colab CSV manifests
.venv/bin/python scripts/02_generate_manifests.py

# Run automated manifest & PDB crystal verification tests
.venv/bin/pytest -v
```

### 2. Run Structure Predictions on Google Colab
Follow [`docs/colab_workflow_guide.md`](docs/colab_workflow_guide.md) step by step:
1. Precompute MSAs **once** (CPU-only, no GPU credits) with `MSA.ipynb` using `data/manifests/module0_msa_unique_chains.csv` (`fetch_pdb_templates = False`, `fetch_afdb_templates = False`).
2. Run the 2-job pre-flight check (`data/manifests/smoke_test_2jobs.csv`) in `Boltz2.ipynb` and `OpenDDE.ipynb` to verify `TYS` rendering and `ipSAE_batch` outputs.
3. Run `module1_core_and_controls.csv` (21 jobs) and `module1_ospsy_expansion.csv` (20 jobs) — or `module1_all.csv` (41 jobs) — across the 5-engine consensus panel: **`Boltz-2`**, **`OpenFold3`**, **`Protenix-v2`**, **`IntelliFold-2`**, and **`OpenDDE`** (reusing the same `MSA_Results` folder in Google Drive).

### 3. Post-Folding Empirical Calibration & Consensus Analysis
Sync the Drive output folders (`Boltz2_Results/`, `OpenFold3_Results/`, `Protenix_Results/`, `IntelliFold_Results/`, `OpenDDE_Results/`) into `results/raw_predictions/`, then run:
```bash
.venv/bin/python scripts/03_analyze_consensus.py --results-dir results/raw_predictions
```
This outputs:
- `results/tables/engine_calibration.csv` & `results/figures/module1_engine_calibration.png` (per-engine $\tau_e^{\text{pos}}$ / $\tau_e^{\text{neg}}$ and crystal `L-RMSD`)
- `results/tables/module1_consensus_summary.csv` & `results/figures/module1_consensus_heatmap.png` (cross-engine `ipSAE`, inter-engine peptide/`TYS` RMSD, polarity checks, and Tier 1/2/3 robustness calls)
- `results/tables/contacts_<job>.csv` & `results/figures/barcode_<job>.png` (per-residue contact occupancy $f_{ij}$ mapped back to full-length receptor numbering)
- `results/chimerax/<job>_overlay.cxc` (multi-engine 3D overlay scripts for ChimeraX)

---

## Key Citations

- **Kourelis, Bentham, & Bozkurt (2026)**, *New Phytologist*, `10.1111/nph.71772` (`Colab-AllAtom-ProteinFolding` & `ipSAE_batch`)
- **Dunbrack (2025)**, *bioRxiv*, `10.1101/2025.02.10.637595` (`ipSAE` scoring & engine-specific calibration)
- **Basu & Wallner (2016)**, *PLOS ONE*, `10.1371/journal.pone.0161879` & **Lensink et al. (2020)**, *Proteins*, `10.1002/prot.25870` (DockQ / CAPRI geometric quality criteria)
- **Luu et al. (2019)**, *PNAS*, `10.1073/pnas.1818275116` (Native RaxB cleavage of proRaxX releasing 16-aa mature `RaxX`)
- **Wang et al. (2015)**, *Nature*, `10.1038/nature14858` (PDB `4Z63`); **Okuda et al. (2020)**, *PNAS*, `10.1073/pnas.1911553117` (PDB `6S6Q`); **Song et al. (2016)**, *Cell Research*, `10.1038/cr.2016.62` (PDB `5HYX`)
