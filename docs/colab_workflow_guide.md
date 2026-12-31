# Google Colab Workflow Guide — Module 1 (Kourelis et al. 2026 Suite)

This guide walks through running Module 1 end-to-end on **Google Colab (Google AI Pro)** using the patched notebooks from [Kourelis, Bentham, & Bozkurt (2026)](https://doi.org/10.1111/nph.71772) (`Colab-AllAtom-ProteinFolding`) in your shared Google Drive folder.

> **Google Drive Path Note (`<DRIVE_PROJECT_ROOT>`):**
> All `gdrive_folder` parameters are relative to your Google Drive root (`MyDrive/`), while `msa_folder` and `csv_path_override` take full `/content/drive/MyDrive/...` paths. If your project folder lives inside a subfolder (for example `MyDrive/projects/xa21_psyr_structure_prediction`), substitute `projects/xa21_psyr_structure_prediction` wherever `<PROJECT_REL>` appears below.

---

## Overview of Colab CSV Manifests (`data/manifests/`)

| File | Rows | Purpose | Runtime Tier |
|---|---:|---|---|
| `module0_msa_unique_chains.csv` | 21 | Deduplicated unique receptor ECDs & peptides for one-time MSA generation | **CPU only** (`MSA.ipynb`) |
| `smoke_test_2jobs.csv` | 2 | Pre-flight verification (`4Z63` positive control + `OsPSYR1_ECD + RaxX [TYS:2]`) | L4 / A100 / G4 |
| `module1_core_and_controls.csv` | 21 | **Stage 1**: 3 PDB calibration controls + 12 core sulfated/unsulfated pairs + 6 negative controls | L4 / A100 / G4 |
| `module1_ospsy_expansion.csv` | 20 | **Stage 2**: `OsPSYR1_ECD` & `OsPSYR2_ECD` × `OsPSY1b–OsPSY8` (`TYS:2`) + `XA21_ECD` × `OsPSY2/8` | L4 / A100 / G4 |
| `module1_all.csv` | 41 | Combined Stage 1 + Stage 2 (optional single-upload batch) | L4 / A100 / G4 |

> **Why are PDB controls (`4Z63`, `6S6Q`, `5HYX`) included — and which controls are literature-backed vs. inferred?**
> Dunbrack (2025, `10.1101/2025.02.10.637595`) demonstrated that optimal `ipSAE` thresholds vary across model architectures. `scripts/03_analyze_consensus.py` calibrates each engine using **literature-backed positive crystal structures** (`4Z63`, `6S6Q`, `5HYX` → $\tau_e^{\text{pos}}$) against the **literature-proven non-binder** (`XA21 + OsPSY1a_sY`, Luu et al. 2019 *PNAS* Fig. 2 → $\tau_e^{\text{neg,lit}}$) plus **inferred orthogonal-family negatives** (`PSK_sY` on `OsPSYR1`/`XA21` → $\tau_e^{\text{neg}}$). **Untested `D-sY` motif-stress decoys** (`RaxX_scrambled_sY`, `RGF1_sY` → $\tau_e^{\text{decoy}}$) and **unsulfated affinity-shift controls** (including `XA21 + RaxX_unsulf`, a documented ~200 nM binder in Luu et al. 2019 → `mean_delta_sulfation`) are reported separately rather than pooled into $\tau_e^{\text{neg}}$. Full provenance and citations are documented in [`docs/benchmark_and_provenance.md`](benchmark_and_provenance.md) Section 5.

---

## Patches Applied Directly to the Drive Notebooks

During smoke-testing on Google Colab, three upstream issues in the Kourelis notebooks were identified and patched directly in place across the Drive `.ipynb` files:

1. **Matplotlib backend crash in isolated `uv` venvs (`All 7 folding notebooks`)**: Colab exports `MPLBACKEND=module://matplotlib_inline.backend_inline`, which is unavailable inside `/opt/fold-venvs/*` and crashes `biotite`/`igraph`/`ipsae-batch`. Added `os.environ["MPLBACKEND"] = "Agg"` before batch execution and `ipsae-batch`.
2. **Precomputed MSAs silently ignored (`OpenDDE.ipynb` & `Protenix.ipynb`)**: Upstream passed `"--use_msa", "true" if (use_online and cfg["use_msa"]) else "false"`, causing precomputed-MSA runs (`use_online=False`) to run single-sequence (`N_msa = 1`). Fixed to `"--use_msa", "true" if cfg["use_msa"] else "false"`, which loads local staged `.a3m` files (`N_msa ≈ 13,500–13,900`) without triggering an online search.
3. **OpenDDE checkpoint download (`OpenDDE.ipynb`)**: Added an idempotent checkpoint download step pulling `checkpoints/v1/opendde.pt` (2.63 GB) from HuggingFace into `/content/opendde-data/checkpoint/opendde.pt` if not already present.
4. **`ipSAE_batch` on `TYS`-modified OpenDDE/Protenix outputs**: Because OpenDDE/Protenix expands each modified `TYS` residue into 16 atom tokens (`N_token > N_res`), `ipsae-batch --backend protenix` logs a dimension mismatch and writes 0 rows. No Colab workaround is needed: `src/xa21_psyr/parse_predictions.py` automatically computes exact residue-level Dunbrack `ipSAE` (both `d0res` and `d0chn`) directly from `*_full_data_sample_*.json` + `.cif` by mapping each residue (including `TYS`) to its single `CA` token.

---

## Step 1 — Precompute MSAs Once (CPU-Only, Zero GPU Credits)

1. Open **`MSA.ipynb`** in Google Colab on a standard **CPU runtime**.
2. In **Upload CSV and Mount Google Drive**:
   - Set `use_gdrive = True`
   - Set `gdrive_folder = "<PROJECT_REL>/results/MSA_Results"`
   - Set `csv_path_override = "/content/drive/MyDrive/<PROJECT_REL>/data/manifests/module0_msa_unique_chains.csv"`
3. In **Configure MSA Search, Retries & Optional Templates** (critical settings for leak-free PDB calibration):
   - `msa_mode = "env"` (UniRef30 + ColabFoldDB)
   - `pairing_mode = "none"` *(individual per-chain SHA-256 MSAs; bacterial RaxX and plant LRR-RKs do not share paired MSAs)*
   - **`fetch_afdb_templates = False`**
   - **`fetch_pdb_templates = False`** *(prevents crystal-structure template leakage into `4Z63`, `6S6Q`, and `5HYX` calibration jobs!)*
4. Run all cells and confirm `MSA_Results/msa_manifest.json` and `MSA_Results/individual/*.a3m` appear in Google Drive.

---

## Step 2 — 2-Job Pre-Flight Smoke Test (Before Longer GPU Runs)

Run **`data/manifests/smoke_test_2jobs.csv`** (`calib_4Z63_AtPSKR1_PSK_sY` and `core_OsPSYR1_RaxX_sY`) in **`OpenDDE.ipynb`** and **`Boltz2.ipynb`** first:

1. Select an **L4 (24 GB)**, **A100 (40/80 GB)**, or **G4** runtime (`OpenDDE.ipynb` requires L4 or newer due to `cuEquivariance` kernels; T4 is not supported for OpenDDE).
2. In **Upload CSV and Mount Google Drive**:
   - `use_gdrive = True`
   - `gdrive_folder = "<PROJECT_REL>/results/SmokeTest/Boltz2_Results"` (or `.../SmokeTest/OpenDDE_Results`)
   - `msa_folder = "/content/drive/MyDrive/<PROJECT_REL>/results/MSA_Results"`
   - `csv_path_override = "/content/drive/MyDrive/<PROJECT_REL>/data/manifests/smoke_test_2jobs.csv"`
3. In **Configure Prediction Parameters**:
   - `diffusion_samples = 3`
   - `enable_ipsae = True`
   - Leave `predict_affinity = False` in Boltz-2 (affinity head applies only to small-molecule ligands, not peptide chains).
4. **Verify before scaling up**:
   - Both jobs log `2 full-reuse` (and `N_msa` in the thousands for OpenDDE/Protenix, not `1`) without falling back to online MSA search.
   - `verify_tys_in_structure()` confirms authentic `TYS` sulfur atoms in output `.cif` files and `calib_4Z63` recovers `< 2.0 Å` crystal ligand Cα RMSD.

---

## Step 3 — Full Module 1 Multi-Engine Runs (CU-Budgeted Staged Plan)

To fit comfortably inside a **200 CU/month Google AI Pro** allowance (~75–115 CU on G4/A100 or ~35–60 CU on L4), run Module 1 in two waves using **`diffusion_samples = 3`**:

- **Stage 1 (`module1_core_and_controls.csv`, 21 jobs)**: Run across **4 core engines** (`Boltz-2`, `OpenDDE`, `Protenix-v2`, `OpenFold3`), keeping `IntelliFold-2` as an optional 5th tie-breaker engine.
- **Stage 2 (`module1_ospsy_expansion.csv`, 20 jobs)**: Run across the **top 2 best-calibrated engines** from Stage 1.

| Engine Notebook | Drive Output Folder (`gdrive_folder`) | Minimum GPU | Recommended Parameter Settings |
|---|---|---|---|
| **`Boltz2.ipynb`** | `<PROJECT_REL>/results/Module1/Boltz2_Results` | L4 / A100 *(T4 works)* | `recycling_steps=3`, `diffusion_samples=3`, `seed=42`, `enable_ipsae=True`, `skip_existing=True` |
| **`OpenDDE.ipynb`** | `<PROJECT_REL>/results/Module1/OpenDDE_Results` | **L4 / A100 / G4** *(no T4)* | `model_name="opendde_v1"`, `num_cycles=10`, `diffusion_samples=3`, `seeds="101"`, `autopurge=False`, `skip_existing=True` |
| **`Protenix.ipynb`** | `<PROJECT_REL>/results/Module1/Protenix_Results` | L4 / A100 / G4 | `model_name="protenix_base_default_v1.0.0"` *(Apache-2.0; ByteDance gated `protenix-v2.pt`)*, `num_cycles=10`, `diffusion_samples=3`, `seeds="101"`, `autopurge=False`, `skip_existing=True` |
| **`OpenFold3.ipynb`** | `<PROJECT_REL>/results/Module1/OpenFold3_Results` | L4 / A100 / G4 | `num_recycles=10`, `num_model_seeds=1`, `num_diffusion_samples=3`, `seeds="42"`, `enable_ipsae=True`, `skip_existing=True` |
| **`IntelliFold.ipynb`** *(optional 5th)* | `<PROJECT_REL>/results/Module1/IntelliFold_Results` | L4 / A100 / G4 | `seeds="42,43,44"`, `enable_ipsae=True`, `skip_existing=True` |

> **Compute-Unit Tips**:
> - **Disconnect immediately** (`Runtime → Disconnect and delete runtime`) when a batch finishes exporting to Drive.
> - **Batch all 21 jobs per engine in one session** to avoid repeating ~10 min cold-start installs/downloads.
> - **L4 (24 GB)** is typically ~1.5–2× cheaper in CUs per job than G4/A100 for our compact 636–751 aa ECD complexes, at slower wall-clock speed.
> - Keep **`autopurge = False`** in OpenDDE/Protenix so lower-confidence complexes (negative controls, binary `XA21 + RaxX`) retain coordinates for RMSD and polarity diagnostics.
> - Keeping `skip_existing = True` and `reuse_compile_cache = True` lets you resume any interrupted batch cleanly.

---

## Step 4 — Sync Results Back & Run Consensus Analysis

Place or sync the unpacked engine folders under `results/raw_predictions/`:
```text
results/raw_predictions/
├── Boltz2_Results/
├── OpenDDE_Results/
├── Protenix_Results/
├── OpenFold3_Results/
└── IntelliFold_Results/  # optional
```

Then run:
```bash
.venv/bin/python scripts/03_analyze_consensus.py --results-dir results/raw_predictions
```
The script empirically calibrates each engine on `4Z63`, `6S6Q`, and `5HYX` vs. the negative controls, computes direct CA-token `ipSAE` whenever `ipsae-batch` skips `TYS`-modified outputs, assigns **Tier 1 / Tier 2 / Tier 3** robustness classifications for every receptor–ligand pair, exports per-residue contact-occupancy barcodes (`f_ij` mapped to full-length receptor coordinates), and writes ChimeraX `.cxc` multi-engine overlay scripts.
