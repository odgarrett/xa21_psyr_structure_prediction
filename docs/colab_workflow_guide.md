# Google Colab Workflow Guide — Module 1 (Kourelis et al. 2026 Suite)

This guide walks through running Module 1 end-to-end on **Google Colab (Google AI Pro)** using the notebooks from [Kourelis, Bentham, & Bozkurt (2026)](https://doi.org/10.1111/nph.71772) (`Colab-AllAtom-ProteinFolding`) in your shared Google Drive folder.

---

## Overview of Colab CSV Manifests (`data/manifests/`)

| File | Rows | Purpose | Runtime Tier |
|---|---:|---|---|
| `module0_msa_unique_chains.csv` | 21 | Deduplicated unique receptor ECDs & peptides for one-time MSA generation | **CPU only** (`MSA.ipynb`) |
| `smoke_test_2jobs.csv` | 2 | Pre-flight verification (`4Z63` positive control + `OsPSYR1_ECD + RaxX [TYS:2]`) | L4 / A100 (~3–5 min) |
| `module1_core_and_controls.csv` | 21 | **Wave 1A**: 3 PDB calibration controls + 12 core sulfated/unsulfated pairs + 6 negative controls | L4 / A100 |
| `module1_ospsy_expansion.csv` | 20 | **Wave 1B**: `OsPSYR1_ECD` & `OsPSYR2_ECD` × `OsPSY1b–OsPSY8` (`TYS:2`) + `XA21_ECD` × `OsPSY2/8` | L4 / A100 |
| `module1_all.csv` | 41 | Combined Wave 1A + Wave 1B (optional single-upload batch) | A100 recommended |

> **Why are PDB controls (`4Z63`, `6S6Q`, `5HYX`) included in `module1_core_and_controls.csv`?**
> Dunbrack (2025, `10.1101/2025.02.10.637595`) demonstrated that optimal `ipSAE` thresholds vary across model architectures (e.g., Boltz-2 vs. AF3-family models). Including three experimental binary plant LRR-RK–sulfopeptide crystal structures (`4Z63` AtPSKR1–PSK with 2×`TYS`, `6S6Q` AtGSO1–CIF2 with 1×`TYS`, and `5HYX` AtRGI3–RGF1 defining the RxGG sTyr pocket) alongside six negative controls allows `scripts/03_analyze_consensus.py` to empirically calibrate per-engine thresholds ($\tau_e^{\text{pos}}$, $\tau_e^{\text{neg}}$) and verify CAPRI `L-RMSD` accuracy. Full programmatic retrieval logs and caveats (including `5HYX`'s crystal `PTR`/`HZP` vs. native `TYS:2;HYP:10`) are documented in [`docs/benchmark_and_provenance.md`](benchmark_and_provenance.md).

---

## Step 1 — Precompute MSAs Once (CPU-Only, Zero GPU Credits)

1. Open **`MSA.ipynb`** in Google Colab on a standard **CPU runtime**.
2. In **Cell 1**:
   - Set `use_gdrive = True`
   - Set `gdrive_folder = "xa21_psyr_structure_prediction/results/MSA_Results"`
   - Either upload **`data/manifests/module0_msa_unique_chains.csv`** or set:
     `csv_path_override = "/content/drive/MyDrive/xa21_psyr_structure_prediction/data/manifests/module0_msa_unique_chains.csv"`
3. In **Cell 4** (critical settings for leak-free PDB calibration):
   - `msa_mode = "env"` (UniRef30 + ColabFoldDB)
   - `pairing_mode = "none"` *(individual per-chain SHA-256 MSAs; bacterial RaxX and plant LRR-RKs do not share paired MSAs)*
   - **`fetch_afdb_templates = False`**
   - **`fetch_pdb_templates = False`** *(prevents crystal-structure template leakage into `4Z63`, `6S6Q`, and `5HYX` calibration jobs!)*
4. Run all cells and confirm `MSA_Results/msa_manifest.json` and `MSA_Results/individual/*.a3m` appear in Google Drive.

---

## Step 2 — 2-Job Pre-Flight Smoke Test (Before Longer GPU Runs)

Run **`data/manifests/smoke_test_2jobs.csv`** (`calib_4Z63_AtPSKR1_PSK_sY` and `core_OsPSYR1_RaxX_sY`) in **`Boltz2.ipynb`** and **`OpenDDE.ipynb`** first:

1. Select an **L4 (24 GB)** or **A100 (40/80 GB)** runtime (note: `OpenDDE.ipynb` requires L4 or newer due to `cuEquivariance` kernels; T4 is not supported for OpenDDE).
2. In **Cell 1**:
   - `use_gdrive = True`
   - `gdrive_folder = "xa21_psyr_structure_prediction/results/SmokeTest/Boltz2_Results"` (and `.../SmokeTest/OpenDDE_Results`)
   - `msa_folder = "/content/drive/MyDrive/xa21_psyr_structure_prediction/results/MSA_Results"`
   - `csv_path_override = "/content/drive/MyDrive/xa21_psyr_structure_prediction/data/manifests/smoke_test_2jobs.csv"`
3. In **Cell 4**:
   - `enable_ipsae = True`
   - `diffusion_samples = 3` (or `5` for OpenDDE default)
   - Leave `predict_affinity = False` in Boltz-2 (affinity head applies only to small-molecule ligands, not peptide chains).
4. **Verify before scaling up**:
   - Both jobs complete cleanly without falling back to online MSA search.
   - `ipSAE_batch` produces summary CSVs in the Drive output folder.
   - Check back in so we can verify via `verify_tys_in_structure()` that `TYS` sulfate atoms are present in the output `.cif` files and that `03_analyze_consensus.py` parses both engines cleanly!

---

## Step 3 — Full Module 1 Multi-Engine Runs (5-Engine Consensus Panel)

Once the smoke test passes, run **`module1_core_and_controls.csv`** (21 jobs — Wave 1A) first, followed by **`module1_ospsy_expansion.csv`** (20 jobs — Wave 1B), across the **5 consensus engines** (pointing `msa_folder` to `/content/drive/MyDrive/xa21_psyr_structure_prediction/results/MSA_Results` and `csv_path_override` to `/content/drive/MyDrive/xa21_psyr_structure_prediction/data/manifests/module1_core_and_controls.csv`):

| Engine Notebook | Drive Output Folder (`gdrive_folder`) | Minimum GPU | Recommended Cell 4 Settings |
|---|---|---|---|
| **`Boltz2.ipynb`** | `xa21_psyr_structure_prediction/results/Module1/Boltz2_Results` | L4 / A100 *(T4 works)* | `recycling_steps=3`, `diffusion_samples=5`, `seed=42`, `enable_ipsae=True`, `skip_existing=True` |
| **`OpenFold3.ipynb`** | `xa21_psyr_structure_prediction/results/Module1/OpenFold3_Results` | L4 / A100 | `num_recycles=10`, `num_model_seeds=1`, `num_diffusion_samples=5`, `seeds="42"`, `enable_ipsae=True`, `skip_existing=True` |
| **`Protenix.ipynb`** | `xa21_psyr_structure_prediction/results/Module1/Protenix_Results` | L4 / A100 | `model_name="protenix-v2"`, `diffusion_samples=5`, `enable_ipsae=True`, `skip_existing=True` |
| **`IntelliFold.ipynb`** | `xa21_psyr_structure_prediction/results/Module1/IntelliFold_Results` | L4 / A100 | `seeds="42,43,44"`, `enable_ipsae=True`, `skip_existing=True` |
| **`OpenDDE.ipynb`** | `xa21_psyr_structure_prediction/results/Module1/OpenDDE_Results` | **L4 / A100** *(no T4)* | `model_name="opendde_v1"`, `num_cycles=10`, `diffusion_samples=5`, `seeds="101"`, `autopurge=False`, `enable_ipsae=True`, `skip_existing=True` |

> **Important `OpenDDE` Setting**: Keep **`autopurge = False`** so coordinates of lower-confidence complexes (including negative controls and binary `XA21 + RaxX` if low-confidence) are preserved for inter-engine RMSD and polarity diagnostics!
>
> **Resuming Interrupted Colab Sessions**: Keeping `skip_existing = True` and `reuse_compile_cache = True` lets you resume any interrupted batch from the exact job where Colab disconnected without re-running completed structures.
>
> **Optional Engines**: Because `03_analyze_consensus.py` is engine-agnostic, you can also run **`ESMFold2.ipynb`** (L4/A100+) or **`Chai1.ipynb`** on the exact same CSVs and drop their output folders alongside the five above.

---

## Step 4 — Sync Results Back & Run Consensus Analysis

Place or sync the engine folders under `results/raw_predictions/`:
```text
results/raw_predictions/
├── Boltz2_Results/
├── OpenFold3_Results/
├── Protenix_Results/
├── IntelliFold_Results/
└── OpenDDE_Results/
```

Then run:
```bash
.venv/bin/python scripts/03_analyze_consensus.py --results-dir results/raw_predictions
```
The script will empirically calibrate each engine on `4Z63`, `6S6Q`, and `5HYX` vs. the negative controls, assign **Tier 1 / Tier 2 / Tier 3** robustness classifications for every receptor–ligand pair, export per-residue contact-occupancy barcodes (`f_ij` mapped to full-length receptor coordinates), and write ChimeraX `.cxc` multi-engine overlay scripts.
