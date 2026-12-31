"""Publication-ready matplotlib/seaborn figures and ChimeraX (.cxc) overlay script generators."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ENGINE_COLORS = {
    "boltz2": "#1b9e77",
    "openfold3": "#d95f02",
    "protenix": "#7570b3",
    "intellifold": "#e7298a",
    "opendde": "#66a61e",
    "esmfold2": "#e6ab02",
    "chai1": "#a6761d",
}


def plot_calibration_strip(
    best_scores_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot per-engine empirical calibration separating literature-backed positives, proven/orthogonal
    negatives, untested D-sY motif-stress decoys, and unsulfated affinity-shift controls."""
    sub = best_scores_df.copy()

    def _plot_cat(r: pd.Series) -> str | None:
        ev = str(r.get("control_evidence", ""))
        grp = str(r.get("group", ""))
        if ev == "literature_positive_pdb" or grp == "pdb_calibration":
            return "PDB Positive (Lit.)"
        if ev in ("literature_negative_nonbinder", "inferred_negative_orthogonal_family") or (
            r.get("jobname") == "core_XA21_OsPSY1a_sY"
        ):
            return "Proven / Orthogonal Neg."
        if ev == "inferred_decoy_motif_stress" or grp == "negative_control":
            return "Untested D-sY Decoys"
        if grp == "core_unsulfated":
            return "Unsulfated (Weak / Shift)"
        return None

    sub["calib_group"] = sub.apply(_plot_cat, axis=1)
    sub = sub.dropna(subset=["calib_group"])
    if sub.empty:
        return

    engines = sorted(calib_df["engine"].unique())
    fig, ax = plt.subplots(figsize=(max(7.2, 2.1 * len(engines)), 4.8), dpi=200)
    palette = {
        "PDB Positive (Lit.)": "#1b9e77",
        "Proven / Orthogonal Neg.": "#d95f02",
        "Untested D-sY Decoys": "#e6ab02",
        "Unsulfated (Weak / Shift)": "#7570b3",
    }
    hue_order = [k for k in palette if k in set(sub["calib_group"])]
    sns.stripplot(
        data=sub,
        x="engine",
        y="ipSAE",
        hue="calib_group",
        order=engines,
        hue_order=hue_order,
        palette=palette,
        dodge=True,
        size=7.5,
        alpha=0.88,
        ax=ax,
    )
    for idx, eng in enumerate(engines):
        row = calib_df[calib_df["engine"] == eng].iloc[0]
        if np.isfinite(row.get("tau_pos", float("nan"))):
            ax.hlines(row["tau_pos"], idx - 0.38, idx + 0.38, colors="#1b9e77", linestyles="--", linewidth=1.6)
        if np.isfinite(row.get("tau_neg", float("nan"))):
            ax.hlines(row["tau_neg"], idx - 0.38, idx + 0.38, colors="#d95f02", linestyles=":", linewidth=1.6)

    ax.set_ylim(-0.02, 1.05)
    ax.set_ylabel("Top-ranked ipSAE")
    ax.set_xlabel("Structure Prediction Engine")
    ax.set_title("Per-Engine Empirical Calibration (Literature-Backed vs. Inferred Controls)")
    ax.legend(title="Control Category", frameon=True, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8)
    sns.despine(ax=ax)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_consensus_heatmap(
    consensus_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Plot Receptor x Ligand consensus ipSAE heatmap annotated with mean +- SD and engine pass ratio."""
    sub = consensus_df[consensus_df["group"].isin(["core_sulfated", "core_unsulfated", "ospsy_expansion", "negative_control"])].copy()
    if sub.empty:
        return
    sub["lig_label"] = sub.apply(
        lambda r: f"{r['ligand']} ({'sY' if r['sulfated'] else 'Y'})", axis=1
    )
    piv_val = sub.pivot_table(index="receptor", columns="lig_label", values="mean_ipSAE", aggfunc="first")
    piv_txt = sub.pivot_table(
        index="receptor",
        columns="lig_label",
        values="cell_annotation",
        aggfunc="first",
    )

    fig_w = max(8.0, 0.95 * piv_val.shape[1] + 2.2)
    fig_h = max(3.6, 1.15 * piv_val.shape[0] + 1.6)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
    sns.heatmap(
        piv_val,
        annot=piv_txt,
        fmt="",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.6,
        linecolor="#ffffff",
        cbar_kws={"label": "Cross-engine mean ipSAE"},
        annot_kws={"fontsize": 7.5},
        ax=ax,
    )
    ax.set_title("Module 1 Multi-Engine Consensus Matrix (mean ± SD ipSAE | k/E pass | Tier)")
    ax.set_xlabel("Peptide Ligand")
    ax.set_ylabel("Receptor ECD")
    plt.xticks(rotation=38, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=9)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_contact_barcode(
    contact_df: pd.DataFrame,
    title: str,
    out_path: Path,
    min_occupancy: float = 0.2,
) -> None:
    """Plot per-residue contact occupancy f_ij (Receptor full-length residues x Ligand positions)."""
    sub = contact_df[contact_df["occupancy"] >= min_occupancy].copy()
    if sub.empty:
        return
    sub["rec_label"] = sub.apply(lambda r: f"{r['rec_resname']}{r['rec_resnum']}", axis=1)
    piv = sub.pivot_table(index="lig_pos", columns="rec_label", values="occupancy", fill_value=0.0)
    # Sort receptor columns numerically by residue index
    col_order = sorted(piv.columns, key=lambda s: int("".join(ch for ch in s if ch.isdigit())))
    piv = piv[col_order]

    fig_w = max(7.5, 0.42 * len(col_order) + 2.0)
    fig_h = max(3.5, 0.35 * len(piv.index) + 1.8)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=200)
    sns.heatmap(
        piv,
        cmap="mako_r",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.4,
        linecolor="#eeeeee",
        cbar_kws={"label": "Cross-model contact occupancy f_ij"},
        ax=ax,
    )
    ax.set_title(title)
    ax.set_xlabel("Receptor Residue (full-length numbering)")
    ax.set_ylabel("Peptide Position (1-based)")
    plt.xticks(rotation=55, ha="right", fontsize=7.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def write_chimerax_overlay(
    jobname: str,
    engine_to_cif: dict[str, Path],
    out_cxc: Path,
    highlight_receptor_res: list[int] | None = None,
) -> None:
    """Write a ChimeraX (.cxc) script overlaying top structures across engines aligned on chain A."""
    lines = [
        f"# Auto-generated multi-engine overlay for {jobname}",
        "set bgColor white",
        "lighting soft",
        "graphics silhouettes true",
        "",
    ]
    ordered = sorted(engine_to_cif.items())
    for idx, (eng, cpath) in enumerate(ordered, start=1):
        color = ENGINE_COLORS.get(eng.lower(), "#444444")
        lines.append(f'open "{cpath}" # model #{idx} ({eng})')
        lines.append(f"color #{idx}/A #d9dee3")
        lines.append(f"color #{idx}/B {color}")
        if idx > 1:
            lines.append(f"matchmaker #{idx}/A to #1/A")
        lines.append(f"show #{idx}/B:TYS atoms")
        lines.append(f"style #{idx}/B:TYS stick")
        lines.append("")

    if highlight_receptor_res:
        res_spec = ",".join(str(r) for r in highlight_receptor_res)
        lines.append(f"# Highlight predicted pocket / motif residues on reference receptor (#1)")
        lines.append(f"show #1/A:{res_spec} atoms")
        lines.append(f"style #1/A:{res_spec} stick")
        lines.append(f"color #1/A:{res_spec} #d95f02")
    lines.extend(["view #1/B pad 0.25", ""])

    out_cxc.parent.mkdir(parents=True, exist_ok=True)
    out_cxc.write_text("\n".join(lines), encoding="utf-8")
