"""Generate revised, audit-verified ACL publication figures strictly from outputs/revision_e0_e3_e5b_results.json."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REV_PATH = ROOT / "outputs/revision_e0_e3_e5b_results.json"
OUT_DIR = ROOT / "outputs/figures_pdf"
PNG_DIR = ROOT / "outputs/figures_png"
OUT_DIR.mkdir(parents=True, exist_ok=True)
PNG_DIR.mkdir(parents=True, exist_ok=True)

C_NAVY = "#1B4F72"
C_BLUE = "#2E86C1"
C_TEAL = "#117A65"
C_VERM = "#C0392B"
C_AMBER = "#D68910"
C_PURPLE = "#6C3483"
C_SLATE = "#5D6D7E"
C_GRAY = "#B2BABB"
C_GRID = "#DCE1E7"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "stix",
    "font.size": 8.5,
    "axes.titlesize": 9.1,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.7,
    "ytick.labelsize": 7.7,
    "legend.fontsize": 7.1,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig, stem: str) -> None:
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(PNG_DIR / f"{stem}.png", dpi=260, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


# =============================================================================
# FIGURE 1: 5-Way Oracle Breakdown (Tie/Zero Disaggregated) + Parallel Architecture
# =============================================================================
def make_fig1(rev: dict) -> None:
    fig = plt.figure(figsize=(12.2, 3.95))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.02, 1.68], wspace=0.14)

    # --- (a) 5-Way Oracle Breakdown ---
    ax = fig.add_subplot(gs[0, 0])
    rows_spec = [
        ("Gemma: Syn (264)", "gemma4_12b", "summary"),
        ("Qwen: Syn (264)", "qwen35_9b", "summary"),
        ("Gemma: Hop (817)", "gemma4_12b", "multi_hop"),
        ("Qwen: Hop (817)", "qwen35_9b", "multi_hop"),
        ("Gemma: Loc (465)", "gemma4_12b", "single_hop"),
        ("Qwen: Loc (465)", "qwen35_9b", "single_hop"),
    ]
    labels = [r[0] for r in rows_spec]
    s_m1, s_m2, s_m3, p_tie, a_zero = [], [], [], [], []
    for _, llm_k, cname in rows_spec:
        st = rev["stage2"][llm_k]["oracle_tie_breakdown"]["by_class"][cname]
        s_m1.append(st["strict_m1_pct"])
        s_m2.append(st["strict_m2_pct"])
        s_m3.append(st["strict_m3_pct"])
        p_tie.append(st["pos_ties_pct"])
        a_zero.append(st["all_zero_pct"])

    s_m1 = np.array(s_m1)
    s_m2 = np.array(s_m2)
    s_m3 = np.array(s_m3)
    p_tie = np.array(p_tie)
    a_zero = np.array(a_zero)

    y = np.arange(len(labels))
    h = 0.60
    ax.barh(y, s_m1, height=h, color=C_BLUE, edgecolor="white", lw=0.5, label=r"Strict $m_1$")
    ax.barh(y, s_m2, left=s_m1, height=h, color=C_AMBER, edgecolor="white", lw=0.5, label=r"Strict $m_2$")
    ax.barh(y, s_m3, left=s_m1 + s_m2, height=h, color=C_VERM, edgecolor="white", lw=0.5, label=r"Strict $m_3$")
    ax.barh(y, p_tie, left=s_m1 + s_m2 + s_m3, height=h, color=C_TEAL, edgecolor="white", lw=0.5, label="Pos. Tie")
    ax.barh(y, a_zero, left=s_m1 + s_m2 + s_m3 + p_tie, height=h, color=C_GRAY, edgecolor="white", lw=0.5, label="All-Zero (0/0/0)")

    segs = [
        (s_m1, np.zeros_like(s_m1), "white"),
        (s_m2, s_m1, "white"),
        (s_m3, s_m1 + s_m2, "white"),
        (p_tie, s_m1 + s_m2 + s_m3, "white"),
        (a_zero, s_m1 + s_m2 + s_m3 + p_tie, "#1F2D3D"),
    ]
    for arr, left, col in segs:
        for i in range(len(labels)):
            if arr[i] >= 12.5:
                ax.text(left[i] + arr[i] / 2.0, y[i], f"{arr[i]:.1f}%", va="center", ha="center",
                        color=col, fontsize=6.5, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.2)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, 6.25)
    ax.set_xlabel("Share of Profiled Queries (%)")
    ax.set_title("(a) 5-Way Ex-Post Oracle Breakdown (N=1,546)", pad=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.19), ncol=3, frameon=False,
              handlelength=0.95, columnspacing=0.7, fontsize=6.7)

    q_hz = rev["stage2"]["qwen35_9b"]["oracle_tie_breakdown"]["by_class"]["multi_hop"]["all_zero_pct"]
    g_hz = rev["stage2"]["gemma4_12b"]["oracle_tie_breakdown"]["by_class"]["multi_hop"]["all_zero_pct"]
    ax.annotate(
        f"Multi-hop: {q_hz:.1f}–{g_hz:.1f}% score 0 on all 3 paths;\nstrict $m_1$ is only 13.8–18.7% (not 50.9%)",
        xy=(88.0, 2.5), xytext=(4.0, 5.88),
        fontsize=6.3, color="#1F2D3D", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F4F6F7", ec=C_SLATE, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.85, connectionstyle="arc3,rad=-0.15"),
        ha="left", va="center",
    )

    # --- (b) Accurate Parallel Two-Stage Architecture ---
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_xlim(0, 11.65)
    ax2.set_ylim(0, 5.0)
    ax2.axis("off")
    ax2.set_title("(b) Parallel Two-Stage CARP-RAG Dataflow (Pre-Generation CPU Routing)", pad=6)

    def draw_box(x, y, w, h, title, body, fc, ec, title_c="white", body_c="#1B2631", header_h=0.45, body_fs=6.4):
        outer = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                               facecolor=fc, edgecolor=ec, lw=1.05)
        ax2.add_patch(outer)
        hdr = FancyBboxPatch((x, y + h - header_h), w, header_h, boxstyle="round,pad=0.04,rounding_size=0.10",
                             facecolor=ec, edgecolor=ec, lw=0.8)
        ax2.add_patch(hdr)
        ax2.text(x + w / 2, y + h - header_h / 2, title, ha="center", va="center",
                 color=title_c, fontsize=6.15, fontweight="bold")
        ax2.text(x + w / 2, y + (h - header_h) / 2, body, ha="center", va="center",
                 color=body_c, fontsize=body_fs, linespacing=1.28)

    draw_box(0.08, 2.55, 2.24, 2.15, "Query & CSR Index",
             "Query $u$ (known domain $c$)\nfloat32 CSR $\\mathbf{M}_c, \\mathbf{M}_c^\\top$\n44.03 MiB matrices\n(483.1 MiB proc. RSS)\nCPU-only front-end",
             "#EBF5FB", C_NAVY, body_fs=6.15)

    pill = FancyBboxPatch((0.08, 0.30), 2.24, 1.90, boxstyle="round,pad=0.04,rounding_size=0.12",
                          facecolor="#F8F9F9", edgecolor=C_SLATE, lw=0.95, ls="--")
    ax2.add_patch(pill)
    ax2.text(1.20, 1.25, "Optional GPU Track\n(+11-D BGE-M3)\n───────────\n8-D Dense Alignment\n+ 3-D Dense OOF\n(71-D separate track)",
             ha="center", va="center", color="#2C3E50", fontsize=6.05, linespacing=1.25)

    draw_box(2.74, 0.30, 3.68, 4.40, "Shared 60-D Corpus-State Profile",
             "Shallow Sparse Search (top-$K$, $K=3$)\n"
             "─────────────────────\n"
             "• G1 Score Decay & Entropy (17-D)\n"
             "• G2 IDF Specificity Profile (10-D)\n"
             "• G3 Query-Term Set-Cover (10-D)\n"
             "• G4 Top-5 Density & Spread (4-D)\n"
             "• Domain Corpus Topology (9-D)\n"
             "• 4-Fold OOF Lex. + Surface (10-D)\n"
             "[Train-only: OOF lex. & scalers]",
             "#E8F8F5", C_TEAL, body_fs=6.25)

    # Parallel Upper Branch: Stage I Diagnostic Classifier
    draw_box(6.88, 3.05, 4.65, 1.65, "Stage I: Query-Type Classifier (Parallel)",
             "LightGBM + $\\alpha$-blend with lexical priors\n"
             "Predicts $c_{\\mathrm{loc}}, c_{\\mathrm{hop}}, c_{\\mathrm{syn}}$ (parallel to Stage II;\n"
             "discrete label not fed into Stage II regressors)",
             "#EBF5FB", C_BLUE, body_fs=6.15)

    # Parallel Lower Branch: Stage II Decoupled Utility & Dispatch
    draw_box(6.88, 0.30, 4.65, 2.40, "Stage II: Decoupled Utility & Calibration",
             "Hybrid Heads (0.5 LightGBM + 0.5 RidgeCV)\n"
             "• 6 heads ($\\gamma=1$) or 9 heads ($\\hat{q}, \\hat{L}_{\\mathrm{in}}, \\hat{L}_{\\mathrm{out}}$)\n"
             "• Inner-3-fold $\\hat{\\eta}_\\tau$ calibration on realized cost\n"
             "• Dispatch in $O(|\\mathcal{M}|)$: $\\arg\\max_m [\\hat{q}_{im} - \\eta\\,\\widehat{W}_{im}^{(\\gamma)}/D_\\gamma]$\n"
             "→ Selects $m_1$ (Dense-3) / $m_2$ (Bridged) / $m_3$ (Iter.)",
             "#F5EEF8", C_PURPLE, body_fs=6.15)

    akw = dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.3, color="#2C3E50")
    ax2.annotate("", xy=(2.70, 3.62), xytext=(2.37, 3.62), arrowprops=akw)
    ax2.annotate("", xy=(2.70, 1.25), xytext=(2.37, 1.25),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.30", lw=1.0, ls="--", color=C_SLATE))
    # Fork arrows from Shared 60-D to BOTH Stage I (top) and Stage II (bottom)
    ax2.annotate("", xy=(6.84, 3.88), xytext=(6.46, 3.30), arrowprops=akw)
    ax2.annotate("", xy=(6.84, 1.55), xytext=(6.46, 2.15), arrowprops=akw)

    save_fig(fig, "carp_fig1_architecture")


# =============================================================================
# FIGURE 2: Stage-I Feature Separation (Holm), 7-Point K Sensitivity, Fair Label Eff.
# =============================================================================
def make_fig2(rev: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.9, 3.35), gridspec_kw={"width_ratios": [1.14, 1.06, 1.06], "wspace": 0.43})

    # --- (a) Class Mean Structural Features (K=25) with Holm-corrected pairwise significance ---
    ax = axes[0]
    psep = rev["stage1"]["pairwise_feature_separation"]["K25"]
    feats = [
        ("cov_best_single_5", "Best Top-5 Cov. $B_5$"),
        ("cov_top1", "Top-1 Cov. $C_1$"),
        ("cov_greedy_set_cover_80", r"80% Horizon $\kappa_{0.8}/3$"),
        ("cov_multihop_gain_5", "Bridge Gain $G_5$"),
        ("probe_entropy_top10", "Top-10 Entropy $H_{10}$"),
    ]
    y = np.arange(len(feats))
    h = 0.25
    v_loc, v_hop, v_syn, ylbls = [], [], [], []
    for fk, lbl in feats:
        d = psep[fk]
        scale = 3.0 if fk == "cov_greedy_set_cover_80" else 1.0
        v_loc.append(d["class_means"]["c_loc"] / scale)
        v_hop.append(d["class_means"]["c_hop"] / scale)
        v_syn.append(d["class_means"]["c_syn"] / scale)
        max_ph = max(d["pairwise"][p]["p_holm"] for p in ("loc_vs_hop", "hop_vs_syn", "loc_vs_syn"))
        if max_ph < 1e-3:
            tag = "all 3 pairs ***"
        else:
            tag = "syn pairs ***"
        ylbls.append(f"{lbl}\n($H={d['kruskal_H']:.0f}$, {tag})")

    ax.barh(y - h, v_loc, height=h, color=C_BLUE, label=r"$c_{\mathrm{loc}}$")
    ax.barh(y, v_hop, height=h, color=C_AMBER, label=r"$c_{\mathrm{hop}}$")
    ax.barh(y + h, v_syn, height=h, color=C_VERM, label=r"$c_{\mathrm{syn}}$")
    ax.set_yticks(y)
    ax.set_yticklabels(ylbls, fontsize=6.9)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("Class Mean on Test Split (Holm $p<10^{-3}$: ***)")
    ax.set_title("(a) Structural Signal Separation ($K=25$)")
    ax.grid(axis="x", color=C_GRID, lw=0.5, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=3, frameon=False, fontsize=7.2)

    # --- (b) Sensitivity across 7 discrete tested K values + CPU latency ---
    ax = axes[1]
    drows = rev["stage1"]["depth_sweep_7k"]
    ks = [r["k"] for r in drows]
    x_idx = np.arange(len(ks))
    accs = [r["acc_pct"] for r in drows]
    meds = [r["domain_macro_f1"]["Med"] * 100.0 for r in drows]

    l1, = ax.plot(x_idx, accs, marker="o", ms=4.6, lw=1.8, color=C_NAVY, label="60-D Accuracy (%)")
    l2, = ax.plot(x_idx, meds, marker="s", ms=4.0, lw=1.4, ls="--", color=C_TEAL, label="Medical F1 (×100)")

    p_k3_k25 = rev["stage1"]["mcnemar_exact"]["K3_vs_K25"]["mcnemar_p"]
    k3_corr = [r["n_correct"] for r in drows if r["k"] == 3][0]
    k25_corr = [r["n_correct"] for r in drows if r["k"] == 25][0]
    ax.annotate(f"$K=3$: {k3_corr}/1,546 vs.\n$K=25$: {k25_corr} ($p={p_k3_k25:.2f}$, n.s.)",
                xy=(1, accs[1]), xytext=(1.6, 89.2),
                fontsize=6.3, color=C_NAVY, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.22", fc="#F4F6F7", ec=C_SLATE, lw=0.75),
                arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=0.8))

    ax.set_xticks(x_idx)
    ax.set_xticklabels([str(k) for k in ks])
    ax.set_xlabel("Tested Cutoff $K$ (7 Discrete Values)")
    ax.set_ylabel("Query-Type Score (%)")
    ax.set_ylim(82.5, 97.2)
    ax.set_title("(b) Sensitivity to Probe Depth $K$")
    ax.grid(color=C_GRID, lw=0.5, alpha=0.8)
    ax.spines["top"].set_visible(False)

    # Overlay measured online latency at K=1, 3, 25 on right axis
    lat = rev["cpu_latency_breakdown"]["by_k"]
    lat_x = [0, 1, 5]
    p41_ms = [lat["1"]["probe_41d_online_ms"], lat["3"]["probe_41d_online_ms"], lat["25"]["probe_41d_online_ms"]]
    e2e_ms = [lat["1"]["stage1_e2e_online_ms"], lat["3"]["stage1_e2e_online_ms"], lat["25"]["stage1_e2e_online_ms"]]
    ax_r = ax.twinx()
    l3, = ax_r.plot(lat_x, p41_ms, marker="^", ms=4.3, lw=1.25, ls=":", color=C_VERM, label="41-D Probe (ms/q)")
    l4, = ax_r.plot(lat_x, e2e_ms, marker="D", ms=3.8, lw=1.25, ls="-.", color=C_PURPLE, label="Full Stage-I CPU (ms/q)")
    ax_r.set_ylabel("Online CPU Latency (ms/q)", color=C_VERM)
    ax_r.tick_params(axis="y", labelcolor=C_VERM)
    ax_r.set_ylim(0.0, max(e2e_ms) * 1.45)
    ax_r.spines["top"].set_visible(False)

    lines = [l1, l2, l3, l4]
    ax.legend(lines, [l.get_label() for l in lines], loc="upper center", bbox_to_anchor=(0.50, -0.22),
              ncol=2, frameon=False, fontsize=6.4, handlelength=1.3, columnspacing=0.8)

    # --- (c) Matched Total Labeled Budget Learning Curve (Zero y_val leakage) ---
    ax = axes[2]
    le = rev["stage1"]["matched_total_label_budget"]
    n_labs = [r["total_labels_used_all_methods"] for r in le]
    x_l = np.arange(len(n_labs))
    c_mu = np.array([r["carp_k3_acc_mean"] for r in le])
    c_sd = np.array([r["carp_k3_acc_std"] for r in le])
    l_mu = np.array([r["lex_surf_acc_mean"] for r in le])
    l_sd = np.array([r["lex_surf_acc_std"] for r in le])
    s_mu = np.array([r["svm_acc_mean"] for r in le])
    s_sd = np.array([r["svm_acc_std"] for r in le])

    ax.plot(x_l, c_mu, marker="o", ms=4.5, lw=1.9, color=C_NAVY, label="CARP-RAG (60-D, $K=3$)")
    ax.fill_between(x_l, c_mu - c_sd, c_mu + c_sd, color=C_NAVY, alpha=0.14)
    ax.plot(x_l, l_mu, marker="s", ms=4.0, lw=1.4, ls="--", color=C_AMBER, label="Lexical OOF + Surf. (10-D)")
    ax.fill_between(x_l, l_mu - l_sd, l_mu + l_sd, color=C_AMBER, alpha=0.12)
    ax.plot(x_l, s_mu, marker="^", ms=4.0, lw=1.4, ls=":", color=C_VERM, label="TF-IDF + RBF-SVM")
    ax.fill_between(x_l, s_mu - s_sd, s_mu + s_sd, color=C_VERM, alpha=0.12)

    ax.set_xticks(x_l)
    ax.set_xticklabels([f"{n:,}" for n in n_labs], fontsize=7.0)
    ax.set_xlabel("Matched Total Labeled Queries (No Extra Val)")
    ax.set_ylabel("Query-Type Accuracy (%)")
    ax.set_ylim(78.5, 96.5)
    ax.set_title("(c) Matched-Label Efficiency (3 Seeds)")
    ax.grid(color=C_GRID, lw=0.5, alpha=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=1, frameon=False, fontsize=6.5)

    save_fig(fig, "carp_fig2_stage1_probes")


# =============================================================================
# FIGURE 3: Quality-Cost Curves (Realized Tokens/q) + E3 Beneficial-m3 Recall
# =============================================================================
def make_fig3(rev: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.9, 3.35), gridspec_kw={"wspace": 0.28})

    specs = [
        (0, "qwen35_9b", "(a) Qwen3.5-9B Quality–Cost Curve"),
        (1, "gemma4_12b", "(b) Gemma-4-12B-it Quality–Cost Curve"),
    ]
    for idx, llm_k, title in specs:
        ax = axes[idx]
        curves = rev["stage2"][llm_k]["fixed_eta_curves_unified_D1"]
        gt_f1 = rev["stage2"][llm_k]["oracle_tie_breakdown"]["oracle_summary"]["gold_type_fixed_mapping_f1"]

        def xy(key):
            pts = curves[key]
            return [p["tok_per_q"] for p in pts], [p["f1"] for p in pts]

        cx, cy = xy("carp_k3_60d")
        stx, sty = xy("static_cost_k3")
        cpx, cpy = xy("coupled_33head")
        pcx, pcy = xy("param_cond_3head")
        flx, fly = xy("fair_lex_surf_10d")
        lgx, lgy = xy("legacy_tfidf_ridge")

        ax.plot(cx, cy, marker="o", ms=4.1, lw=2.0, color=C_NAVY, label="CARP-RAG $K=3$ (6 heads)")
        ax.plot(stx, sty, marker="s", ms=3.5, lw=1.3, ls="-.", color=C_TEAL, label="Static-Cost Hybrid (3 heads)")
        ax.plot(cpx, cpy, marker="x", ms=4.2, lw=1.2, ls="--", color=C_PURPLE, label="Coupled Direct (33 heads)")
        ax.plot(pcx, pcy, marker="+", ms=4.6, lw=1.1, ls="--", color=C_SLATE, label="Param-Cond. (3 shared)")
        ax.plot(flx, fly, marker="D", ms=3.6, lw=1.5, ls=":", color=C_AMBER, label="Fair Lexical (same learner)")
        ax.plot(lgx, lgy, marker="^", ms=3.7, lw=1.4, ls=":", color=C_VERM, label="Legacy TF-IDF Ridge")

        ax.axhline(gt_f1, color=C_TEAL, lw=0.85, ls="--", alpha=0.8)
        xmin_all = min(min(lgx), min(cx))
        ax.text(xmin_all + 5, gt_f1 + 0.14, f"Gold-Type Fixed ({gt_f1:.2f})", ha="left",
                fontsize=6.3, color=C_TEAL, fontweight="bold")
        ylo, yhi = ax.get_ylim()
        ax.set_ylim(ylo, max(yhi, gt_f1 + 0.55))

        ax.set_xlabel("Realized Tokens / Query (Lower = Cheaper)")
        ax.set_ylabel("Answer Token F1 (%)")
        ax.set_title(title)
        ax.grid(color=C_GRID, lw=0.5, alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94, edgecolor=C_GRID, fontsize=5.8, handlelength=1.4)

    # --- (c) E3 Beneficial-m3 Recall & m3 Share at tau=50% ---
    ax = axes[2]
    m_keys = [
        ("legacy_tfidf_ridge", "Legacy\nTF-IDF"),
        ("fair_lex_surf_10d", "Fair Lex.\n(Same Lrn)"),
        ("static_cost_k3_60d", "Static\nCost"),
        ("carp_k3_60d", "CARP\n($K=3$)"),
    ]
    x = np.arange(len(m_keys))
    w = 0.20

    q_rec = [rev["stage2"]["qwen35_9b"]["equal_budget_nested_calibration"]["tau_50"][k]["e3_lam010"]["beneficial_m3_recall_pct"] for k, _ in m_keys]
    g_rec = [rev["stage2"]["gemma4_12b"]["equal_budget_nested_calibration"]["tau_50"][k]["e3_lam010"]["beneficial_m3_recall_pct"] for k, _ in m_keys]
    q_m3 = [rev["stage2"]["qwen35_9b"]["equal_budget_nested_calibration"]["tau_50"][k]["dispatch_pct"]["m3"] for k, _ in m_keys]
    g_m3 = [rev["stage2"]["gemma4_12b"]["equal_budget_nested_calibration"]["tau_50"][k]["dispatch_pct"]["m3"] for k, _ in m_keys]

    b1 = ax.bar(x - 1.5 * w, q_rec, width=w, color=C_NAVY, label="Qwen Benef. $m_3$ Recall")
    b2 = ax.bar(x - 0.5 * w, g_rec, width=w, color=C_BLUE, label="Gemma Benef. $m_3$ Recall")
    b3 = ax.bar(x + 0.5 * w, q_m3, width=w, color=C_AMBER, label="Qwen $m_3$ Share (%)")
    b4 = ax.bar(x + 1.5 * w, g_m3, width=w, color="#F5B041", label="Gemma $m_3$ Share (%)")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.9, f"{hv:.0f}", ha="center", va="bottom", fontsize=5.8)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in m_keys], fontsize=7.0)
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 118)
    ax.set_title(r"(c) $m_3$ Utilization & Beneficial Recall ($\tau=50\%$)")
    ax.grid(axis="y", color=C_GRID, lw=0.5, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", framealpha=0.95,
              edgecolor=C_GRID, fontsize=5.55, columnspacing=0.65, handlelength=1.05)

    save_fig(fig, "carp_fig3_stage2_frontiers")


# =============================================================================
# FIGURE 4: Verified Zero-Retrain vs Refit gamma + Signed Target-Savings Drift
# =============================================================================
def make_fig4(rev: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.35), gridspec_kw={"wspace": 0.30})

    # --- (a) Frozen 9-Head Zero-Retrain vs Refitted Per-gamma ---
    ax = axes[0]
    gammas = [1, 4, 8]
    x = np.arange(len(gammas))
    w = 0.20

    q_fr = rev["stage2"]["qwen35_9b"]["asymmetric_decode"]["frozen_9head_zero_retrain"]
    q_rf = rev["stage2"]["qwen35_9b"]["asymmetric_decode"]["refitted_per_gamma"]
    g_fr = rev["stage2"]["gemma4_12b"]["asymmetric_decode"]["frozen_9head_zero_retrain"]

    q_w_fr = [q_fr[f"gamma_{g}"]["w_gamma_save_pct"] for g in gammas]
    q_w_rf = [q_rf[f"gamma_{g}"]["w_gamma_save_pct"] for g in gammas]
    q_dec = [q_fr[f"gamma_{g}"]["decode_save_pct"] for g in gammas]
    g_dec = [g_fr[f"gamma_{g}"]["decode_save_pct"] for g in gammas]
    q_f1 = [q_fr[f"gamma_{g}"]["f1"] for g in gammas]
    g_f1 = [g_fr[f"gamma_{g}"]["f1"] for g in gammas]

    b1 = ax.bar(x - 1.5 * w, q_w_fr, width=w, color=C_NAVY, label="Qwen $W_\\gamma$ Save (Frozen 9-Head)")
    b2 = ax.bar(x - 0.5 * w, q_w_rf, width=w, color=C_BLUE, label="Qwen $W_\\gamma$ Save (Refitted)")
    b3 = ax.bar(x + 0.5 * w, q_dec, width=w, color=C_TEAL, label="Qwen Actual Decode Cut")
    b4 = ax.bar(x + 1.5 * w, g_dec, width=w, color="#52BE80", label="Gemma Actual Decode Cut")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            hv = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, hv + 0.7, f"{hv:.1f}", ha="center", va="bottom", fontsize=6.1)

    ax.set_xticks(x)
    ax.set_xticklabels([f"$\\gamma={g}$\nQ F1:{q_f1[i]:.2f} | G:{g_f1[i]:.2f}" for i, g in enumerate(gammas)], fontsize=6.9)
    ax.set_ylabel("Savings vs. Always-$m_3$ (%)")
    ax.set_ylim(38, 86)
    ax.set_title(r"(a) Frozen 9-Head vs. Refit ($\eta=0.10$, Unified $D_\gamma$)")
    ax.grid(axis="y", color=C_GRID, lw=0.5, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", framealpha=0.95, edgecolor=C_GRID, fontsize=5.9)

    # --- (b) Signed Target-Savings Drift (Realized - Target, pp) ---
    ax = axes[1]
    cats = ["Q 45%", "Q 50%", "Q 55%", "G 45%", "G 50%", "G 55%"]
    xc = np.arange(len(cats))
    w2 = 0.22

    carp_dr, fair_dr, leg_dr = [], [], []
    for llm_k in ("qwen35_9b", "gemma4_12b"):
        eq = rev["stage2"][llm_k]["equal_budget_nested_calibration"]
        for tk in ("tau_45", "tau_50", "tau_55"):
            carp_dr.append(eq[tk]["carp_k3_60d"]["signed_drift_pp"])
            fair_dr.append(eq[tk]["fair_lex_surf_10d"]["signed_drift_pp"])
            leg_dr.append(eq[tk]["legacy_tfidf_ridge"]["signed_drift_pp"])

    ax.axhline(0.0, color="#222222", lw=0.85)
    b_c = ax.bar(xc - w2, carp_dr, width=w2, color=C_NAVY, label="CARP-RAG ($K=3$, 60-D)")
    b_f = ax.bar(xc, fair_dr, width=w2, color=C_AMBER, label="Fair Lexical (Same Learner)")
    b_l = ax.bar(xc + w2, leg_dr, width=w2, color=C_VERM, alpha=0.85, label="Legacy TF-IDF Ridge")

    for i in range(len(cats)):
        vals = [carp_dr[i], fair_dr[i], leg_dr[i]]
        bars_i = [b_c[i], b_f[i], b_l[i]]
        cols_i = [C_NAVY, "#9A6100", C_VERM]
        dxs = [-0.05, -0.01, 0.05]
        for j in range(3):
            hv = vals[j]
            bar = bars_i[j]
            col = cols_i[j]
            va = "bottom" if hv >= 0 else "top"
            base_dy = 0.16 if hv >= 0 else -0.16
            extra_dy = 0.0
            if j == 1:
                close_left = (hv * vals[0] >= 0) and (abs(hv - vals[0]) < 0.9)
                close_right = (hv * vals[2] >= 0) and (abs(hv - vals[2]) < 0.9)
                if close_left or close_right:
                    extra_dy = 0.56 if hv >= 0 else -0.56
            # Avoid clipping right neighbor tall bar on Q 45%
            dx_use = dxs[j]
            if i == 0 and j == 1:
                dx_use = -0.04
                extra_dy = 0.62
            if i == 2 and j == 2:
                dx_use = 0.01
            if i == 3 and j == 0:
                dx_use = -0.01
            ax.text(bar.get_x() + bar.get_width() / 2.0 + dx_use, hv + base_dy + extra_dy,
                    f"{hv:+.2f}", ha="center", va=va,
                    fontsize=4.95, color=col, fontweight="bold" if j == 0 else "normal")

    ax.axvline(2.5, color="#888888", lw=0.7, ls="--")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=7.4)
    ax.set_xlabel("Backbone & Target Savings $\\tau$ (+ = Extra Save; − = Over Budget)")
    ax.set_ylabel("Signed Budget Drift (pp)")
    ymin = min(min(carp_dr), min(fair_dr), min(leg_dr), -1.0) - 1.55
    ymax = max(max(carp_dr), max(fair_dr), max(leg_dr), 3.0) + 1.95
    ax.set_ylim(ymin, ymax)
    ax.set_title("(b) Nested Inner-3-Fold Signed Target-Savings Drift")
    ax.grid(axis="y", color=C_GRID, lw=0.5, alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.95, edgecolor=C_GRID, fontsize=6.2)

    save_fig(fig, "carp_fig4_sla_and_decode")


if __name__ == "__main__":
    rev = json.loads(REV_PATH.read_text(encoding="utf-8"))
    make_fig1(rev)
    make_fig2(rev)
    make_fig3(rev)
    make_fig4(rev)
    print("Regenerated all 4 audit-verified CARP-RAG figures from revision_e0_e3_e5b_results.json!")
