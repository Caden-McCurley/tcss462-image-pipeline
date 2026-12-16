import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ======================== STYLE & WORDING CONFIG ======================== #
FONT_FAMILY = "Atkinson Hyperlegible"   # Also installed: "Lato"
SHOW_TITLES = False                     # False = put Merriweather titles in your slides
TRANSPARENT_BG = True                   # True = blends cleanly onto dark gradient slide backgrounds
SAVE_SVG = True                         # Exports editable .svg alongside high-DPI .png

W_STD, H_STD = 1050, 540
SCALE = 3                               # 3150 x 1620 px crisp PNGs

COLORS = {
    "x86": "#38BDF8",                   # Luminous sky blue
    "arm": "#C084FC",                   # Luminous orchid purple
    "x86_light": "#BAE6FD",             # Pale ice blue (same-gen x86)
    "arm_light": "#E9D5FF",             # Pale lavender (same-gen ARM)
    "red": "#FB7185",                   # Bright rose-coral
    "orange": "#FBBF24",                # Bright amber-gold
    "blue": "#38BDF8",                  # Sky blue
    "green": "#34D399",                 # Bright emerald
    "purple": "#C084FC",                # Orchid purple
    "gray": "#94A3B8",                  # Light slate
    "text": "#F8FAFC",                  # Primary white text
    "subtext": "#CBD5E1",               # Secondary light-slate text
    "grid": "rgba(226,232,240,0.18)",   # Subtle light gridlines
    "axis": "rgba(226,232,240,0.45)",   # Axis & zero lines
    "border": "rgba(255,255,255,0.28)", # Subtle bar outlines
}

ARCH_ORDER = [
    "isolation",
    "switchboard_3call_s3",
    "switchboard_1call_s3",
    "switchboard_1call_tmp",
]

ARCH_LABELS = {
    "isolation": "Full Isolation<br>(3 Lambdas, S3)",
    "switchboard_3call_s3": "Switchboard<br>(3 Calls, S3)",
    "switchboard_1call_s3": "Consolidated<br>(1 Call, S3)",
    "switchboard_1call_tmp": "Consolidated<br>(1 Call, /tmp)",
}

ARCH_INLINE = {
    "isolation": "Full Isolation (3-Call S3)",
    "switchboard_3call_s3": "Switchboard (3-Call S3)",
    "switchboard_1call_s3": "Consolidated (1-Call S3)",
    "switchboard_1call_tmp": "Consolidated (1-Call /tmp)",
}
# ======================================================================== #

PIPES_CSV = os.path.join("testing", "results", "benchmark_pipelines_final.csv")
STEPS_CSV = os.path.join("testing", "results", "benchmark_steps_final.csv")
SUMMARY_CSV = os.path.join("analysis", "output", "summary_all_48_configs.csv")
DIAG_CSV = os.path.join("analysis", "output", "stats_distribution_diagnostics.csv")
COST_CSV = os.path.join("analysis", "output", "cost_model_1m_images.csv")
STEP_TBL_CSV = os.path.join("analysis", "output", "step_level_breakdown.csv")

OUT_DIR = os.path.join("analysis", "charts_plotly")
os.makedirs(OUT_DIR, exist_ok=True)


def map_cpu_gen(cpu_arch: str, cpu_type: str) -> str:
    s = str(cpu_type).strip()
    if cpu_arch == "arm":
        return {
            "0xd0c": "Graviton2<br>(0xd0c)",
            "0xd40": "Graviton3<br>(0xd40)",
            "0xd4f": "Graviton4<br>(0xd4f)",
        }.get(s, f"ARM ({s})")
    if "2.50GHz" in s:
        return "Xeon 2.50 GHz"
    if "2.90GHz" in s:
        return "Xeon 2.90 GHz"
    if "3.00GHz" in s:
        return "Xeon 3.00 GHz"
    return "Xeon (Other)"


def load_data():
    summary = pd.read_csv(SUMMARY_CSV)
    diag = pd.read_csv(DIAG_CSV)
    cost = pd.read_csv(COST_CSV)
    step_tbl = pd.read_csv(STEP_TBL_CSV)
    pipes = pd.read_csv(PIPES_CSV)
    steps = pd.read_csv(STEPS_CSV)

    # Merge 95% CI half-widths into summary
    summary = summary.merge(
        diag[["state", "tier", "arch", "cpu", "ci95_half_ms", "median_ms", "iqr_ms"]],
        on=["state", "tier", "arch", "cpu"],
        how="left",
    )

    steps["cpu_gen"] = [map_cpu_gen(c, t) for c, t in zip(steps["cpu"], steps["cpu_type"])]
    run_cpu = (
        steps.groupby("run_id")["cpu_gen"]
        .agg(lambda s: s.iloc[0] if s.nunique() == 1 else "Mixed")
        .rename("cpu_gen")
    )
    pipes = pipes.merge(run_cpu, on="run_id", how="left")
    expected_cold = np.where(pipes["arch"] == "isolation", 3, 1)
    is_pure = np.where(pipes["state"] == "warm", pipes["any_cold"] == 0, pipes["cold_steps"] == expected_cold)
    clean_pipes = pipes[(pipes["status"] == "success") & is_pure].copy()

    return summary, cost, step_tbl, pipes, clean_pipes


def base_layout(title: str = "", width: int = W_STD, height: int = H_STD, margin=None):
    bg = "rgba(0,0,0,0)" if TRANSPARENT_BG else "#0F172A"
    top_m = 65 if (SHOW_TITLES and title) else 28
    m = margin or dict(l=98, r=32, t=top_m, b=84)
    layout = dict(
        width=width,
        height=height,
        margin=m,
        paper_bgcolor=bg,
        plot_bgcolor=bg,
        font=dict(family=FONT_FAMILY, size=14, color=COLORS["text"]),
        xaxis=dict(
            showgrid=False,
            linecolor=COLORS["axis"],
            linewidth=1,
            ticks="outside",
            ticklen=6,
            tickcolor=COLORS["axis"],
            tickfont=dict(color=COLORS["text"]),
            ticklabelstandoff=6,
            title=dict(standoff=14, font=dict(color=COLORS["text"])),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=COLORS["grid"],
            gridwidth=1,
            zeroline=True,
            zerolinecolor=COLORS["axis"],
            zerolinewidth=1,
            ticks="outside",
            ticklen=6,
            tickcolor="rgba(0,0,0,0)",
            tickfont=dict(color=COLORS["text"]),
            ticklabelstandoff=10,
            title=dict(standoff=18, font=dict(color=COLORS["text"])),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=13, color=COLORS["text"]),
        ),
    )
    if SHOW_TITLES and title:
        layout["title"] = dict(text=title, x=0.0, xanchor="left", font=dict(size=18, color=COLORS["text"]))
    return layout


def save_chart(fig: go.Figure, name: str, y_tick_pad: int = 10):
    fig.update_yaxes(ticklabelstandoff=y_tick_pad, title_standoff=18)
    fig.update_xaxes(ticklabelstandoff=6, title_standoff=14)
    png_path = os.path.join(OUT_DIR, f"{name}.png")
    fig.write_image(png_path, scale=SCALE)
    if SAVE_SVG:
        fig.write_image(os.path.join(OUT_DIR, f"{name}.svg"))
    print(f"  [OK] {name}")


# ---------- 01a & 01b: Cold and Warm RTT by Architecture (Large) ---------- #
def make_rtt_large(summary: pd.DataFrame, state: str, filename: str):
    s = summary[(summary["tier"] == "large") & (summary["state"] == state)].copy()
    x_idx = np.arange(len(ARCH_ORDER))
    bar_w = 0.34
    offsets = {"x86": -bar_w / 2 - 0.02, "arm": bar_w / 2 + 0.02}
    names = {"x86": "x86_64 (Intel Xeon)", "arm": "ARM64 (Graviton)"}

    fig = go.Figure()
    ymax = 0.0

    for cpu in ["x86", "arm"]:
        vals, errs = [], []
        for arch in ARCH_ORDER:
            row = s[(s["arch"] == arch) & (s["cpu"] == cpu)].iloc[0]
            vals.append(row["mean_rtt_ms"] / 1000.0)
            errs.append(row["ci95_half_ms"] / 1000.0)
        xs = x_idx + offsets[cpu]
        ymax = max(ymax, max(v + e for v, e in zip(vals, errs)))

        fig.add_trace(go.Bar(
            x=xs, y=vals, width=bar_w, name=names[cpu],
            marker=dict(color=COLORS[cpu], line=dict(color=COLORS["border"], width=0.8)),
            error_y=dict(type="data", array=errs, visible=True, color=COLORS["text"], thickness=1.5, width=5),
        ))
        for xi, v, e in zip(xs, vals, errs):
            fig.add_annotation(
                x=xi, y=v + e, yshift=11, showarrow=False,
                text=f"<b>{v:.1f}s</b>",
                font=dict(size=13, color=COLORS["text"]),
            )

    if state == "warm":
        # Clean callout for Graviton2 pinning with ample headroom above bar
        row_g2 = s[(s["arch"] == "switchboard_1call_s3") & (s["cpu"] == "arm")].iloc[0]
        y_g2 = (row_g2["mean_rtt_ms"] + row_g2["ci95_half_ms"]) / 1000.0
        fig.add_annotation(
            x=2 + offsets["arm"], y=y_g2 + 0.9,
            ax=2.75, ay=y_g2 + 3.0, axref="x", ayref="y",
            text="Pinned to Graviton2 (0xd0c);<br>other warm ARM ran on Graviton3",
            showarrow=True, arrowhead=2, arrowwidth=1.4, arrowcolor=COLORS["red"],
            font=dict(size=12, color="#FFE4E6"),
            bgcolor="rgba(30, 27, 75, 0.85)", bordercolor=COLORS["red"], borderwidth=1, borderpad=5,
        )
        ymax = max(ymax, y_g2 + 3.8)

    title = f"Large Image Pipeline RTT ({state.capitalize()}, 12.95 MiB)"
    fig.update_layout(**base_layout(title))
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(
        tickmode="array", tickvals=x_idx,
        ticktext=[ARCH_LABELS[a] for a in ARCH_ORDER],
        range=[-0.55, 3.65],
    )
    fig.update_yaxes(title_text="Mean Turnaround Time (s, error bars = 95% CI)", range=[0, ymax * 1.15])
    save_chart(fig, filename)


# ---------- 02: Hidden Cold-Start Tax (Init vs In-Handler Overhead) ---------- #
def make_cold_start_tax(summary: pd.DataFrame):
    s = summary[(summary["tier"] == "large") & (summary["state"] == "cold")].copy()
    x_idx = np.arange(len(ARCH_ORDER))
    bar_w = 0.34
    offsets = {"x86": -bar_w / 2 - 0.02, "arm": bar_w / 2 + 0.02}

    fig = go.Figure()
    ymax = 0.0
    for cpu in ["x86", "arm"]:
        inits, hiddens = [], []
        for arch in ARCH_ORDER:
            row = s[(s["arch"] == arch) & (s["cpu"] == cpu)].iloc[0]
            inits.append(row["mean_init_ms"] / 1000.0)
            hiddens.append(row["mean_hidden_overhead_ms"] / 1000.0)
        xs = x_idx + offsets[cpu]
        tots = [i + h for i, h in zip(inits, hiddens)]
        ymax = max(ymax, max(tots))

        # Draw stacked segments manually via base= so grouped stacks work with exact x positions
        c_init = "#FB7185" if cpu == "x86" else "#F43F5E"
        c_hid = COLORS["x86"] if cpu == "x86" else COLORS["arm"]

        fig.add_trace(go.Bar(
            x=xs, y=inits, width=bar_w,
            name="AWS Init Duration" if cpu == "x86" else None,
            showlegend=(cpu == "x86"),
            marker=dict(color=c_init, line=dict(color=COLORS["border"], width=0.7)),
        ))
        fig.add_trace(go.Bar(
            x=xs, y=hiddens, base=inits, width=bar_w,
            name=f"In-Handler Cold Tax ({'x86_64' if cpu == 'x86' else 'ARM64'})",
            marker=dict(color=c_hid, line=dict(color=COLORS["border"], width=0.7)),
        ))
        for xi, tot, init_v in zip(xs, tots, inits):
            tag = "x86" if cpu == "x86" else "ARM"
            fig.add_annotation(
                x=xi, y=tot, yshift=13, showarrow=False,
                text=f"<b>{tot:.2f}s</b><br><span style='font-size:11px;color:{COLORS['subtext']}'>{tag}</span>",
                font=dict(size=12.5, color=COLORS["text"]),
            )

    fig.update_layout(**base_layout("Cold-Start Overhead: AWS Init vs In-Handler JVM/SDK Setup (Large)"))
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(tickmode="array", tickvals=x_idx, ticktext=[ARCH_LABELS[a] for a in ARCH_ORDER])
    fig.update_yaxes(title_text="Mean Cold-Start Overhead per Pipeline (s)", range=[0, ymax * 1.24])
    save_chart(fig, "02_cold_start_tax_large")


# ---------- 03a & 03b: Horizontal Stacked Time Breakdown ---------- #
def make_time_breakdown(summary: pd.DataFrame, state: str, filename: str):
    s = summary[(summary["tier"] == "large") & (summary["state"] == state)].copy()
    s["arch_idx"] = s["arch"].map({a: i for i, a in enumerate(ARCH_ORDER)})
    s["cpu_idx"] = s["cpu"].map({"x86": 0, "arm": 1})
    s = s.sort_values(["arch_idx", "cpu_idx"], ascending=[False, False])

    y_labels = [f"{ARCH_INLINE[a]}  [{c.upper()}]" for a, c in zip(s["arch"], s["cpu"])]
    comps = [
        ("mean_init_ms", "AWS Init", COLORS["red"]),
        ("mean_hidden_overhead_ms", "In-Handler Cold Tax", COLORS["orange"]),
        ("mean_download_ms", "Read & Decode", COLORS["blue"]),
        ("mean_process_ms", "Filter Compute", COLORS["green"]),
        ("mean_upload_ms", "Encode & Write", COLORS["purple"]),
        ("mean_net_overhead_ms", "Client Network", COLORS["gray"]),
    ]

    fig = go.Figure()
    totals = np.zeros(len(s))
    for col, lbl, color in comps:
        vals = s[col].to_numpy() / 1000.0
        if state == "warm" and col in ("mean_init_ms", "mean_hidden_overhead_ms"):
            continue
        totals += vals
        fig.add_trace(go.Bar(
            y=y_labels, x=vals, name=lbl, orientation="h",
            marker=dict(color=color, line=dict(color="rgba(15, 23, 42, 0.7)", width=0.8)),
        ))

    for yl, tot in zip(y_labels, totals):
        fig.add_annotation(
            x=tot, y=yl, xshift=24, showarrow=False,
            text=f"<b>{tot:.1f}s</b>", font=dict(size=13, color=COLORS["text"]),
        )

    fig.update_layout(**base_layout(
        f"Pipeline Time Breakdown ({state.capitalize()}, Large 12.95 MiB)",
        width=1120, height=560,
        margin=dict(l=268, r=60, t=65 if SHOW_TITLES else 48, b=66),
    ))
    fig.update_layout(
        barmode="stack",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.45, font=dict(size=12.5, color=COLORS["text"])),
    )
    fig.update_xaxes(title_text="Time (seconds)", showgrid=True, gridcolor=COLORS["grid"], range=[0, totals.max() * 1.14])
    fig.update_yaxes(showgrid=False)
    save_chart(fig, filename, y_tick_pad=14)


# ---------- 04: Per-Stage I/O vs Compute Profile ---------- #
def make_per_step_profile(step_tbl: pd.DataFrame):
    s = step_tbl[
        (step_tbl["state"] == "warm")
        & (step_tbl["tier"] == "large")
        & (step_tbl["arch"] == "isolation")
    ].copy()
    labels, dl, proc, ul = [], [], [], []
    for st in ["blur", "flip", "resize"]:
        for cpu in ["x86", "arm"]:
            r = s[(s["step_name"] == st) & (s["cpu"] == cpu)].iloc[0]
            labels.append(f"{st.capitalize()}<br>({cpu.upper()})")
            dl.append(r["mean_download_ms"] / 1000.0)
            proc.append(r["mean_process_ms"] / 1000.0)
            ul.append(r["mean_upload_ms"] / 1000.0)

    tots = [a + b + c for a, b, c in zip(dl, proc, ul)]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=labels, y=dl, name="S3 Download & Decode", marker=dict(color=COLORS["blue"], line=dict(color=COLORS["border"], width=0.7))))
    fig.add_trace(go.Bar(x=labels, y=proc, name="Filter Compute", marker=dict(color=COLORS["green"], line=dict(color=COLORS["border"], width=0.7))))
    fig.add_trace(go.Bar(x=labels, y=ul, name="PNG Encode & S3 Upload", marker=dict(color=COLORS["purple"], line=dict(color=COLORS["border"], width=0.7))))

    for lbl, tot, pv in zip(labels, tots, proc):
        fig.add_annotation(
            x=lbl, y=tot, yshift=18, showarrow=False,
            text=f"<b>{tot:.2f}s</b><br><span style='font-size:11.5px;color:{COLORS['subtext']}'>({pv/tot*100:.0f}% CPU)</span>",
            font=dict(size=12.5, color=COLORS["text"]),
        )

    fig.update_layout(**base_layout("Per-Stage I/O vs Compute Profile (Isolation, Warm Large)"))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="Mean Stage Runtime (s)", range=[0, max(tots) * 1.24])
    save_chart(fig, "04_per_step_profile")


# ---------- 05: Cold RTT Savings Across Image Tiers (Small vs Med vs Large) ---------- #
def make_tier_savings(summary: pd.DataFrame):
    s = summary[(summary["state"] == "cold") & (summary["cpu"] == "x86")].copy()
    tiers = ["small", "medium", "large"]
    tier_labels = ["Small<br>(0.44 MiB)", "Medium<br>(5.56 MiB)", "Large<br>(12.95 MiB)"]
    comp_archs = [
        ("switchboard_3call_s3", "Switchboard (3-Call S3)", COLORS["purple"]),
        ("switchboard_1call_s3", "Consolidated (1-Call S3)", COLORS["blue"]),
        ("switchboard_1call_tmp", "Consolidated (1-Call /tmp)", COLORS["green"]),
    ]

    x_idx = np.arange(len(tiers))
    bar_w = 0.24
    offsets = [-bar_w - 0.02, 0.0, bar_w + 0.02]

    fig = go.Figure()
    ymax = 0.0
    for (arch, lbl, color), off in zip(comp_archs, offsets):
        savs = []
        for t in tiers:
            base_v = s[(s["tier"] == t) & (s["arch"] == "isolation")]["mean_rtt_ms"].values[0]
            v = s[(s["tier"] == t) & (s["arch"] == arch)]["mean_rtt_ms"].values[0]
            savs.append((1.0 - v / base_v) * 100.0)
        xs = x_idx + off
        ymax = max(ymax, max(savs))
        fig.add_trace(go.Bar(
            x=xs, y=savs, width=bar_w, name=lbl,
            marker=dict(color=color, line=dict(color=COLORS["border"], width=0.7)),
        ))
        for xi, sv in zip(xs, savs):
            fig.add_annotation(
                x=xi, y=sv, yshift=11, showarrow=False,
                text=f"<b>{sv:.1f}%</b>", font=dict(size=12.5, color=COLORS["text"]),
            )

    fig.update_layout(**base_layout("Cold Latency Reduction vs Full Isolation Across Image Tiers (x86_64)"))
    fig.update_layout(barmode="overlay")
    fig.update_xaxes(tickmode="array", tickvals=x_idx, ticktext=tier_labels)
    fig.update_yaxes(title_text="Cold RTT Reduction vs Full Isolation (%)", range=[0, ymax * 1.2])
    save_chart(fig, "05_cold_savings_by_tier")


# ---------- 06a & 06b: Hardware Heterogeneity (Xeon vs Graviton 2/3/4) ---------- #
def make_graviton_generations(clean_pipes: pd.DataFrame, arch: str, filename: str, label_ctx: str):
    gen_order = ["Xeon 2.50 GHz", "Graviton2<br>(0xd0c)", "Graviton3<br>(0xd40)", "Graviton4<br>(0xd4f)"]
    pal = {
        "Xeon 2.50 GHz": COLORS["x86"],
        "Graviton2<br>(0xd0c)": COLORS["red"],
        "Graviton3<br>(0xd40)": COLORS["purple"],
        "Graviton4<br>(0xd4f)": COLORS["green"],
    }
    s = clean_pipes[
        (clean_pipes["state"] == "cold")
        & (clean_pipes["tier"] == "large")
        & (clean_pipes["arch"] == arch)
        & (clean_pipes["cpu_gen"].isin(gen_order))
    ].copy()
    s["rtt_s"] = s["total_rtt_ms"] / 1000.0

    fig = go.Figure()
    ymin, ymax = float("inf"), 0.0
    tick_labels = []

    for g in gen_order:
        vals = s[s["cpu_gen"] == g]["rtt_s"]
        n = len(vals)
        lbl = f"{g}<br>(n={n})"
        tick_labels.append(lbl)
        if n == 0:
            continue
        ymin = min(ymin, float(vals.min()))
        ymax = max(ymax, float(vals.max()))
        fig.add_trace(go.Box(
            y=vals, name=lbl, boxpoints="all", jitter=0.35, pointpos=0,
            marker=dict(color=pal[g], size=6, opacity=0.8, line=dict(color="rgba(15, 23, 42, 0.85)", width=0.6)),
            fillcolor=pal[g], line=dict(color=COLORS["text"], width=1.6),
            opacity=0.85, showlegend=False, width=0.45,
        ))
        fig.add_annotation(
            x=lbl, y=float(vals.max()), yshift=16, showarrow=False,
            text=f"<b>mean {vals.mean():.1f}s</b>",
            font=dict(size=12.5, color=COLORS["text"]),
            bgcolor="rgba(15, 23, 42, 0.65)",
            borderpad=3,
        )

    pad = (ymax - ymin) * 0.16
    fig.update_layout(**base_layout(f"CPU Generation Breakdown: {label_ctx} (Cold Large)"))
    fig.update_yaxes(title_text="Pipeline Turnaround Time (s)", range=[ymin - pad * 0.5, ymax + pad * 1.25])
    fig.update_xaxes(categoryorder="array", categoryarray=tick_labels)
    save_chart(fig, filename)


# ---------- 07: Fleet-Wide CV vs Same-CPU-Generation CV ---------- #
def make_cv_comparison(clean_pipes: pd.DataFrame):
    s = clean_pipes[(clean_pipes["state"] == "cold") & (clean_pipes["tier"] == "large")].copy()
    groups = [
        ("x86", "fleet", "x86_64 Fleet-Wide", COLORS["x86"]),
        ("x86", "same", "x86_64 Same-Gen (Xeon 2.50 GHz)", COLORS["x86_light"]),
        ("arm", "fleet", "ARM64 Fleet-Wide", COLORS["arm"]),
        ("arm", "same", "ARM64 Same-Gen (Graviton3)", COLORS["arm_light"]),
    ]

    x_idx = np.arange(len(ARCH_ORDER))
    bar_w = 0.18
    offsets = [-1.5 * bar_w - 0.03, -0.5 * bar_w - 0.01, 0.5 * bar_w + 0.01, 1.5 * bar_w + 0.03]

    fig = go.Figure()
    ymax = 0.0
    for (cpu, scope, lbl, color), off in zip(groups, offsets):
        cvs = []
        for arch in ARCH_ORDER:
            g = s[(s["arch"] == arch) & (s["cpu"] == cpu)]
            if scope == "same":
                dom = "Xeon 2.50 GHz" if cpu == "x86" else "Graviton3<br>(0xd40)"
                g = g[g["cpu_gen"] == dom]
            cv = (g["total_rtt_ms"].std(ddof=1) / g["total_rtt_ms"].mean()) * 100.0
            cvs.append(cv)
        xs = x_idx + off
        ymax = max(ymax, max(cvs))
        fig.add_trace(go.Bar(
            x=xs, y=cvs, width=bar_w, name=lbl,
            marker=dict(color=color, line=dict(color=COLORS["border"], width=0.7)),
        ))
        for xi, cv in zip(xs, cvs):
            fig.add_annotation(
                x=xi, y=cv, yshift=10, showarrow=False,
                text=f"<b>{cv:.1f}%</b>", font=dict(size=11.5, color=COLORS["text"]),
            )

    fig.update_layout(**base_layout("Cold-Start Variability (CV): Fleet-Wide vs Single CPU Generation (Large)"))
    fig.update_layout(
        barmode="overlay",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, font=dict(size=12, color=COLORS["text"])),
    )
    fig.update_xaxes(tickmode="array", tickvals=x_idx, ticktext=[ARCH_LABELS[a] for a in ARCH_ORDER])
    fig.update_yaxes(title_text="Coefficient of Variation (%)", range=[0, ymax * 1.22])
    save_chart(fig, "07_cv_fleet_vs_samegen")


# ---------- 08a & 08b: Scaled 1M-Image Hosting Cost ---------- #
def make_cost_1m(cost_df: pd.DataFrame, state: str, filename: str):
    s = cost_df[(cost_df["tier"] == "large") & (cost_df["state"] == state)].copy()
    s["arch_idx"] = s["arch"].map({a: i for i, a in enumerate(ARCH_ORDER)})
    s["cpu_idx"] = s["cpu"].map({"x86": 0, "arm": 1})
    s = s.sort_values(["arch_idx", "cpu_idx"])

    short_arch = {
        "isolation": "Isolation<br>(3-Call S3)",
        "switchboard_3call_s3": "Switchboard<br>(3-Call S3)",
        "switchboard_1call_s3": "Consolidated<br>(1-Call S3)",
        "switchboard_1call_tmp": "Consolidated<br>(1-Call /tmp)",
    }
    x_labels = [
        f"{short_arch[a]}<br><b>{c.upper()}</b>"
        for a, c in zip(s["arch"], s["cpu"])
    ]
    c_comp = s["lambda_compute_usd"].to_numpy()
    c_fees = s["lambda_req_usd"].to_numpy() + s["s3_req_usd"].to_numpy()
    tots = c_comp + c_fees

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=x_labels, y=c_comp, name="Lambda Compute (GB-s)",
        marker=dict(color=COLORS["blue"], line=dict(color=COLORS["border"], width=0.7)),
    ))
    fig.add_trace(go.Bar(
        x=x_labels, y=c_fees, name="Lambda + S3 Request Fees",
        marker=dict(color=COLORS["red"], line=dict(color=COLORS["border"], width=0.7)),
    ))

    for xl, tot, sav in zip(x_labels, tots, s["savings_vs_iso_x86_pct"]):
        delta = -sav
        if abs(delta) < 0.5:
            tag = f"<b>${tot:,.0f}</b><br><span style='font-size:11px;color:{COLORS['subtext']}'>baseline</span>"
        else:
            clr = COLORS["green"] if delta < 0 else COLORS["red"]
            tag = f"<b>${tot:,.0f}</b><br><span style='font-size:11.5px;color:{clr}'><b>{delta:+.0f}%</b></span>"
        fig.add_annotation(x=xl, y=tot, yshift=18, showarrow=False, text=tag, font=dict(size=12.5, color=COLORS["text"]))

    fig.update_layout(**base_layout(
        f"Estimated AWS Cost per 1,000,000 Large Images ({state.capitalize()})",
        width=1100, height=560,
        margin=dict(l=102, r=32, t=65 if SHOW_TITLES else 36, b=96),
    ))
    fig.update_layout(barmode="stack")
    fig.update_yaxes(title_text="Total Hosting Cost ($ / 1M Images)", range=[0, tots.max() * 1.24])
    fig.update_xaxes(tickfont=dict(size=12))
    save_chart(fig, filename)

# ---------- 09: Warm /tmp Disk Exhaustion Timeline ---------- #
def make_tmp_exhaustion(all_pipes: pd.DataFrame):
    s = all_pipes[
        (all_pipes["arch"] == "switchboard_1call_tmp")
        & (all_pipes["state"] == "warm")
        & (all_pipes["tier"] == "large")
    ].sort_values("iteration")

    fig = go.Figure()
    for cpu, lbl in [("x86", "x86_64 (Xeon 2.50 GHz) - Success"), ("arm", "ARM64 (Graviton3) - Success")]:
        ok = s[(s["cpu"] == cpu) & (s["status"] == "success")]
        fig.add_trace(go.Scatter(
            x=ok["iteration"], y=ok["total_rtt_ms"] / 1000.0,
            mode="lines+markers", name=lbl,
            line=dict(color=COLORS[cpu], width=2.2),
            marker=dict(size=5.5, color=COLORS[cpu]),
        ))

    errs = s[s["status"] != "success"]
    fig.add_trace(go.Scatter(
        x=errs["iteration"], y=errs["total_rtt_ms"] / 1000.0,
        mode="markers", name="Failed: /tmp 512 MB full (I/O error)",
        marker=dict(symbol="x", size=11, color=COLORS["red"], line=dict(width=1.5, color="#FECDD3")),
    ))

    fig.add_vline(x=44.5, line_dash="dash", line_color=COLORS["red"], line_width=1.8)
    fig.add_annotation(
        x=44.2, y=10.1, xanchor="right", showarrow=False,
        text="<b>Iteration 45: 512 MB /tmp exhausted</b><br>on both x86_64 and ARM64 containers",
        font=dict(size=12.5, color="#FFE4E6"),
        bgcolor="rgba(30, 27, 75, 0.85)", bordercolor=COLORS["red"], borderwidth=1, borderpad=5,
    )

    fig.update_layout(**base_layout("Warm /tmp Cache Exhaustion Timeline (Large, 12.95 MiB)"))
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0, font=dict(size=12.5, color=COLORS["text"])),
    )
    fig.update_xaxes(title_text="Warm Large Iteration (after 50 Small + 50 Medium runs on same container)", range=[0, 51.5])
    fig.update_yaxes(title_text="Pipeline Turnaround Time (s)", range=[5.4, 10.8])
    save_chart(fig, "09_tmp_exhaustion_timeline")


def main():
    print(f"Generating dark-theme Plotly charts using font '{FONT_FAMILY}'...")
    summary, cost, step_tbl, all_pipes, clean_pipes = load_data()

    make_rtt_large(summary, "cold", "01a_rtt_cold_large")
    make_rtt_large(summary, "warm", "01b_rtt_warm_large")
    make_cold_start_tax(summary)
    make_time_breakdown(summary, "cold", "03a_time_breakdown_cold_large")
    make_time_breakdown(summary, "warm", "03b_time_breakdown_warm_large")
    make_per_step_profile(step_tbl)
    make_tier_savings(summary)
    make_graviton_generations(clean_pipes, "switchboard_1call_s3", "06a_graviton_gens_1call_s3", "Consolidated 1-Call S3")
    make_graviton_generations(clean_pipes, "switchboard_1call_tmp", "06b_graviton_gens_1call_tmp", "Consolidated 1-Call /tmp")
    make_cv_comparison(clean_pipes)
    make_cost_1m(cost, "cold", "08a_cost_1m_cold_large")
    make_cost_1m(cost, "warm", "08b_cost_1m_warm_large")
    make_tmp_exhaustion(all_pipes)
    print(f"\nDone. Saved 13 PNG+SVG charts to {OUT_DIR}/")


if __name__ == "__main__":
    main()