import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", category=FutureWarning)

PIPES_CSV = os.path.join("testing", "results", "benchmark_pipelines_final.csv")
STEPS_CSV = os.path.join("testing", "results", "benchmark_steps_final.csv")
OUT_DIR = os.path.join("analysis", "output")
CHART_DIR = os.path.join("analysis", "charts")

os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CHART_DIR, exist_ok=True)

ARCH_ORDER = [
    "isolation",
    "switchboard_3call_s3",
    "switchboard_1call_s3",
    "switchboard_1call_tmp",
]
ARCH_LABELS = {
    "isolation": "Full Isolation\n(3 Lambdas, S3)",
    "switchboard_3call_s3": "Switchboard 3-Call\n(1 Lambda, S3)",
    "switchboard_1call_s3": "Consolidated 1-Call\n(1 Lambda, S3)",
    "switchboard_1call_tmp": "Consolidated 1-Call\n(1 Lambda, /tmp)",
}
ARCH_SHORT = {
    "isolation": "Isolation (3-Call S3)",
    "switchboard_3call_s3": "Switchboard (3-Call S3)",
    "switchboard_1call_s3": "Consolidated (1-Call S3)",
    "switchboard_1call_tmp": "Consolidated (1-Call /tmp)",
}
TIER_ORDER = ["small", "medium", "large"]

# Exact measured deterministic object byte sizes from S3 (us-east-2)
TIER_SIZES = {
    "small":  {"input": 459776,   "blur": 200241,   "flip": 200450,   "final": 79705},
    "medium": {"input": 5830082,  "blur": 9319294,  "flip": 9338100,  "final": 2747193},
    "large":  {"input": 13579059, "blur": 21585488, "flip": 21602352, "final": 6763569},
}

# AWS us-east-2 Standard Pricing (2048 MB = 2.0 GB)
MEM_GB = 2.0
LAMBDA_REQ_PER_1M = 0.20
LAMBDA_GBS_RATE = {"x86": 0.0000166667, "arm": 0.0000133334}
S3_PUT_PER_1K = 0.005
S3_GET_PER_1K = 0.0004


def map_cpu_gen(cpu_arch: str, cpu_type: str) -> str:
    s = str(cpu_type).strip()
    if cpu_arch == "arm":
        return {
            "0xd0c": "Graviton2 (0xd0c)",
            "0xd40": "Graviton3 (0xd40)",
            "0xd4f": "Graviton4 (0xd4f)",
        }.get(s, f"ARM Other ({s})")
    if "2.50GHz" in s:
        return "Xeon @ 2.50GHz"
    if "2.90GHz" in s:
        return "Xeon @ 2.90GHz"
    if "3.00GHz" in s:
        return "Xeon @ 3.00GHz"
    return "Xeon (Unspecified GHz)"


def s3_bytes_per_pipeline(arch: str, state: str, tier: str) -> int:
    sz = TIER_SIZES[tier]
    if arch == "switchboard_1call_tmp":
        # Warm hits input in /tmp (0 GETs, 1 PUT); cold/unique input does 1 GET + 1 PUT
        return sz["final"] if state == "warm" else (sz["input"] + sz["final"])
    return sz["input"] + 2 * sz["blur"] + 2 * sz["flip"] + sz["final"]


def load_and_clean():
    pipes = pd.read_csv(PIPES_CSV)
    steps = pd.read_csv(STEPS_CSV)

    steps["cpu_gen"] = [map_cpu_gen(c, t) for c, t in zip(steps["cpu"], steps["cpu_type"])]
    steps["hidden_handler_overhead_ms"] = (
        steps["aws_duration_ms"]
        - (steps["download_ms"] + steps["process_ms"] + steps["upload_ms"])
    ).clip(lower=0.0)

    # Attach pipeline-level CPU generation label (exact if all steps share gen, else Mixed)
    run_cpu = (
        steps.groupby("run_id")["cpu_gen"]
        .agg(lambda s: s.iloc[0] if s.nunique() == 1 else "Mixed")
        .rename("cpu_gen")
    )
    pipes = pipes.merge(run_cpu, on="run_id", how="left")

    pipes["hidden_handler_overhead_ms"] = (
        pipes["total_aws_duration_ms"]
        - (pipes["total_download_ms"] + pipes["total_process_ms"] + pipes["total_upload_ms"])
    ).clip(lower=0.0)

    # Purity flag:
    # - status == success
    # - warm: any_cold == 0
    # - cold isolation: cold_steps == 3
    # - cold switchboard_*: cold_steps == 1
    expected_cold = np.where(pipes["arch"] == "isolation", 3, 1)
    is_pure_state = np.where(
        pipes["state"] == "warm",
        pipes["any_cold"] == 0,
        pipes["cold_steps"] == expected_cold,
    )
    pipes["is_clean"] = (pipes["status"] == "success") & is_pure_state

    clean_pipes = pipes[pipes["is_clean"]].copy()
    clean_steps = steps[steps["run_id"].isin(clean_pipes["run_id"])].copy()
    return pipes, steps, clean_pipes, clean_steps


def compute_config_summary(clean_pipes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for state in ["warm", "cold"]:
        for tier in TIER_ORDER:
            for arch in ARCH_ORDER:
                for cpu in ["x86", "arm"]:
                    g = clean_pipes[
                        (clean_pipes["state"] == state)
                        & (clean_pipes["tier"] == tier)
                        & (clean_pipes["arch"] == arch)
                        & (clean_pipes["cpu"] == cpu)
                    ]
                    if g.empty:
                        continue
                    rtt = g["total_rtt_ms"]
                    bill = g["total_aws_billed_ms"]
                    mean_rtt = rtt.mean()
                    sd_rtt = rtt.std(ddof=1)
                    mean_bill = bill.mean()
                    sd_bill = bill.std(ddof=1)

                    in_mib = TIER_SIZES[tier]["input"] / (1024 ** 2)
                    s3_mib = s3_bytes_per_pipeline(arch, state, tier) / (1024 ** 2)

                    rows.append({
                        "state": state,
                        "tier": tier,
                        "arch": arch,
                        "cpu": cpu,
                        "n_clean": len(g),
                        "cpu_gens": ", ".join(sorted(g["cpu_gen"].dropna().unique())),
                        "mean_rtt_ms": round(mean_rtt, 2),
                        "sd_rtt_ms": round(sd_rtt, 2),
                        "cv_rtt_pct": round((sd_rtt / mean_rtt) * 100.0, 2),
                        "p50_rtt_ms": round(rtt.median(), 2),
                        "p95_rtt_ms": round(rtt.quantile(0.95), 2),
                        "min_rtt_ms": round(rtt.min(), 2),
                        "max_rtt_ms": round(rtt.max(), 2),
                        "mean_billed_ms": round(mean_bill, 2),
                        "sd_billed_ms": round(sd_bill, 2),
                        "cv_billed_pct": round((sd_bill / mean_bill) * 100.0, 2),
                        "mean_init_ms": round(g["total_aws_init_ms"].mean(), 2),
                        "mean_hidden_overhead_ms": round(g["hidden_handler_overhead_ms"].mean(), 2),
                        "mean_download_ms": round(g["total_download_ms"].mean(), 2),
                        "mean_process_ms": round(g["total_process_ms"].mean(), 2),
                        "mean_upload_ms": round(g["total_upload_ms"].mean(), 2),
                        "mean_net_overhead_ms": round(g["total_network_overhead_ms"].mean(), 2),
                        "max_mem_mb": int(g["max_mem_mb"].max()),
                        "throughput_img_s": round(1000.0 / mean_rtt, 4),
                        "throughput_in_mib_s": round(in_mib / (mean_rtt / 1000.0), 4),
                        "s3_transfer_mib_per_img": round(s3_mib, 2),
                    })
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "summary_all_48_configs.csv"), index=False)
    return df


def compute_cost_model(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in summary.iterrows():
        arch, cpu, state, tier = r["arch"], r["cpu"], r["state"], r["tier"]
        invocs_per_img = 3 if arch in ("isolation", "switchboard_3call_s3") else 1
        lambda_req_cost = invocs_per_img * LAMBDA_REQ_PER_1M

        gbs_1m = 1_000_000 * MEM_GB * (r["mean_billed_ms"] / 1000.0)
        lambda_compute_cost = gbs_1m * LAMBDA_GBS_RATE[cpu]

        if arch == "switchboard_1call_tmp":
            s3_gets = 0 if state == "warm" else 1
            s3_puts = 1
        else:
            s3_gets = 3
            s3_puts = 3
        s3_cost = (s3_gets * 1000.0 * S3_GET_PER_1K) + (s3_puts * 1000.0 * S3_PUT_PER_1K)

        # Also compute production-unique-input S3 cost for warm /tmp (1 GET + 1 PUT = $5.40)
        s3_cost_unique_in = (1 * 1000.0 * S3_GET_PER_1K) + (1 * 1000.0 * S3_PUT_PER_1K) if arch == "switchboard_1call_tmp" else s3_cost

        total_cost = lambda_req_cost + lambda_compute_cost + s3_cost
        total_cost_unique = lambda_req_cost + lambda_compute_cost + s3_cost_unique_in

        rows.append({
            "state": state,
            "tier": tier,
            "arch": arch,
            "cpu": cpu,
            "mean_billed_ms": r["mean_billed_ms"],
            "lambda_req_usd": round(lambda_req_cost, 2),
            "lambda_compute_usd": round(lambda_compute_cost, 2),
            "s3_req_usd": round(s3_cost, 2),
            "total_usd_per_1m": round(total_cost, 2),
            "total_usd_per_1m_unique_input": round(total_cost_unique, 2),
            "images_per_dollar": round(1_000_000 / total_cost, 1),
        })
    df = pd.DataFrame(rows)
    # Add % savings vs Isolation x86 baseline within each (state, tier)
    base = df[(df["arch"] == "isolation") & (df["cpu"] == "x86")].set_index(["state", "tier"])["total_usd_per_1m"]
    df["savings_vs_iso_x86_pct"] = [
        round((1.0 - row["total_usd_per_1m"] / base.loc[(row["state"], row["tier"])]) * 100.0, 2)
        for _, row in df.iterrows()
    ]
    df.to_csv(os.path.join(OUT_DIR, "cost_model_1m_images.csv"), index=False)
    return df


def run_welch_test(a: pd.Series, b: pd.Series, comp_type: str, group_ctx: str, label_a: str, label_b: str, metric: str):
    if len(a) < 2 or len(b) < 2:
        return None
    t_stat, p_val = stats.ttest_ind(a, b, equal_var=False)
    ma, mb = a.mean(), b.mean()
    pct_diff = ((mb - ma) / ma) * 100.0  # negative means B is faster/lower than A
    return {
        "comparison_type": comp_type,
        "context": group_ctx,
        "metric": metric,
        "group_a": label_a,
        "group_b": label_b,
        "n_a": len(a),
        "n_b": len(b),
        "mean_a": round(ma, 2),
        "mean_b": round(mb, 2),
        "diff_b_minus_a": round(mb - ma, 2),
        "pct_change_a_to_b": round(pct_diff, 2),
        "t_stat": round(float(t_stat), 4),
        "p_value": float(p_val),
        "p_formatted": "< 0.0001" if p_val < 1e-4 else f"{p_val:.4f}",
        "significant_05": bool(p_val < 0.05),
    }


def compute_ttests(clean_pipes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    # 1. Adjacent architecture ablations + full isolation vs 1call_tmp
    arch_pairs = [
        ("isolation", "switchboard_3call_s3", "Arch: Cold-Start Amortization"),
        ("switchboard_3call_s3", "switchboard_1call_s3", "Arch: 3-Call vs 1-Call Overhead"),
        ("switchboard_1call_s3", "switchboard_1call_tmp", "Arch: S3 vs /tmp I/O"),
        ("isolation", "switchboard_1call_tmp", "Arch: Isolation vs Best Consolidated"),
    ]
    for state in ["warm", "cold"]:
        for tier in TIER_ORDER:
            for cpu in ["x86", "arm"]:
                sub = clean_pipes[
                    (clean_pipes["state"] == state)
                    & (clean_pipes["tier"] == tier)
                    & (clean_pipes["cpu"] == cpu)
                ]
                for a_name, b_name, ctype in arch_pairs:
                    for metric in ["total_rtt_ms", "total_aws_billed_ms"]:
                        res = run_welch_test(
                            sub[sub["arch"] == a_name][metric],
                            sub[sub["arch"] == b_name][metric],
                            ctype, f"{state} | {tier} | {cpu}", a_name, b_name, metric
                        )
                        if res:
                            rows.append(res)

    # 2. CPU comparisons (x86 vs arm overall)
    for state in ["warm", "cold"]:
        for tier in TIER_ORDER:
            for arch in ARCH_ORDER:
                sub = clean_pipes[
                    (clean_pipes["state"] == state)
                    & (clean_pipes["tier"] == tier)
                    & (clean_pipes["arch"] == arch)
                ]
                for metric in ["total_rtt_ms", "total_aws_billed_ms", "total_process_ms"]:
                    res = run_welch_test(
                        sub[sub["cpu"] == "x86"][metric],
                        sub[sub["cpu"] == "arm"][metric],
                        "CPU: x86 vs ARM (Fleet Overall)",
                        f"{state} | {tier} | {arch}", "x86", "arm", metric
                    )
                    if res:
                        rows.append(res)

    # 3. CPU comparisons stratified by ARM generation vs Xeon 2.50GHz (1-call cold modes)
    for tier in TIER_ORDER:
        for arch in ["switchboard_1call_s3", "switchboard_1call_tmp"]:
            sub = clean_pipes[
                (clean_pipes["state"] == "cold")
                & (clean_pipes["tier"] == tier)
                & (clean_pipes["arch"] == arch)
            ]
            xeon = sub[sub["cpu_gen"] == "Xeon @ 2.50GHz"]["total_rtt_ms"]
            for grav in ["Graviton2 (0xd0c)", "Graviton3 (0xd40)", "Graviton4 (0xd4f)"]:
                res = run_welch_test(
                    xeon,
                    sub[sub["cpu_gen"] == grav]["total_rtt_ms"],
                    "CPU: Xeon 2.50GHz vs Specific Graviton Gen",
                    f"cold | {tier} | {arch}", "Xeon @ 2.50GHz", grav, "total_rtt_ms"
                )
                if res:
                    rows.append(res)

    # 4. Cold vs Warm
    for tier in TIER_ORDER:
        for arch in ARCH_ORDER:
            for cpu in ["x86", "arm"]:
                sub = clean_pipes[
                    (clean_pipes["tier"] == tier)
                    & (clean_pipes["arch"] == arch)
                    & (clean_pipes["cpu"] == cpu)
                ]
                res = run_welch_test(
                    sub[sub["state"] == "warm"]["total_rtt_ms"],
                    sub[sub["state"] == "cold"]["total_rtt_ms"],
                    "State: Warm vs Cold",
                    f"{tier} | {arch} | {cpu}", "warm", "cold", "total_rtt_ms"
                )
                if res:
                    rows.append(res)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "ttest_comparisons.csv"), index=False)
    return df


def compute_hardware_and_step_tables(clean_steps: pd.DataFrame):
    hw = (
        clean_steps.groupby(["state", "tier", "arch", "cpu", "cpu_gen"])
        .agg(
            n_steps=("rtt_ms", "count"),
            mean_rtt_ms=("rtt_ms", "mean"),
            sd_rtt_ms=("rtt_ms", "std"),
            mean_proc_ms=("process_ms", "mean"),
            mean_init_ms=("aws_init_ms", "mean"),
            mean_steal=("cpu_steal_delta", "mean"),
        )
        .reset_index()
    )
    hw["cv_rtt_pct"] = (hw["sd_rtt_ms"] / hw["mean_rtt_ms"] * 100.0).round(2)
    for col in ["mean_rtt_ms", "sd_rtt_ms", "mean_proc_ms", "mean_init_ms", "mean_steal"]:
        hw[col] = hw[col].round(2)
    hw.to_csv(os.path.join(OUT_DIR, "hardware_heterogeneity_summary.csv"), index=False)

    step_tbl = (
        clean_steps[clean_steps["arch"].isin(["isolation", "switchboard_3call_s3"])]
        .groupby(["state", "tier", "arch", "cpu", "step_name"])
        .agg(
            n=("rtt_ms", "count"),
            mean_rtt_ms=("rtt_ms", "mean"),
            mean_billed_ms=("aws_billed_ms", "mean"),
            mean_init_ms=("aws_init_ms", "mean"),
            mean_hidden_ms=("hidden_handler_overhead_ms", "mean"),
            mean_download_ms=("download_ms", "mean"),
            mean_process_ms=("process_ms", "mean"),
            mean_upload_ms=("upload_ms", "mean"),
            max_mem_mb=("aws_max_mem_mb", "max"),
        )
        .round(2)
        .reset_index()
    )
    step_tbl.to_csv(os.path.join(OUT_DIR, "step_level_breakdown.csv"), index=False)
    return hw, step_tbl


# ------------------------- CHARTS ------------------------- #

def setup_style():
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.titleweight": "bold",
        "axes.labelweight": "bold",
        "font.size": 11,
    })


def chart_01_ablation_rtt_large(summary: pd.DataFrame):
    sub = summary[summary["tier"] == "large"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=False)
    colors = {"x86": "#2b6cb0", "arm": "#dd6b20"}

    for ax, state, title in [
        (axes[0], "cold", "Cold Start (50-Wide Burst)"),
        (axes[1], "warm", "Warm Execution (Sequential)"),
    ]:
        s = sub[sub["state"] == state]
        x = np.arange(len(ARCH_ORDER))
        w = 0.36
        for idx, cpu in enumerate(["x86", "arm"]):
            vals, errs = [], []
            for arch in ARCH_ORDER:
                row = s[(s["arch"] == arch) & (s["cpu"] == cpu)]
                vals.append(row["mean_rtt_ms"].values[0] / 1000.0)
                errs.append(row["sd_rtt_ms"].values[0] / 1000.0)
            offset = -w / 2 if idx == 0 else w / 2
            bars = ax.bar(
                x + offset, vals, w, yerr=errs, capsize=4,
                label="x86_64 (Intel Xeon)" if cpu == "x86" else "ARM64 (Graviton2/3/4)",
                color=colors[cpu], alpha=0.92, edgecolor="black", linewidth=0.6
            )
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + max(errs) * 0.15 + 0.35,
                        f"{v:.1f}s", ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([ARCH_LABELS[a] for a in ARCH_ORDER], fontsize=9)
        ax.set_ylabel("Mean Pipeline Turnaround Time (s)")
        ax.set_title(title)
        ax.set_ylim(0, max(s["mean_rtt_ms"] + s["sd_rtt_ms"]) / 1000.0 * 1.18)
        if state == "warm":
            ax.annotate(
                "Pinned on Graviton2 (0xd0c);\nother warm ARM ran on Graviton3",
                xy=(2 + w / 2, s[(s["arch"] == "switchboard_1call_s3") & (s["cpu"] == "arm")]["mean_rtt_ms"].values[0] / 1000.0),
                xytext=(1.65, 18.2),
                arrowprops=dict(arrowstyle="->", color="crimson", lw=1.2),
                fontsize=8.5, color="crimson", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", fc="#fff5f5", ec="crimson", lw=0.8)
            )
    axes[0].legend(loc="upper right", fontsize=9.5)
    fig.suptitle("4-Mode Architectural Ablation — Large Image (mallard_large.png, 12.95 MiB)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "01_ablation_rtt_large.png"), bbox_inches="tight")
    plt.close()


def chart_02_time_breakdown_stacked_large(summary: pd.DataFrame):
    sub = summary[summary["tier"] == "large"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
    comp_cols = [
        ("mean_init_ms", "AWS Init Duration", "#c53030"),
        ("mean_hidden_overhead_ms", "In-Handler JVM/SDK Cold Tax", "#ed8936"),
        ("mean_download_ms", "S3 /tmp Read & Decode", "#3182ce"),
        ("mean_process_ms", "Filter Compute (Blur+Flip+Resize)", "#38a169"),
        ("mean_upload_ms", "Encode & S3 /tmp Write", "#805ad5"),
        ("mean_net_overhead_ms", "Client-AWS Network Overhead", "#718096"),
    ]
    for ax, state, title in [(axes[0], "cold", "Cold Start Breakdown (Large)"), (axes[1], "warm", "Warm Execution Breakdown (Large)")]:
        s = sub[sub["state"] == state].copy()
        s["arch_idx"] = s["arch"].map({a: i for i, a in enumerate(ARCH_ORDER)})
        s["cpu_idx"] = s["cpu"].map({"x86": 0, "arm": 1})
        s = s.sort_values(["arch_idx", "cpu_idx"])
        labels = [f"{ARCH_SHORT[a]}\n[{c.upper()}]" for a, c in zip(s["arch"], s["cpu"])]
        y = np.arange(len(labels))
        left = np.zeros(len(labels))
        for col, lbl, color in comp_cols:
            vals = s[col].values / 1000.0
            ax.barh(y, vals, left=left, label=lbl, color=color, edgecolor="white", linewidth=0.4)
            left += vals
        for yi, tot in zip(y, left):
            ax.text(tot + 0.25, yi, f"{tot:.1f}s", va="center", fontsize=9, fontweight="bold")
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Time (seconds)")
        ax.set_title(title)
        ax.set_xlim(0, left.max() * 1.15)
    handles, lbls = axes[0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=3, fontsize=9.5, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("End-to-End Pipeline Time Decomposition — Large Image (12.95 MiB)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "02_time_breakdown_stacked_large.png"), bbox_inches="tight")
    plt.close()


def chart_03_tier_scaling(summary: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    x_mib = [TIER_SIZES[t]["input"] / (1024 ** 2) for t in TIER_ORDER]
    palette = {
        "isolation": "#c53030",
        "switchboard_3call_s3": "#dd6b20",
        "switchboard_1call_s3": "#3182ce",
        "switchboard_1call_tmp": "#2f855a",
    }
    for ax, state, title in [(axes[0], "cold", "Cold Start Scaling Across Image Sizes"), (axes[1], "warm", "Warm Execution Scaling Across Image Sizes")]:
        for arch in ARCH_ORDER:
            for cpu, ls, mk in [("x86", "-", "o"), ("arm", "--", "s")]:
                ys = []
                for tier in TIER_ORDER:
                    row = summary[(summary["state"] == state) & (summary["tier"] == tier) & (summary["arch"] == arch) & (summary["cpu"] == cpu)]
                    ys.append(row["mean_rtt_ms"].values[0] / 1000.0)
                ax.plot(x_mib, ys, linestyle=ls, marker=mk, linewidth=2.0, color=palette[arch],
                        label=f"{ARCH_SHORT[arch]} ({cpu.upper()})")
        ax.set_xticks(x_mib)
        ax.set_xticklabels(["Small\n(0.44 MiB)", "Medium\n(5.56 MiB)", "Large\n(12.95 MiB)"])
        ax.set_ylabel("Mean Pipeline RTT (s)")
        ax.set_title(title)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.suptitle("Pipeline Turnaround Scaling Across Dataset Tiers (Solid = x86_64, Dashed = ARM64)", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "03_tier_scaling.png"), bbox_inches="tight")
    plt.close()


def chart_04_arm_graviton_heterogeneity(clean_pipes: pd.DataFrame):
    sub = clean_pipes[
        (clean_pipes["state"] == "cold")
        & (clean_pipes["tier"] == "large")
        & (clean_pipes["arch"].isin(["switchboard_1call_s3", "switchboard_1call_tmp"]))
        & (clean_pipes["cpu_gen"].isin(["Xeon @ 2.50GHz", "Graviton2 (0xd0c)", "Graviton3 (0xd40)", "Graviton4 (0xd4f)"]))
    ].copy()
    sub["rtt_s"] = sub["total_rtt_ms"] / 1000.0
    sub["proc_s"] = sub["total_process_ms"] / 1000.0
    gen_order = ["Xeon @ 2.50GHz", "Graviton2 (0xd0c)", "Graviton3 (0xd40)", "Graviton4 (0xd4f)"]
    pal = {
        "Xeon @ 2.50GHz": "#4a5568",
        "Graviton2 (0xd0c)": "#e53e3e",
        "Graviton3 (0xd40)": "#dd6b20",
        "Graviton4 (0xd4f)": "#38a169",
    }

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, arch, title in [
        (axes[0], "switchboard_1call_s3", "Consolidated 1-Call S3 (Cold Large)"),
        (axes[1], "switchboard_1call_tmp", "Consolidated 1-Call /tmp (Cold Large)"),
    ]:
        s = sub[sub["arch"] == arch]
        sns.boxplot(data=s, x="cpu_gen", y="rtt_s", order=gen_order, palette=pal, ax=ax, width=0.55, showfliers=False)
        sns.stripplot(data=s, x="cpu_gen", y="rtt_s", order=gen_order, color="black", alpha=0.55, size=5, jitter=0.15, ax=ax)
        counts = s["cpu_gen"].value_counts()
        means = s.groupby("cpu_gen")["rtt_s"].mean()
        ax.set_xticklabels([f"{g}\n(n={counts.get(g, 0)})" for g in gen_order], fontsize=9)
        for idx, g in enumerate(gen_order):
            if g in means:
                ax.text(idx, means[g], f"  {means[g]:.1f}s", va="center", ha="left", fontsize=9, fontweight="bold", color="navy")
        ax.set_xlabel("")
        ax.set_ylabel("Pipeline Turnaround Time (s)")
        ax.set_title(title)
    fig.suptitle("AWS Lambda Hardware Heterogeneity in us-east-2: Intel Xeon vs. 3 Graviton Generations", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "04_arm_graviton_heterogeneity.png"), bbox_inches="tight")
    plt.close()


def chart_05_cv_comparison(clean_pipes: pd.DataFrame):
    # Compare Fleet-Wide CV vs Within-CPU-Generation CV on Cold Large
    sub = clean_pipes[(clean_pipes["state"] == "cold") & (clean_pipes["tier"] == "large")].copy()
    records = []
    for arch in ARCH_ORDER:
        for cpu in ["x86", "arm"]:
            g = sub[(sub["arch"] == arch) & (sub["cpu"] == cpu)]
            fleet_cv = (g["total_rtt_ms"].std(ddof=1) / g["total_rtt_ms"].mean()) * 100.0
            records.append({"arch": ARCH_SHORT[arch], "label": f"{cpu.upper()} Fleet-Wide", "cv": fleet_cv})
            # Dominant single generation (Xeon 2.50GHz for x86, Graviton3 0xd40 for arm)
            dom = "Xeon @ 2.50GHz" if cpu == "x86" else "Graviton3 (0xd40)"
            gd = g[g["cpu_gen"] == dom]
            if len(gd) >= 5:
                dom_cv = (gd["total_rtt_ms"].std(ddof=1) / gd["total_rtt_ms"].mean()) * 100.0
                records.append({"arch": ARCH_SHORT[arch], "label": f"{cpu.upper()} Same-Gen Only", "cv": dom_cv})

    df_cv = pd.DataFrame(records)
    fig, ax = plt.subplots(figsize=(13, 5.8))
    pal = {
        "X86 Fleet-Wide": "#2b6cb0",
        "X86 Same-Gen Only": "#90cdf4",
        "ARM Fleet-Wide": "#c05621",
        "ARM Same-Gen Only": "#fbd38d",
    }
    sns.barplot(data=df_cv, x="arch", y="cv", hue="label", palette=pal, edgecolor="black", linewidth=0.6, ax=ax)
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.text(p.get_x() + p.get_width() / 2, h + 0.35, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Coefficient of Variation — CV (%)")
    ax.set_title("Runtime Variability on Cold Large: Fleet-Wide CV vs. Same-CPU-Generation CV")
    ax.set_ylim(0, df_cv["cv"].max() * 1.2)
    ax.legend(title="Scope", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "05_cv_and_distribution.png"), bbox_inches="tight")
    plt.close()


def chart_06_cost_1m_images(cost_df: pd.DataFrame):
    sub = cost_df[cost_df["tier"] == "large"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))
    for ax, state, title in [
        (axes[0], "cold", "Cold Start Cost per 1M Large Images"),
        (axes[1], "warm", "Warm Execution Cost per 1M Large Images"),
    ]:
        s = sub[sub["state"] == state].copy()
        s["arch_idx"] = s["arch"].map({a: i for i, a in enumerate(ARCH_ORDER)})
        s["cpu_idx"] = s["cpu"].map({"x86": 0, "arm": 1})
        s = s.sort_values(["arch_idx", "cpu_idx"])
        labels = [f"{ARCH_SHORT[a]}\n[{c.upper()}]" for a, c in zip(s["arch"], s["cpu"])]
        x = np.arange(len(labels))
        c_comp = s["lambda_compute_usd"].values
        c_req = s["lambda_req_usd"].values
        c_s3 = s["s3_req_usd"].values

        ax.bar(x, c_comp, label="Lambda Compute (GB-s)", color="#3182ce", edgecolor="black", linewidth=0.5)
        ax.bar(x, c_req, bottom=c_comp, label="Lambda Requests", color="#ecc94b", edgecolor="black", linewidth=0.5)
        ax.bar(x, c_s3, bottom=c_comp + c_req, label="S3 GET/PUT Requests", color="#e53e3e", edgecolor="black", linewidth=0.5)

        totals = c_comp + c_req + c_s3
        for xi, tot, sav in zip(x, totals, s["savings_vs_iso_x86_pct"]):
            tag = f"${tot:,.0f}" if sav == 0 else f"${tot:,.0f}\n(-{sav:.0f}%)"
            ax.text(xi, tot + totals.max() * 0.02, tag, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8, rotation=20, ha="right")
        ax.set_ylabel("Total AWS Hosting Cost ($ / 1,000,000 Images)")
        ax.set_title(title)
        ax.set_ylim(0, totals.max() * 1.18)
    axes[0].legend(loc="upper right", fontsize=9.5)
    fig.suptitle("Scaled 1,000,000-Image Cloud Hosting Cost (us-east-2, 2048 MB RAM)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "06_cost_1m_images.png"), bbox_inches="tight")
    plt.close()


def chart_07_per_step_profile(step_tbl: pd.DataFrame):
    sub = step_tbl[(step_tbl["state"] == "warm") & (step_tbl["tier"] == "large") & (step_tbl["arch"] == "isolation")].copy()
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    step_order = ["blur", "flip", "resize"]
    labels, dl, proc, ul = [], [], [], []
    for st in step_order:
        for cpu in ["x86", "arm"]:
            r = sub[(sub["step_name"] == st) & (sub["cpu"] == cpu)].iloc[0]
            labels.append(f"{st.capitalize()}\n({cpu.upper()})")
            dl.append(r["mean_download_ms"] / 1000.0)
            proc.append(r["mean_process_ms"] / 1000.0)
            ul.append(r["mean_upload_ms"] / 1000.0)
    x = np.arange(len(labels))
    dl, proc, ul = np.array(dl), np.array(proc), np.array(ul)
    ax.bar(x, dl, label="S3 Download + Decode", color="#3182ce", edgecolor="black", linewidth=0.5)
    ax.bar(x, proc, bottom=dl, label="Filter Compute", color="#38a169", edgecolor="black", linewidth=0.5)
    ax.bar(x, ul, bottom=dl + proc, label="PNG Encode + S3 Upload", color="#805ad5", edgecolor="black", linewidth=0.5)
    tots = dl + proc + ul
    for xi, tot, p_val in zip(x, tots, proc):
        ax.text(xi, tot + 0.12, f"{tot:.2f}s\n({p_val/tot*100:.0f}% CPU)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("Mean Stage Runtime (s)")
    ax.set_title("Per-Stage I/O vs. Compute Profile — Full Isolation Warm Large (12.95 MiB)")
    ax.set_ylim(0, tots.max() * 1.2)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "07_per_step_profile.png"), bbox_inches="tight")
    plt.close()


def chart_08_tmp_exhaustion(all_pipes: pd.DataFrame):
    sub = all_pipes[
        (all_pipes["arch"] == "switchboard_1call_tmp")
        & (all_pipes["state"] == "warm")
        & (all_pipes["tier"] == "large")
    ].sort_values("iteration")

    fig, ax = plt.subplots(figsize=(11.5, 5.2))
    for cpu, color, lbl in [("x86", "#2b6cb0", "x86_64 (Xeon 2.50GHz)"), ("arm", "#dd6b20", "ARM64 (Graviton3)")]:
        g = sub[sub["cpu"] == cpu]
        ok = g[g["status"] == "success"]
        err = g[g["status"] != "success"]
        ax.plot(ok["iteration"], ok["total_rtt_ms"] / 1000.0, marker="o", ms=4, lw=1.8, color=color, label=f"{lbl} — Success")
        ax.scatter(err["iteration"], err["total_rtt_ms"] / 1000.0, marker="X", s=90, color="crimson", zorder=5,
                   label="Failed: I/O error writing PNG (/tmp 512 MB full)" if cpu == "x86" else None)

    ax.axvline(44.5, color="crimson", linestyle="--", linewidth=1.4)
    ax.text(44.8, 9.6, "Iteration 45:\n512 MB /tmp exhausted\non BOTH x86 & ARM", color="crimson", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("Sequential Warm Iteration (following 50 Small + 50 Medium runs on same container)")
    ax.set_ylabel("Pipeline Turnaround Time (s)")
    ax.set_title("Operational Limit of Unbounded /tmp Caching on Long-Lived Warm Containers")
    ax.set_xlim(0, 51.5)
    ax.set_ylim(5.0, 10.6)
    ax.legend(loc="lower left", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "08_tmp_exhaustion_timeline.png"), bbox_inches="tight")
    plt.close()


def write_executive_report(all_pipes, clean_pipes, summary, cost_df, ttests, hw):
    lines = []
    lines.append("========================================================================")
    lines.append("TCSS 462 SERVERLESS IMAGE PIPELINE — EXECUTIVE STATISTICAL REPORT")
    lines.append("========================================================================")
    lines.append(f"Total pipelines recorded: {len(all_pipes)} | Clean pure-state pipelines analyzed: {len(clean_pipes)}")
    lines.append(f"Excluded: {(all_pipes['status']!='success').sum()} /tmp disk-full errors + "
                 f"{((all_pipes['status']=='success') & (~all_pipes['is_clean'])).sum()} impure state runs\n")

    lines.append("--- 1. LARGE TIER (12.95 MiB) PERFORMANCE & COST SUMMARY ---")
    m = summary[summary["tier"] == "large"].merge(
        cost_df[cost_df["tier"] == "large"][["state", "tier", "arch", "cpu", "total_usd_per_1m", "savings_vs_iso_x86_pct"]],
        on=["state", "tier", "arch", "cpu"]
    )
    cols = ["state", "arch", "cpu", "n_clean", "mean_rtt_ms", "sd_rtt_ms", "cv_rtt_pct",
            "mean_billed_ms", "mean_init_ms", "mean_hidden_overhead_ms", "total_usd_per_1m", "savings_vs_iso_x86_pct"]
    lines.append(m[cols].to_string(index=False))

    lines.append("\n--- 2. KEY WELCH'S T-TESTS (LARGE TIER, TOTAL RTT) ---")
    t_large = ttests[(ttests["context"].str.contains("large")) & (ttests["metric"] == "total_rtt_ms")]
    t_cols = ["comparison_type", "context", "group_a", "group_b", "mean_a", "mean_b", "pct_change_a_to_b", "t_stat", "p_formatted", "significant_05"]
    lines.append(t_large[t_cols].to_string(index=False))

    lines.append("\n--- 3. ARM64 & X86_64 HARDWARE HETEROGENEITY (COLD LARGE, 1-CALL MODES) ---")
    hw_sub = hw[(hw["state"] == "cold") & (hw["tier"] == "large") & (hw["arch"].isin(["switchboard_1call_s3", "switchboard_1call_tmp"]))]
    lines.append(hw_sub[["arch", "cpu", "cpu_gen", "n_steps", "mean_rtt_ms", "cv_rtt_pct", "mean_proc_ms", "mean_steal"]].to_string(index=False))

    report = "\n".join(lines)
    report_path = os.path.join(OUT_DIR, "executive_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(report)
    print(f"\nSaved all CSVs to {OUT_DIR}/ and 8 PNG charts to {CHART_DIR}/")


def main():
    setup_style()
    all_pipes, all_steps, clean_pipes, clean_steps = load_and_clean()
    summary = compute_config_summary(clean_pipes)
    cost_df = compute_cost_model(summary)
    ttests = compute_ttests(clean_pipes)
    hw, step_tbl = compute_hardware_and_step_tables(clean_steps)

    chart_01_ablation_rtt_large(summary)
    chart_02_time_breakdown_stacked_large(summary)
    chart_03_tier_scaling(summary)
    chart_04_arm_graviton_heterogeneity(clean_pipes)
    chart_05_cv_comparison(clean_pipes)
    chart_06_cost_1m_images(cost_df)
    chart_07_per_step_profile(step_tbl)
    chart_08_tmp_exhaustion(all_pipes)

    write_executive_report(all_pipes, clean_pipes, summary, cost_df, ttests, hw)


if __name__ == "__main__":
    main()
