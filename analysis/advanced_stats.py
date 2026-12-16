import os
import numpy as np
import pandas as pd
from scipy import stats

PIPES_CSV = os.path.join("testing", "results", "benchmark_pipelines_final.csv")
STEPS_CSV = os.path.join("testing", "results", "benchmark_steps_final.csv")
OUT_DIR = os.path.join("analysis", "output")
os.makedirs(OUT_DIR, exist_ok=True)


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


def load_clean():
    pipes = pd.read_csv(PIPES_CSV)
    steps = pd.read_csv(STEPS_CSV)
    steps["cpu_gen"] = [map_cpu_gen(c, t) for c, t in zip(steps["cpu"], steps["cpu_type"])]
    run_cpu = (
        steps.groupby("run_id")["cpu_gen"]
        .agg(lambda s: s.iloc[0] if s.nunique() == 1 else "Mixed")
        .rename("cpu_gen")
    )
    pipes = pipes.merge(run_cpu, on="run_id", how="left")
    expected_cold = np.where(pipes["arch"] == "isolation", 3, 1)
    is_pure = np.where(pipes["state"] == "warm", pipes["any_cold"] == 0, pipes["cold_steps"] == expected_cold)
    return pipes[(pipes["status"] == "success") & is_pure].copy()


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    pooled_sd = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
    return float((np.mean(b) - np.mean(a)) / pooled_sd) if pooled_sd > 0 else 0.0


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, p * (m - rank))
        running_max = max(running_max, val)
        adj[orig_idx] = running_max
    return adj


def distribution_diagnostics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (state, tier, arch, cpu), g in df.groupby(["state", "tier", "arch", "cpu"]):
        x = g["total_rtt_ms"].to_numpy(dtype=float)
        n = len(x)
        mean = float(np.mean(x))
        sd = float(np.std(x, ddof=1))
        se = sd / np.sqrt(n)
        ci_half = float(stats.t.ppf(0.975, df=n - 1) * se)

        q1, med, q3 = np.percentile(x, [25, 50, 75])
        iqr = float(q3 - q1)
        iqr_outliers = int(np.sum((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)))

        # Modified Z-score using MAD (robust outlier check; threshold |M| > 3.5)
        mad = float(np.median(np.abs(x - med)))
        mod_z_outliers = int(np.sum(np.abs(0.6745 * (x - med) / mad) > 3.5)) if mad > 0 else 0
        std_z_outliers = int(np.sum(np.abs((x - mean) / sd) > 3.0)) if sd > 0 else 0

        sw_stat, sw_p = stats.shapiro(x) if n >= 3 else (np.nan, np.nan)

        rows.append({
            "state": state, "tier": tier, "arch": arch, "cpu": cpu, "n": n,
            "mean_ms": round(mean, 2), "sd_ms": round(sd, 2),
            "ci95_low_ms": round(mean - ci_half, 2), "ci95_high_ms": round(mean + ci_half, 2),
            "ci95_half_ms": round(ci_half, 2),
            "median_ms": round(float(med), 2), "iqr_ms": round(iqr, 2),
            "skewness": round(float(stats.skew(x, bias=False)), 3),
            "kurtosis_excess": round(float(stats.kurtosis(x, bias=False)), 3),
            "shapiro_w": round(float(sw_stat), 4),
            "shapiro_p": float(sw_p),
            "normal_at_05": bool(sw_p >= 0.05),
            "outliers_std_z3": std_z_outliers,
            "outliers_mod_z35": mod_z_outliers,
            "outliers_iqr": iqr_outliers,
        })
    out = pd.DataFrame(rows).sort_values(["tier", "state", "arch", "cpu"])
    out.to_csv(os.path.join(OUT_DIR, "stats_distribution_diagnostics.csv"), index=False)
    return out


def pairwise_tests_with_effect_size(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    arch_pairs = [
        ("isolation", "switchboard_3call_s3"),
        ("switchboard_3call_s3", "switchboard_1call_s3"),
        ("switchboard_1call_s3", "switchboard_1call_tmp"),
        ("isolation", "switchboard_1call_tmp"),
    ]
    for state in ["warm", "cold"]:
        for tier in ["small", "medium", "large"]:
            for cpu in ["x86", "arm"]:
                sub = df[(df["state"] == state) & (df["tier"] == tier) & (df["cpu"] == cpu)]
                for a_lbl, b_lbl in arch_pairs:
                    a = sub[sub["arch"] == a_lbl]["total_rtt_ms"].to_numpy()
                    b = sub[sub["arch"] == b_lbl]["total_rtt_ms"].to_numpy()
                    t_stat, t_p = stats.ttest_ind(a, b, equal_var=False)
                    u_stat, u_p = stats.mannwhitneyu(a, b, alternative="two-sided")
                    rows.append({
                        "family": "architecture",
                        "context": f"{state} | {tier} | {cpu}",
                        "group_a": a_lbl, "group_b": b_lbl,
                        "mean_a": round(float(np.mean(a)), 2), "mean_b": round(float(np.mean(b)), 2),
                        "pct_diff": round(((np.mean(b) - np.mean(a)) / np.mean(a)) * 100.0, 2),
                        "cohens_d": round(cohens_d(a, b), 3),
                        "welch_t": round(float(t_stat), 3), "welch_p": float(t_p),
                        "mannwhitney_u": round(float(u_stat), 1), "mannwhitney_p": float(u_p),
                    })
            for arch in ["isolation", "switchboard_3call_s3", "switchboard_1call_s3", "switchboard_1call_tmp"]:
                sub = df[(df["state"] == state) & (df["tier"] == tier) & (df["arch"] == arch)]
                a = sub[sub["cpu"] == "x86"]["total_rtt_ms"].to_numpy()
                b = sub[sub["cpu"] == "arm"]["total_rtt_ms"].to_numpy()
                t_stat, t_p = stats.ttest_ind(a, b, equal_var=False)
                u_stat, u_p = stats.mannwhitneyu(a, b, alternative="two-sided")
                rows.append({
                    "family": "cpu_x86_vs_arm",
                    "context": f"{state} | {tier} | {arch}",
                    "group_a": "x86", "group_b": "arm",
                    "mean_a": round(float(np.mean(a)), 2), "mean_b": round(float(np.mean(b)), 2),
                    "pct_diff": round(((np.mean(b) - np.mean(a)) / np.mean(a)) * 100.0, 2),
                    "cohens_d": round(cohens_d(a, b), 3),
                    "welch_t": round(float(t_stat), 3), "welch_p": float(t_p),
                    "mannwhitney_u": round(float(u_stat), 1), "mannwhitney_p": float(u_p),
                })

    out = pd.DataFrame(rows)
    out["welch_p_holm"] = holm_bonferroni(out["welch_p"].tolist())
    out["mw_p_holm"] = holm_bonferroni(out["mannwhitney_p"].tolist())
    out["agree_sig_05"] = (out["welch_p_holm"] < 0.05) & (out["mw_p_holm"] < 0.05)
    out.to_csv(os.path.join(OUT_DIR, "stats_pairwise_rigorous.csv"), index=False)
    return out


def variance_equality_tests(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    sub = df[(df["state"] == "cold") & (df["tier"] == "large")]
    for arch in ["isolation", "switchboard_3call_s3", "switchboard_1call_s3", "switchboard_1call_tmp"]:
        g = sub[sub["arch"] == arch]
        x86_all = g[g["cpu"] == "x86"]["total_rtt_ms"].to_numpy()
        arm_all = g[g["cpu"] == "arm"]["total_rtt_ms"].to_numpy()
        stat_all, p_all = stats.levene(x86_all, arm_all, center="median")

        x86_dom = g[g["cpu_gen"] == "Xeon @ 2.50GHz"]["total_rtt_ms"].to_numpy()
        arm_dom = g[g["cpu_gen"] == "Graviton3 (0xd40)"]["total_rtt_ms"].to_numpy()
        if len(x86_dom) >= 5 and len(arm_dom) >= 5:
            stat_dom, p_dom = stats.levene(x86_dom, arm_dom, center="median")
        else:
            stat_dom, p_dom = np.nan, np.nan

        rows.append({
            "arch": arch,
            "x86_fleet_sd": round(float(np.std(x86_all, ddof=1)), 2),
            "arm_fleet_sd": round(float(np.std(arm_all, ddof=1)), 2),
            "bf_stat_fleet": round(float(stat_all), 3),
            "bf_p_fleet": float(p_all),
            "x86_samegen_sd": round(float(np.std(x86_dom, ddof=1)), 2) if len(x86_dom) >= 5 else np.nan,
            "arm_samegen_sd": round(float(np.std(arm_dom, ddof=1)), 2) if len(arm_dom) >= 5 else np.nan,
            "bf_stat_samegen": round(float(stat_dom), 3) if not np.isnan(stat_dom) else np.nan,
            "bf_p_samegen": float(p_dom) if not np.isnan(p_dom) else np.nan,
        })
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT_DIR, "stats_variance_levene.csv"), index=False)
    return out


def two_way_anova_interaction(df: pd.DataFrame, state: str, tier: str, subset_note: str):
    """Unweighted-means / OLS Type-II two-way ANOVA for Arch x CPU using numpy lstsq."""
    sub = df[(df["state"] == state) & (df["tier"] == tier)].copy()
    y = sub["total_rtt_ms"].to_numpy(dtype=float)
    n = len(y)

    # Design matrices with dummy encoding
    d_arch = pd.get_dummies(sub["arch"], drop_first=True, dtype=float)
    d_cpu = pd.get_dummies(sub["cpu"], drop_first=True, dtype=float)
    d_int = pd.DataFrame(
        {f"{a}:{c}": d_arch[a] * d_cpu[c] for a in d_arch.columns for c in d_cpu.columns}
    )

    def sse(X_df):
        X = np.column_stack([np.ones(n), X_df.to_numpy(dtype=float)]) if X_df.shape[1] > 0 else np.ones((n, 1))
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        return float(np.sum(resid ** 2)), X.shape[1]

    sse_full, p_full = sse(pd.concat([d_arch, d_cpu, d_int], axis=1))
    sse_add, p_add = sse(pd.concat([d_arch, d_cpu], axis=1))
    sse_cpu_only, _ = sse(d_cpu)
    sse_arch_only, _ = sse(d_arch)

    df_resid = n - p_full
    ms_resid = sse_full / df_resid

    results = []
    for term, ss, df_term in [
        ("Arch (main)", sse_cpu_only - sse_add, d_arch.shape[1]),
        ("CPU (main)", sse_arch_only - sse_add, d_cpu.shape[1]),
        ("Arch x CPU (interaction)", sse_add - sse_full, d_int.shape[1]),
    ]:
        f_val = (ss / df_term) / ms_resid
        p_val = float(stats.f.sf(f_val, df_term, df_resid))
        eta_sq_partial = ss / (ss + sse_full)
        results.append({
            "subset": subset_note, "state": state, "tier": tier, "term": term,
            "df": f"{df_term}, {df_resid}", "F_stat": round(float(f_val), 3),
            "p_value": p_val, "partial_eta_sq": round(float(eta_sq_partial), 4),
        })
    return results


def main():
    df = load_clean()
    diag = distribution_diagnostics(df)
    pw = pairwise_tests_with_effect_size(df)
    lev = variance_equality_tests(df)

    anova_rows = []
    anova_rows += two_way_anova_interaction(df, "cold", "large", "all_4_archs_fleet")
    anova_rows += two_way_anova_interaction(df, "warm", "large", "all_4_archs_fleet")
    # Matched warm subset (excludes warm 1call_s3 where ARM was pinned on Graviton2)
    matched_warm = df[df["arch"] != "switchboard_1call_s3"]
    anova_rows += two_way_anova_interaction(matched_warm, "warm", "large", "3_archs_matched_graviton3")
    anova_df = pd.DataFrame(anova_rows)
    anova_df.to_csv(os.path.join(OUT_DIR, "stats_two_way_anova.csv"), index=False)

    print("=== 1. LARGE TIER DISTRIBUTION DIAGNOSTICS (CI, NORMALITY, OUTLIERS) ===")
    cols = ["state", "arch", "cpu", "mean_ms", "ci95_half_ms", "median_ms", "iqr_ms",
            "skewness", "shapiro_p", "normal_at_05", "outliers_mod_z35", "outliers_iqr"]
    print(diag[diag["tier"] == "large"][cols].to_string(index=False))

    print("\n=== 2. BROWN-FORSYTHE VARIANCE EQUALITY TEST (COLD LARGE: X86 vs ARM) ===")
    print(lev.to_string(index=False))

    print("\n=== 3. TWO-WAY ANOVA: ARCHITECTURE x CPU INTERACTION (LARGE) ===")
    print(anova_df.to_string(index=False))

    print("\n=== 4. LARGE TIER PAIRWISE: WELCH vs MANN-WHITNEY + COHEN'S D (HOLM-CORRECTED) ===")
    pw_l = pw[pw["context"].str.contains("large")]
    pcols = ["context", "group_a", "group_b", "pct_diff", "cohens_d", "welch_p_holm", "mw_p_holm", "agree_sig_05"]
    print(pw_l[pcols].to_string(index=False))


if __name__ == "__main__":
    main()
