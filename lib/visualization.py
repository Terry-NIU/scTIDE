# revise_analysis.py
import os
import re
from typing import List, Tuple, Optional, Dict, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats


# -----------------------------
# data cleaning
# -----------------------------
def extract_num(col_name: str) -> Tuple[str, float]:

    if col_name.startswith("E"):
        m = re.search(r"E(\d+(?:\.\d+)?)", col_name)
        return ("E", float(m.group(1)) if m else float("inf"))
    if col_name.startswith("P"):
        m = re.search(r"P(\d+(?:\.\d+)?)", col_name)
        return ("P", float(m.group(1)) if m else float("inf"))
    if re.search(r"day", col_name, re.IGNORECASE):
        m = re.search(r"day(\d+(?:\.\d+)?)", col_name, re.IGNORECASE)
        return ("D", float(m.group(1)) if m else float("inf"))
    return ("Z", float("inf"))  # 不含数字的列


def remove_outliers_iqr(series: pd.Series) -> pd.Series:

    s = series.dropna()
    if s.empty:
        return s
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    lb = q1 - 1.5 * iqr
    ub = q3 + 1.5 * iqr
    return s[(s >= lb) & (s <= ub)]


def compute_sei(data: pd.Series, bins: int = 20) -> float:
    """Shannon SEI"""
    data = data.dropna()
    if len(data) == 0:
        return np.nan
    hist, _ = np.histogram(data, bins=bins, density=True)
    if np.sum(hist) == 0:
        return np.nan
    p = hist / np.sum(hist)
    p = p[p > 0]
    return -np.sum(p * np.log(p))


# -----------------------------
# 文件名解析 & 合并 revise
# -----------------------------
def extract_prefix_before_revise(filename: str) -> str:
    """

    Day1.5_revise.csv -> Day1.5
    """
    m = re.match(r"(.+?)_revise\.(csv|xlsx)$", filename, flags=re.IGNORECASE)
    if m:
        return m.group(1)
    return os.path.splitext(filename)[0]


def parse_time_from_name(name: str) -> float:

    nums = re.findall(r"(\d+(?:\.\d+)?)", str(name))
    if not nums:
        return float("inf")
    return float(nums[-1])


def process_file_revise(file_path: str, series_name: str, quantile_q: float = 0.9) -> Optional[pd.Series]:

    try:
        if file_path.lower().endswith(".xlsx"):
            df = pd.read_excel(file_path)
        else:
            df = pd.read_csv(file_path)

        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if not numeric_cols:
            print(f"⚠️ warning: {file_path} has no numerical columns")
            return None

        rep = {}
        for col in numeric_cols:
            col_data = df[col].dropna()
            if len(col_data) == 0:
                continue
            threshold = col_data.quantile(quantile_q)  #  0.9 => top 10%
            top_data = col_data[col_data >= threshold]
            rep[col] = top_data.mean() if len(top_data) > 0 else col_data.mean()

        if not rep:
            print(f"⚠️ warning: {file_path} all the columns are empty")
            return None

        return pd.Series(rep, name=str(series_name))

    except Exception as e:
        print(f"error when processing {file_path}: {e}")
        return None


def build_combined_representative_scores(
    input_dir: str = ".",
    pattern: str = r".+_revise\.(csv|xlsx)$",
    quantile_q: float = 0.9,
    save_path: Optional[str] = "combined_representative_scores.xlsx",
) -> pd.DataFrame:

    files = [
        f for f in os.listdir(input_dir)
        if re.match(pattern, f, flags=re.IGNORECASE)
    ]
    if not files:
        raise FileNotFoundError(f"In  {input_dir} there is no matching file：{pattern}")

    all_series = []
    for f in files:
        prefix = extract_prefix_before_revise(f)
        fp = os.path.join(input_dir, f)
        s = process_file_revise(fp, prefix, quantile_q=quantile_q)
        if s is not None:
            all_series.append(s)

    if not all_series:
        raise RuntimeError("unsuccessful for processing all the files")

    final_df = pd.concat(all_series, axis=1)

    # ranking with time
    sorted_cols = sorted(final_df.columns, key=lambda c: (parse_time_from_name(c), str(c).lower()))
    final_df = final_df[sorted_cols]

    if save_path:
        final_df.to_excel(save_path, index=True)

    return final_df


# -----------------------------
# boxplot + Welch t-test + SEI
# -----------------------------
def plot_boxplot_with_t_test(
    df_or_path: Union[str, pd.DataFrame],
    target_group_idx: Optional[int] = None,
    alpha: float = 0.05,
    quantile_threshold: float = 0.1,
    show_means: bool = True,
    custom_palette: Optional[List[str]] = None,
) -> Tuple[plt.Figure, pd.DataFrame, Dict, Dict]:
    """
    - Input：DataFrame or Excel path
    - fliter
    - ranking：E -> P -> day

    """
    # 1) load
    if isinstance(df_or_path, str):
        df = pd.read_excel(df_or_path)
    else:
        df = df_or_path.copy()

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    df_numeric = df[numeric_cols]

    # 2) quantile filter
    quantile_thresholds = df_numeric.quantile(quantile_threshold)
    df_filtered = df_numeric.apply(lambda col: col.where(col >= quantile_thresholds[col.name]))

    # 3) IQR remove
    df_iqr_filtered = pd.DataFrame()
    for col in df_filtered.columns:
        df_iqr_filtered[col] = remove_outliers_iqr(df_filtered[col])

    # 4) sort columns by your logic
    non_digit_cols = [c for c in df_iqr_filtered.columns if not re.search(r"\d", c)]
    other_cols = [c for c in df_iqr_filtered.columns if c not in non_digit_cols]
    sort_keys = [extract_num(c) for c in other_cols]
    sorted_other_cols = [c for _, c in sorted(zip(sort_keys, other_cols))]
    final_cols = sorted_other_cols + non_digit_cols
    df_sorted = df_iqr_filtered[final_cols]

    means = df_sorted.mean()

    # 5) SEI
    sei_dict = {c: compute_sei(df_sorted[c]) for c in final_cols}

    # 6) plot
    if custom_palette is None:
        custom_palette = ["#A6C9E2", "#F69A62", "#8FA3CE", "#2C56A0",
                          "#639282", "#6BB59E", "#F39191", "#B09EC8"]

    fig, ax = plt.subplots(figsize=(6, 6))
    x_positions = np.arange(len(means))
    palette_used = custom_palette[:len(final_cols)]

    boxplot = sns.boxplot(
        data=df_sorted,
        ax=ax,
        palette=palette_used,
        showfliers=False,
        linewidth=2
    )

    ax.set_title("Boxplot with Independent t-test", fontsize=14, pad=20)
    ax.set_xlabel("Column Name", fontsize=12)
    ax.set_ylabel("Value Distribution", fontsize=12)
    ax.grid(False)

    if show_means:
        ax.plot(
            x_positions, means,
            marker="D", markersize=8,
            color="red", markerfacecolor="red",
            markeredgecolor="black",
            linestyle="-", linewidth=3, zorder=3
        )

    # 7) Welch t-test (greater)
    test_results: Dict = {}
    if target_group_idx is not None:
        if not 0 <= target_group_idx < len(final_cols):
            raise ValueError(f"target_group_idx={target_group_idx} 超出范围 0..{len(final_cols)-1}")

        target_col = final_cols[target_group_idx]
        target_data = df_sorted[target_col].dropna()

        if target_group_idx == 1 and len(final_cols) > 2:
            compare_groups = [0, 2]
        elif target_group_idx > 1:
            compare_groups = [target_group_idx - 1, target_group_idx - 2]
        else:
            compare_groups = []

        print("\n=== independent two sample t-test ===")
        for comp_idx in compare_groups:
            comp_col = final_cols[comp_idx]
            comp_data = df_sorted[comp_col].dropna()

            t_stat, p_value = stats.ttest_ind(
                target_data, comp_data,
                equal_var=False,
                alternative="greater"
            )

            pooled_std = np.sqrt(((target_data.std(ddof=1) ** 2) + (comp_data.std(ddof=1) ** 2)) / 2)
            cohen_d = np.nan if (pooled_std == 0 or np.isnan(pooled_std)) else (target_data.mean() - comp_data.mean()) / pooled_std
            significant = (p_value < alpha)
            note = "significantly increase ↑" if significant else "not significant"

            print(f"{target_col} vs {comp_col}:")
            print(f"  mean(target)={target_data.mean():.3f}, mean(comp)={comp_data.mean():.3f}")
            print(f"  t={t_stat:.3f}, p={p_value:.4e}, d={cohen_d:.3f}, {note}\n")

            test_results[f"{target_col}_vs_{comp_col}"] = {
                "target_group": target_col,
                "comparison_group": comp_col,
                "mean_target": float(target_data.mean()),
                "mean_comparison": float(comp_data.mean()),
                "t_statistic": float(t_stat),
                "p_value": float(p_value),
                "cohen_d": float(cohen_d) if not np.isnan(cohen_d) else np.nan,
                "significant": bool(significant),
            }

        # highlight target
        for i, box in enumerate(boxplot.artists):
            if i == target_group_idx:
                box.set_edgecolor("red")
                box.set_linewidth(3)
                for line in boxplot.lines[i * 6: i * 6 + 6]:
                    line.set_color("red")
                    line.set_linewidth(2)

    ax.tick_params(axis="x", rotation=45)
    ax.set_xticks(np.arange(len(final_cols)))
    ax.set_xticklabels(final_cols, fontsize=9)
    for spine in ax.spines.values():
        spine.set_linewidth(3)

    plt.tight_layout()
    return fig, df_sorted, test_results, sei_dict



def run_revise_analysis(
    input_dir: str = ".",
    target_group_idx: Optional[int] = None,
    quantile_q: float = 0.9,
    combined_save_path: str = "combined_representative_scores.xlsx",
    filtered_save_path: Optional[str] = "filtered_data.xlsx",
    fig_save_path: Optional[str] = "boxplot_with_t_test.png",
    alpha: float = 0.05,
    quantile_threshold: float = 0.1,
    show_plot: bool = True,
    show_means: bool = True,
) -> Dict:
    """
    一站式：
    1)  *_revise  -> combined_save_path
    2) boxplot + Welch t-test + SEI
    3) saving data and figures


    """
    final_df = build_combined_representative_scores(
        input_dir=input_dir,
        quantile_q=quantile_q,
        save_path=combined_save_path
    )

    fig, df_filtered, test_results, sei_dict = plot_boxplot_with_t_test(
        final_df,
        target_group_idx=target_group_idx,
        alpha=alpha,
        quantile_threshold=quantile_threshold,
        show_means=show_means
    )

    if filtered_save_path:
        df_filtered.to_excel(filtered_save_path, index=False)
    if fig_save_path:
        fig.savefig(fig_save_path, dpi=300, bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    return {
        "final_df": final_df,
        "df_filtered": df_filtered,
        "test_results": test_results,
        "sei_dict": sei_dict,
        "fig": fig,
        "combined_path": combined_save_path,
        "filtered_path": filtered_save_path,
        "fig_path": fig_save_path,
    }



if __name__ == "__main__":
    out = run_revise_analysis(
        input_dir=".",
        target_group_idx=2,
        quantile_q=0.9,
        combined_save_path="combined_representative_scores.xlsx",
        filtered_save_path="filtered_data.xlsx",
        fig_save_path="boxplot_with_t_test.png",
        alpha=0.05,
        quantile_threshold=0.1,
        show_plot=True
    )

    print("\n=== t 检验结果 ===")
    for key, val in out["test_results"].items():
        print(f"\n对比: {key}")
        print(f"  目标组: {val['target_group']}")
        print(f"  比较组: {val['comparison_group']}")
        print(f"  mean(target)={val['mean_target']:.4f}")
        print(f"  mean(comp)={val['mean_comparison']:.4f}")
        print(f"  t统计量: {val['t_statistic']:.4f}")
        print(f"  p值: {val['p_value']:.4e}")
        print(f"  Cohen's d: {val['cohen_d']}")
        print(f"  是否显著: {'是' if val['significant'] else '否'}")

    print("\n=== SEI（Shannon Entropy Index）===\n")
    for col, sei_val in out["sei_dict"].items():
        print(f"{col}: SEI = {sei_val:.4f}")