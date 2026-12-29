# split_csv.py
import os
import re
import pandas as pd

def sanitize_filename(name: str) -> str:
    name = str(name).strip()
    if name == "" or name.lower() == "nan":
        name = "unknown"
    name = re.sub(r'[\\/:*?"<>|]+', "_", name)
    name = re.sub(r"\s+", " ", name).strip()
    return name

def split_csv_by_header_groups(
    input_csv: str,
    output_dir: str,
    keep_first_col: bool = True,
    base_start_col: int = 1,
    base_width: int = 32,
    encoding: str = "utf-8",
    skip_unknown: bool = False,
):
    """
    Read CSV with header=None. Group columns (except first column) by the first row's value,
    then write multiple CSVs: (col0 optional) + base block + each group's columns.
    """
    os.makedirs(output_dir, exist_ok=True)

    df = pd.read_csv(input_csv, header=None, encoding=encoding)
    ncols = df.shape[1]
    if ncols <= base_start_col:
        raise ValueError(f"CSV has only {ncols} columns; nothing to split.")

    base_end_col = min(base_start_col + base_width - 1, ncols - 1)
    base_cols = list(range(base_start_col, base_end_col + 1))

    header_row = df.iloc[0, :]

    group_candidate_cols = [
        c for c in range(ncols)
        if (c != 0) and (c not in base_cols)
    ]

    groups = {}
    for c in group_candidate_cols:
        field = header_row.iloc[c]
        key = str(field).strip()
        if key == "" or key.lower() == "nan":
            key = "unknown"
        groups.setdefault(key, []).append(c)

    prefix_cols = ([0] if keep_first_col else []) + base_cols

    used_names = set()
    wrote = 0
    for field_name, cols in groups.items():
        if skip_unknown and field_name == "unknown":
            continue

        safe = sanitize_filename(field_name)
        out_name = safe
        k = 1
        while out_name.lower() in used_names:
            k += 1
            out_name = f"{safe}_{k}"
        used_names.add(out_name.lower())

        out_path = os.path.join(output_dir, f"{out_name}.csv")
        out_df = df.loc[:, prefix_cols + cols]
        out_df.to_csv(out_path, index=False, header=False, encoding=encoding)
        wrote += 1

    print(f"[split_csv] Done. Wrote {wrote} files to: {output_dir}")
    if "unknown" in groups:
        print(f"[split_csv] Note: unknown group columns = {groups['unknown']} (set skip_unknown=True to skip)")