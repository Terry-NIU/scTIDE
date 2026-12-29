# main.py
import os
import torch.multiprocessing as mp

from lib.split_csv import split_csv_by_header_groups
from lib.sctide import run_energy_pipeline
from lib.visualization import run_revise_analysis


def main():

    INPUT_BIG_CSV = "data/GSE107122.csv"
    SPLIT_DIR = "split_output"
    FINAL_OUTPUT = "all_results"

    # 1) split
    split_csv_by_header_groups(
        input_csv=INPUT_BIG_CSV,
        output_dir=SPLIT_DIR,
        keep_first_col=True,
        base_start_col=1,
        base_width=64,
        encoding="utf-8",
        skip_unknown=True,   
    )

    # 2) loop each split csv and run pipeline
    os.makedirs(FINAL_OUTPUT, exist_ok=True)

    for fname in sorted(os.listdir(SPLIT_DIR)):
        if not fname.lower().endswith(".csv"):
            continue
        csv_path = os.path.join(SPLIT_DIR, fname)

        
        run_energy_pipeline(
            csv_path=csv_path,
            out_root=FINAL_OUTPUT,
            base_cols=64,        # the scale of the reference group
            topk_ratio=0.1,      # pick an average of top 10% PES to represent the score of each cell
            sigma=0.1,
            max_workers=8
        )
    out = run_revise_analysis(
        input_dir="all_results",      #
        target_group_idx=2,           # target group for two sample t-test
        show_plot=True,
        fig_save_path="boxplot"#
    )

    print(out["combined_path"])
    print(out["test_results"].keys())
if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()