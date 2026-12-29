
import os
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

from tqdm import tqdm
import numpy as np
import pandas as pd
import torch
from torchcfm import ExactOptimalTransportConditionalFlowMatcher
from torch.optim import Adam
from torch.nn import MSELoss
import torch.nn as nn
from dtne import DTNE
from multiprocessing import Pool, cpu_count
import time
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
import torch.multiprocessing as mp


# ------------------ General Settings ------------------
def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


from sklearn.metrics.pairwise import cosine_distances


def compute_euclidean_distance(matrix):
    diff = matrix[:, np.newaxis, :] - matrix[np.newaxis, :, :]
    return cosine_distances(matrix)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


def process_single_row(args):
    set_seed(42)
    i, A, B, fm = args
    try:
        A = A + 1e-8
        B = B + 1e-8

        diff = A - B
        abs_diff = torch.abs(diff)
        k = max(1, int(0.01 * abs_diff.numel()))
        topk_values = torch.topk(abs_diff.flatten(), k).values
        threshold = topk_values[-1]
        mask = (abs_diff >= threshold)

        A_masked = A * mask
        B_masked = B * mask

        non_zero_indices = mask.nonzero(as_tuple=True)
        A_nonzero = A_masked[non_zero_indices]
        B_nonzero = B_masked[non_zero_indices]

        if A_nonzero.numel() > 0:
            A_sum = A_nonzero.sum() + 1e-8
            B_sum = B_nonzero.sum() + 1e-8
            A_nonzero = A_nonzero / A_sum
            B_nonzero = B_nonzero / B_sum

            A_masked[non_zero_indices] = A_nonzero
            B_masked[non_zero_indices] = B_nonzero

        A_compact = A_nonzero.reshape(1, -1)
        B_compact = B_nonzero.reshape(1, -1)

        model = VelocityNet(A_compact.size(1)).to(device)
        optimizer = Adam(model.parameters(), lr=1e-3)
        loss_fn = MSELoss()
        early_stopper = EarlyStopping(patience=10)

        for epoch in range(100):
            model.train()
            optimizer.zero_grad()
            t, xt, ut = fm.sample_location_and_conditional_flow(A_compact, B_compact)
            xt, ut, t = xt.to(device), ut.to(device), t.to(device)
            vt = model(t, xt)
            loss = loss_fn(vt, ut)
            loss.backward()
            optimizer.step()

            if early_stopper(loss.item(), epoch):
                break

        model.eval()
        with torch.no_grad():
            energy = compute_single_path_energy(model, A_compact)
        return energy

    except Exception as e:
        print(f"⚠️ Row {i} processing failed: {e}")
        return np.nan


class VelocityNet(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 1, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, dim)
        )

    def forward(self, t, x):
        if t.dim() < 2:
            t = t.view(-1, 1)
        if t.size(0) != x.size(0):
            t = t.expand(x.size(0), 1)
        return self.net(torch.cat([x, t.float()], dim=-1))


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float('inf')
        self.should_stop = False
        self.stopped_epoch = None

    def __call__(self, val_loss, epoch):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                self.stopped_epoch = epoch
        return self.should_stop


def compute_single_path_energy(model, x0, dt=0.01):
    x = x0.clone().float().to(device)
    if x.dim() == 1:
        x = x.unsqueeze(0)
    energy = 0.0
    t_values = torch.arange(0, 1, dt, device=device)
    for t_step in t_values:
        t_batch = torch.full((x.size(0),), t_step.item(), device=device)
        v = model(t_batch, x)
        x = x + v * dt
        energy += torch.sum(v ** 2).item()
    return energy


# =========================
# Core: convert original main() into callable function
# =========================
def run_energy_pipeline(csv_path: str,
                        out_root: str,
                        base_cols: int = 40,
                        sigma: float = 0.1,
                        topk_ratio: float = 0.1,
                        max_workers: int = 8):
    """
    Works exactly the same as the original main(), except:
    - Input changed to csv_path (split csv, header=None)
    - Output changed to out_root/<csv_filename>/
    """
    # ------------------ Data preprocessing ------------------
    set_seed(42)

    df = pd.read_csv(csv_path, header=None)
    numeric_df = df.apply(pd.to_numeric, errors='coerce').fillna(0)

    full_matrix = numeric_df.values
    n_rows, total_cols = full_matrix.shape
    start_col = base_cols

    if total_cols <= start_col:
        print(f"Skip {csv_path}: total columns {total_cols} <= base_cols {base_cols}")
        return

    mat_i_df1 = numeric_df.iloc[:, :base_cols].copy()
    mat_i1 = mat_i_df1.values
    euc1 = compute_euclidean_distance(mat_i1)

    dtne = DTNE(n_components=3, verbose=0)
    manifold1 = dtne.compute_embedding(X=euc1, k_neighbors=10, kernel='box')
    row_sums = np.sum(manifold1, axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1
    normalized_manifold = manifold1 / row_sums
    C_np = normalized_manifold
    C = torch.tensor(C_np, dtype=torch.float32).to(device)

    # ------------------ Main training loop ------------------
    fm = ExactOptimalTransportConditionalFlowMatcher(sigma=sigma)

    out_dir = out_root
    os.makedirs(out_dir, exist_ok=True)

    csv_name = os.path.splitext(os.path.basename(csv_path))[0]

    results = []
    print(f"Start processing {total_cols - start_col} columns...")

    for i_col in range(start_col, total_cols):
        print(f"\n⏳ Processing column {i_col + 1}")

        set_seed(42)

        mat_i = numeric_df.iloc[:, list(range(base_cols)) + [i_col]].values
        t = time.time()
        euc = compute_euclidean_distance(mat_i)
        print("cosine done", time.time() - t)
        dtne = DTNE(n_components=3, verbose=0)
        t = time.time()
        manifold = dtne.compute_embedding(X=euc, k_neighbors=10, kernel='box')
        print("dtne done", time.time() - t)

        row_sums = np.sum(manifold, axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        manifold = manifold / row_sums
        D_np = manifold
        D = torch.tensor(manifold, dtype=torch.float32).to(device)

        # Train row by row
        energies = []
        t = time.time()
        args_list = [(i, C[i:i + 1].to(device), D[i:i + 1].to(device), fm) for i in range(len(C))]
        print("args_list done", time.time() - t)
        num_workers = min(cpu_count(), 8)

        with Pool(processes=num_workers) as pool:
            energies = list(
                tqdm(pool.imap(process_single_row, args_list), total=len(args_list), desc="Parallel training",
                     leave=False))

        energies_tensor = torch.tensor(energies, dtype=torch.float32)
        energies_tensor = torch.nan_to_num(energies_tensor, nan=0.0)
        column_energies = energies_tensor.cpu().numpy()

        from scipy.stats import skew
        avg_energy = np.mean(column_energies)
        max_energy = np.max(column_energies)
        std_energy = np.std(column_energies)
        skew_energy = skew(column_energies)

        print(
            f"Column {i_col + 1}: avg={avg_energy:.4f}, max={max_energy:.4f}, std={std_energy:.4f}, skew={skew_energy:.4f}")

        k = max(1, int(topk_ratio * len(energies_tensor)))
        top_energies, _ = torch.topk(energies_tensor, k)
        avg_energy = top_energies.mean().item()
        results.append(avg_energy)
        print(f"Column {i_col + 1} processed, average energy (Top 5%) = {avg_energy:.6f}")

        results_xlsx_path = os.path.join(out_dir, f"{csv_name}_results.xlsx")
        revise_path = os.path.join(out_dir, f"{csv_name}_revise.csv")
        if i_col == start_col:
            revise_df = pd.DataFrame({'energy_col1': column_energies})
            revise_df.to_csv(revise_path, index=False)
            print(f"Created new file {revise_path} and wrote first energy column")
        else:
            revise_df = pd.read_csv(revise_path)

            if len(column_energies) != len(revise_df):
                print(
                    f"Warning: energy row count ({len(column_energies)}) does not match CSV row count ({len(revise_df)})!")
                revise_df[f'energy_col{i_col + 1}'] = column_energies
            else:
                revise_df[f'energy_col{i_col + 1}'] = column_energies

            revise_df.to_csv(revise_path, index=False)
            print(f"Successfully appended column {i_col + 1} energy data to {revise_path}")

    final_df = pd.DataFrame({
        'column_index': range(start_col + 1, total_cols + 1),
        'average_energy': results
    })
    final_df.to_excel(f'{out_dir}/final_results.xlsx', index=False)
    print("All processing completed, results saved to final_results.xlsx")


if __name__ == '__main__':
    mp.set_start_method('spawn', force=True)
    run_energy_pipeline("split_output/example.csv", "all_results")