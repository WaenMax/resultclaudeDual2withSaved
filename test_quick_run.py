import os
import torch
import numpy as np
import pandas as pd
from deeprobust.graph.data import Dataset

# 导入被修改的模块中的函数/类
from explore_eta import (
    WeightedMettackGPU,
    evaluate_nc_gpu,
    calculate_denoising_metrics,
    analyze_degree_stratified_acc,
    plot_deep_analysis_results,
    normalize_features_tensor,
)


def quick_test(dataset='cora'):
    device = torch.device('cpu')
    print(f"Quick test running on device: {device}")

    data_root = os.path.join(os.path.dirname(__file__), 'data')
    data = Dataset(root=data_root, name=dataset, setting='nettack')
    adj_sp, features_sp, labels_np = data.adj, data.features, data.labels
    idx_train_np, idx_val_np, idx_test_np = data.idx_train, data.idx_val, data.idx_test

    if hasattr(adj_sp, 'todense'):
        adj_dense = np.array(adj_sp.todense(), dtype=np.float32)
    else:
        adj_dense = np.array(adj_sp, dtype=np.float32)
    adj = torch.from_numpy(adj_dense).float().to(device)

    if hasattr(features_sp, 'todense'):
        feats = np.array(features_sp.todense(), dtype=np.float32)
    else:
        feats = np.array(features_sp, dtype=np.float32)
    feats = torch.from_numpy(feats).float().to(device)
    feats = normalize_features_tensor(feats)

    labels = torch.from_numpy(np.array(labels_np)).long().to(device)
    idx_train = torch.from_numpy(np.array(idx_train_np)).long().to(device)
    idx_val = torch.from_numpy(np.array(idx_val_np)).long().to(device)
    idx_test = torch.from_numpy(np.array(idx_test_np)).long().to(device)

    # quick config
    ptb_rate_list = [0.05]
    eta_list = [10, 0, -10]
    strategy_list = ['delete', 'random_delete']

    results = []

    # baseline
    acc_clean, model_clean = evaluate_nc_gpu(adj, feats, labels, idx_train, idx_val, idx_test, device, train_iters=8)
    base_hetero, _, _ = calculate_denoising_metrics(adj, adj, labels)
    _, acc_top_clean, acc_bot_clean = analyze_degree_stratified_acc(adj, adj, feats, labels, idx_test, model_clean)
    results.append({
        'ptb_rate': 0.0,
        'strategy': 'clean',
        'eta': 'clean',
        'nc': float(acc_clean),
        'baseline_hetero': float(base_hetero),
        'deleted_hetero': 0.0,
        'denoising_factor': 0.0,
        'acc_top': float(acc_top_clean),
        'acc_bot': float(acc_bot_clean),
    })
    print(f"Clean NC: {acc_clean:.4f}, top:{acc_top_clean:.4f}, bot:{acc_bot_clean:.4f}")

    orig_edges = int(adj.sum().item() // 2)

    for ptb in ptb_rate_list:
        n_perturbs = max(1, int((adj.sum().item() // 2) * ptb))
        for strat in strategy_list:
            for eta in eta_list:
                print(f"Running strat={strat}, eta={eta}, ptb={ptb} (n={n_perturbs})")
                atk = WeightedMettackGPU(nnodes=adj.shape[0], eta=eta, strategy=strat, sample=False, device=device)
                atk = atk.to(device)
                adj_mod = atk.attack(feats, adj, labels, idx_train, idx_val, n_perturbs)
                nc_acc, model_mod = evaluate_nc_gpu(adj_mod, feats, labels, idx_train, idx_val, idx_test, device, train_iters=8)

                b_hetero, d_hetero, factor = calculate_denoising_metrics(adj, adj_mod, labels)
                acc_all, acc_top, acc_bot = analyze_degree_stratified_acc(adj, adj_mod, feats, labels, idx_test, model_mod)

                if isinstance(adj_mod, torch.Tensor):
                    mod_edges = int(adj_mod.sum().item() // 2)
                else:
                    mod_edges = int(np.sum(adj_mod) // 2)

                results.append({
                    'ptb_rate': float(ptb),
                    'strategy': strat,
                    'eta': int(eta),
                    'nc': float(nc_acc),
                    'baseline_hetero': float(b_hetero),
                    'deleted_hetero': float(d_hetero),
                    'denoising_factor': float(factor),
                    'acc_top': float(acc_top),
                    'acc_bot': float(acc_bot),
                    'edge_change': int(mod_edges - orig_edges),
                })
                print(f"  Result NC: {nc_acc:.4f}, factor={factor:.4f}, top={acc_top:.4f}, bot={acc_bot:.4f}")

    df = pd.DataFrame(results)
    out_csv = f"quick_test_{dataset}.csv"
    df.to_csv(out_csv, index=False)
    print(f"Saved quick results to {out_csv}")

    try:
        plot_deep_analysis_results(df, dataset)
    except Exception as e:
        print(f"Plotting failed: {e}")


if __name__ == '__main__':
    quick_test('cora')
