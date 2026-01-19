"""
本模块用于探索基于节点度数幂次 (eta) 的边权值引导攻击策略（GPU 端到端版）。

主要改动：
- 引入 WeightedMettackGPU：所有计算在 GPU 上的 torch.Tensor 中完成，使用向量化索引与采样，禁止 Python 循环修改邻接矩阵。
- evaluate_nc_gpu / evaluate_lp_gpu：基于纯 PyTorch 的两层 GCN 实现，评估全部在 GPU 上（仅在最终计算 AUC/AP 时将分数转回 CPU numpy）。
- run_exploration：加载数据后立即将 adj/features/labels/idx_* 转为 GPU Tensor，后续流程无 CPU<->GPU 传输开销。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import pandas as pd
import scipy.sparse as sp
import argparse
import csv
import os
import time
from copy import deepcopy
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    try:
        plt.style.use('seaborn-darkgrid')
    except:
        pass

# DeepRobust Dataset 仅用于数据加载（仍返回 SciPy / numpy）
from deeprobust.graph.data import Dataset
from tqdm import tqdm

# ================= GPU 攻击器：WeightedMettackGPU =================

class WeightedMettackGPU(nn.Module):
    """
    GPU 端向量化攻击器。所有输入/输出均为 GPU 上的 torch.FloatTensor（稠密矩阵 N x N）。
    支持策略：'weight','delete','add','flip','random_delete','random_add','random_flip'
    """
    def __init__(self, nnodes, eta=0, strategy='weight', sample=False, device='cuda'):
        super(WeightedMettackGPU, self).__init__()
        self.eta = eta
        self.strategy = strategy
        self.sample = sample
        self.device = device
        self.register_buffer('_dummy', torch.tensor(0.0))  # 便于 .to(device) 接口

    def compute_edge_weights(self, adj_tensor, eta):
        """
        输入/输出均为在 self.device 上的 Tensor。
        adj_tensor: FloatTensor (N,N)
        返回 weight_matrix: FloatTensor (N,N)
        """
        N = adj_tensor.shape[0]
        #总节点数
        # degrees
        degrees = adj_tensor.sum(dim=1)  # (N,)
        if eta == 0:
            return torch.ones((N, N), dtype=torch.float32, device=self.device)
        d_eta = (degrees + 1e-6).pow(eta)  # (N,)
        weight_matrix = d_eta.unsqueeze(1) + d_eta.unsqueeze(0)  # (N,N)
        mean_weight = weight_matrix.mean()
        weight_matrix = weight_matrix / (mean_weight + 1e-10)
        return weight_matrix

    def _select_candidates(self, weights, cand_mask, n_select):
        """
        weights: (N,N) FloatTensor
        cand_mask: (N,N) BoolTensor (候选位置，通常上三角 & 其他条件)
        返回 rows, cols (1D LongTensors)，可能长度 < n_select
        """
        device = self.device
        N = weights.shape[0]
        # 扁平化选取
        mask_flat = cand_mask.flatten()
        if mask_flat.sum().item() == 0:
            return torch.empty(0, dtype=torch.long, device=device), torch.empty(0, dtype=torch.long, device=device)
        cand_vals = weights.masked_select(cand_mask)          # (num_cand,)
        cand_idx_flat = mask_flat.nonzero(as_tuple=False).squeeze()  # (num_cand,)
        num_cand = cand_vals.numel()
        k = min(n_select, num_cand)
        if k <= 0:
            return torch.empty(0, dtype=torch.long, device=device), torch.empty(0, dtype=torch.long, device=device)

        if self.sample:
            s = cand_vals.sum()
            if s.item() > 0:
                probs = cand_vals / (s + 1e-30)
            else:
                probs = torch.full_like(cand_vals, 1.0 / num_cand)
            # multinomial expects 1D probs on same device
            pick = torch.multinomial(probs, num_samples=k, replacement=False)
        else:
            # topk on candidate values
            _, pick = torch.topk(cand_vals, k=k, largest=True)
        selected_flat = cand_idx_flat[pick]  # 扁平下标（相对于 N*N）
        rows = (selected_flat // N).long()
        cols = (selected_flat % N).long()
        return rows, cols

    def attack(self, features, adj, labels, idx_train, idx_val, n_perturbations):
        """
        入口：features/adj/labels/idx_* 全部为 GPU 上的 Tensor（adj: FloatTensor N x N）。
        返回 modified_adj (FloatTensor, N x N) 在 GPU 上。
        """
        strategy = self.strategy
        if strategy in ['weight', 'flip']:
            return self._attack_weight_based(adj, n_perturbations)
        elif strategy == 'delete':
            return self._attack_delete_only(adj, n_perturbations)
        elif strategy == 'add':
            return self._attack_add_only(adj, n_perturbations)
        elif strategy == 'random_delete':
            return self._attack_random_delete(adj, n_perturbations)
        elif strategy == 'random_add':
            return self._attack_random_add(adj, n_perturbations)
        elif strategy == 'random_flip':
            return self._attack_random_flip(adj, n_perturbations)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")

    def _attack_weight_based(self, adj, n_perturbations):
        device = self.device
        N = adj.shape[0]
        weights = self.compute_edge_weights(adj, self.eta)
        weights = weights.clone()
        weights.fill_diagonal_(0)
        upper_mask = torch.triu(torch.ones_like(weights, dtype=torch.bool, device=device), diagonal=1)
        rows, cols = self._select_candidates(weights, upper_mask, n_perturbations)
        modified = adj.clone()
        if rows.numel() > 0:
            old_vals = modified[rows, cols]
            new_vals = 1.0 - old_vals
            modified[rows, cols] = new_vals
            modified[cols, rows] = new_vals
        return modified

    def _attack_delete_only(self, adj, n_perturbations):
        device = self.device
        N = adj.shape[0]
        weights = self.compute_edge_weights(adj, self.eta)
        weights = weights.clone()
        weights.fill_diagonal_(0)
        upper_mask = torch.triu(torch.ones_like(weights, dtype=torch.bool, device=device), diagonal=1)
        exist_mask = (adj == 1.0) & upper_mask
        rows, cols = self._select_candidates(weights, exist_mask, n_perturbations)
        modified = adj.clone()
        if rows.numel() > 0:
            modified[rows, cols] = 0.0
            modified[cols, rows] = 0.0
        return modified

    def _attack_add_only(self, adj, n_perturbations):
        device = self.device
        N = adj.shape[0]
        weights = self.compute_edge_weights(adj, self.eta)
        weights = weights.clone()
        weights.fill_diagonal_(0)
        upper_mask = torch.triu(torch.ones_like(weights, dtype=torch.bool, device=device), diagonal=1)
        nonexist_mask = (adj == 0.0) & upper_mask
        rows, cols = self._select_candidates(weights, nonexist_mask, n_perturbations)
        modified = adj.clone()
        if rows.numel() > 0:
            modified[rows, cols] = 1.0
            modified[cols, rows] = 1.0
        return modified

    def _attack_random_delete(self, adj, n_perturbations):
        device = self.device
        N = adj.shape[0]
        upper_mask = torch.triu(torch.ones_like(adj, dtype=torch.bool, device=device), diagonal=1)
        candidate_mask = (adj == 1.0) & upper_mask
        # Uniform sampling: create uniform weights on candidates
        weights = torch.zeros_like(adj, device=device)
        rows, cols = self._select_candidates(weights, candidate_mask, n_perturbations)
        modified = adj.clone()
        if rows.numel() > 0:
            modified[rows, cols] = 0.0
            modified[cols, rows] = 0.0
        return modified

    def _attack_random_add(self, adj, n_perturbations):
        device = self.device
        N = adj.shape[0]
        upper_mask = torch.triu(torch.ones_like(adj, dtype=torch.bool, device=device), diagonal=1)
        candidate_mask = (adj == 0.0) & upper_mask
        weights = torch.zeros_like(adj, device=device)
        rows, cols = self._select_candidates(weights, candidate_mask, n_perturbations)
        modified = adj.clone()
        if rows.numel() > 0:
            modified[rows, cols] = 1.0
            modified[cols, rows] = 1.0
        return modified

    def _attack_random_flip(self, adj, n_perturbations):
        device = self.device
        N = adj.shape[0]
        upper_mask = torch.triu(torch.ones_like(adj, dtype=torch.bool, device=device), diagonal=1)
        weights = torch.zeros_like(adj, device=device)
        rows, cols = self._select_candidates(weights, upper_mask, n_perturbations)
        modified = adj.clone()
        if rows.numel() > 0:
            old_vals = modified[rows, cols]
            new_vals = 1.0 - old_vals
            modified[rows, cols] = new_vals
            modified[cols, rows] = new_vals
        return modified

# ================= GPU 评估：轻量 PyTorch GCN =================

class GCN_PyTorch(nn.Module):
    """
    两层 GCN（稠密实现），在 GPU 上训练与推断。
    adj_norm: 预先归一化的邻接矩阵（Tensor, N x N）
    """
    def __init__(self, nfeat, nhid, nclass, dropout=0.5):
        super(GCN_PyTorch, self).__init__()
        self.gc1 = nn.Linear(nfeat, nhid, bias=False)
        self.gc2 = nn.Linear(nhid, nclass, bias=False)
        self.dropout = nn.Dropout(p=dropout)
        self.relu = nn.ReLU()

    def forward(self, x, adj_norm):
        # adj_norm @ x -> Linear -> ReLU -> Dropout -> adj_norm @ hidden -> Linear -> logits
        h = torch.matmul(adj_norm, x)          # (N, nfeat)
        h = self.gc1(h)                        # (N, nhid)
        h = self.relu(h)
        h = self.dropout(h)
        h = torch.matmul(adj_norm, h)          # (N, nhid)
        out = self.gc2(h)                      # (N, nclass)
        return out

    def get_embedding(self, x, adj_norm):
        h = torch.matmul(adj_norm, x)
        h = self.gc1(h)
        h = self.relu(h)
        return h  # (N, nhid)

# ----------------- GAT (Graph Attention Network) -----------------

class GAT_PyTorch(nn.Module):
    """
    两层 GAT（稠密实现，基于邻接掩码的注意力），默认多头第一层 + 单头第二层。
    参考: Veličković et al., ICLR 2018.
    注意：为保持可行性与简洁性，使用加性注意力：e_ij = LeakyReLU(a_src^T h_i + a_dst^T h_j)。
    """
    def __init__(self, nfeat, nhid, nclass, heads=8, dropout=0.6, alpha=0.2):
        super(GAT_PyTorch, self).__init__()
        self.heads = heads
        self.nhid = nhid
        self.dropout = nn.Dropout(p=dropout)
        self.leakyrelu = nn.LeakyReLU(alpha)

        # 第一层：线性 + 多头注意力参数
        self.W1 = nn.Linear(nfeat, nhid * heads, bias=False)
        self.a_src_1 = nn.Parameter(torch.empty(heads, nhid))
        self.a_dst_1 = nn.Parameter(torch.empty(heads, nhid))

        # 第二层：线性 + 单头注意力参数（输出类别）
        self.W2 = nn.Linear(nhid * heads, nclass, bias=False)
        self.a_src_2 = nn.Parameter(torch.empty(1, nclass))
        self.a_dst_2 = nn.Parameter(torch.empty(1, nclass))

        nn.init.xavier_uniform_(self.W1.weight)
        nn.init.xavier_uniform_(self.W2.weight)
        nn.init.xavier_uniform_(self.a_src_1)
        nn.init.xavier_uniform_(self.a_dst_1)
        nn.init.xavier_uniform_(self.a_src_2)
        nn.init.xavier_uniform_(self.a_dst_2)

    def _masked_softmax(self, scores, mask):
        # mask: BoolTensor (N,N) 标识有效边；无效位置置为 -inf，沿行做 softmax
        neg_inf = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~mask, neg_inf)
        return torch.softmax(scores, dim=1)

    def forward(self, x, adj):
        device = x.device
        N = adj.shape[0]
        # 加自环
        A_hat = adj + torch.eye(N, device=device)
        mask = A_hat > 0

        # 第一层
        h = self.W1(x)  # (N, nhid*heads)
        h = self.dropout(h)
        h_heads = h.view(N, self.heads, self.nhid)  # (N, H, D)
        # 注意力分数: e^{(k)}_ij = LeakyReLU(a_src_k^T h_i + a_dst_k^T h_j)
        e_src = torch.einsum('nhd,hd->nh', h_heads, self.a_src_1)  # (N,H)
        e_dst = torch.einsum('nhd,hd->nh', h_heads, self.a_dst_1)  # (N,H)
        # 将 e_src/e_dst 扩展成 (H, N, N)
        e_src_exp = e_src.transpose(0,1).unsqueeze(2).expand(self.heads, N, N)
        e_dst_exp = e_dst.transpose(0,1).unsqueeze(1).expand(self.heads, N, N)
        e = self.leakyrelu(e_src_exp + e_dst_exp)  # (H, N, N)
        mask_h = mask.unsqueeze(0).expand(self.heads, N, N)
        alpha = self._masked_softmax(e, mask_h)  # (H, N, N)
        # 聚合：每个头 (N,N) @ (N,D) -> (N,D)
        h_heads_t = h_heads.transpose(0,1)  # (H,N,D)
        out_heads = torch.einsum('hij,hjd->hid', alpha, h_heads_t)  # (H,N,D)
        out = out_heads.transpose(0,1).reshape(N, self.heads * self.nhid)  # (N, H*D)
        out = F.elu(out)
        out = self.dropout(out)

        # 第二层（单头注意力到类别维度）
        z = self.W2(out)  # (N, nclass)
        e2_src = torch.matmul(z, self.a_src_2.t()).squeeze(1)  # (N,)
        e2_dst = torch.matmul(z, self.a_dst_2.t()).squeeze(1)  # (N,)
        e2 = self.leakyrelu(e2_src.unsqueeze(1) + e2_dst.unsqueeze(0))  # (N,N)
        alpha2 = self._masked_softmax(e2, mask)
        logits = torch.matmul(alpha2, z)  # (N, nclass)
        return logits

# ----------------- APPNP (Personalized PageRank) -----------------

class APPNP_PyTorch(nn.Module):
    """
    两层 MLP + K 次 PPR 传播：Y^{k+1} = (1-\alpha) S Y^k + \alpha Z
    参考: Klicpera et al., ICLR 2019.
    """
    def __init__(self, nfeat, nhid, nclass, K=10, alpha=0.1, dropout=0.5):
        super(APPNP_PyTorch, self).__init__()
        self.fc1 = nn.Linear(nfeat, nhid, bias=False)
        self.fc2 = nn.Linear(nhid, nclass, bias=False)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout)
        self.K = K
        self.alpha = alpha

    def forward(self, x, adj_norm):
        # MLP part
        z = self.fc1(x)
        z = self.relu(z)
        z = self.dropout(z)
        z = self.fc2(z)  # (N, nclass)
        # PPR propagation
        y = z
        for _ in range(self.K):
            y = (1 - self.alpha) * torch.matmul(adj_norm, y) + self.alpha * z
        return y

# ================= GPU 辅助函数 =================

def normalize_features_tensor(features):
    """
    features: FloatTensor (N, F) on GPU
    返回按行归一化后的 tensor（在原 device 上）
    """
    rowsum = features.sum(dim=1)  # (N,)
    inv = 1.0 / torch.clamp(rowsum, min=1e-12)
    return features * inv.unsqueeze(1)

def normalize_adj_tensor(adj):
    """
    输入 adj: FloatTensor (N,N)（稠密），返回归一化的 adj_norm = D^{-1/2}(A+I)D^{-1/2}（Tensor）
    """
    device = adj.device
    N = adj.shape[0]
    A_hat = adj + torch.eye(N, device=device)
    rowsum = A_hat.sum(dim=1)
    d_inv_sqrt = torch.pow(rowsum, -0.5)
    d_inv_sqrt[torch.isinf(d_inv_sqrt)] = 0.0
    D_inv_sqrt = torch.diag(d_inv_sqrt)
    adj_norm = torch.matmul(torch.matmul(D_inv_sqrt, A_hat), D_inv_sqrt)
    return adj_norm

# ================= GPU 评估函数 =================

# def evaluate_nc_gpu(adj, features, labels, idx_train, idx_val, idx_test, device, train_iters=200, lr=0.01):
#     """
#     在 GPU 上训练并评估两层 GCN。假设所有输入均为 GPU Tensor：
#     - adj: FloatTensor (N,N)
#     - features: FloatTensor (N,F)
#     - labels: LongTensor (N,)
#     - idx_*: LongTensor 索引（1D）
#     返回 acc (float) 和训练好的 model (GCN_PyTorch)
#     """
#     try:
#         # 保证输入均在 device 上
#         N, F = features.shape
#         nclass = int(labels.max().item()) + 1
#         adj_norm = normalize_adj_for_lp_tensor(adj)  # (N,N) on device

#         model = GCN_PyTorch(nfeat=F, nhid=16, nclass=nclass, dropout=0.5).to(device)
#         optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
#         best_val_loss = float('inf')
#         best_state = None
#         patience = 20
#         wait = 0

#         for epoch in range(train_iters):
#             model.train()
#             optimizer.zero_grad()
#             logits = model(features, adj_norm)  # (N, nclass)
#             loss = F.cross_entropy(logits[idx_train], labels[idx_train])
#             loss.backward()
#             optimizer.step()

#             # val loss
#             model.eval()
#             with torch.no_grad():
#                 val_logits = model(features, adj_norm)
#                 val_loss = F.cross_entropy(val_logits[idx_val], labels[idx_val]).item()

#             if val_loss < best_val_loss - 1e-6:
#                 best_val_loss = val_loss
#                 best_state = {k: v.cpu() for k, v in model.state_dict().items()}
#                 wait = 0
#             else:
#                 wait += 1
#                 if wait >= patience:
#                     break

#         # load best
#         if best_state is not None:
#             # 将 state dict 放回 model（device 上）
#             sd_on_device = {k: v.to(device) for k, v in best_state.items()}
#             model.load_state_dict(sd_on_device)

#         model.eval()
#         with torch.no_grad():
#             logits = model(features, adj_norm)
#             preds = logits[idx_test].argmax(dim=1)
#             correct = (preds == labels[idx_test]).sum().item()
#             acc = correct / idx_test.numel()

#         return acc, model
#     except Exception as e:
#         print(f"Error in evaluate_nc_gpu: {e}")
#         import traceback
#         traceback.print_exc()
#         return 0.0, None

# ================= GPU 评估函数 (修复版) =================

def evaluate_nc_gpu(adj, features, labels, idx_train, idx_val, idx_test, device, train_iters=200, lr=0.01):
    """
    在 GPU 上训练并评估两层 GCN。假设所有输入均为 GPU Tensor。
    修复：避免变量名 F 覆盖 torch.nn.functional
    """
    try:
        # 保证输入均在 device 上
        # === 修复点：原代码 N, F = features.shape 导致 F 被覆盖 ===
        N, num_features = features.shape  # 将 F 改为 num_features
        
        nclass = int(labels.max().item()) + 1
        adj_norm = normalize_adj_tensor(adj)  # (N,N) on device

        # 使用 num_features 初始化模型
        model = GCN_PyTorch(nfeat=num_features, nhid=16, nclass=nclass, dropout=0.5).to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
        best_val_loss = float('inf')
        best_state = None
        patience = 20
        wait = 0

        for epoch in range(train_iters):
            model.train()
            optimizer.zero_grad()
            logits = model(features, adj_norm)  # (N, nclass)
            # 此时 F 依然是指向 torch.nn.functional，没有被覆盖
            loss = F.cross_entropy(logits[idx_train], labels[idx_train])
            loss.backward()
            optimizer.step()

            # val loss
            model.eval()
            with torch.no_grad():
                val_logits = model(features, adj_norm)
                val_loss = F.cross_entropy(val_logits[idx_val], labels[idx_val]).item()

            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        # load best
        if best_state is not None:
            # 将 state dict 放回 model（device 上）
            sd_on_device = {k: v.to(device) for k, v in best_state.items()}
            model.load_state_dict(sd_on_device)

        model.eval()
        with torch.no_grad():
            logits = model(features, adj_norm)
            preds = logits[idx_test].argmax(dim=1)
            correct = (preds == labels[idx_test]).sum().item()
            acc = correct / idx_test.numel()

        return acc, model
    except Exception as e:
        print(f"Error in evaluate_nc_gpu: {e}")
        import traceback
        traceback.print_exc()
        return 0.0, None

def evaluate_nc_gat_gpu(adj, features, labels, idx_train, idx_val, idx_test, device, train_iters=200, lr=0.005):
    """
    使用两层 GAT 在 GPU 上训练并评估。学习率默认更小以稳定注意力训练。
    """
    try:
        N, num_features = features.shape
        nclass = int(labels.max().item()) + 1
        model = GAT_PyTorch(nfeat=num_features, nhid=8, nclass=nclass, heads=8, dropout=0.6, alpha=0.2).to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

        # 使用带自环的邻接作为掩码
        adj_used = adj
        best_val_loss = float('inf')
        best_state = None
        patience = 20
        wait = 0

        for epoch in range(train_iters):
            model.train()
            optimizer.zero_grad()
            logits = model(features, adj_used)
            loss = F.cross_entropy(logits[idx_train], labels[idx_train])
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                val_logits = model(features, adj_used)
                val_loss = F.cross_entropy(val_logits[idx_val], labels[idx_val]).item()

            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        if best_state is not None:
            sd_on_device = {k: v.to(device) for k, v in best_state.items()}
            model.load_state_dict(sd_on_device)

        model.eval()
        with torch.no_grad():
            logits = model(features, adj_used)
            preds = logits[idx_test].argmax(dim=1)
            correct = (preds == labels[idx_test]).sum().item()
            acc = correct / idx_test.numel()
        return acc, model
    except Exception as e:
        print(f"Error in evaluate_nc_gat_gpu: {e}")
        import traceback
        traceback.print_exc()
        return 0.0, None

def evaluate_nc_appnp_gpu(adj, features, labels, idx_train, idx_val, idx_test, device, train_iters=200, lr=0.01, K=10, alpha=0.1):
    """
    使用 APPNP 在 GPU 上训练并评估。
    """
    try:
        N, num_features = features.shape
        nclass = int(labels.max().item()) + 1
        adj_norm = normalize_adj_tensor(adj)
        model = APPNP_PyTorch(nfeat=num_features, nhid=32, nclass=nclass, K=K, alpha=alpha, dropout=0.5).to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
        best_val_loss = float('inf')
        best_state = None
        patience = 20
        wait = 0

        for epoch in range(train_iters):
            model.train()
            optimizer.zero_grad()
            logits = model(features, adj_norm)
            loss = F.cross_entropy(logits[idx_train], labels[idx_train])
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                val_logits = model(features, adj_norm)
                val_loss = F.cross_entropy(val_logits[idx_val], labels[idx_val]).item()

            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                wait = 0
            else:
                wait += 1
                if wait >= patience:
                    break

        if best_state is not None:
            sd_on_device = {k: v.to(device) for k, v in best_state.items()}
            model.load_state_dict(sd_on_device)

        model.eval()
        with torch.no_grad():
            logits = model(features, adj_norm)
            preds = logits[idx_test].argmax(dim=1)
            correct = (preds == labels[idx_test]).sum().item()
            acc = correct / idx_test.numel()
        return acc, model
    except Exception as e:
        print(f"Error in evaluate_nc_appnp_gpu: {e}")
        import traceback
        traceback.print_exc()
        return 0.0, None


def save_checkpoint(filepath, adj_final, adj_orig, features, labels, idx_train, idx_val, idx_test, model, args_dict, metrics):
    """
    Save experiment state into a compressed .pt file.
    - adj_final, adj_orig: dense GPU FloatTensor (N,N)
    - features: FloatTensor (N,F)
    - labels: LongTensor (N,)
    - idx_*: LongTensor
    - model: trained model (may be None)
    - args_dict: metadata dict
    - metrics: dict
    """
    
    try:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        # Move sparse representation to CPU to save space
        adj_sparse = adj_final.detach().cpu().to_sparse()
        adj_orig_sparse = adj_orig.detach().cpu().to_sparse()

        # Perturbation log: edges that changed (upper triangle only)
        with torch.no_grad():
            diff = (adj_orig != adj_final)
            upper = torch.triu(torch.ones_like(diff, dtype=torch.bool), diagonal=1)
            changed_mask = diff & upper.to(diff.device)
            if changed_mask.any():
                rows, cols = changed_mask.nonzero(as_tuple=True)
                indices = torch.stack([rows.long(), cols.long()], dim=1).cpu()
                old_vals = adj_orig[rows, cols].detach().cpu()
                new_vals = adj_final[rows, cols].detach().cpu()
            else:
                indices = torch.empty((0,2), dtype=torch.long)
                old_vals = torch.empty((0,), dtype=torch.float32)
                new_vals = torch.empty((0,), dtype=torch.float32)

        model_state = None
        if model is not None:
            try:
                model_state = {k: v.cpu() for k, v in model.state_dict().items()}
            except Exception:
                model_state = None

        save_dict = {
            'adj_sparse': adj_sparse,
            'adj_orig_sparse': adj_orig_sparse,
            'features': features.detach().cpu(),
            'labels': labels.detach().cpu(),
            'idx_train': idx_train.detach().cpu(),
            'idx_val': idx_val.detach().cpu(),
            'idx_test': idx_test.detach().cpu(),
            'perturbation_log': {
                'indices': indices,
                'old': old_vals,
                'new': new_vals
            },
            'model_state_dict': model_state,
            'meta_args': args_dict,
            'metrics': metrics
        }

        torch.save(save_dict, filepath)
    except Exception as e:
        print(f"Failed to save checkpoint {filepath}: {e}")
        import traceback
        traceback.print_exc()


def load_checkpoint(filepath, current_args_dict, device):
    """
    Load and verify cache. Returns data bundle or None if invalid/missing.
    """
    if not os.path.exists(filepath):
        return None
    try:
        saved = torch.load(filepath, map_location='cpu')
    except Exception as e:
        print(f"Failed to load checkpoint {filepath}: {e}")
        return None

    meta = saved.get('meta_args', {})
    # Sanity check keys
    for key in ['seed', 'eta', 'strategy', 'ptb_rate', 'dataset']:
        if key in current_args_dict and key in meta:
            if meta[key] != current_args_dict[key]:
                print(f"Warning: cached meta mismatch for {key} (saved={meta[key]} != current={current_args_dict[key]}). Forcing re-run.")
                return None

    # Recover adj dense on device
    try:
        adj_sparse = saved.get('adj_sparse', None)
        if adj_sparse is None:
            return None
        adj_dense = adj_sparse.to_dense().to(device)

        data_bundle = {
            'adj': adj_dense,
            'features': saved.get('features').to(device) if saved.get('features') is not None else None,
            'labels': saved.get('labels').to(device) if saved.get('labels') is not None else None,
            'idx_train': saved.get('idx_train').to(device) if saved.get('idx_train') is not None else None,
            'idx_val': saved.get('idx_val').to(device) if saved.get('idx_val') is not None else None,
            'idx_test': saved.get('idx_test').to(device) if saved.get('idx_test') is not None else None,
            'perturbation_log': saved.get('perturbation_log', None),
            'model_state_dict': saved.get('model_state_dict', None),
            'metrics': saved.get('metrics', None),
            'meta_args': meta
        }
        return data_bundle
    except Exception as e:
        print(f"Error while restoring checkpoint tensors: {e}")
        import traceback
        traceback.print_exc()
        return None


def calculate_denoising_metrics(adj_orig, adj_mod, labels):
    """
    Calculates detailed denoising metrics: Baseline Heterophily, Deleted Edge Heterophily, Denoising Factor.
    """
    # 1. Baseline Heterophily (Global)
    row_all, col_all = torch.triu(adj_orig, diagonal=1).nonzero(as_tuple=True)
    total_edges = row_all.numel()
    if total_edges == 0: return 0.0, 0.0, 0.0

    base_hetero_count = (labels[row_all] != labels[col_all]).sum().item()
    base_hetero_rate = base_hetero_count / total_edges

    # 2. Deleted Edge Heterophily
    # Edges present in adj_orig (1) but absent in adj_mod (0)
    del_mask = (adj_orig == 1) & (adj_mod == 0)
    row_del, col_del = torch.triu(del_mask, diagonal=1).nonzero(as_tuple=True)
    num_deleted = row_del.numel()

    if num_deleted == 0:
        return base_hetero_rate, 0.0, 0.0 

    del_hetero_count = (labels[row_del] != labels[col_del]).sum().item()
    del_hetero_rate = del_hetero_count / num_deleted

    # 3. Denoising Factor (>1.0 implies effective denoising)
    factor = del_hetero_rate / (base_hetero_rate + 1e-9)

    return base_hetero_rate, del_hetero_rate, factor


def analyze_degree_stratified_acc(adj_orig, adj_mod, features, labels, idx_test, model):
    """
    Calculates Stratified Accuracy based on Node Degree (Top-20% Hubs vs Bottom-20% Tails).
    Uses ORIGINAL degree to identify node roles.
    """
    device = adj_orig.device
    N = adj_orig.shape[0]

    # 1. Identify Hubs and Tails based on original degree
    degrees = adj_orig.sum(dim=1)
    k = int(N * 0.2)
    _, top_indices = torch.topk(degrees, k, largest=True)
    _, bot_indices = torch.topk(degrees, k, largest=False)

    # 2. Create Masks combined with Test Set
    test_mask = torch.zeros(N, dtype=torch.bool, device=device)
    test_mask[idx_test] = True

    top_mask = torch.zeros(N, dtype=torch.bool, device=device)
    top_mask[top_indices] = True
    final_top_mask = top_mask & test_mask

    bot_mask = torch.zeros(N, dtype=torch.bool, device=device)
    bot_mask[bot_indices] = True
    final_bottom_mask = bot_mask & test_mask

    # 3. Evaluate using the NEW modified graph
    model.eval()
    with torch.no_grad():
        adj_norm = normalize_adj_tensor(adj_mod)
        logits = model(features, adj_norm)
        preds = logits.argmax(dim=1)
        correct_vec = (preds == labels)

        def calc_acc_from_mask(mask):
            if mask.sum() == 0: return 0.0
            return correct_vec[mask].float().mean().item()

        acc_top = calc_acc_from_mask(final_top_mask)
        acc_bot = calc_acc_from_mask(final_bottom_mask)
        acc_all = calc_acc_from_mask(test_mask)

    return acc_all, acc_top, acc_bot

# ================= 绘图工具（保持不变，输入为 pandas DataFrame） =================

def plot_results(df, dataset_name, strategy_list, eta_list, ptb_rate_list):
    print(f"\nDataFrame shape: {df.shape}")
    print(f"Strategies in data: {df['strategy'].unique()}")
    print(f"Eta values in data: {df['eta'].unique()}")
    colors = {10: '#e41a1c', 5: '#377eb8', 0: '#4daf4a', -5: '#984ea3', -10: '#ff7f00'}
    markers = {10: 'o', 5: 's', 0: '^', -5: 'D', -10: 'v'}
    for strategy in strategy_list:
        try:
            
            fig, ax = plt.subplots(figsize=(10, 7))
            clean_data = df[df['strategy'] == 'clean']
            if len(clean_data) > 0:
                clean_nc = clean_data.iloc[0]['nc']
                ax.axhline(y=clean_nc, color='gray', linestyle='--', linewidth=2.5, label='Clean Graph', alpha=0.7)
            lines_plotted = 0
            for eta in eta_list:
                subset = df[(df['strategy'] == strategy) & (df['eta'] == eta)]
                if len(subset) > 0:
                    subset = subset.sort_values('ptb_rate')
                    lines_plotted += 1
                    ax.plot(subset['ptb_rate'], subset['nc'], color=colors[eta], marker=markers[eta],
                           linewidth=2.5, markersize=9, label=f'η={eta}', alpha=0.85,
                           markeredgewidth=1.5, markeredgecolor='white')
            ax.set_xlabel('Perturbation Rate', fontsize=15, fontweight='bold')
            ax.set_ylabel('Node Classification Accuracy', fontsize=15, fontweight='bold')
            ax.set_title(f'NC Performance - Strategy: {strategy.upper()}', fontsize=17, fontweight='bold', pad=15)
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.legend(loc='best', fontsize=12, framealpha=0.95, edgecolor='black')
            ax.tick_params(labelsize=13)
            ax.set_xlim(-0.005, max(ptb_rate_list) + 0.005)
            plt.tight_layout()
            plot_filename = f"nc_{strategy}_{dataset_name}.png"
            plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
            print(f"  ✓ {plot_filename} ({lines_plotted} lines plotted)")
            plt.close()
        except Exception as e:
            print(f"  ✗ Error plotting NC for {strategy}: {e}")
            import traceback
            traceback.print_exc()
            plt.close()
    # 已移除链路预测 (LP) 相关绘图，仅保留 NC 与 NC Drop
    for strategy in strategy_list:
        try:
            fig, ax = plt.subplots(figsize=(10, 7))
            lines_plotted = 0
            for eta in eta_list:
                subset = df[(df['strategy'] == strategy) & (df['eta'] == eta)]
                if len(subset) > 0:
                    subset = subset.sort_values('ptb_rate')
                    lines_plotted += 1
                    ax.plot(subset['ptb_rate'], subset['nc_drop'], color=colors[eta], marker=markers[eta],
                           linewidth=2.5, markersize=9, label=f'η={eta}', alpha=0.85,
                           markeredgewidth=1.5, markeredgecolor='white')
            ax.axhline(y=0, color='black', linestyle='-', linewidth=1.5, alpha=0.5)
            ax.set_xlabel('Perturbation Rate', fontsize=15, fontweight='bold')
            ax.set_ylabel('NC Accuracy Drop', fontsize=15, fontweight='bold')
            ax.set_title(f'Attack Effectiveness - Strategy: {strategy.upper()}', fontsize=17, fontweight='bold', pad=15)
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.legend(loc='best', fontsize=12, framealpha=0.95, edgecolor='black')
            ax.tick_params(labelsize=13)
            ax.set_xlim(-0.005, max(ptb_rate_list) + 0.005)
            plt.tight_layout()
            plot_filename = f"nc_drop_{strategy}_{dataset_name}.png"
            plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
            print(f"  ✓ {plot_filename} ({lines_plotted} lines plotted)")
            plt.close()
        except Exception as e:
            print(f"  ✗ Error plotting NC Drop for {strategy}: {e}")
            import traceback
            traceback.print_exc()
            plt.close()
    print(f"\n✓ Total: {len(strategy_list) * 2} plots expected")


def plot_deep_analysis_results(df, dataset_name):
    """
    Plots: 1. Denoising Factor Comparison. 2. Stratified Accuracy Comparison.
    Focuses on: High (eta=10), Random (eta=0), Low (eta=-10).
    """
    print("\nGenerating deep analysis plots for paper...")
    plot_configs = [
        ('delete', 10, 'High (η=10)', '#e41a1c', 'o'),
        ('random_delete', 0, 'Random', '#4daf4a', '^'),
        ('delete', -10, 'Low (η=-10)', '#377eb8', 'v')
    ]
    plt.style.use('seaborn-v0_8-darkgrid')

    # --- Plot 1: Denoising Factor ---
    try:
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.axhline(y=1.0, color='gray', linestyle='--', linewidth=2, label='Base Rate (Factor=1.0)')
        
        for strat, eta, label, color, marker in plot_configs:
            if strat == 'random_delete':
                subset = df[(df['strategy'] == strat) & (df['eta'] == 0)]
            else:
                subset = df[(df['strategy'] == strat) & (df['eta'] == eta)]
            subset = subset.sort_values('ptb_rate')
            
            if len(subset) > 0:
                ax.plot(subset['ptb_rate'], subset['denoising_factor'], label=label,
                        color=color, marker=marker, linewidth=2.5, markersize=8)

        ax.set_xlabel('Perturbation Rate', fontsize=14, fontweight='bold')
        ax.set_ylabel('Denoising Factor', fontsize=14, fontweight='bold')
        ax.set_title(f'Mechanism Analysis: Denoising Factor ({dataset_name.upper()})', fontsize=16, fontweight='bold')
        ax.legend(loc='best', fontsize=12)
        plt.tight_layout()
        plt.savefig(f"deep_analysis_denoising_{dataset_name}.png", dpi=300)
        plt.close()
    except Exception as e:
        print(f"Error plotting Denoising Factor: {e}")

    # --- Plot 2: Stratified Accuracy ---
    try:
        fig, ax = plt.subplots(figsize=(8, 6))
        for strat, eta, label, color, marker in plot_configs:
            if strat == 'random_delete':
                subset = df[(df['strategy'] == strat) & (df['eta'] == 0)]
            else:
                subset = df[(df['strategy'] == strat) & (df['eta'] == eta)]
            subset = subset.sort_values('ptb_rate')
            
            if len(subset) > 0:
                ax.plot(subset['ptb_rate'], subset['acc_top'], label=f"{label} - Top20%",
                        color=color, marker=marker, linestyle='-', linewidth=2.5)
                ax.plot(subset['ptb_rate'], subset['acc_bot'], label=f"{label} - Bot20%",
                        color=color, marker=marker, linestyle='--', linewidth=2.0, alpha=0.6)

        ax.set_xlabel('Perturbation Rate', fontsize=14, fontweight='bold')
        ax.set_ylabel('Stratified Accuracy', fontsize=14, fontweight='bold')
        ax.set_title(f'Impact Analysis: Hubs vs. Tails ({dataset_name.upper()})', fontsize=16, fontweight='bold')
        ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
        plt.tight_layout()
        plt.savefig(f"deep_analysis_stratified_{dataset_name}.png", dpi=300)
        plt.close()
    except Exception as e:
        print(f"Error plotting Stratified Acc: {e}")

# ================= 主实验脚本（GPU 端到端） =================

def run_exploration():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='cora')
    parser.add_argument('--seed', type=int, default=15)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--sample', action='store_true', help='Use probability sampling in WeightedMettackGPU')
    parser.add_argument('--attack_force', action='store_true', help='Force re-generation even if cached graph exists')
    parser.add_argument('--evaluator', type=str, default='gcn', choices=['gcn','gat','appnp'], help='Choose evaluator model')
    parser.add_argument('--repeat', type=int, default=1, help='Repeat runs with different seeds and average results')
    # # NOTE: action='store_true' typically defaults to False; to honor request default True, set default=True
    # parser.add_argument('--save_graphs', action='store_true', default=True, help='Enable saving generated graphs (default: True)')
       # NOTE: action='store_true' typically defaults to False; keep default True but allow disabling via --no_save_graphs
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--save_graphs', dest='save_graphs', action='store_true', help='Enable saving generated graphs')
    group.add_argument('--no_save_graphs', dest='save_graphs', action='store_false', help='Disable saving generated graphs')
    parser.set_defaults(save_graphs=True)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == 'cpu' else 'cpu')

    print(f"Loading {args.dataset} dataset...")
    data_root = os.path.join(os.path.dirname(__file__), 'data')
    data = Dataset(root=data_root, name=args.dataset, setting='nettack')
    adj_sp, features_sp, labels_np = data.adj, data.features, data.labels
    idx_train_np, idx_val_np, idx_test_np = data.idx_train, data.idx_val, data.idx_test

    # 转为稠密 numpy -> torch.Tensor 并移动到 device
    if sp.issparse(adj_sp):
        adj_dense = np.array(adj_sp.todense(), dtype=np.float32)
    else:
        adj_dense = np.array(adj_sp, dtype=np.float32)
    adj_tensor = torch.from_numpy(adj_dense).float().to(device)

    # features 可能是 sparse
    if sp.issparse(features_sp):
        feat_dense = np.array(features_sp.todense(), dtype=np.float32)
    else:
        feat_dense = np.array(features_sp, dtype=np.float32)
    feat_tensor = torch.from_numpy(feat_dense).float().to(device)
    feat_tensor = normalize_features_tensor(feat_tensor)

    labels = torch.from_numpy(np.array(labels_np)).long().to(device)
    idx_train = torch.from_numpy(np.array(idx_train_np)).long().to(device)
    idx_val = torch.from_numpy(np.array(idx_val_np)).long().to(device)
    idx_test = torch.from_numpy(np.array(idx_test_np)).long().to(device)

    print(f"  Nodes: {adj_tensor.shape[0]}, Edges: {int(adj_tensor.sum().item()//2)}")
    print(f"  Train/Val/Test: {len(idx_train)}/{len(idx_val)}/{len(idx_test)}")

    ptb_rate_list = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1,
                     0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 0.17, 0.18, 0.19, 0.2]
    eta_list = [10, 5, 0, -5, -10]
    strategy_list = ['weight', 'delete', 'add', 'flip', 'random_delete', 'random_add', 'random_flip']

    all_results = []

    print(f"\n=== Exploration on {args.dataset} ===")

    all_runs_results = []
    for run_idx in range(args.repeat):
        # 设置不同种子以便取平均（保持 run_idx=0 为原始 seed）
        cur_seed = args.seed + run_idx
        np.random.seed(cur_seed)
        torch.manual_seed(cur_seed)
        if args.device == 'cuda':
            torch.cuda.manual_seed_all(cur_seed)

        print(f"\n[Clean Baseline] (seed={cur_seed})")
        total_steps = 1 + len(ptb_rate_list) * len(strategy_list) * len(eta_list)
        pbar = tqdm(total=total_steps, desc=f"Exploration:{args.dataset}:seed{cur_seed}", unit="step")

        # Clean baseline：根据评估器选择
        if args.evaluator == 'gcn':
            clean_nc, clean_model = evaluate_nc_gpu(adj_tensor, feat_tensor, labels, idx_train, idx_val, idx_test, device)
        elif args.evaluator == 'gat':
            clean_nc, clean_model = evaluate_nc_gat_gpu(adj_tensor, feat_tensor, labels, idx_train, idx_val, idx_test, device)
        elif args.evaluator == 'appnp':
            clean_nc, clean_model = evaluate_nc_appnp_gpu(adj_tensor, feat_tensor, labels, idx_train, idx_val, idx_test, device)
        else:
            raise ValueError(f"Unknown evaluator: {args.evaluator}")
        print(f"  NC Acc: {clean_nc:.4f}")
        pbar.update(1)

    # Compute clean stratified accuracy and baseline heterophily
    try:
        clean_acc_all, clean_acc_top, clean_acc_bot = analyze_degree_stratified_acc(adj_tensor, adj_tensor, feat_tensor, labels, idx_test, clean_model)
    except Exception as e:
        print(f"Error computing clean stratified acc: {e}")
        clean_acc_all, clean_acc_top, clean_acc_bot = clean_nc, 0.0, 0.0

    try:
        clean_base_hetero, _, _ = calculate_denoising_metrics(adj_tensor, adj_tensor, labels)
    except Exception as e:
        print(f"Error computing baseline heterophily: {e}")
        clean_base_hetero = 0.0

        all_results.append({
        'ptb_rate': 0.0,
        'strategy': 'clean',
            'eta': 'Clean',
        'nc': float(clean_nc),
        'nc_drop': 0.0,
        'edge_change': 0,
        'baseline_hetero': float(clean_base_hetero),
        'deleted_hetero': 0.0,
        'denoising_factor': 0.0,
        'acc_top': float(clean_acc_top),
        'acc_bot': float(clean_acc_bot)
        })

    orig_edges = int(adj_tensor.sum().item() // 2)

    for ptb_rate in ptb_rate_list:
        n_perturbations = int((adj_tensor.sum().item() // 2) * ptb_rate)
        print(f"\n{'='*70}")
        print(f"Perturbation Rate: {ptb_rate} (n={n_perturbations})")
        print(f"{'='*70}")
        for strategy in strategy_list:
            print(f"\n{'='*70}")
            print(f"Strategy: {strategy.upper()}")
            print(f"{'='*70}")
            for eta in eta_list:
                print(f"\n>>> Eta = {eta}...")
                # Construct cache path
                cache_path = os.path.join('saved_graphs', args.dataset, strategy, f"eta_{eta}")
                os.makedirs(cache_path, exist_ok=True)
                cache_file = os.path.join(cache_path, f"adj_ptb_{ptb_rate:.4f}_seed_{args.seed}.pt")

                current_args_dict = {
                    'dataset': args.dataset,
                    'seed': args.seed,
                    'eta': eta,
                    'strategy': strategy,
                    'ptb_rate': float(ptb_rate)
                }

                loaded = load_checkpoint(cache_file, current_args_dict, device)
                if loaded is not None and (not args.attack_force):
                    print(f">> Loaded from cache: {cache_file} (skipping attack)")
                    modified_adj = loaded['adj']
                    # If features/labels/idx saved, prefer loaded ones; otherwise reuse current
                    feat_used = loaded.get('features') if loaded.get('features') is not None else feat_tensor
                    labels_used = loaded.get('labels') if loaded.get('labels') is not None else labels
                    idx_train_used = loaded.get('idx_train') if loaded.get('idx_train') is not None else idx_train
                    idx_val_used = loaded.get('idx_val') if loaded.get('idx_val') is not None else idx_val
                    idx_test_used = loaded.get('idx_test') if loaded.get('idx_test') is not None else idx_test

                    # Evaluate on loaded modified graph (re-train to keep metrics consistent)
                    if args.evaluator == 'gcn':
                        nc_acc, nc_model = evaluate_nc_gpu(modified_adj, feat_used, labels_used, idx_train_used, idx_val_used, idx_test_used, device)
                    elif args.evaluator == 'gat':
                        nc_acc, nc_model = evaluate_nc_gat_gpu(modified_adj, feat_used, labels_used, idx_train_used, idx_val_used, idx_test_used, device)
                    elif args.evaluator == 'appnp':
                        nc_acc, nc_model = evaluate_nc_appnp_gpu(modified_adj, feat_used, labels_used, idx_train_used, idx_val_used, idx_test_used, device)
                    attack_time = None
                    saved_metrics = loaded.get('metrics', {}) or {}
                    # merge metrics with newly computed NC if needed
                    saved_metrics.update({'nc': float(nc_acc)})
                    metrics = saved_metrics
                    nc_drop = clean_nc - nc_acc
                    was_loaded = True
                else:
                    # Generate (attack) and optionally save
                    attacker = WeightedMettackGPU(nnodes=adj_tensor.shape[0], eta=eta, strategy=strategy, sample=args.sample, device=device)
                    attacker = attacker.to(device)
                    t0 = time.time()
                    modified_adj = attacker.attack(feat_tensor, adj_tensor, labels, idx_train, idx_val, n_perturbations)
                    attack_time = time.time() - t0

                    # Evaluate on modified graph and obtain trained model for stratified analysis
                    if args.evaluator == 'gcn':
                        nc_acc, nc_model = evaluate_nc_gpu(modified_adj, feat_tensor, labels, idx_train, idx_val, idx_test, device)
                    elif args.evaluator == 'gat':
                        nc_acc, nc_model = evaluate_nc_gat_gpu(modified_adj, feat_tensor, labels, idx_train, idx_val, idx_test, device)
                    elif args.evaluator == 'appnp':
                        nc_acc, nc_model = evaluate_nc_appnp_gpu(modified_adj, feat_tensor, labels, idx_train, idx_val, idx_test, device)
                    nc_drop = clean_nc - nc_acc

                    metrics = {
                        'nc': float(nc_acc),
                        'nc_drop': float(clean_nc - nc_acc),
                        'attack_time': attack_time
                    }

                    # Save checkpoint if enabled
                    if args.save_graphs:
                        args_meta = current_args_dict.copy()
                        args_meta.update({'dataset': args.dataset, 'seed': args.seed})
                        try:
                            save_checkpoint(cache_file, modified_adj, adj_tensor, feat_tensor, labels, idx_train, idx_val, idx_test, nc_model, args_meta, metrics)
                            print(f">> Generated and saved: {cache_file}")
                        except Exception as e:
                            print(f"Failed to save generated graph: {e}")
                    was_loaded = False
                # Denoising metrics
                try:
                    base_hetero, del_hetero, factor = calculate_denoising_metrics(adj_tensor, modified_adj, labels)
                except Exception as e:
                    print(f"Error computing denoising metrics: {e}")
                    base_hetero, del_hetero, factor = clean_base_hetero, 0.0, 0.0

                # Stratified accuracy (Top/Bottom) on modified graph
                try:
                    acc_all, acc_top, acc_bot = analyze_degree_stratified_acc(adj_tensor, modified_adj, feat_tensor, labels, idx_test, nc_model)
                except Exception as e:
                    print(f"Error computing stratified acc: {e}")
                    acc_all, acc_top, acc_bot = nc_acc, 0.0, 0.0

                if isinstance(modified_adj, torch.Tensor):
                    mod_edges = int(modified_adj.sum().item() // 2)
                else:
                    mod_edges = int(np.sum(modified_adj) // 2)
                edge_change = int(mod_edges - orig_edges)
                print(f"  [{strategy}, Eta={eta}]")
                print(f"    Edges: {orig_edges} → {mod_edges} ({edge_change:+d})")
                print(f"    NC: {nc_acc:.4f} (Δ{nc_drop:+.4f}) | Denoising Factor: {factor:.4f}")

                all_results.append({
                    'ptb_rate': float(ptb_rate),
                    'strategy': strategy,
                    'eta': int(eta),
                    'nc': float(nc_acc),
                    'nc_drop': float(nc_drop),
                    'edge_change': int(edge_change),
                    'baseline_hetero': float(base_hetero),
                    'deleted_hetero': float(del_hetero),
                    'denoising_factor': float(factor),
                    'acc_top': float(acc_top),
                    'acc_bot': float(acc_bot)
                })

                # 更新全局进度条并显示当前状态
                try:
                    pbar.set_postfix({'ptb':ptb_rate, 'strategy':strategy, 'eta':eta})
                except Exception:
                    pass
                pbar.update(1)

    # 保存结果为 CSV + Excel（若可用）
        # 将本次 run 的结果加入总集合
        all_runs_results.append(pd.DataFrame(all_results))
        df = pd.DataFrame(all_results)
        filename = f"eta_exploration_{args.dataset}_full_gpu_seed_{cur_seed}.csv"
        df.to_csv(filename, index=False)
        print(f"\n{'='*70}")
        print(f"Results saved to {filename}")

    xlsx_name = f"eta_exploration_{args.dataset}_full_gpu.xlsx"
    try:
        df.to_excel(xlsx_name, index=False)
        print(f"Results also saved to {xlsx_name}")
    except ImportError:
        print("openpyxl not installed — skipping Excel export. Install openpyxl to enable .xlsx export.")
    except Exception as e:
        print(f"Failed to write Excel file: {e}")

        print(f"{'='*70}")

        print("\nGenerating plots...")
        plot_results(df, args.dataset, strategy_list, eta_list, ptb_rate_list)

        # Deep analysis plots for paper
        try:
            plot_deep_analysis_results(df, args.dataset)
        except Exception as e:
            print(f"Error generating deep analysis plots: {e}")

        print("\n=== Summary by Strategy (seed run) ===")
        for strategy in strategy_list:
            subset = df[df['strategy'] == strategy]
            if len(subset) > 0:
                print(f"\n{strategy.upper()}:")
                print(subset[['eta', 'nc', 'nc_drop', 'edge_change', 'denoising_factor']].to_string(index=False))

        print("\n=== Strategy Comparison (Best Performance, seed run) ===")
        print(f"{'Strategy':<12} {'Best Eta':<10} {'NC Drop':<12}")
        print("-" * 40)
        for strategy in strategy_list:
            subset = df[df['strategy'] == strategy]
            if len(subset) > 0:
                best_row = subset.loc[subset['nc_drop'].idxmax()]
                print(f"{strategy:<12} {best_row['eta']:<10.0f} {best_row['nc_drop']:<12.4f}")

        print("\n=== Eta Impact Analysis (seed run) ===")
        for eta in eta_list:
            subset = df[df['eta'] == eta]
            if len(subset) > 0:
                avg_nc_drop = subset['nc_drop'].mean()
                print(f"Eta={eta:3d}: Avg NC Drop={avg_nc_drop:+.4f}")

        pbar.close()

    # 如果 repeat>1，聚合平均
    if args.repeat > 1:
        df_all = pd.concat(all_runs_results, ignore_index=True)
        group_cols = ['ptb_rate','strategy','eta']
        mean_df = df_all.groupby(group_cols, as_index=False).agg({
            'nc':'mean',
            'nc_drop':'mean',
            'edge_change':'mean',
            'baseline_hetero':'mean',
            'deleted_hetero':'mean',
            'denoising_factor':'mean',
            'acc_top':'mean',
            'acc_bot':'mean'
        })
        avg_name = f"eta_exploration_{args.dataset}_full_gpu_avg_{args.repeat}runs.csv"
        mean_df.to_csv(avg_name, index=False)
        print(f"\nAveraged results over {args.repeat} runs saved to {avg_name}")

if __name__ == '__main__':
    run_exploration()