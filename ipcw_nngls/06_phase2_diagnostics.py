"""
scripts/06_phase2_diagnostics.py
================================
Phase 2 Diagnostic & Sensitivity Studies addressing Instructor Jie Min's comments:
  - Part A (Comments #7, #19, #20, #25): Validation-set hyperparameter selection
      (layers/nodes, dropout, learning rate, batch size).
  - Part B (Comment #21): Full 200-cabinet exact spatial GLS (Woodbury identity,
      zero neighborhood approximation) vs. NNGP k=10 and k=30.
  - Part C (Comment #9): Unique-location companion simulation generated from the
      exact postmean.csv parameters with 10,000 unique continuous spatial locations
      from the very beginning, diagnosing whether duplicate cabinet locations cause
      unexpected NN-GLS behavior.

Usage:
    python scripts/06_phase2_diagnostics.py --part all   # or A / B / C
"""

import os, sys, time, copy, argparse
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from lifelines import KaplanMeierFitter, CoxPHFitter
from src import data_utils, ipcw_weights, models, metrics

OUTPUT_DIR = os.path.join(project_root, 'outputs')
DATA_PATH  = os.path.join(project_root, 'data', 'gpu_failure_data.csv')
SEED       = 42
EPOCHS     = 15


# ── Exact Full 200-Cabinet Spatial GLS (Comment #21) ──────────────────────────

def _fit_200loc_cov_params(e_res: np.ndarray, cab_idx: np.ndarray, D200: np.ndarray):
    """
    Exact marginal maximum likelihood for (sigma^2, phi, tau^2) over the M=200
    unique cabinet locations using the Woodbury identity & matrix determinant lemma.
    """
    M = D200.shape[0]
    n = len(e_res)
    counts = np.bincount(cab_idx, minlength=M).astype(np.float64)
    sum_e  = np.bincount(cab_idx, weights=e_res, minlength=M)
    ee     = float(np.dot(e_res, e_res))

    def neg_loglik(log_params):
        sigma2 = np.exp(np.clip(log_params[0], -10, 4))
        phi    = np.exp(np.clip(log_params[1], -6, 6))
        tau2   = np.exp(np.clip(log_params[2], -10, 4))
        C = sigma2 * np.exp(-phi * D200) + 1e-6 * np.eye(M)
        try:
            L_c = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            return 1e12
        C_inv = np.linalg.solve(L_c.T, np.linalg.solve(L_c, np.eye(M)))
        A = C_inv + np.diag(counts / tau2)
        try:
            L_a = np.linalg.cholesky(A)
        except np.linalg.LinAlgError:
            return 1e12
        # log|Sigma| = (n - M)*log(tau2) + M*log(tau2) + log|C| + log|A|
        logdet_C = 2.0 * np.sum(np.log(np.diag(L_c)))
        logdet_A = 2.0 * np.sum(np.log(np.diag(L_a)))
        logdet   = n * np.log(tau2) + logdet_C + logdet_A
        # e^T Sigma^{-1} e = ee/tau2 - (sum_e/tau2)^T A^{-1} (sum_e/tau2)
        v = np.linalg.solve(L_a, sum_e / tau2)
        quad = ee / tau2 - float(np.dot(v, v))
        return 0.5 * (logdet + quad)

    res = minimize(neg_loglik, x0=np.log([0.02, 0.3, 0.04]), method='Nelder-Mead',
                   options={'maxiter': 150})
    sigma2, phi, tau2 = np.exp(np.clip(res.x, -10, 6))
    return float(sigma2), float(phi), float(tau2)


def train_full_200loc_gls(X_train: np.ndarray, y_train_log: np.ndarray,
                          coord_train: np.ndarray, X_test: np.ndarray,
                          coord_test: np.ndarray, weights: np.ndarray = None,
                          epochs: int = 15, lr: float = 0.01, seed: int = 42,
                          batch_size: int = 64, hidden_dims: tuple = (64, 32),
                          dropout: float = 0.0):
    """
    Train MLP using EXACT Full-200-Cabinet Spatial GLS (no NNGP neighbor truncation).
    Returns (pred_t_mlp_only, pred_t_with_kriging, theta_est).
    """
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)

    # Map all 200 unique cabinet locations (row 0..7, col 0..24)
    uniq_locs = np.unique(np.vstack([coord_train, coord_test]), axis=0)
    loc_to_id = {(float(r), float(c)): i for i, (r, c) in enumerate(uniq_locs)}
    cab_all = np.array([loc_to_id[(float(r), float(c))] for r, c in coord_train], dtype=np.int64)
    cab_te  = np.array([loc_to_id[(float(r), float(c))] for r, c in coord_test], dtype=np.int64)
    D200 = cdist(uniq_locs, uniq_locs, metric='euclidean')
    M = len(uniq_locs)

    # 85% / 15% train / val split
    n = len(X_train)
    perm = rng.permutation(n)
    n_tr = int(0.85 * n)
    tr_i, va_i = perm[:n_tr], perm[n_tr:]

    X_tr_t = torch.tensor(X_train[tr_i], dtype=torch.float32)
    y_tr_t = torch.tensor(y_train_log[tr_i], dtype=torch.float32)
    c_tr   = cab_all[tr_i]
    w_tr_t = torch.tensor(weights[tr_i], dtype=torch.float32) if weights is not None else torch.ones(n_tr)

    X_va_t = torch.tensor(X_train[va_i], dtype=torch.float32)
    y_va_t = torch.tensor(y_train_log[va_i], dtype=torch.float32)
    X_te_t = torch.tensor(X_test, dtype=torch.float32)

    net = models._build_mlp(X_train.shape[1], seed=seed, hidden_dims=hidden_dims, dropout=dropout)
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    sigma2, phi, tau2 = 0.02, 0.3, 0.04
    w_hat_200 = np.zeros(M, dtype=np.float32)
    best_val, best_state, best_w200, wait = float('inf'), None, None, 0

    for ep in range(epochs):
        # Update exact 200-location covariance & cabinet BLUP every 3 epochs from ep=2
        if ep >= 2 and ep % 3 == 0:
            net.eval()
            with torch.no_grad():
                res_np = (y_tr_t - net(X_tr_t).squeeze(-1)).numpy()
            sigma2, phi, tau2 = _fit_200loc_cov_params(res_np, c_tr, D200)
            C = sigma2 * np.exp(-phi * D200) + 1e-6 * np.eye(M)
            counts = np.bincount(c_tr, minlength=M).astype(np.float64)
            sum_e  = np.bincount(c_tr, weights=res_np, minlength=M)
            A = np.linalg.inv(C) + np.diag(counts / tau2)
            w_hat_200 = np.linalg.solve(A, sum_e / tau2).astype(np.float32)

        # Mini-batch weighted GLS gradient updates (subtracting cabinet BLUP w_hat)
        net.train()
        w_cab_t = torch.tensor(w_hat_200[c_tr], dtype=torch.float32)
        idx_perm = torch.randperm(n_tr, generator=torch.Generator().manual_seed(seed + ep))
        for start in range(0, n_tr, batch_size):
            b = idx_perm[start:start + batch_size]
            opt.zero_grad()
            pred = net(X_tr_t[b]).squeeze(-1)
            # Conditional GLS residual (y - w_hat(s) - f(x))
            sq_err = (y_tr_t[b] - w_cab_t[b] - pred) ** 2
            loss = torch.mean(w_tr_t[b] * sq_err)
            loss.backward()
            opt.step()

        net.eval()
        with torch.no_grad():
            va_loss = nn.functional.mse_loss(net(X_va_t).squeeze(-1), y_va_t).item()
        if va_loss < best_val - 1e-4:
            best_val = va_loss
            best_state = copy.deepcopy(net.state_dict())
            best_w200 = w_hat_200.copy()
            wait = 0
        else:
            wait += 1
            if wait >= 5:
                break

    if best_state is not None:
        net.load_state_dict(best_state)
        w_hat_200 = best_w200

    net.eval()
    with torch.no_grad():
        pred_log_mlp = net(X_te_t).squeeze(-1).numpy()
    pred_log_krig = pred_log_mlp + w_hat_200[cab_te]
    return np.exp(pred_log_mlp), np.exp(pred_log_krig), (sigma2, phi, tau2)


# ── Population Test Weights Helper ────────────────────────────────────────────

def get_pop_test_weights(df, df_test, cov_cols, spatial_cols):
    kmf = KaplanMeierFitter()
    kmf.fit(df['t'].values, event_observed=(df['censor1'].values != 1).astype(int))
    w_km = 1.0 / kmf.survival_function_at_times(df_test['t'].values).values

    cdf = df[cov_cols + list(spatial_cols)].copy()
    cdf['t_obs'] = df['t'].values
    cdf['delta_c'] = (df['censor1'].values != 1).astype(int)
    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(cdf, duration_col='t_obs', event_col='delta_c', show_progress=False)
    bh = cph.baseline_cumulative_hazard_
    h0 = np.interp(df_test['t'].values, bh.index.values, bh.iloc[:, 0].values)
    ph = cph.predict_partial_hazard(df_test[cov_cols + list(spatial_cols)]).values
    w_cox = 1.0 / np.exp(-h0 * ph)
    return w_km, w_cox


# ── Part A: Validation-Set Hyperparameter Tuning (Comments #7, #19, #20, #25) ──

def run_part_a(df, df_pool, df_test, cov_cols):
    print("\n" + "="*80)
    print(" PART A: VALIDATION-SET HYPERPARAMETER TUNING (IPCW_Cox_Stab_NNGLS)")
    print("="*80)
    t_true = df_test['t'].values.astype(np.float32)
    lt_true = np.log(t_true)
    X_te = df_test[cov_cols].values.astype(np.float32)
    w_km_te, w_cox_te = get_pop_test_weights(df, df_test, cov_cols, ['z.idx1', 'z.idx2'])

    # Focused, informative grid covering architecture, dropout, lr, and batch_size
    configs = [
        # Vary architecture (layers / nodes)
        {'hidden_dims': (32, 16),     'dropout': 0.0, 'lr': 0.01,  'batch_size': 64},
        {'hidden_dims': (64, 32),     'dropout': 0.0, 'lr': 0.01,  'batch_size': 64},
        {'hidden_dims': (128, 64),    'dropout': 0.0, 'lr': 0.01,  'batch_size': 64},
        {'hidden_dims': (64, 32, 16), 'dropout': 0.0, 'lr': 0.01,  'batch_size': 64},
        # Vary dropout
        {'hidden_dims': (64, 32),     'dropout': 0.1, 'lr': 0.01,  'batch_size': 64},
        {'hidden_dims': (64, 32),     'dropout': 0.2, 'lr': 0.01,  'batch_size': 64},
        # Vary learning rate
        {'hidden_dims': (64, 32),     'dropout': 0.0, 'lr': 0.005, 'batch_size': 64},
        {'hidden_dims': (64, 32),     'dropout': 0.0, 'lr': 0.02,  'batch_size': 64},
        # Vary batch size
        {'hidden_dims': (64, 32),     'dropout': 0.0, 'lr': 0.01,  'batch_size': 128},
        {'hidden_dims': (64, 32),     'dropout': 0.0, 'lr': 0.01,  'batch_size': 256},
    ]

    rows = []
    for reg_lbl in ['39.2% (Baseline)', '50.8% (Mild)']:
        cutoff = data_utils.CENSORING_REGIMES[reg_lbl]
        wr = ipcw_weights.compute_all_weights(df_pool, cutoff, cov_cols)
        ev = np.where(wr['delta_otb'] == 1)[0]
        df_tr = df_pool.iloc[ev].reset_index(drop=True)
        X_tr = df_tr[cov_cols].values.astype(np.float32)
        y_tr = np.log(df_tr['t'].values.astype(np.float32))
        coord_tr = df_tr[['z.idx1', 'z.idx2']].values.astype(np.float32)
        wts = wr['w_cox_stab'][ev]

        for cfg in configs:
            t0 = time.time()
            pred_t, val_mse = models.train_nngls(
                X_tr, y_tr, coord_tr, X_te, weights=wts, epochs=EPOCHS,
                neighbor_k=10, lr=cfg['lr'], seed=SEED, batch_size=cfg['batch_size'],
                hidden_dims=cfg['hidden_dims'], dropout=cfg['dropout'],
                return_val_loss=True
            )
            plog = np.log(np.clip(pred_t, 1e-5, None))
            m = metrics.compute_metrics(lt_true, plog, t_true, pred_t)
            mw = metrics.compute_weighted_eval_metrics(lt_true, plog, t_true, pred_t, w_km_te, w_cox_te)
            row = {
                'Regime': reg_lbl,
                'Arch': str(cfg['hidden_dims']),
                'Dropout': cfg['dropout'],
                'LR': cfg['lr'],
                'Batch_Size': cfg['batch_size'],
                'Val_MSE_log': round(val_mse, 5),
                'Test_MSE_log': round(m['MSE_log'], 4),
                'Cox_W_MSE': round(mw['Cox_W_MSE'], 4),
                'Tail_MSE': round(mw['Tail_MSE'], 4),
                'Rel_Bias_Pct': m['Rel_Bias_Pct'],
                'C_Index': round(m['C_Index'], 4),
                'TD_AUC_7yr': round(mw['TD_AUC_7yr'], 4),
                'Time_s': round(time.time() - t0, 1),
            }
            rows.append(row)
            print(f"  [{reg_lbl:<16}] {row['Arch']:<12} drop={row['Dropout']} lr={row['LR']:<5} bs={row['Batch_Size']:<3} "
                  f"| Val={row['Val_MSE_log']:.4f} Test={row['Test_MSE_log']:.4f} CoxW={row['Cox_W_MSE']:.4f} "
                  f"Bias={row['Rel_Bias_Pct']:+.2f}% ({row['Time_s']}s)", flush=True)

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(OUTPUT_DIR, 'phase2_hyperparam_tuning.csv')
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved Part A results → {out_path}")
    return out_df


# ── Part B: 200-Location Exact Spatial GLS vs. NNGP k=10 / k=30 (Comment #21) ─

def run_part_b(df, df_pool, df_test, cov_cols):
    print("\n" + "="*80)
    print(" PART B: 200-LOCATION FULL SPATIAL GLS vs. NNGP (k=10, k=30)")
    print("="*80)
    t_true = df_test['t'].values.astype(np.float32)
    lt_true = np.log(t_true)
    X_te = df_test[cov_cols].values.astype(np.float32)
    coord_te = df_test[['z.idx1', 'z.idx2']].values.astype(np.float32)
    w_km_te, w_cox_te = get_pop_test_weights(df, df_test, cov_cols, ['z.idx1', 'z.idx2'])

    rows = []
    for reg_lbl, cutoff in data_utils.CENSORING_REGIMES.items():
        wr = ipcw_weights.compute_all_weights(df_pool, cutoff, cov_cols)
        ev = np.where(wr['delta_otb'] == 1)[0]
        df_tr = df_pool.iloc[ev].reset_index(drop=True)
        X_tr = df_tr[cov_cols].values.astype(np.float32)
        y_tr = np.log(df_tr['t'].values.astype(np.float32))
        coord_tr = df_tr[['z.idx1', 'z.idx2']].values.astype(np.float32)
        wts = wr['w_cox_stab'][ev]

        # 1) NNGP k=10 and k=30
        for k_val in (10, 30):
            t0 = time.time()
            pred_t = models.train_nngls(
                X_tr, y_tr, coord_tr, X_te, weights=wts, epochs=EPOCHS,
                neighbor_k=k_val, lr=0.01, seed=SEED, batch_size=64
            )
            plog = np.log(np.clip(pred_t, 1e-5, None))
            m = metrics.compute_metrics(lt_true, plog, t_true, pred_t)
            mw = metrics.compute_weighted_eval_metrics(lt_true, plog, t_true, pred_t, w_km_te, w_cox_te)
            rows.append({
                'Regime': reg_lbl, 'Spatial_Model': f'NNGP_k{k_val}_MLP_only',
                'MSE_log': round(m['MSE_log'], 4), 'Cox_W_MSE': round(mw['Cox_W_MSE'], 4),
                'Tail_MSE': round(mw['Tail_MSE'], 4), 'Rel_Bias_Pct': m['Rel_Bias_Pct'],
                'C_Index': round(m['C_Index'], 4), 'TD_AUC_7yr': round(mw['TD_AUC_7yr'], 4),
                'Time_s': round(time.time() - t0, 1),
            })

        # 2) Exact Full 200-Cabinet GLS (MLP-only AND with 200-Cabinet BLUP Kriging)
        t0 = time.time()
        p_mlp, p_krig, theta_200 = train_full_200loc_gls(
            X_tr, y_tr, coord_tr, X_te, coord_te, weights=wts,
            epochs=EPOCHS, lr=0.01, seed=SEED, batch_size=64
        )
        el = round(time.time() - t0, 1)
        for lbl, pt in [('Full_200Loc_GLS_MLP_only', p_mlp), ('Full_200Loc_GLS_with_BLUP', p_krig)]:
            plog = np.log(np.clip(pt, 1e-5, None))
            m = metrics.compute_metrics(lt_true, plog, t_true, pt)
            mw = metrics.compute_weighted_eval_metrics(lt_true, plog, t_true, pt, w_km_te, w_cox_te)
            rows.append({
                'Regime': reg_lbl, 'Spatial_Model': lbl,
                'MSE_log': round(m['MSE_log'], 4), 'Cox_W_MSE': round(mw['Cox_W_MSE'], 4),
                'Tail_MSE': round(mw['Tail_MSE'], 4), 'Rel_Bias_Pct': m['Rel_Bias_Pct'],
                'C_Index': round(m['C_Index'], 4), 'TD_AUC_7yr': round(mw['TD_AUC_7yr'], 4),
                'Time_s': el,
            })

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(OUTPUT_DIR, 'phase2_200loc_comparison.csv')
    out_df.to_csv(out_path, index=False)
    print(out_df.to_string(index=False))
    print(f"\nSaved Part B results → {out_path}")
    return out_df


# ── Part C: Unique-Location Companion Simulation (Comment #9) ────────────────

def generate_unique_location_dataset(df_orig: pd.DataFrame, cov_cols: list, seed: int = 42):
    """
    Replicate data_generate_mix_new (func_simu.R + postmean.csv) with 10,000 UNIQUE
    continuous spatial locations s_i in [0, 7] x [0, 24] drawn from the very beginning.
    Spatial random fields w1(s), w2(s) are sampled from the true separable exponential
    GP via exact Cholesky over a 400-node inducing grid + conditional Kriging interpolation.
    """
    rng = np.random.RandomState(seed)
    n = len(df_orig)
    X = df_orig[cov_cols].values.astype(np.float64)

    # Exact postmean.csv parameters (rounded to 2 decimals as in func_simu.R line 424)
    mu11 = 1.90
    mu21 = 1.51
    beta1 = np.array([0.67, 0.27, 0.04, 0.03, 0.05, 0.04, 0.07, 0.01, -0.01, -0.29, -0.30, -0.06])
    beta2 = np.array([0.57, 0.23, 0.04, 0.08, 0.07, 0.09, 0.06, 0.06, 0.03, -0.24, -0.26, -0.06])
    sigma11 = 0.19
    sigma21 = 0.14
    sigma22 = float(np.exp(0.411403947880793))
    ss11 = round(0.13458882591352 ** 2, 3)   # 0.018
    ss22 = round(0.114505814952953 ** 2, 3)  # 0.013
    nu_ph, nu_lo = 0.6, 0.5
    mix_prob, eta = 0.5, 4.0

    # Unique continuous spatial locations in [0, 7] x [0, 24]
    s1 = rng.uniform(0.0, 7.0, size=n)
    s2 = rng.uniform(0.0, 24.0, size=n)

    # Exact separable exponential GP over a fine 16x25 = 400-knot grid + GP interpolation
    g1, g2 = np.meshgrid(np.linspace(0, 1, 16), np.linspace(0, 1, 25), indexing='ij')
    knots = np.column_stack([g1.ravel(), g2.ravel()])
    d1_k = np.abs(knots[:, 0:1] - knots[:, 0:1].T)
    d2_k = np.abs(knots[:, 1:2] - knots[:, 1:2].T)
    d2_k = np.minimum(d2_k, 1.0 - d2_k) * 2.0  # circular distance scaled to [0, 1]
    K_kk = np.exp(-d1_k / nu_ph - d2_k / nu_lo) + 1e-6 * np.eye(len(knots))
    L_k = np.linalg.cholesky(K_kk)
    z1_k = L_k @ rng.normal(size=len(knots)) * np.sqrt(ss11)
    z2_k = L_k @ rng.normal(size=len(knots)) * np.sqrt(ss22)

    pts = np.column_stack([s1 / 7.0, s2 / 24.0])
    d1_pk = np.abs(pts[:, 0:1] - knots[:, 0:1].T)
    d2_pk = np.abs(pts[:, 1:2] - knots[:, 1:2].T)
    d2_pk = np.minimum(d2_pk, 1.0 - d2_pk) * 2.0
    K_pk = np.exp(-d1_pk / nu_ph - d2_pk / nu_lo)
    alpha1 = np.linalg.solve(K_kk, z1_k)
    alpha2 = np.linalg.solve(K_kk, z2_k)
    w1 = K_pk @ alpha1
    w2 = K_pk @ alpha2

    # Log-normal OTB & 2-component log-normal mixture DBE
    mui11 = mu11 + X @ beta1 + w1
    mui21 = mu21 + X @ beta2 + w2
    mui22 = mui21 + eta

    time1 = np.exp(rng.normal(mui11, sigma11))
    t2_ind = rng.binomial(1, mix_prob, size=n)
    time21 = np.exp(rng.normal(mui21, sigma21))
    time22 = np.exp(rng.normal(mui22, sigma22))
    time2 = time21 * t2_ind + time22 * (1 - t2_ind)

    t_obs = np.minimum(time1, time2)
    censor1 = (time1 <= time2).astype(int)
    censor2 = 1 - censor1

    out = df_orig[cov_cols].copy()
    out.insert(0, 't', t_obs)
    out.insert(1, 'censor1', censor1)
    out.insert(2, 'censor2', censor2)
    out['z.idx1'] = s1
    out['z.idx2'] = s2
    out['censor'] = np.where(censor1 == 1, 1, 2)
    return out


def run_part_c(df_orig, cov_cols):
    print("\n" + "="*80)
    print(" PART C: UNIQUE-LOCATION COMPANION SIMULATION DIAGNOSTIC (Comment #9)")
    print("="*80)
    df_u = generate_unique_location_dataset(df_orig, cov_cols, seed=SEED)
    u_path = os.path.join(project_root, 'data', 'gpu_unique_locations.csv')
    df_u.to_csv(u_path, index=False)
    print(f"Generated unique-location dataset ({len(df_u)} rows, OTB events={df_u['censor1'].sum()}, "
          f"unique coords={len(df_u[['z.idx1','z.idx2']].drop_duplicates())}) → {u_path}")

    tr_idx, te_idx = data_utils.make_train_test_split(df_u, seed=SEED)
    df_pool = df_u.loc[tr_idx].reset_index(drop=True)
    df_test = df_u.loc[te_idx].reset_index(drop=True)
    t_true = df_test['t'].values.astype(np.float32)
    lt_true = np.log(t_true)
    X_te_cov = df_test[cov_cols].values.astype(np.float32)
    X_te_all = df_test[cov_cols + ['z.idx1', 'z.idx2']].values.astype(np.float32)
    w_km_te, w_cox_te = get_pop_test_weights(df_u, df_test, cov_cols, ['z.idx1', 'z.idx2'])

    specs = {
        'NNGLS_Unique_CC':      ('nngls', 'none',     'cov'),
        'WERNN_KM_CovOnly':     ('wernn', 'km',       'cov'),
        'WERNN_KM_WithCoords':  ('wernn', 'km',       'all'),
        'IPCW_KM_NNGLS':        ('nngls', 'km',       'cov'),
        'IPCW_Cox_NNGLS':       ('nngls', 'cox',      'cov'),
        'IPCW_Cox_Stab_NNGLS':  ('nngls', 'cox_stab', 'cov'),
    }

    rows = []
    for reg_lbl, cutoff in data_utils.CENSORING_REGIMES.items():
        wr = ipcw_weights.compute_all_weights(df_pool, cutoff, cov_cols)
        ev = np.where(wr['delta_otb'] == 1)[0]
        df_tr = df_pool.iloc[ev].reset_index(drop=True)
        X_tr_cov = df_tr[cov_cols].values.astype(np.float32)
        X_tr_all = df_tr[cov_cols + ['z.idx1', 'z.idx2']].values.astype(np.float32)
        y_tr = np.log(df_tr['t'].values.astype(np.float32))
        coord_tr = df_tr[['z.idx1', 'z.idx2']].values.astype(np.float32)
        wmap = {'none': None, 'km': wr['w_km'][ev], 'cox': wr['w_cox'][ev], 'cox_stab': wr['w_cox_stab'][ev]}

        for m_name, (fn, wt, xmode) in specs.items():
            t0 = time.time()
            X_tr_use = X_tr_all if xmode == 'all' else X_tr_cov
            X_te_use = X_te_all if xmode == 'all' else X_te_cov
            if fn == 'nngls':
                pred_t = models.train_nngls(
                    X_tr_use, y_tr, coord_tr, X_te_use, weights=wmap[wt],
                    epochs=EPOCHS, neighbor_k=10, lr=0.01, seed=SEED, batch_size=64
                )
            else:
                pred_t = models.train_wernn(
                    X_tr_use, y_tr, X_te_use, weights=wmap[wt],
                    epochs=EPOCHS, lr=0.01, seed=SEED, batch_size=64
                )
            plog = np.log(np.clip(pred_t, 1e-5, None))
            m = metrics.compute_metrics(lt_true, plog, t_true, pred_t)
            mw = metrics.compute_weighted_eval_metrics(lt_true, plog, t_true, pred_t, w_km_te, w_cox_te)
            rows.append({
                'Regime': reg_lbl, 'Method': m_name,
                'MSE_log': round(m['MSE_log'], 4), 'Cox_W_MSE': round(mw['Cox_W_MSE'], 4),
                'Tail_MSE': round(mw['Tail_MSE'], 4), 'Rel_Bias_Pct': m['Rel_Bias_Pct'],
                'C_Index': round(m['C_Index'], 4), 'TD_AUC_7yr': round(mw['TD_AUC_7yr'], 4),
                'Time_s': round(time.time() - t0, 1),
            })
            print(f"  [{reg_lbl:<16}] {m_name:<20} MSE={m['MSE_log']:.4f} CoxW={mw['Cox_W_MSE']:.4f} "
                  f"Tail={mw['Tail_MSE']:.4f} Bias={m['Rel_Bias_Pct']:+.2f}% C={m['C_Index']:.4f}", flush=True)

    out_df = pd.DataFrame(rows)
    out_path = os.path.join(OUTPUT_DIR, 'phase2_unique_loc_benchmark.csv')
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved Part C results → {out_path}")
    return out_df


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--part', choices=['A', 'B', 'C', 'all'], default='all')
    args = parser.parse_args()

    df = data_utils.load_data(DATA_PATH)
    cov_cols = data_utils.get_covariate_columns(df)
    tr_idx, te_idx = data_utils.make_train_test_split(df, seed=SEED)
    df_pool = df.loc[tr_idx].reset_index(drop=True)
    df_test = df.loc[te_idx].reset_index(drop=True)

    if args.part in ('A', 'all'):
        run_part_a(df, df_pool, df_test, cov_cols)
    if args.part in ('B', 'all'):
        run_part_b(df, df_pool, df_test, cov_cols)
    if args.part in ('C', 'all'):
        run_part_c(df, cov_cols)
