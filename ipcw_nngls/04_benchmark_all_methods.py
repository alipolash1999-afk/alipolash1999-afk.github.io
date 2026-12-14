# %% [markdown]
# # Script 04 — Full Benchmark: All 5 Methods × 4 Censoring Regimes
#
# Goal: Compare all methods on the same held-out test set across all censoring regimes.
#       Each method is trained ONCE per regime (single seed = fast, ~15–20 min total).
#
# Methods:
#   1. NNGLS_Discrete_CC   : Discrete grid coords, complete case (original baseline)
#   2. NNGLS_Continuous_CC : Continuous coords, complete case
#   3. WERNN_KM            : Zhang et al. 2024 — plain MLP + KM-IPCW (non-spatial)
#   4. IPCW_KM_NNGLS       : Continuous coords + KM-IPCW + spatial NN-GLS
#   5. IPCW_Cox_NNGLS      : Continuous coords + Cox-IPCW + spatial NN-GLS (OURS)
#
# Metrics: MSE (log scale), MAE, Pearson R, C-Index, Bias

# %%
# ── Setup ─────────────────────────────────────────────────────────────────────
import sys, os, time

# Fix for Windows OpenMP crash (prevents libiomp5md.dll conflict between PyTorch & R)
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Ensure Windows R path is linked if running inside Conda
if sys.platform == "win32":
    r_home = os.path.join(sys.prefix, "Lib", "R")
    if os.path.exists(r_home):
        os.environ["R_HOME"] = r_home
        r_bin = os.path.join(r_home, "bin", "x64")
        if not os.path.exists(r_bin):
            r_bin = os.path.join(r_home, "bin")
        os.environ["PATH"] = r_bin + os.pathsep + os.environ.get("PATH", "")

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter, CoxPHFitter
from src import data_utils, ipcw_weights, models, metrics, viz

OUTPUT_DIR = os.path.join(project_root, 'outputs')
DATA_PATH  = os.path.join(project_root, 'data', 'gpu_failure_data.csv')

SEED       = 42
EPOCHS     = 15
NEIGHBOR_K = 10
BATCH_SIZE = 64

# %%
# ── Cell 1: Load and prep data ────────────────────────────────────────────────
df = data_utils.load_data(DATA_PATH)
df = data_utils.add_continuous_coords(df, seed=SEED)
cov_cols = data_utils.get_covariate_columns(df)

# Fixed train/test split (SAME in all scripts — reproducibility)
train_pool_idx, test_idx = data_utils.make_train_test_split(df, seed=SEED)

df_test = df.loc[test_idx].copy().reset_index(drop=True)
df_pool = df.loc[train_pool_idx].copy().reset_index(drop=True)

t_true  = df_test['t'].values.astype(np.float32)
lt_true = np.log(t_true)

X_test_cov = df_test[cov_cols].values.astype(np.float32)
X_test_all = df_test[cov_cols + ['z.idx1', 'z.idx2']].values.astype(np.float32)

# Population test-set censoring weights for weighted evaluation metrics
kmf_pop = KaplanMeierFitter()
kmf_pop.fit(df['t'].values, event_observed=(df['censor1'].values != 1).astype(int))
w_km_test = 1.0 / kmf_pop.survival_function_at_times(df_test['t'].values).values

cox_pop_df = df[cov_cols + ['z.idx1', 'z.idx2']].copy()
cox_pop_df['t_obs']   = df['t'].values
cox_pop_df['delta_c'] = (df['censor1'].values != 1).astype(int)
cph_pop = CoxPHFitter(penalizer=0.01)
cph_pop.fit(cox_pop_df, duration_col='t_obs', event_col='delta_c', show_progress=False)
bh_pop  = cph_pop.baseline_cumulative_hazard_
h0_test = np.interp(df_test['t'].values, bh_pop.index.values, bh_pop.iloc[:, 0].values)
ph_test = cph_pop.predict_partial_hazard(df_test[cov_cols + ['z.idx1', 'z.idx2']]).values
w_cox_test = 1.0 / np.exp(-h0_test * ph_test)

print(f"\nTest set mean failure time:  {t_true.mean():.3f} years")
print(f"Test set median failure time: {np.median(t_true):.3f} years")

# %%
# ── Cell 2: Define the 5 methods ──────────────────────────────────────────────
# We define each method as a small dictionary describing:
#   - fn_type : 'nngls' or 'wernn'
#   - coord   : which coordinates to use (set dynamically per regime below)
#   - weights : 'none', 'km', or 'cox' (set dynamically per regime below)
#   - X_te    : test features (cov only vs cov+spatial)

METHOD_SPECS = {
    # Method name             fn_type    coord       weights     X_te
    'NNGLS_Discrete_CC':    ('nngls', 'discrete',   'none',     'cov'),
    'WERNN_KM':             ('wernn', None,          'km',      'cov_spatial'),
    'IPCW_KM_NNGLS':        ('nngls', 'discrete',   'km',       'cov'),
    'IPCW_Cox_NNGLS':       ('nngls', 'discrete',   'cox',      'cov'),
    'IPCW_Cox_Stab_NNGLS':  ('nngls', 'discrete',   'cox_stab', 'cov'),
}

print("\nMethod definitions:")
for m, (fn, coord, w, xte) in METHOD_SPECS.items():
    print(f"  {m:<22} fn={fn}, coord={coord}, weights={w}, X_test={xte}")

# %%
# ── Cell 3: Run the full benchmark ────────────────────────────────────────────
# This cell runs all methods × all regimes.
# Expected time: ~15–25 min (CPU, single thread)

all_results    = []
all_preds      = []

t_total = time.time()

for regime_label, cutoff in data_utils.CENSORING_REGIMES.items():
    print(f"\n{'─'*65}")
    print(f" REGIME: {regime_label}  (cutoff = {cutoff})")
    print(f"{'─'*65}")

    # Compute IPCW weights on training pool
    weight_result = ipcw_weights.compute_all_weights(df_pool, cutoff, cov_cols)
    delta_otb     = weight_result['delta_otb']
    censor_pct    = weight_result['censoring_pct']

    # Training data = only observed OTB events under this regime
    ev_idx = np.where(delta_otb == 1)[0]
    df_tr  = df_pool.iloc[ev_idx].copy().reset_index(drop=True)

    X_tr_cov    = df_tr[cov_cols].values.astype(np.float32)
    X_tr_all    = df_tr[cov_cols + ['z.idx1', 'z.idx2']].values.astype(np.float32)
    y_tr        = np.log(df_tr['t'].values.astype(np.float32))
    coord_disc  = df_tr[['z.idx1', 'z.idx2']].values.astype(np.float32)
    coord_cont  = df_tr[['x1', 'x2']].values.astype(np.float32)
    w_km        = weight_result['w_km'][ev_idx]
    w_cox       = weight_result['w_cox'][ev_idx]
    w_cox_stab  = weight_result['w_cox_stab'][ev_idx]

    print(f"  Training events: {len(df_tr)} | Censoring: {censor_pct:.1f}%")
    print(f"  Stabilized Cox weights: min={w_cox_stab.min():.4f}, mean={w_cox_stab.mean():.4f}, max={w_cox_stab.max():.4f}")

    for m_name, (fn_type, coord_type, weight_type, xte_type) in METHOD_SPECS.items():
        t_m = time.time()

        # Resolve coordinates and weights for this method
        coord_tr = coord_disc if coord_type == 'discrete' else coord_cont
        wts = {'none': None, 'km': w_km, 'cox': w_cox, 'cox_stab': w_cox_stab}[weight_type]
        X_tr_use = X_tr_all if fn_type == 'wernn' else X_tr_cov
        X_te_use = X_test_all if xte_type == 'cov_spatial' else X_test_cov

        # Train model (true discrete cabinet coords, validation early stopping, batch_size = 64)
        if fn_type == 'nngls':
            pred_t = models.train_nngls(
                X_train=X_tr_use, y_train_log=y_tr,
                coord_train=coord_tr, X_test=X_te_use,
                weights=wts, epochs=EPOCHS, neighbor_k=NEIGHBOR_K,
                seed=SEED, batch_size=BATCH_SIZE
            )
        else:   # wernn
            pred_t = models.train_wernn(
                X_train=X_tr_use, y_train_log=y_tr, X_test=X_te_use,
                weights=wts, epochs=EPOCHS, seed=SEED, batch_size=BATCH_SIZE
            )

        elapsed = time.time() - t_m
        pred_log = np.log(np.clip(pred_t, 1e-5, None))
        m = metrics.compute_metrics(lt_true, pred_log, t_true, pred_t)
        mw = metrics.compute_weighted_eval_metrics(
            lt_true, pred_log, t_true, pred_t, w_km_test, w_cox_test
        )

        print(f"  [{m_name:<22}] MSE={m['MSE_log']:.4f}  CoxW={mw['Cox_W_MSE']:.4f}  "
              f"Tail={mw['Tail_MSE']:.4f}  C={m['C_Index']:.4f}  "
              f"AUC7={mw['TD_AUC_7yr']:.4f}  Bias={m['Rel_Bias_Pct']:+.2f}%  ({elapsed:.0f}s)")

        all_results.append({
            'Regime':       regime_label,
            'Censoring_Pct': censor_pct,
            'N_Events':     len(df_tr),
            'Method':       m_name,
            **m,
            **mw,
        })

        # Store predictions for plotting
        for pv, tv, lp, lt in zip(pred_t, t_true, pred_log, lt_true):
            all_preds.append({
                'Regime': regime_label, 'Method': m_name,
                'Pred_t': float(pv), 'True_t': float(tv),
                'Pred_log': float(lp), 'True_log': float(lt),
            })

print(f"\nTotal benchmark time: {(time.time()-t_total)/60:.1f} min")

# %%
# ── Cell 4: Save results ───────────────────────────────────────────────────────
results_df = pd.DataFrame(all_results)
preds_df   = pd.DataFrame(all_preds)

results_df.to_csv(os.path.join(OUTPUT_DIR, 'benchmark_summary_phase1.csv'), index=False)
preds_df.to_csv(os.path.join(OUTPUT_DIR, 'benchmark_predictions_phase1.csv'), index=False)
print(f"Results saved to {OUTPUT_DIR}/benchmark_*_phase1.csv")

# %%
# ── Cell 5: Results table ─────────────────────────────────────────────────────
ACTIVE_METHODS = list(METHOD_SPECS.keys())
print("\nPooled MSE (log scale) — pivot table:")
mse_pivot = results_df.pivot_table(
    index='Method', columns='Regime', values='MSE_log'
).reindex(index=ACTIVE_METHODS, columns=list(data_utils.CENSORING_REGIMES.keys()))
print(mse_pivot.round(4).to_string())

print("\nCox-IPCW Weighted MSE pivot table:")
cw_pivot = results_df.pivot_table(
    index='Method', columns='Regime', values='Cox_W_MSE'
).reindex(index=ACTIVE_METHODS, columns=list(data_utils.CENSORING_REGIMES.keys()))
print(cw_pivot.round(4).to_string())

print("\nC-Index pivot table:")
c_pivot = results_df.pivot_table(
    index='Method', columns='Regime', values='C_Index'
).reindex(index=ACTIVE_METHODS, columns=list(data_utils.CENSORING_REGIMES.keys()))
print(c_pivot.round(4).to_string())

print("\nIPCW Time-Dependent AUC (7 yrs) pivot table:")
auc_pivot = results_df.pivot_table(
    index='Method', columns='Regime', values='TD_AUC_7yr'
).reindex(index=ACTIVE_METHODS, columns=list(data_utils.CENSORING_REGIMES.keys()))
print(auc_pivot.round(4).to_string())

# %%
# ── Cell 6: Visualize MSE vs censoring ────────────────────────────────────────
# (single-run, no bootstrap CI — see script 05 for the multi-run version)
viz.plot_mse_vs_censoring(results_df.rename(columns={'MSE_log': 'Pooled_MSE_log'}),
                           OUTPUT_DIR)

# %%
# ── Cell 7: Visualize C-Index vs censoring ────────────────────────────────────
viz.plot_c_index_vs_censoring(results_df.rename(columns={'C_Index': 'C_Index'}),
                               OUTPUT_DIR)

# %%
# ── Cell 8: Visualize bias vs censoring ───────────────────────────────────────
viz.plot_bias_vs_censoring(results_df, OUTPUT_DIR)

# %%
# ── Cell 9: MSE heatmap ───────────────────────────────────────────────────────
viz.plot_mse_heatmap(results_df.rename(columns={'MSE_log': 'Pooled_MSE_log'}),
                     OUTPUT_DIR)

# %%
# ── Cell 10: Scatter grid — predicted vs true for baseline ───────────────────
viz.set_style()
fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharey=True)
flat_axes = axes.ravel()
for ax in flat_axes[len(ACTIVE_METHODS):]:
    ax.set_visible(False)

baseline_preds = preds_df[preds_df['Regime'] == '39.2% (Baseline)']
for ax, method in zip(flat_axes, ACTIVE_METHODS):
    sub = baseline_preds[baseline_preds['Method'] == method]
    ax.scatter(sub['True_t'], sub['Pred_t'],
               alpha=0.3, s=10, color=viz.METHOD_COLORS[method])
    lim = max(sub['True_t'].max(), sub['Pred_t'].max()) * 1.05
    ax.plot([0, lim], [0, lim], 'k--', linewidth=1)
    mse = results_df[(results_df['Method'] == method) &
                     (results_df['Regime'] == '39.2% (Baseline)')]['MSE_log'].values
    ax.set_title(f'{viz.METHOD_LABELS.get(method, method)}\nMSE={mse[0]:.4f}' if len(mse) else method,
                 fontsize=8)
    ax.set_xlabel('True t (yrs)')

flat_axes[0].set_ylabel('Predicted t (yrs)')
fig.suptitle('Predicted vs True Failure Time — All Methods (Baseline 39.2%)',
             fontweight='bold')
plt.tight_layout()
viz.save_fig(fig, OUTPUT_DIR, 'fig08_scatter_grid_baseline.png')
viz.show_or_close(fig)

# %%
print("\n=== Script 04 complete ===")
print("Run script 05 for the multi-run pooled MSE analysis with bootstrap CIs.")


# %%
