"""
src/metrics.py
==============
Evaluation metrics for survival / failure time prediction.

All metrics operate on log(failure time) scale unless noted.

Functions
---------
compute_metrics(y_true_log, pred_log, pred_t, t_true)
    -> dict of all metrics for one model run

pooled_mse_with_bootstrap(se_matrix, n_boot, seed)
    -> pooled MSE + 95% bootstrap CI

per_obs_mse(se_matrix)
    -> per-observation MSE (mean over runs)
"""

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index


def compute_metrics(log_t_true: np.ndarray,
                    log_t_pred: np.ndarray,
                    t_true:     np.ndarray = None,
                    t_pred:     np.ndarray = None) -> dict:
    """
    Compute all prediction quality metrics for one model run.

    Parameters
    ----------
    log_t_true : true log failure times (ground truth)
    log_t_pred : predicted log failure times
    t_true     : true failure times in years (optional, computed if None)
    t_pred     : predicted failure times in years (optional, computed if None)

    Returns
    -------
    dict with:
        MSE_log       : Mean Squared Error in log scale  (primary metric)
        MAE_log       : Mean Absolute Error in log scale
        Pearson_R     : Pearson correlation (log scale)
        C_Index       : Harrell's Concordance Index
        Mean_True_t   : mean true failure time (years)
        Mean_Pred_t   : mean predicted failure time (years)
        Bias_years    : Mean_Pred_t - Mean_True_t
        Rel_Bias_Pct  : relative bias as percentage
    """
    if t_true is None:
        t_true = np.exp(log_t_true)
    if t_pred is None:
        t_pred = np.exp(log_t_pred)

    mse_log  = float(np.mean((log_t_pred - log_t_true) ** 2))
    mae_log  = float(np.mean(np.abs(log_t_pred - log_t_true)))
    corr     = float(np.corrcoef(log_t_true, log_t_pred)[0, 1])
    c_idx    = float(concordance_index(t_true, t_pred))
    mean_true = float(np.mean(t_true))
    mean_pred = float(np.mean(t_pred))
    bias      = mean_pred - mean_true
    rel_bias  = 100.0 * bias / mean_true

    return {
        'MSE_log':      round(mse_log, 6),
        'MAE_log':      round(mae_log, 6),
        'Pearson_R':    round(corr, 6),
        'C_Index':      round(c_idx, 6),
        'Mean_True_t':  round(mean_true, 4),
        'Mean_Pred_t':  round(mean_pred, 4),
        'Bias_years':   round(bias, 4),
        'Rel_Bias_Pct': round(rel_bias, 2),
    }


def pooled_mse_with_bootstrap(se_matrix: np.ndarray,
                               n_boot: int = 100,
                               seed: int = 42) -> dict:
    """
    Compute pooled MSE and a 95% bootstrap confidence interval.

    Parameters
    ----------
    se_matrix : (n_runs, n_obs) squared errors matrix
                Each row = one model training run
                Each column = one test observation
    n_boot    : number of bootstrap resamples
    seed      : random seed

    Returns
    -------
    dict with:
        pooled_mse : mean over all runs and all observations
        boot_lo95  : 2.5th percentile of bootstrapped pooled MSEs
        boot_hi95  : 97.5th percentile
        boot_std   : standard deviation of bootstrapped pooled MSEs

    How bootstrap works here
    ------------------------
    We resample the n_runs dimension with replacement (n_boot times),
    compute the pooled MSE for each resample, and use the percentile
    method for the CI. This captures training-stochasticity uncertainty.
    """
    n_runs, n_obs = se_matrix.shape
    rng = np.random.RandomState(seed)

    # True pooled MSE
    pooled_mse = float(se_matrix.mean())

    # Bootstrap
    boot_mses = np.zeros(n_boot)
    for b in range(n_boot):
        idx = rng.randint(0, n_runs, size=n_runs)   # resample runs with replacement
        boot_mses[b] = se_matrix[idx, :].mean()

    return {
        'pooled_mse': round(pooled_mse, 6),
        'boot_lo95':  round(float(np.percentile(boot_mses, 2.5)), 6),
        'boot_hi95':  round(float(np.percentile(boot_mses, 97.5)), 6),
        'boot_std':   round(float(np.std(boot_mses)), 6),
        'n_runs':     n_runs,
        'n_obs':      n_obs,
    }


def per_obs_mse(se_matrix: np.ndarray) -> np.ndarray:
    """
    Per-observation MSE: average squared error across all runs for each observation.

    Parameters
    ----------
    se_matrix : (n_runs, n_obs) squared errors

    Returns
    -------
    obs_mse : (n_obs,) array of per-observation MSE values
    """
    return se_matrix.mean(axis=0)


def ipcw_time_dependent_auc(t_true: np.ndarray,
                            t_pred: np.ndarray,
                            w_ipcw: np.ndarray,
                            horizon: float) -> float:
    """
    Uno-style IPCW Time-Dependent AUC at evaluation horizon t (years).

    Cases:    T_i <= horizon (failed by horizon t)
    Controls: T_j >  horizon (survived past horizon t)
    Risk score: -t_pred (shorter predicted survival = higher risk), so
    concordant pair satisfies t_pred[i] < t_pred[j].
    Case weights w_ipcw[i] = 1 / G(T_i) adjust for right-censoring.
    """
    cases = t_true <= horizon
    ctrls = t_true > horizon
    if cases.sum() == 0 or ctrls.sum() == 0:
        return float('nan')

    p_case = t_pred[cases][:, None]
    p_ctrl = t_pred[ctrls][None, :]
    w_case = w_ipcw[cases][:, None]

    concord = (p_case < p_ctrl).astype(float) + 0.5 * (p_case == p_ctrl).astype(float)
    num = float((w_case * concord).sum())
    den = float((w_case * np.ones_like(concord)).sum())
    return round(num / den, 6) if den > 0 else float('nan')


def compute_weighted_eval_metrics(log_t_true: np.ndarray,
                                  log_t_pred: np.ndarray,
                                  t_true: np.ndarray,
                                  t_pred: np.ndarray,
                                  w_km_test: np.ndarray,
                                  w_cox_test: np.ndarray,
                                  auc_horizons: tuple = (5.0, 7.0, 9.0)) -> dict:
    """
    Compute weighted error and discrimination metrics on the test cohort:
      - Population IPCW-weighted MSE & MAE (KM and Cox weights)
      - Weighted Expectile Loss EL_0.5 (= 0.5 * weighted MSE, Zhang et al., 2024)
      - Qiao-style Tail-Weighted MSE (0.1 for t < 8.0, 0.9 for t >= 8.0)
      - Tail MSE on t >= 8.0 yrs
      - IPCW Time-Dependent AUC(t) at specified horizons (Uno et al., 2007)
    """
    err = log_t_pred - log_t_true
    se  = err ** 2
    ae  = np.abs(err)
    tail_mask = t_true >= 8.0
    w_qiao = np.where(tail_mask, 0.9, 0.1)

    km_wmse  = float(np.average(se, weights=w_km_test))
    cox_wmse = float(np.average(se, weights=w_cox_test))
    km_wmae  = float(np.average(ae, weights=w_km_test))
    cox_wmae = float(np.average(ae, weights=w_cox_test))

    out = {
        'Tail_MSE':      round(float(se[tail_mask].mean()), 6),
        'KM_W_MSE':      round(km_wmse, 6),
        'Cox_W_MSE':     round(cox_wmse, 6),
        'KM_W_MAE':      round(km_wmae, 6),
        'Cox_W_MAE':     round(cox_wmae, 6),
        'KM_W_EL05':     round(0.5 * km_wmse, 6),
        'Cox_W_EL05':    round(0.5 * cox_wmse, 6),
        'Qiao_Tail_MSE': round(float(np.average(se, weights=w_qiao)), 6),
    }
    for h in auc_horizons:
        out[f'TD_AUC_{int(h)}yr'] = ipcw_time_dependent_auc(t_true, t_pred, w_km_test, h)
    return out


def metrics_table(results: list) -> pd.DataFrame:
    """
    Convert a list of result dicts into a formatted summary DataFrame.

    Parameters
    ----------
    results : list of dicts, each with keys: Method, Regime, + metric keys

    Returns
    -------
    Formatted DataFrame suitable for display
    """
    df = pd.DataFrame(results)
    # Round display columns
    for col in ['MSE_log', 'MAE_log', 'Pearson_R', 'C_Index',
                'Bias_years', 'Rel_Bias_Pct']:
        if col in df.columns:
            df[col] = df[col].round(4)
    return df

