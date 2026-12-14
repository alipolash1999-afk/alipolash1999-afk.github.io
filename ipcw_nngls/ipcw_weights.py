"""
src/ipcw_weights.py
===================
Compute Inverse Probability of Censoring Weights (IPCW) for right-censored data.

Two methods implemented
-----------------------
1. KM-IPCW   : Kaplan-Meier estimator of censoring survival function
               Assumes censoring is INDEPENDENT of covariates (non-informative).

2. Cox-IPCW  : Cause-specific Cox proportional hazards model for censoring
               Handles INFORMATIVE censoring (censoring depends on covariates).
               This is our proposed approach.

WHY IPCW?
---------
When observations are censored, we don't observe their true outcome (failure time).
Naively dropping censored observations creates SELECTION BIAS — the surviving
(uncensored) observations tend to be systematically different.

IPCW upweights observed events by the inverse probability that they were NOT
censored, effectively "re-creating" the full uncensored population.

IPCW weight for observation i = 1 / P(not censored by time t_i | covariates_i)
                              = 1 / S_C(t_i | covariates_i)
where S_C is the censoring survival function.
"""

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter, CoxPHFitter


def compute_km_ipcw(t_obs: np.ndarray, delta_event: np.ndarray) -> np.ndarray:
    """
    Kaplan-Meier IPCW weights.

    Parameters
    ----------
    t_obs       : observed times (min of true event time and censoring time)
    delta_event : 1 if the event of interest (OTB failure) was observed, 0 otherwise

    Returns
    -------
    weights_raw : raw (unclipped, unnormalized) IPCW weights 1 / S_C(t_i) for event
                  observations (non-events get weight 0 — excluded from training)

    Notes
    -----
    Censoring indicator = 1 - delta_event
    We fit KM on the CENSORING indicator (not the event indicator).
    S_C(t) = P(censoring time > t) = KM survival curve for censoring.
    """
    # Censoring event indicator (1 = censored, 0 = observed event)
    delta_censoring = 1 - delta_event

    # Fit KM to estimate the censoring survival function
    kmf = KaplanMeierFitter()
    kmf.fit(t_obs, event_observed=delta_censoring)

    # Evaluate S_C at each observed time
    s_c = kmf.survival_function_at_times(t_obs).values

    # Raw unclipped, unnormalized weights: w_i = delta_i / S_C(t_i)
    event_mask = delta_event == 1
    weights_raw = np.zeros_like(t_obs, dtype=np.float64)
    weights_raw[event_mask] = 1.0 / s_c[event_mask]

    return weights_raw


def compute_cox_ipcw(t_obs: np.ndarray, delta_event: np.ndarray,
                      covariate_df: pd.DataFrame) -> np.ndarray:
    """
    Cause-Specific Cox model IPCW weights.

    WHY Cox instead of KM?
    ----------------------
    In our OTB study, censoring is caused by DBE (Double Bit Error) failures,
    which share covariates with OTB failures. So censoring is INFORMATIVE —
    it depends on the same covariates as the event of interest.
    KM assumes independent censoring, which is violated here.
    Cox-IPCW accounts for this by modeling P(censoring | covariates).

    Parameters
    ----------
    t_obs        : observed times
    delta_event  : OTB event indicator (1=event, 0=censored)
    covariate_df : DataFrame of covariates to include in the Cox model
                   (should include spatial coordinates x1, x2 and V1–V12)

    Returns
    -------
    weights_raw : raw (unclipped, unnormalized) Cox-IPCW weights 1 / S_C(t_i | X_i)
                  for event observations (non-events get weight 0)
    """
    # Censoring indicator
    delta_censoring = 1 - delta_event

    # Build Cox model dataframe
    cox_df = covariate_df.copy()
    cox_df['t_obs']    = t_obs
    cox_df['delta_c']  = delta_censoring

    # Fit cause-specific Cox model for censoring
    # penalizer=0.01 adds L2 regularization to prevent overfitting
    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(cox_df, duration_col='t_obs', event_col='delta_c', show_progress=False)

    # Get baseline cumulative hazard H0(t)
    bh = cph.baseline_cumulative_hazard_
    h0_at_t = np.interp(t_obs, bh.index.values, bh.iloc[:, 0].values)

    # Partial hazard exp(beta * X) for each subject
    partial_hazard = cph.predict_partial_hazard(cox_df).values

    # Censoring survival: S_C(t | X) = exp(-H0(t) * exp(beta*X))
    s_c = np.exp(-h0_at_t * partial_hazard)

    # Raw unclipped, unnormalized weights: w_i = delta_i / S_C(t_i | X_i)
    event_mask  = delta_event == 1
    weights_raw = np.zeros_like(t_obs, dtype=np.float64)
    weights_raw[event_mask] = 1.0 / s_c[event_mask]

    return weights_raw


def compute_stabilized_cox_ipcw(t_obs: np.ndarray, delta_event: np.ndarray,
                                 covariate_df: pd.DataFrame) -> np.ndarray:
    """
    Stabilized Cause-Specific Cox IPCW weights (Matsouaka & Atem, 2020, Sec. 2.4.1).

        w_{i,stab} = delta_i * G_KM(t_i) / G_Cox(t_i | X_i, s_i)

    Multiplying the inverse conditional censoring survival by the marginal
    Kaplan-Meier censoring survival G_KM(t_i) naturally stabilizes extreme tail
    weights without requiring an arbitrary truncation cap, while assigning
    weight 0 to censored observations (delta_i = 0).
    """
    delta_censoring = 1 - delta_event
    event_mask = delta_event == 1

    # Marginal KM censoring survival G_KM(t_i)
    kmf = KaplanMeierFitter()
    kmf.fit(t_obs, event_observed=delta_censoring)
    s_km = kmf.survival_function_at_times(t_obs).values

    # Conditional Cox censoring survival G_Cox(t_i | X_i, s_i)
    cox_df = covariate_df.copy()
    cox_df['t_obs']   = t_obs
    cox_df['delta_c'] = delta_censoring
    cph = CoxPHFitter(penalizer=0.01)
    cph.fit(cox_df, duration_col='t_obs', event_col='delta_c', show_progress=False)

    bh = cph.baseline_cumulative_hazard_
    h0_at_t = np.interp(t_obs, bh.index.values, bh.iloc[:, 0].values)
    partial_hazard = cph.predict_partial_hazard(cox_df).values
    s_cox = np.exp(-h0_at_t * partial_hazard)

    weights_stab = np.zeros_like(t_obs, dtype=np.float64)
    weights_stab[event_mask] = s_km[event_mask] / s_cox[event_mask]
    return weights_stab


def compute_all_weights(df_pool: pd.DataFrame, cutoff: float,
                         cov_cols: list,
                         spatial_cols: list = None) -> dict:
    """
    Convenience function: compute KM-IPCW, raw Cox-IPCW, and Stabilized Cox-IPCW
    weights using true cabinet spatial coordinates (z.idx1, z.idx2) by default.
    """
    if spatial_cols is None:
        spatial_cols = ['z.idx1', 'z.idx2']

    # Apply cutoff to get observed times and event indicators
    t_obs = np.minimum(df_pool['t'].values, cutoff)

    if cutoff == float('inf'):
        delta_otb = (df_pool['censor1'].values == 1).astype(int)
    else:
        delta_otb = (
            (df_pool['censor1'].values == 1) & (df_pool['t'].values <= cutoff)
        ).astype(int)

    n_events     = int(delta_otb.sum())
    censoring_pct = 100.0 * (1 - n_events / len(df_pool))

    print(f"  → Events: {n_events}/{len(df_pool)} | Censoring: {censoring_pct:.1f}%")

    # KM-IPCW (non-informative censoring assumption)
    w_km = compute_km_ipcw(t_obs, delta_otb)

    # Cox-IPCW & Stabilized Cox-IPCW (informative censoring — covariates + true cabinet coords)
    cox_covariate_df = df_pool[cov_cols + list(spatial_cols)].copy()
    w_cox = compute_cox_ipcw(t_obs, delta_otb, cox_covariate_df)
    w_cox_stab = compute_stabilized_cox_ipcw(t_obs, delta_otb, cox_covariate_df)

    return {
        'delta_otb':     delta_otb,
        'w_km':          w_km.astype(np.float32),
        'w_cox':         w_cox.astype(np.float32),
        'w_cox_stab':    w_cox_stab.astype(np.float32),
        'n_events':      n_events,
        'censoring_pct': censoring_pct,
        't_obs':         t_obs,
    }


def summarize_weights(w_km: np.ndarray, w_cox: np.ndarray,
                       delta_otb: np.ndarray) -> pd.DataFrame:
    """
    Print a summary table of weight distributions for event observations.
    Useful for diagnosing if weights are well-behaved (not too extreme).
    """
    ev = delta_otb == 1
    summary = pd.DataFrame({
        'Statistic': ['Min', 'P25', 'Median', 'Mean', 'P75', 'Max'],
        'KM-IPCW':  [np.min(w_km[ev]), np.percentile(w_km[ev], 25),
                     np.median(w_km[ev]), np.mean(w_km[ev]),
                     np.percentile(w_km[ev], 75), np.max(w_km[ev])],
        'Cox-IPCW': [np.min(w_cox[ev]), np.percentile(w_cox[ev], 25),
                     np.median(w_cox[ev]), np.mean(w_cox[ev]),
                     np.percentile(w_cox[ev], 75), np.max(w_cox[ev])],
    })
    summary[['KM-IPCW', 'Cox-IPCW']] = summary[['KM-IPCW', 'Cox-IPCW']].round(4)
    print(summary.to_string(index=False))
    return summary

