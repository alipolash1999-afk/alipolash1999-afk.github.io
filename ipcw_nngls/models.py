"""
src/models.py
=============
Neural network model definitions and training wrappers.

Models
------
1. IPCW_NNGLS  : Spatial Neural Network GLS (Nearest Neighbor Gaussian Process)
                 with optional IPCW weighting. Wraps geospaNN library.
                 Used for: NNGLS_Discrete_CC, NNGLS_Continuous_CC,
                           IPCW_KM_NNGLS, IPCW_Cox_NNGLS

2. WERNN       : Weighted Expectile Regression Neural Network (Zhang et al. 2024)
                 Plain MLP with IPCW-weighted MSE loss. No spatial structure.
                 Used for: WERNN_KM baseline comparison

Architecture
------------
Both use the same 3-layer MLP backbone:
  Input(p) → Linear(64) → ReLU → Linear(32) → ReLU → Linear(1)

The key difference is in the LOSS:
  WERNN : weighted_MSE(pred, y) = mean(w_i * (pred_i - y_i)^2)
  NNGLS : weighted_MSE applied to spatially DECORRELATED residuals
          (decorrelation removes spatial autocorrelation so IID assumption holds)
"""

import copy
import numpy as np
import torch
import torch.nn as nn
import geospaNN


# ── Helpers ────────────────────────────────────────────────────────────────────

class _SimpleVal:
    """Lightweight container for the validation split (required by geospaNN)."""
    def __init__(self, x, y):
        self.x = x
        self.y = y


def _build_mlp(n_input: int, seed: int = 42,
               hidden_dims: tuple = (64, 32),
               dropout: float = 0.0) -> nn.Sequential:
    """
    Build the shared MLP backbone with configurable hidden layers and dropout.

    Default architecture: Input(n_input) → 64 → ReLU → 32 → ReLU → 1
    """
    torch.manual_seed(seed)
    layers = []
    in_dim = n_input
    for h_dim in hidden_dims:
        layers.append(nn.Linear(in_dim, h_dim))
        layers.append(nn.ReLU())
        if dropout and dropout > 0.0:
            layers.append(nn.Dropout(dropout))
        in_dim = h_dim
    layers.append(nn.Linear(in_dim, 1))
    return nn.Sequential(*layers)


# ── IPCW-aware NN-GLS trainer ──────────────────────────────────────────────────

class _IPCW_NNGLS_Trainer(geospaNN.nngls_train):
    """
    Extends geospaNN.nngls_train to support IPCW-weighted loss.

    geospaNN's standard trainer minimizes plain MSE on decorrelated residuals.
    We modify the per-batch loss to multiply each squared residual by its
    IPCW weight, so censored-biased regions are upweighted.

    The spatial decorrelation (NNGP Cholesky transformation) still happens
    inside self.model(batch) — we just reweight the already-decorrelated
    squared errors.
    """
    def __init__(self, model, lr: float = 0.01, min_delta: float = 0.0005):
        super().__init__(model, lr=lr, min_delta=min_delta)

    def train(self, data_train, data_val, epoch_num: int = 15,
              update_init: int = 2, update_step: int = 3, seed: int = 42,
              batch_size: int = 64, patience: int = 5,
              min_delta: float = 1e-4, restore_best: bool = True):
        """
        Training loop with validation-based early stopping and best-checkpoint restoration.
        """
        torch.manual_seed(seed)
        train_loader = geospaNN.split_loader(data_train, batch_size)
        val_losses   = []
        best_val     = float('inf')
        best_state   = None
        wait         = 0

        for epoch in range(epoch_num):
            # Update spatial correlation parameters (theta) periodically
            residuals = data_train.y - self.model.estimate(data_train.x)
            self.model.train()
            self.model.theta.requires_grad = False
            if (epoch >= update_init) and (epoch % update_step == 0):
                self.theta_update(residuals, data_train)

            # Mini-batch gradient descent
            for batch in train_loader:
                self.optimizer.zero_grad()

                # Forward pass: returns decorrelated predictions, targets, raw estimates
                decorr_pred, decorr_target, _ = self.model(batch)
                bs = batch.batch_size

                # Squared error on decorrelated (spatially whitened) residuals
                sq_err = (decorr_pred[:bs] - decorr_target[:bs]) ** 2

                # Apply IPCW weights directly (no safety truncation or re-normalization)
                if hasattr(batch, 'weights') and batch.weights is not None:
                    bw = batch.weights[:bs]
                    loss = torch.mean(bw * sq_err)
                else:
                    loss = torch.mean(sq_err)             # unweighted (complete case)

                loss.backward()
                self.optimizer.step()

            # Track validation loss & check early stopping
            self.model.eval()
            with torch.no_grad():
                val_pred = self.model.estimate(data_val.x)
                val_loss = nn.functional.mse_loss(val_pred, data_val.y).item()
            val_losses.append(val_loss)

            if val_loss < best_val - min_delta:
                best_val   = val_loss
                best_state = copy.deepcopy(self.model.state_dict())
                wait       = 0
            else:
                wait += 1
                if patience is not None and wait >= patience:
                    break

        if restore_best and best_state is not None:
            self.model.load_state_dict(best_state)

        return val_losses


# ── Public training functions ──────────────────────────────────────────────────

def train_nngls(X_train: np.ndarray,
                y_train_log: np.ndarray,
                coord_train: np.ndarray,
                X_test: np.ndarray,
                weights: np.ndarray = None,
                epochs: int = 15,
                neighbor_k: int = 10,
                lr: float = 0.01,
                seed: int = 42,
                batch_size: int = 64,
                hidden_dims: tuple = (64, 32),
                dropout: float = 0.0,
                return_val_loss: bool = False):
    """
    Train the NN-GLS model and return predictions on the test set.

    Parameters
    ----------
    X_train     : (n_train, p) covariate matrix
    y_train_log : (n_train,) log-transformed failure times for training events
    coord_train : (n_train, 2) spatial coordinates (either discrete or continuous)
    X_test      : (n_test, p) covariate matrix for prediction
    weights     : (n_train,) IPCW weights (None = complete case, no reweighting)
    epochs      : number of training epochs
    neighbor_k  : number of NNGP nearest neighbors
    lr          : learning rate
    seed        : random seed (controls MLP initialization + spatial ordering)

    Returns
    -------
    pred_t : (n_test,) predicted failure times in ORIGINAL scale (years)
             i.e., exp(predicted log-time)

    Model flow
    ----------
    1. Convert arrays to tensors
    2. Order training data spatially (Morton ordering for NNGP efficiency)
    3. Build NNGP graph (k nearest neighbors for each location)
    4. Train with IPCW-weighted decorrelated MSE loss
    5. Predict on test set using the MLP component (no spatial kriging at test time)

    Note on prediction
    ------------------
    At test time we use model.mlp(X_test) directly — not spatial kriging.
    This is intentional: test locations are new/unseen, so we rely on the
    MLP's learned relationship between covariates and failure time.
    The NNGP structure improves TRAINING (removes spatial autocorrelation bias)
    but prediction is via the MLP.
    """
    p = X_train.shape[1]

    # Convert to tensors
    X_tr_t  = torch.tensor(X_train,     dtype=torch.float32)
    y_tr_t  = torch.tensor(y_train_log, dtype=torch.float32)
    coord_t = torch.tensor(coord_train, dtype=torch.float32)
    X_te_t  = torch.tensor(X_test,      dtype=torch.float32)

    # Spatially order training data (improves NNGP neighbor accuracy)
    X_ord, y_ord, coord_ord, order_idx = geospaNN.spatial_order(
        X_tr_t, y_tr_t, coord_t, seed=seed
    )

    # Reorder weights to match spatial ordering
    weights_ord = None
    if weights is not None:
        w_t = torch.tensor(weights, dtype=torch.float32)
        weights_ord = w_t[order_idx]

    # Train/validation split (85% / 15%) within training data
    n_tr = int(0.85 * len(X_tr_t))
    data_train = geospaNN.make_graph(
        X_ord[:n_tr], y_ord[:n_tr], coord_ord[:n_tr], neighbor_size=neighbor_k
    )
    if weights_ord is not None:
        data_train.weights = weights_ord[:n_tr]

    data_val = _SimpleVal(X_ord[n_tr:], y_ord[n_tr:])

    # Build model
    mlp = _build_mlp(p, seed=seed, hidden_dims=hidden_dims, dropout=dropout)
    model = geospaNN.nngls(
        p=p,
        neighbor_size=neighbor_k,
        coord_dimensions=coord_train.shape[1],
        mlp=mlp,
        theta=torch.tensor([1.0, 1.0, 0.1])   # initial: sigma^2=1, phi=1, tau^2=0.1
    )

    # Train
    trainer = _IPCW_NNGLS_Trainer(model, lr=lr)
    val_losses = trainer.train(data_train, data_val, epoch_num=epochs, seed=seed, batch_size=batch_size)

    # Predict on test set (MLP only, no spatial kriging)
    model.eval()
    with torch.no_grad():
        pred_log = model.mlp(X_te_t).squeeze().cpu().numpy()

    pred_t = np.exp(pred_log)   # convert from log-scale back to years
    if return_val_loss:
        return pred_t, float(min(val_losses))
    return pred_t


def train_wernn(X_train: np.ndarray,
                y_train_log: np.ndarray,
                X_test: np.ndarray,
                weights: np.ndarray = None,
                epochs: int = 15,
                lr: float = 0.01,
                seed: int = 42,
                batch_size: int = 64,
                hidden_dims: tuple = (64, 32),
                dropout: float = 0.0,
                return_val_loss: bool = False):
    """
    Train the WERNN (Zhang et al. 2024 style) MLP and return predictions.

    This is the NON-spatial baseline:
    - Same MLP architecture (64 → 32 → 1)
    - Same IPCW weighting
    - NO spatial NNGP decorrelation
    - NO spatial ordering

    Parameters
    ----------
    X_train     : (n_train, p) covariates  [includes x1, x2 as extra features]
    y_train_log : (n_train,) log failure times
    X_test      : (n_test, p) test covariates
    weights     : IPCW weights (None = unweighted)
    epochs, lr, seed : as above

    Returns
    -------
    pred_t : (n_test,) predicted failure times in original scale (years)
    """
    torch.manual_seed(seed)
    p = X_train.shape[1]

    net       = _build_mlp(p, seed=seed, hidden_dims=hidden_dims, dropout=dropout)
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    X_tr_t = torch.tensor(X_train,     dtype=torch.float32)
    y_tr_t = torch.tensor(y_train_log, dtype=torch.float32)
    X_te_t = torch.tensor(X_test,      dtype=torch.float32)

    # Use raw weights directly (no re-normalization)
    if weights is not None:
        w_t = torch.tensor(weights, dtype=torch.float32)
    else:
        w_t = torch.ones_like(y_tr_t)

    # Internal 85% / 15% train/validation split (matching NN-GLS early stopping)
    n_total = len(X_tr_t)
    perm = torch.randperm(n_total, generator=torch.Generator().manual_seed(seed))
    n_tr = int(0.85 * n_total)
    tr_idx, va_idx = perm[:n_tr], perm[n_tr:]

    dataset = torch.utils.data.TensorDataset(X_tr_t[tr_idx], y_tr_t[tr_idx], w_t[tr_idx])
    loader  = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed)
    )
    X_va_t, y_va_t = X_tr_t[va_idx], y_tr_t[va_idx]

    best_val   = float('inf')
    best_state = None
    wait       = 0
    patience   = 5
    min_delta  = 1e-4

    for _ in range(epochs):
        net.train()
        for bx, by, bw in loader:
            optimizer.zero_grad()
            pred = net(bx).squeeze(-1)
            loss = torch.mean(bw * (pred - by) ** 2)
            loss.backward()
            optimizer.step()

        net.eval()
        with torch.no_grad():
            va_pred = net(X_va_t).squeeze(-1)
            va_loss = nn.functional.mse_loss(va_pred, y_va_t).item()
        if va_loss < best_val - min_delta:
            best_val   = va_loss
            best_state = copy.deepcopy(net.state_dict())
            wait       = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        net.load_state_dict(best_state)

    net.eval()
    with torch.no_grad():
        pred_log = net(X_te_t).squeeze().cpu().numpy()

    pred_t = np.exp(pred_log)
    if return_val_loss:
        return pred_t, float(best_val)
    return pred_t

