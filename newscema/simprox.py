from typing import Dict, List, Optional, Tuple

import numpy as np

from flwr.common import (
    FitRes,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

EPS = 1e-12


# ============================================================
# Helper numpy (padanan Persamaan 7-14 paper SimProx)
# ============================================================
def _float_mask(ndarrays: List[np.ndarray]) -> List[bool]:
    """Layer floating-point (weight + BN running stats) dipakai untuk similarity.
    Layer integer (mis. num_batches_tracked) diabaikan."""
    return [np.issubdtype(a.dtype, np.floating) for a in ndarrays]


def _flatten(ndarrays: List[np.ndarray], mask: List[bool]) -> np.ndarray:
    return np.concatenate(
        [a.ravel().astype(np.float64) for a, f in zip(ndarrays, mask) if f]
    )


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + EPS))


def _pairwise_distances(W: np.ndarray) -> Tuple[float, np.ndarray]:
    """Eq.(7): sigma = rata-rata jarak Euclidean antar pasangan client."""
    m = W.shape[0]
    D = np.zeros((m, m))
    for i in range(m):
        for j in range(i + 1, m):
            D[i, j] = D[j, i] = np.linalg.norm(W[i] - W[j])
    n_pairs = m * (m - 1) / 2
    sigma = D[np.triu_indices(m, 1)].sum() / max(n_pairs, 1)
    return float(sigma), D


def _similarity_matrix(W: np.ndarray, lam: float) -> Tuple[np.ndarray, float]:
    """Eq.(8)-(10): S = lam * cosine + (1 - lam) * gaussian. Return (S, sigma)."""
    m = W.shape[0]
    sigma, D = _pairwise_distances(W)
    sigma = max(sigma, EPS)
    S_gauss = np.exp(-(D ** 2) / (2.0 * sigma ** 2))

    S_cos = np.eye(m)
    for i in range(m):
        for j in range(i + 1, m):
            S_cos[i, j] = S_cos[j, i] = _cosine(W[i], W[j])

    return lam * S_cos + (1.0 - lam) * S_gauss, sigma


def _dynamic_lambda(
    W: np.ndarray, w_ref: np.ndarray, lam0: float, tau: float
) -> Tuple[float, float]:
    """lam = lam0 * s_bar / tau jika s_bar < tau, selain itu lam0."""
    s_bar = float(np.mean([_cosine(W[i], w_ref) for i in range(W.shape[0])]))
    lam = lam0 * (s_bar / tau) if s_bar < tau else lam0
    return lam, s_bar


def _client_weights(
    W: np.ndarray, w_prev: np.ndarray, S: np.ndarray, apply_softmax: bool
) -> Tuple[np.ndarray, np.ndarray]:
    """Eq.(11)-(14). Return (alpha, grad_norms).

    Eq.(12)+(13) dihitung di log-space: alpha / sum(alpha) == softmax(log alpha).
    exp(-g) bisa underflow jadi 0 untuk model besar; hasilnya identik secara matematis.
    """
    m = W.shape[0]
    g = np.linalg.norm(W - w_prev[None, :], axis=1)  # Eq.(11)
    avg_sim = (S.sum(axis=1) - np.diag(S)) / max(m - 1, 1)

    log_alpha = -g + np.log1p(avg_sim)  # log Eq.(12)
    log_alpha -= log_alpha.max()
    alpha = np.exp(log_alpha)
    alpha /= alpha.sum()  # Eq.(13)

    if apply_softmax:  # Eq.(14), sesuai paper
        e = np.exp(alpha - alpha.max())
        alpha = e / e.sum()
    return alpha, g


def _weighted_average(
    models: List[List[np.ndarray]], weights: np.ndarray
) -> List[np.ndarray]:
    """Weighted average per layer. weights harus sudah sum = 1.
    Layer non-float (num_batches_tracked) disalin dari client pertama."""
    out = []
    for layer_idx in range(len(models[0])):
        ref = models[0][layer_idx]
        if not np.issubdtype(ref.dtype, np.floating):
            out.append(ref.copy())
            continue
        stack = np.stack([m[layer_idx] for m in models], axis=0).astype(np.float64)
        w = weights.reshape([-1] + [1] * (stack.ndim - 1))
        out.append(np.sum(stack * w, axis=0).astype(ref.dtype))
    return out


# ============================================================
# Builder (signature sama dengan build_fedsim_strategy)
# ============================================================
def build_simprox_strategy(
    num_clients: int,
    init_params: Parameters,
    evaluate_fn,
    fit_metrics_agg,
    lam: float = 0.7,
    tau: float = 0.95,
    dynamic_lambda: bool = True,
    apply_softmax: bool = True,
) -> "SimProx":
    return SimProx(
        lam=lam,
        tau=tau,
        dynamic_lambda=dynamic_lambda,
        apply_softmax=apply_softmax,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=num_clients,
        min_available_clients=num_clients,
        initial_parameters=init_params,
        evaluate_fn=evaluate_fn,
        fit_metrics_aggregation_fn=fit_metrics_agg,
    )


# ============================================================
# SimProx Strategy
# ============================================================
class SimProx(FedAvg):
    """
    SimProx (El-Niss et al., IEEE OJ-COMS 2024) di atas Flower.

    Alur aggregate_fit:
        1. Flatten model tiap client (layer float saja) -> W [m, d].
        2. (opsional) lambda dinamis dari cosine(client, global).
        3. Matriks similarity S = lam*cosine + (1-lam)*gaussian   (Eq. 7-10).
        4. g_i = ||w_i - w_global||, alpha_i = exp(-g_i) * (1 + mean_{j!=i} S_ij)
           lalu normalisasi dan softmax                              (Eq. 11-14).
        5. Model global baru = sum_i alpha_i * w_i.

    Catatan:
      - Paper tidak memakai num_examples; bobot murni dari similarity + gradient norm.
      - Eq.(14) (softmax setelah normalisasi sum=1) membuat bobot akhir sangat
        dekat seragam. Set apply_softmax=False untuk ablation.
      - tau tidak disebut di paper; perlu di-tune (cosine client vs global
        biasanya sangat dekat 1, jadi lambda dinamis jarang aktif jika tau rendah).
      - Jika model global belum diketahui (initial_parameters tidak diberikan),
        rata-rata model client dipakai sebagai referensi pada round pertama.
    """

    def __init__(
        self,
        *args,
        lam: float = 0.7,
        tau: float = 0.95,
        dynamic_lambda: bool = True,
        apply_softmax: bool = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        if not 0.0 <= lam <= 1.0:
            raise ValueError("lam harus di [0, 1]")
        if tau <= 0:
            raise ValueError("tau harus > 0")

        self.lam = lam
        self.tau = tau
        self.dynamic_lambda = dynamic_lambda
        self.apply_softmax = apply_softmax

        # Salinan model global (FedAvg menghapus initial_parameters setelah dipakai)
        init = kwargs.get("initial_parameters")
        self._global_ndarrays: Optional[List[np.ndarray]] = (
            parameters_to_ndarrays(init) if init is not None else None
        )

        # Untuk logging/analisis dari luar
        self.last_alpha: Optional[np.ndarray] = None
        self.last_lambda: Optional[float] = None
        self.last_similarity: Optional[np.ndarray] = None

    # --------------------------------------------------------
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures,
    ):
        if not results:
            return None, {}

        client_ndarrays = [parameters_to_ndarrays(r.parameters) for _, r in results]
        m = len(client_ndarrays)

        # ---- Flatten ----
        mask = _float_mask(client_ndarrays[0])
        W = np.stack([_flatten(c, mask) for c in client_ndarrays])  # [m, d]
        if self._global_ndarrays is not None:
            w_ref = _flatten(self._global_ndarrays, mask)
        else:
            w_ref = W.mean(axis=0)

        # ---- Bobot SimProx ----
        if m == 1:
            alpha = np.ones(1)
            grad_norms = np.linalg.norm(W - w_ref[None, :], axis=1)
            lam, s_bar, sigma = self.lam, float("nan"), 0.0
            S = np.ones((1, 1))
        else:
            if self.dynamic_lambda:
                lam, s_bar = _dynamic_lambda(W, w_ref, self.lam, self.tau)
            else:
                lam, s_bar = self.lam, float("nan")
            S, sigma = _similarity_matrix(W, lam)
            alpha, grad_norms = _client_weights(W, w_ref, S, self.apply_softmax)

        self.last_alpha, self.last_lambda, self.last_similarity = alpha, lam, S

        # ---- Aggregasi ----
        aggregated = _weighted_average(client_ndarrays, alpha)
        self._global_ndarrays = aggregated
        aggregated_parameters = ndarrays_to_parameters(aggregated)

        # ---- Metrics ----
        aggregated_metrics: Dict[str, Scalar] = {}
        if self.fit_metrics_aggregation_fn is not None:
            aggregated_metrics = self.fit_metrics_aggregation_fn(
                [(r.num_examples, r.metrics) for _, r in results]
            )

        aggregated_metrics["simprox_lambda"] = float(lam)
        aggregated_metrics["simprox_sigma"] = float(sigma)
        if self.dynamic_lambda and m > 1:
            aggregated_metrics["simprox_s_bar"] = float(s_bar)
        for idx, (_, r) in enumerate(results):
            name = r.metrics.get("client_name", f"client_{idx}")
            aggregated_metrics[f"weight_{name}"] = float(alpha[idx])
            aggregated_metrics[f"gradnorm_{name}"] = float(grad_norms[idx])

        return aggregated_parameters, aggregated_metrics