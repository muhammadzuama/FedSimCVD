"""
aggregation.py
================
Custom Flower (flwr) aggregation strategy: FedCosinePairwise.

Strategi FedAvg custom yang membobotkan kontribusi tiap client
berdasarkan PAIRWISE cosine similarity antar parameter model
seluruh client pada ronde tersebut (dihitung sebelum agregasi).

Cara pakai singkat:
    strategy = build_fedcosine_pairwise_strategy(
        num_clients=10,
        init_params=initial_parameters,
        evaluate_fn=my_evaluate_fn,
        fit_metrics_agg=my_fit_metrics_agg,
        temperature=0.1,
        min_weight=0.0,
        similarity_agg="mean",  # atau "median"
        data_influence=0.2,
    )
"""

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


# ============================================================
# Helper functions
# ============================================================

def _flatten(ndarrays: List[np.ndarray]) -> np.ndarray:
    """Ratakan (flatten) seluruh layer parameter model menjadi 1 vector."""
    return np.concatenate([arr.ravel() for arr in ndarrays])


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Hitung cosine similarity antara dua vector 1D."""
    norm_a = np.linalg.norm(vec_a)
    norm_b = np.linalg.norm(vec_b)

    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))


# ============================================================
# Builder function
# ============================================================

def build_fedcosine_pairwise_strategy(
    num_clients: int,
    init_params: Parameters,
    evaluate_fn,
    fit_metrics_agg,
    temperature: float = 0.1,
    min_weight: float = 0.0,
    similarity_agg: str = "mean",
    data_influence: float = 0.0,
) -> "FedCosinePairwise":
    """
    Args:
        similarity_agg:
            "mean"   -> skor client = rata-rata similarity ke semua
                        client lain (default).
            "median" -> skor client = median similarity ke semua
                        client lain. Lebih tahan terhadap client
                        outlier karena tidak mudah tertarik nilai ekstrem.
        data_influence:
            Seberapa besar jumlah data (num_examples) tiap client
            ikut mempengaruhi bobot akhir.

            0.0  -> murni pairwise similarity (default).
            1.0  -> murni proporsional ke jumlah data (seperti FedAvg).
            0 < data_influence < 1 -> kombinasi lewat weighted harmonic
                    mean. Nilai kecil (mis. 0.1-0.3) disarankan kalau
                    similarity ingin tetap jadi prioritas.
    """
    if not 0.0 <= data_influence <= 1.0:
        raise ValueError("data_influence harus di antara 0.0 dan 1.0")

    return FedCosinePairwise(
        temperature=temperature,
        min_weight=min_weight,
        similarity_agg=similarity_agg,
        data_influence=data_influence,
        fraction_fit=1.0,
        fraction_evaluate=0.0,
        min_fit_clients=num_clients,
        min_available_clients=num_clients,
        initial_parameters=init_params,
        evaluate_fn=evaluate_fn,
        fit_metrics_aggregation_fn=fit_metrics_agg,
    )


# ============================================================
# FedCosine Pairwise Strategy
# ============================================================
class FedCosinePairwise(FedAvg):
    """
    Custom FedAvg dengan pembobotan berdasarkan PAIRWISE cosine
    similarity antar client (dihitung sebelum agregasi apapun).

    Mekanisme:

        1. Ambil parameter tiap client.
        2. Hitung cosine similarity antar semua pasangan client
           -> matriks similarity N x N.
        3. Skor tiap client = mean/median similarity-nya terhadap
           semua client lain.
        4. Ubah skor jadi bobot pakai softmax.
        5. Terapkan batas minimum bobot + normalisasi ulang.
        6. (Opsional) Gabungkan dengan proporsi jumlah data lewat
           weighted harmonic mean, lalu normalisasi ulang.
        7. Lakukan weighted average per layer.
    """

    def __init__(
        self,
        *args,
        temperature: float = 0.1,
        min_weight: float = 0.0,
        similarity_agg: str = "mean",
        data_influence: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.temperature = temperature
        self.min_weight = min_weight

        if similarity_agg not in ("mean", "median"):
            raise ValueError("similarity_agg harus 'mean' atau 'median'")
        self.similarity_agg = similarity_agg

        if not 0.0 <= data_influence <= 1.0:
            raise ValueError("data_influence harus di antara 0.0 dan 1.0")
        self.data_influence = data_influence

        # Disimpan untuk keperluan logging/analisis dari luar kelas
        self.last_data_shares: Optional[np.ndarray] = None
        self.last_similarity_matrix: Optional[np.ndarray] = None
        self.last_sim_weights: Optional[np.ndarray] = None

    # --------------------------------------------------------
    # Helper: matriks pairwise similarity (vectorized)
    # --------------------------------------------------------

    def _pairwise_similarity_matrix(
        self, thetas: List[np.ndarray]
    ) -> np.ndarray:
        """
        Hitung matriks cosine similarity N x N antar semua client.

        Versi vectorized: tiap vector dinormalisasi, lalu cukup satu
        perkalian matriks. Vector bernorma nol diberi similarity 0
        terhadap client lain (sama seperti fungsi cosine_similarity).
        """
        mat = np.stack(thetas, axis=0).astype(np.float64)

        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        safe_norms = np.where(norms == 0.0, 1.0, norms)
        unit = mat / safe_norms  # baris nol tetap nol

        sim_matrix = unit @ unit.T
        sim_matrix = np.clip(sim_matrix, -1.0, 1.0)
        np.fill_diagonal(sim_matrix, 1.0)

        return sim_matrix

    # --------------------------------------------------------
    # Helper: skor representativitas tiap client
    # --------------------------------------------------------

    def _representativeness_scores(
        self, sim_matrix: np.ndarray
    ) -> np.ndarray:
        """
        Skor tiap client = agregasi (mean/median) similarity-nya
        terhadap SEMUA client lain (similarity ke diri sendiri dibuang).
        """
        n = sim_matrix.shape[0]

        # Hanya 1 client: tidak ada pembanding, semua skor sama.
        if n == 1:
            return np.ones(1, dtype=np.float64)

        scores = np.zeros(n, dtype=np.float64)

        for i in range(n):
            others = np.delete(sim_matrix[i], i)

            if self.similarity_agg == "mean":
                scores[i] = others.mean()
            else:
                scores[i] = np.median(others)

        return scores

    # --------------------------------------------------------
    # Helper: softmax skor -> bobot
    # --------------------------------------------------------

    def _softmax_weights(self, scores: np.ndarray) -> np.ndarray:
        temperature = max(self.temperature, 1e-6)

        scaled = scores / temperature
        scaled = scaled - scaled.max()  # stabilitas numerik

        weights = np.exp(scaled)
        weights /= weights.sum()

        return weights

    # --------------------------------------------------------
    # Helper: batas minimum bobot + normalisasi ulang
    # --------------------------------------------------------

    def _apply_min_weight(self, weights: np.ndarray) -> np.ndarray:
        if self.min_weight <= 0.0:
            return weights

        weights = np.maximum(weights, self.min_weight)
        weights /= weights.sum()

        return weights

    # --------------------------------------------------------
    # Helper: gabungkan bobot similarity dengan proporsi data
    # --------------------------------------------------------

    def _blend_with_data_size(
        self,
        sim_weights: np.ndarray,
        num_examples: List[int],
    ) -> np.ndarray:
        """
        Gabungkan bobot berbasis similarity (sim_weights, sum = 1)
        dengan proporsi jumlah data tiap client (d_i), lewat
        weighted harmonic mean:

            final_i = 1 / ( (1 - a) / sim_weights_i + a / d_i )

        dengan a = self.data_influence. Hasil dinormalisasi ulang
        agar sum = 1. (Versi weighted geometric mean tersedia sebagai
        komentar di dalam fungsi ini.)

        Kalau data_influence == 0.0, sim_weights dikembalikan apa adanya.
        """
        if self.data_influence <= 0.0:
            self.last_data_shares = None
            return sim_weights

        num_examples_arr = np.asarray(num_examples, dtype=np.float64)
        data_share = num_examples_arr / num_examples_arr.sum()
        self.last_data_shares = data_share

        eps = 1e-12  # hindari pembagian nol / log(0)
        a = self.data_influence

        # --- AKTIF: weighted harmonic mean ---
        # Catatan: client dengan salah satu komponen sangat kecil
        # akan ditekan jauh lebih keras daripada geometric mean.
        inv_blended = (
            (1.0 - a) / (sim_weights + eps)
            + a / (data_share + eps)
        )
        blended = 1.0 / inv_blended
        blended /= blended.sum()

        # --- NONAKTIF: weighted geometric mean ---
        # Untuk memakai geometric mean, hapus blok harmonic di atas
        # lalu buka komentar blok ini.
        #
        #   log_blended = (
        #       (1.0 - a) * np.log(sim_weights + eps)
        #       + a * np.log(data_share + eps)
        #   )
        #   blended = np.exp(log_blended - log_blended.max())  # stabil
        #   blended /= blended.sum()

        return blended

    # --------------------------------------------------------
    # Aggregate Fit
    # --------------------------------------------------------

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures,
    ):
        """
        Mengagregasi hasil training dari client menggunakan
        pairwise cosine similarity sebagai dasar bobot.
        """

        # 1. Validasi hasil client
        if not results:
            return None, {}

        # Perilaku sama seperti FedAvg bawaan
        if not self.accept_failures and failures:
            return None, {}

        # 2. Ambil parameter dari setiap client
        #    (untuk embedding/feature extraction, ganti di sini)
        client_thetas: List[np.ndarray] = []
        client_ndarrays: List[List[np.ndarray]] = []

        for _, fit_res in results:
            ndarrays = parameters_to_ndarrays(fit_res.parameters)

            client_ndarrays.append(ndarrays)
            client_thetas.append(_flatten(ndarrays))

        # 3. Pairwise similarity SEBELUM agregasi apapun
        sim_matrix = self._pairwise_similarity_matrix(client_thetas)
        self.last_similarity_matrix = sim_matrix

        # 4. Skor representativitas
        scores = self._representativeness_scores(sim_matrix)

        # 5. Softmax -> bobot similarity
        weights = self._softmax_weights(scores)

        # 6. Batas minimum + normalisasi ulang
        weights = self._apply_min_weight(weights)
        self.last_sim_weights = weights.copy()

        # 6b. Gabungkan dengan proporsi jumlah data (opsional)
        num_examples = [fit_res.num_examples for _, fit_res in results]
        weights = self._blend_with_data_size(weights, num_examples)

        # 7. Weighted aggregation setiap layer
        num_layers = len(client_ndarrays[0])
        aggregated_ndarrays: List[np.ndarray] = []

        for layer_idx in range(num_layers):
            layer_stack = np.stack(
                [nd[layer_idx] for nd in client_ndarrays],
                axis=0,
            )

            weight_shape = [-1] + [1] * (layer_stack.ndim - 1)
            reshaped_weights = weights.reshape(weight_shape)

            aggregated_layer = np.sum(layer_stack * reshaped_weights, axis=0)
            aggregated_layer = aggregated_layer.astype(
                client_ndarrays[0][layer_idx].dtype
            )

            aggregated_ndarrays.append(aggregated_layer)

        aggregated_parameters = ndarrays_to_parameters(aggregated_ndarrays)

        # 8. Aggregate metrics dari client
        aggregated_metrics: Dict[str, Scalar] = {}
        if self.fit_metrics_aggregation_fn is not None:
            fit_metrics = [
                (fit_res.num_examples, fit_res.metrics)
                for _, fit_res in results
            ]
            aggregated_metrics = self.fit_metrics_aggregation_fn(fit_metrics)

        # 9. Catat skor & bobot tiap client untuk monitoring
        for idx, (_, fit_res) in enumerate(results):
            client_name = fit_res.metrics.get("client_name", f"client_{idx}")

            aggregated_metrics[f"pairwise_sim_score_{client_name}"] = float(
                scores[idx]
            )
            aggregated_metrics[f"sim_weight_{client_name}"] = float(
                self.last_sim_weights[idx]
            )
            aggregated_metrics[f"agg_weight_{client_name}"] = float(
                weights[idx]
            )

            if self.last_data_shares is not None:
                aggregated_metrics[f"data_share_{client_name}"] = float(
                    self.last_data_shares[idx]
                )

        # 10. Return hasil agregasi
        return aggregated_parameters, aggregated_metrics