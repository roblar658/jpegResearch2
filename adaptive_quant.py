import numpy as np

AQ_OFF = "off"
AQ_VARIANCE = "variance"

AQ_MODE_LABELS = {
    AQ_OFF: "Av (Fast kvantisering)",
    AQ_VARIANCE: "Perseptuell (Blokkvarians)",
}

# Diskrete kvantiseringsnivåer: delta i [-3, +3] => skala = 2^(delta / 4)
MAX_AQ_DELTA = 3
AQ_DELTAS = np.arange(-MAX_AQ_DELTA, MAX_AQ_DELTA + 1, dtype=np.int8)
AQ_SCALES = np.power(2.0, AQ_DELTAS.astype(np.float64) / 4.0)


def delta_to_scale(delta: int) -> float:
    """Konverter diskret QP-delta [-3..+3] til kvantiseringsfaktor."""
    idx = int(np.clip(delta, -MAX_AQ_DELTA, MAX_AQ_DELTA)) + MAX_AQ_DELTA
    return float(AQ_SCALES[idx])


def build_scaled_qtable_bank(base_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forhåndsberegner kvantiseringstabeller og inverse tabeller for alle 7 AQ-nivåer."""
    n = base_q.shape[0]
    num_levels = len(AQ_DELTAS)
    q_bank = np.empty((num_levels, n, n), dtype=np.float64)
    q_inv_bank = np.empty((num_levels, n, n), dtype=np.float64)

    for i, s in enumerate(AQ_SCALES):
        qb = np.clip(np.rint(base_q * s), 1.0, 255.0)
        q_bank[i] = qb
        q_inv_bank[i] = 1.0 / qb

    return q_bank, q_inv_bank


def compute_channel_reference_activity(channel: np.ndarray, ref_size: int = 8) -> float:
    """Beregner gjennomsnittlig log-varians over hele kanalen for sentrert AQ."""
    h, w = channel.shape
    bh, bw = max(1, h // ref_size), max(1, w // ref_size)
    crop = channel[: bh * ref_size, : bw * ref_size]
    blocks = crop.reshape(bh, ref_size, bw, ref_size).swapaxes(1, 2)
    variances = np.var(blocks, axis=(2, 3))
    return float(np.mean(np.log2(variances + 1.0)))


def compute_block_qp_delta(block: np.ndarray, ref_log_var: float, aq_strength: float) -> int:
    """
    Perseptuell adaptiv kvantisering for én blokk av vilkårlig størrelse N x N:
    - Glatte blokker (lav varians) får finere kvantisering (delta < 0).
    - Teksturerte blokker (høy varians) får grovere kvantisering (delta > 0).
    """
    if aq_strength <= 0.0:
        return 0
    var = float(np.var(block))
    log_act = float(np.log2(var + 1.0))
    raw_delta = aq_strength * (log_act - ref_log_var) * 0.55
    return int(np.clip(np.rint(raw_delta), -MAX_AQ_DELTA, MAX_AQ_DELTA))
