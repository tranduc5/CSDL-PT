# -*- coding: utf-8 -*-
import librosa
import numpy as np

from core.config import (
    HOP_LENGTH, EPSILON,
    TEMPO_CONFIDENCE_THRESHOLD
)


def estimate_tempo(onset_envelope, sr):
    """
    Uoc luong Tempo tu Onset Strength.

    Neu khong co nhip dang tin cay thi tra ve 0 BPM.
    Nguong tuong quan 0.20 la quy tac ky thuat khoi tao.
    """

    onset = np.asarray(
        onset_envelope,
        dtype=np.float64
    ).reshape(-1)

    if not np.all(np.isfinite(onset)):
        raise ValueError("Onset Strength khong hop le")

    if onset.size < 2:
        return 0.0

    if np.max(np.abs(onset)) <= EPSILON:
        return 0.0

    tempo_result = librosa.feature.tempo(
        onset_envelope=onset,
        sr=sr,
        hop_length=HOP_LENGTH,
        aggregate=np.mean,
        max_tempo=300.0
    )

    # Tuong thich voi ket qua dang scalar hoac ndarray.
    tempo = float(
        np.asarray(tempo_result).reshape(-1)[0]
    )

    if not np.isfinite(tempo) or tempo <= 0:
        return 0.0

    # Kiem tra tinh chu ky cua onset.
    centered = onset - np.mean(onset)

    lag = int(round(
        60.0 * sr / (tempo * HOP_LENGTH)
    ))

    if lag < 1 or lag >= len(centered):
        return 0.0

    autocorr = librosa.autocorrelate(
        centered,
        max_size=lag + 2
    )

    if autocorr[0] <= EPSILON:
        return 0.0

    confidence = float(
        autocorr[lag] / autocorr[0]
    )

    if confidence < TEMPO_CONFIDENCE_THRESHOLD:
        return 0.0

    return tempo
