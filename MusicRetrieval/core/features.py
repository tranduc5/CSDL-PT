# -*- coding: utf-8 -*-
import librosa
import numpy as np

from core.config import (
    SR, N_FFT, HOP_LENGTH, FRAME_LENGTH,
    N_MFCC, N_CHROMA, N_MELS,
    ROLL_PERCENT, VECTOR_DIM, VECTOR_DTYPE
)
from core.tempo import estimate_tempo


def mean_std(feature):
    """
    Tong hop dac trung theo truc thoi gian.

    Input:  (n_features, T)
    Output: Mean va Std, moi mang n_features.
    """

    feature = np.asarray(
        feature,
        dtype=np.float64
    )

    if feature.size == 0:
        raise ValueError("Ma tran dac trung rong")

    if not np.all(np.isfinite(feature)):
        raise ValueError("Dac trung chua NaN hoac Inf")

    mean = np.mean(
        feature,
        axis=-1
    ).reshape(-1)

    std = np.std(
        feature,
        axis=-1,
        ddof=0
    ).reshape(-1)

    return mean, std


def extract_features(y, sr=SR):
    """
    Trich xuat dung 8 dac trung trong bao cao.

    Bo A: MFCC                    40 chieu
    Bo B: Chroma                  24 chieu
    Bo C: Centroid/Bandwidth/
          Rolloff                  6 chieu
    Bo D: RMS Energy               2 chieu
    Bo E: Tempo/Onset Strength     3 chieu

    Tong cong: 75 chieu.
    """

    if sr != SR:
        raise ValueError(
            f"Yeu cau tan so lay mau {SR} Hz"
        )

    if y.ndim != 1:
        raise ValueError("Tin hieu phai la Mono")

    # --------------------------------------------------------
    # Tinh STFT dung chung cho cac dac trung pho.
    # Day la buoc trung gian, khong phai dac trung bo sung.
    # --------------------------------------------------------

    stft_matrix = librosa.stft(
        y=y,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=N_FFT,
        window="hann",
        center=True,
        pad_mode="constant"
    )

    magnitude = np.abs(stft_matrix)

    # Pho nang luong |X|^2 theo cong thuc trong bao cao.
    power_spectrum = magnitude ** 2

    # Mel Spectrogram dung chung cho MFCC va Onset.
    mel_spectrum = librosa.feature.melspectrogram(
        S=power_spectrum,
        sr=sr,
        n_fft=N_FFT,
        n_mels=N_MELS
    )

    log_mel = librosa.power_to_db(
        mel_spectrum,
        ref=1.0,
        top_db=80.0
    )

    # --------------------------------------------------------
    # BO A - MFCC (40 CHIEU)
    # --------------------------------------------------------

    mfcc = librosa.feature.mfcc(
        S=log_mel,
        n_mfcc=N_MFCC,
        dct_type=2,
        norm="ortho"
    )

    mfcc_mean, mfcc_std = mean_std(mfcc)

    # --------------------------------------------------------
    # BO B - CHROMA (24 CHIEU)
    # --------------------------------------------------------

    chroma = librosa.feature.chroma_stft(
        S=power_spectrum,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_chroma=N_CHROMA
    )

    chroma_mean, chroma_std = mean_std(chroma)

    # --------------------------------------------------------
    # BO C.1 - SPECTRAL CENTROID (2 CHIEU)
    # --------------------------------------------------------

    centroid = librosa.feature.spectral_centroid(
        S=power_spectrum,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH
    )

    centroid_mean, centroid_std = mean_std(
        centroid
    )

    # --------------------------------------------------------
    # BO C.2 - SPECTRAL BANDWIDTH (2 CHIEU)
    # --------------------------------------------------------

    bandwidth = librosa.feature.spectral_bandwidth(
        S=power_spectrum,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        centroid=centroid,
        p=2,
        norm=True
    )

    bandwidth_mean, bandwidth_std = mean_std(
        bandwidth
    )

    # --------------------------------------------------------
    # BO C.3 - SPECTRAL ROLLOFF (2 CHIEU)
    # --------------------------------------------------------

    rolloff = librosa.feature.spectral_rolloff(
        S=power_spectrum,
        sr=sr,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        roll_percent=ROLL_PERCENT
    )

    rolloff_mean, rolloff_std = mean_std(
        rolloff
    )

    # --------------------------------------------------------
    # BO D - RMS ENERGY (2 CHIEU)
    # --------------------------------------------------------

    rms = librosa.feature.rms(
        y=y,
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
        center=True,
        pad_mode="constant"
    )

    rms_mean, rms_std = mean_std(rms)

    # --------------------------------------------------------
    # BO E.1 - ONSET STRENGTH
    # --------------------------------------------------------

    onset = librosa.onset.onset_strength(
        S=log_mel,
        sr=sr,
        hop_length=HOP_LENGTH,
        n_fft=N_FFT,
        lag=1,
        max_size=1,
        center=True
    )

    onset_mean, onset_std = mean_std(onset)

    # --------------------------------------------------------
    # BO E.2 - TEMPO
    # --------------------------------------------------------

    tempo = estimate_tempo(onset, sr)

    # --------------------------------------------------------
    # GHEP VECTOR 75 CHIEU
    # Thu tu bat buoc phai duoc giu nguyen khi truy van.
    # --------------------------------------------------------

    vector = np.concatenate([
        mfcc_mean,          #  0 - 19
        mfcc_std,           # 20 - 39

        chroma_mean,        # 40 - 51
        chroma_std,         # 52 - 63

        centroid_mean,      # 64
        centroid_std,       # 65

        bandwidth_mean,     # 66
        bandwidth_std,      # 67

        rolloff_mean,       # 68
        rolloff_std,        # 69

        rms_mean,           # 70
        rms_std,            # 71

        [tempo],            # 72
        onset_mean,         # 73
        onset_std           # 74

    ]).astype(VECTOR_DTYPE)

    if vector.shape != (VECTOR_DIM,):
        raise ValueError(
            f"Sai kich thuoc vector: {vector.shape}"
        )

    if not np.all(np.isfinite(vector)):
        raise ValueError(
            "Vector dac trung chua NaN hoac Inf"
        )

    return vector
