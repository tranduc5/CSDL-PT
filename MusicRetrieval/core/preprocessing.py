# -*- coding: utf-8 -*-
import librosa
import numpy as np
import soundfile as sf

from core.config import (
    SR, MIN_DURATION, TARGET_DURATION, EPSILON
)


def load_and_preprocess(file_path):
    """
    Doc va chuan hoa am thanh.

    - Chuyen Mono.
    - Resample ve 22050 Hz.
    - Su dung toi da 30 giay dau.
    - Chap nhan doan nhac tu 15 giay.
    - Peak Normalization.
    """

    # Doc metadata cua file goc
    info = sf.info(str(file_path))

    if info.duration < MIN_DURATION:
        raise ValueError(
            f"File ngan hon {MIN_DURATION}s: "
            f"{info.duration:.2f}s"
        )

    # Doc am thanh va chuan hoa tan so lay mau
    y, sample_rate = librosa.load(
        str(file_path),
        sr=SR,
        mono=True,
        duration=TARGET_DURATION,
        dtype=np.float32
    )

    if y.size == 0:
        raise ValueError("File am thanh rong")

    if not np.all(np.isfinite(y)):
        raise ValueError(
            "Tin hieu chua gia tri NaN hoac Inf"
        )

    if sample_rate != SR:
        raise ValueError(
            "Tan so lay mau khong dung cau hinh"
        )

    duration = len(y) / sample_rate

    if duration < MIN_DURATION - (1 / SR):
        raise ValueError(
            f"Tin hieu sau khi doc qua ngan: {duration:.2f}s"
        )

    # Peak Normalization
    peak = float(np.max(np.abs(y)))

    if peak <= EPSILON:
        raise ValueError(
            "File im lang hoac bien do qua nho"
        )

    y = (y / peak).astype(np.float32)

    # Metadata ky thuat phu tro.
    # Khong tham gia vector 75 chieu.
    metadata = {
        "original_duration": float(info.duration),
        "original_sample_rate": int(info.samplerate),
        "original_channels": int(info.channels),
        "original_format": info.format,
        "original_subtype": info.subtype,
        "processed_duration": float(duration),
        "processed_sample_rate": int(sample_rate),
        "processed_channels": 1,
        "amplitude_normalization": "peak"
    }

    return y, sample_rate, metadata
