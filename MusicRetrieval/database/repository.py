# -*- coding: utf-8 -*-
import json
import librosa

from core.config import (
    SR, N_FFT, HOP_LENGTH, FRAME_LENGTH,
    N_MFCC, N_CHROMA, N_MELS,
    MIN_DURATION, TARGET_DURATION,
    ROLL_PERCENT, VECTOR_DIM,
    TEMPO_CONFIDENCE_THRESHOLD
)

from core.file_utils import get_category
from core.vector_utils import array_to_json, vector_to_blob


def insert_feature_config(conn, dataset_dir):

    parameters = {
        "dataset_root": str(dataset_dir),
        "min_duration": MIN_DURATION,
        "duration_policy": "first_30_seconds",
        "n_mels": N_MELS,
        "spectral_input": "power_spectrogram",
        "chroma_input": "power_spectrogram",
        "bandwidth_p": 2,
        "pad_mode": "constant",
        "std_ddof": 0,
        "mfcc_dct_type": 2,
        "mfcc_norm": "ortho",
        "mel_db_reference": 1.0,
        "mel_top_db": 80.0,
        "tempo_max_bpm": 300.0,
        "tempo_confidence_threshold": (
            TEMPO_CONFIDENCE_THRESHOLD
        ),
        "vector_dtype": "<f4",
        "vector_dimension": VECTOR_DIM,
        "vector_order": [
            "mfcc_mean",
            "mfcc_std",
            "chroma_mean",
            "chroma_std",
            "centroid_mean",
            "centroid_std",
            "bandwidth_mean",
            "bandwidth_std",
            "rolloff_mean",
            "rolloff_std",
            "rms_mean",
            "rms_std",
            "tempo",
            "onset_mean",
            "onset_std"
        ]
    }

    cursor = conn.execute("""
        INSERT INTO feature_config (
            sample_rate,
            n_fft,
            hop_length,
            frame_length,
            n_mfcc,
            n_chroma,
            roll_percent,
            target_duration,
            window_type,
            center_frames,
            amplitude_normalization,
            feature_dimension,
            library_version,
            parameters_json
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        SR,
        N_FFT,
        HOP_LENGTH,
        FRAME_LENGTH,
        N_MFCC,
        N_CHROMA,
        ROLL_PERCENT,
        TARGET_DURATION,
        "hann",
        1,
        "peak",
        VECTOR_DIM,
        librosa.__version__,
        json.dumps(
            parameters,
            ensure_ascii=False
        )
    ))

    return cursor.lastrowid


def insert_track(
    conn,
    track_id,
    file_path,
    dataset_dir,
    file_hash,
    metadata
):

    category, instrument, genre = get_category(
        file_path,
        dataset_dir
    )

    relative_path = file_path.relative_to(
        dataset_dir
    ).as_posix()

    conn.execute("""
        INSERT INTO tracks (
            track_id,
            file_name,
            file_path,
            source_url,
            license_type,
            duration,
            sample_rate,
            channels,
            primary_instrument,
            genre,
            category,
            file_hash,
            quality_metadata,
            status
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        track_id,
        file_path.name,
        relative_path,
        None,
        None,
        metadata["processed_duration"],
        SR,
        1,
        instrument,
        genre,
        category,
        file_hash,
        json.dumps(
            metadata,
            ensure_ascii=False
        ),
        "success"
    ))


def insert_features(
    conn,
    track_id,
    config_id,
    vector
):

    conn.execute("""
        INSERT INTO audio_features (
            track_id,
            config_id,
            mfcc_mean,
            mfcc_std,
            chroma_mean,
            chroma_std,
            centroid_mean,
            centroid_std,
            bandwidth_mean,
            bandwidth_std,
            rolloff_mean,
            rolloff_std,
            rms_mean,
            rms_std,
            tempo,
            onset_mean,
            onset_std,
            raw_vector
        )
        VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?, ?, ?
        )
    """, (
        track_id,
        config_id,

        array_to_json(vector[0:20]),
        array_to_json(vector[20:40]),

        array_to_json(vector[40:52]),
        array_to_json(vector[52:64]),

        float(vector[64]),
        float(vector[65]),

        float(vector[66]),
        float(vector[67]),

        float(vector[68]),
        float(vector[69]),

        float(vector[70]),
        float(vector[71]),

        float(vector[72]),
        float(vector[73]),
        float(vector[74]),

        vector_to_blob(vector)
    ))
