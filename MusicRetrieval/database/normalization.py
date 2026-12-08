# -*- coding: utf-8 -*-
import numpy as np
from core.config import VECTOR_DIM, VECTOR_DTYPE
from core.vector_utils import blob_to_vector, vector_to_blob


def normalize_features(conn, config_id):
    """
    Tinh Mean/Std tren toan bo tap tham chieu.

    Z = (X - Mean) / Std

    Luu lai tham so de su dung cho file truy van moi.
    """

    rows = conn.execute("""
        SELECT track_id, raw_vector
        FROM audio_features
        WHERE config_id = ?
        ORDER BY track_id
    """, (config_id,)).fetchall()

    if not rows:
        raise ValueError(
            "Khong co vector hop le de chuan hoa"
        )

    track_ids = [row[0] for row in rows]

    matrix = np.stack([
        blob_to_vector(row[1])
        for row in rows
    ]).astype(np.float64)

    if matrix.shape[1] != VECTOR_DIM:
        raise ValueError(
            "Ma tran dac trung sai kich thuoc"
        )

    print("\nDang chuan hoa Z-score...")

    # Tinh voi float64, sau do luu float32.
    mean_vector = np.mean(
        matrix,
        axis=0
    ).astype(VECTOR_DTYPE)

    std_vector = np.std(
        matrix,
        axis=0,
        ddof=0
    ).astype(VECTOR_DTYPE)

    # Neu Std = 0, su dung he so chia bang 1.
    # Van luu Std goc de giai thich trong bao cao.
    safe_std = np.where(
        std_vector == 0,
        1.0,
        std_vector
    ).astype(np.float64)

    normalized_matrix = (
        matrix - mean_vector.astype(np.float64)
    ) / safe_std

    normalized_matrix = normalized_matrix.astype(
        VECTOR_DTYPE
    )

    if not np.all(np.isfinite(normalized_matrix)):
        raise ValueError(
            "Vector Z-score chua NaN hoac Inf"
        )

    cursor = conn.execute("""
        INSERT INTO normalization_params (
            config_id,
            mean_vector,
            std_vector,
            sample_count,
            feature_dimension,
            is_active
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        config_id,
        vector_to_blob(mean_vector),
        vector_to_blob(std_vector),
        len(track_ids),
        VECTOR_DIM,
        1
    ))

    normalization_id = cursor.lastrowid

    update_rows = [
        (
            vector_to_blob(vector),
            normalization_id,
            track_id
        )
        for track_id, vector in zip(
            track_ids,
            normalized_matrix
        )
    ]

    conn.executemany("""
        UPDATE audio_features
        SET normalized_vector = ?,
            normalization_id = ?
        WHERE track_id = ?
    """, update_rows)

    print(
        f"Ma tran dac trung goc     : {matrix.shape}"
    )

    print(
        f"Ma tran sau chuan hoa    : "
        f"{normalized_matrix.shape}"
    )

    print(
        f"So chieu co Std = 0     : "
        f"{np.count_nonzero(std_vector == 0)}"
    )

    return matrix.shape
