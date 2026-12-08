# -*- coding: utf-8 -*-
from core.config import VECTOR_DIM


def validate_database(conn):

    integrity = conn.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    if integrity != "ok":
        raise RuntimeError(
            f"CSDL khong toan ven: {integrity}"
        )

    foreign_key_errors = conn.execute(
        "PRAGMA foreign_key_check"
    ).fetchall()

    if foreign_key_errors:
        raise RuntimeError(
            "Phat hien loi khoa ngoai"
        )

    total_tracks = conn.execute("""
        SELECT COUNT(*) FROM tracks
    """).fetchone()[0]

    total_features = conn.execute("""
        SELECT COUNT(*) FROM audio_features
    """).fetchone()[0]

    invalid_vectors = conn.execute("""
        SELECT COUNT(*)
        FROM audio_features
        WHERE length(raw_vector) != ?
           OR normalized_vector IS NULL
           OR length(normalized_vector) != ?
           OR normalization_id IS NULL
    """, (
        VECTOR_DIM * 4,
        VECTOR_DIM * 4
    )).fetchone()[0]

    if total_tracks != total_features:
        raise RuntimeError(
            "So luong track va vector khong khop"
        )

    if invalid_vectors > 0:
        raise RuntimeError(
            f"Co {invalid_vectors} vector khong hop le"
        )

    return total_tracks
