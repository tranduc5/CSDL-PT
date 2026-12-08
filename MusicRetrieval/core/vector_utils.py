# -*- coding: utf-8 -*-
import json
import numpy as np
from core.config import VECTOR_DTYPE


def vector_to_blob(vector):
    """Chuyen vector NumPy thanh BLOB SQLite."""

    vector = np.asarray(vector, dtype=VECTOR_DTYPE)

    return vector.tobytes()


def blob_to_vector(blob):
    """Doc vector NumPy tu BLOB SQLite."""

    return np.frombuffer(
        blob,
        dtype=VECTOR_DTYPE
    ).copy()


def array_to_json(array):
    """Chuyen mang NumPy thanh JSON."""

    return json.dumps(
        np.asarray(array).tolist(),
        ensure_ascii=False,
        allow_nan=False
    )
