# -*- coding: utf-8 -*-
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from retrieval.config import DIM, TOP_K


class SimilarityMixin:
    def score(self, raw_vector):
        raw = np.asarray(raw_vector, dtype=np.float64)
        if raw.shape != (DIM,) or not np.isfinite(raw).all():
            raise ValueError('Vector truy van khong dung 75 chieu hoac chua NaN/Inf.')
        z = self.scaler.transform(raw.reshape(1, -1))[0]
        if not np.isfinite(z).all():
            raise ValueError('Vector Z-score truy van khong huu han.')
        if np.linalg.norm(z) == 0:
            raise ValueError('Vector Z-score truy van bang 0; cosine khong xac dinh.')
        scores = cosine_similarity(z.reshape(1,-1), self.z)[0]
        scores = np.clip(scores, -1.0, 1.0)
        # Neu co vector tham chieu bang 0, cosine khong xac dinh; loai.
        scores[np.linalg.norm(self.z, axis=1) == 0] = -np.inf
        if np.count_nonzero(np.isfinite(scores)) < TOP_K:
            raise ValueError('Khong du 5 vector tham chieu co cosine xac dinh.')
        order = np.argsort(-scores, kind='stable')
        order = order[np.isfinite(scores[order])]
        return z, scores, order
