# -*- coding: utf-8 -*-
import librosa
import numpy as np
from pathlib import Path


class QueryMixin:
    def prepare(self, path, crop_seconds=None, rng=None):
        """Full query dung dung file 1. Che do doan ngan chi noi long min_duration.
        Crop danh gia lay tu 30 giay dau (phan du lieu ma CSDL da phan tich).
        """
        b = self.builder
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(str(path))
        offset = 0.0
        if crop_seconds is not None:
            y, sr, _ = b.load_and_preprocess(path)
            n = int(round(crop_seconds * sr))
            if n < 1 or len(y) < n:
                raise ValueError('File ngan hon doan cat danh gia.')
            start = int(rng.integers(0, len(y)-n+1)) if rng is not None else 0
            y = y[start:start+n].copy()
            offset = start/sr
            y = self.peak_normalize(y)
        else:
            # Thu dung chinh loader cua file 1 truoc.
            # Neu file ngan (<15 s), cho phep query ngan toi thieu 1 s.
            # Khong nuot cac loi khac cua file 1 (hong, im lang, ...).
            try:
                y, sr, _ = b.load_and_preprocess(path)
            except ValueError as exc:
                if not str(exc).startswith(('File ngan hon ', 'Tin hieu sau khi doc qua ngan:')):
                    raise
                y, sr = librosa.load(str(path), sr=b.SR, mono=True,
                                     duration=b.TARGET_DURATION, dtype=np.float32)
                if len(y) < sr:
                    raise ValueError('File truy van phai dai it nhat 1 giay.') from exc
                y = self.peak_normalize(y)
            except Exception as exc:
                # Voi dinh dang khong duoc SoundFile doc metadata (vi du MP3
                # tren mot so may), thu backend doc am thanh cua Librosa.
                # Khong dung fallback cho loi DLL/quyen truy cap.
                if not isinstance(exc, b.sf.LibsndfileError):
                    raise
                y, sr = librosa.load(str(path), sr=b.SR, mono=True,
                                     duration=b.TARGET_DURATION, dtype=np.float32)
                if len(y) < sr:
                    raise ValueError('File truy van phai dai it nhat 1 giay.') from exc
                y = self.peak_normalize(y)
        return y, sr, offset

    def prepare_segment(self, path, start_seconds, duration_seconds):
        """Doc doan tuy chon cua file truy van, khong doi prepare/crop danh gia.

        Dung cung SR, mono, peak normalization va gioi han 1–30 giay.
        Tra ve (y, sr, offset) de giao dien dung dung vi tri da chon.
        """
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(str(path))
        start = float(start_seconds)
        duration = float(duration_seconds)
        b = self.builder
        if not np.isfinite([start, duration]).all() or start < 0:
            raise ValueError('Vi tri bat dau khong hop le.')
        if not 1 <= duration <= b.TARGET_DURATION:
            raise ValueError(f'Doan truy van phai dai tu 1 den {b.TARGET_DURATION} giay.')
        y, sr = librosa.load(str(path), sr=b.SR, mono=True, offset=start,
                             duration=duration, dtype=np.float32)
        if sr != b.SR or len(y) < sr:
            raise ValueError('Doan truy van phai dai it nhat 1 giay va nam trong file.')
        # Cho phep sai so lam tron/decoder toi da 0.05 giay; khong am tham cat ngan.
        if len(y) / sr < duration - 0.05:
            raise ValueError('Doan duoc chon vuot qua cuoi file am thanh.')
        return self.peak_normalize(y), sr, start

    def peak_normalize(self, y):
        y = np.asarray(y, dtype=np.float32)
        if y.ndim != 1 or not y.size or not np.isfinite(y).all():
            raise ValueError('Tin hieu khong hop le.')
        peak = float(np.max(np.abs(y)))
        if peak <= self.builder.EPSILON:
            raise ValueError('Doan truy van im lang hoac bien do qua nho.')
        return (y / peak).astype(np.float32)
