# -*- coding: utf-8 -*-
from __future__ import annotations

import importlib
import json
import sqlite3
import time
import librosa
import numpy as np

from pathlib import Path
from sklearn.preprocessing import StandardScaler

from retrieval.config import ROOT, DIM, DTYPE, TOP_K
from retrieval.query import QueryMixin
from retrieval.similarity import SimilarityMixin
from retrieval.export_results import ExportMixin
from retrieval.evaluation import EvaluationMixin


def builder_module():
    """Ten file bat dau bang so: dung importlib thay vi import truc tiep."""
    module = importlib.import_module('1_build_database')
    if Path(module.__file__).resolve() != ROOT / '1_build_database.py':
        raise RuntimeError('Khong nap dung 1_build_database.py trong thu muc du an.')
    if module.VECTOR_DIM != DIM or np.dtype(module.VECTOR_DTYPE) != DTYPE:
        raise ValueError('File 1 khong cung dinh dang vector 75 chieu float32 little-endian.')
    return module


def decode(blob):
    if blob is None or len(blob) != DIM * DTYPE.itemsize:
        raise ValueError('BLOB khong dung 300 byte.')
    vector = np.frombuffer(blob, dtype=DTYPE).astype(np.float64)
    if not np.isfinite(vector).all():
        raise ValueError('Vector trong CSDL chua NaN/Inf.')
    return vector


class MusicSearch(
    QueryMixin,
    SimilarityMixin,
    ExportMixin,
    EvaluationMixin
):
    def __init__(self, db_path, dataset_dir=None):
        self.builder = builder_module()
        self.db_path = Path(db_path).resolve()
        if not self.db_path.is_file():
            raise FileNotFoundError(f'Khong tim thay {self.db_path}. Hay chay file 1 truoc.')
        started = time.perf_counter()
        # Mo read-only: khong ghi de/tao lai music_features.db.
        conn = sqlite3.connect(self.db_path.as_uri() + '?mode=ro', uri=True)
        conn.row_factory = sqlite3.Row
        try:
            if conn.execute('PRAGMA quick_check').fetchone()[0] != 'ok':
                raise ValueError('CSDL khong vuot qua quick_check.')
            if conn.execute('PRAGMA foreign_key_check').fetchone() is not None:
                raise ValueError('CSDL co loi khoa ngoai.')
            configs = conn.execute('SELECT * FROM feature_config').fetchall()
            if len(configs) != 1:
                raise ValueError('Can dung mot cau hinh trich xuat tu file 1.')
            config = dict(configs[0])
            self.config_id = config['config_id']
            parameters = json.loads(config['parameters_json'] or '{}')
            self.check_config(config, parameters)
            params = conn.execute('''SELECT * FROM normalization_params
                WHERE config_id=? AND is_active=1''', (self.config_id,)).fetchall()
            if len(params) != 1:
                raise ValueError('Can dung mot bo tham so Z-score dang hoat dong.')
            norm = dict(params[0])
            tracks = conn.execute('''SELECT t.track_id, t.file_name, t.file_path,
                t.category, t.primary_instrument, t.genre, t.duration, t.file_hash,
                f.config_id, f.normalization_id, f.raw_vector, f.normalized_vector
                FROM tracks t JOIN audio_features f ON f.track_id=t.track_id
                ORDER BY t.track_id''').fetchall()
            n_tracks = conn.execute('SELECT COUNT(*) FROM tracks').fetchone()[0]
            n_features = conn.execute('SELECT COUNT(*) FROM audio_features').fetchone()[0]
        finally:
            conn.close()
        if len(tracks) != n_tracks or n_tracks != n_features or len(tracks) < TOP_K+1:
            raise ValueError('CSDL thieu du lieu, khong khop so ban ghi hoac it hon 6 file.')
        if norm['sample_count'] != len(tracks) or norm['feature_dimension'] != DIM:
            raise ValueError('Bo tham so Z-score khong khop kich thuoc tap du lieu.')
        if any(r['config_id'] != self.config_id or
               r['normalization_id'] != norm['normalization_id'] for r in tracks):
            raise ValueError('CSDL chua vector thuoc cau hinh/chuan hoa khac nhau.')
        self.tracks = [dict(r) for r in tracks]
        self.raw = np.stack([decode(r['raw_vector']) for r in tracks])
        saved_z = np.stack([decode(r['normalized_vector']) for r in tracks])
        # Fit DUY NHAT tren toan bo raw_vector, KHONG fit tren file query,
        # KHONG fit lai tren normalized_vector (tranh chuan hoa hai lan).
        self.scaler = StandardScaler()
        self.z = self.scaler.fit_transform(self.raw)
        if not np.isfinite(self.z).all():
            raise ValueError('StandardScaler tra ve gia tri khong huu han.')
        self.mean_error = float(np.max(np.abs(self.scaler.mean_ - decode(norm['mean_vector']))))
        self.std_error = float(np.max(np.abs(np.sqrt(self.scaler.var_) - decode(norm['std_vector']))))
        self.z_error = float(np.max(np.abs(self.z - saved_z)))
        self.dataset_dir = Path(dataset_dir or parameters.get('dataset_root') or self.builder.DATASET_DIR).resolve()
        self.load_seconds = time.perf_counter() - started
        print('\nNAP CSDL VA CHUAN HOA THAM CHIEU')
        print(f'CSDL: {self.db_path} | Ma tran: {self.raw.shape}')
        print(f'Thu muc am thanh: {self.dataset_dir}')
        print(f'StandardScaler fit tren {len(self.tracks)} vector goc.')
        print(f'Sai khac lon nhat voi Mean/Std/Z da luu: {self.mean_error:.3g} / {self.std_error:.3g} / {self.z_error:.3g}')
        if self.z_error > 1e-3 or not np.allclose(self.scaler.mean_, decode(norm['mean_vector']), rtol=1e-5, atol=1e-5) or not np.allclose(np.sqrt(self.scaler.var_), decode(norm['std_vector']), rtol=1e-5, atol=1e-5):
            print('[CANH BAO] Tham so/vector luu co sai khac dang ke; kiem tra file 1 va CSDL. Xep hang dung StandardScaler fit tren raw_vector.')
        print(f'Thoi gian nap CSDL + fit: {self.load_seconds:.3f} s (khong tinh vao moi truy van).')

    def check_config(self, config, parameters):
        b = self.builder
        expected = {'sample_rate': b.SR, 'n_fft': b.N_FFT,
                    'hop_length': b.HOP_LENGTH, 'frame_length': b.FRAME_LENGTH,
                    'n_mfcc': b.N_MFCC, 'n_chroma': b.N_CHROMA,
                    'roll_percent': b.ROLL_PERCENT, 'target_duration': b.TARGET_DURATION,
                    'window_type': 'hann', 'center_frames': 1,
                    'amplitude_normalization': 'peak', 'feature_dimension': DIM}
        for k, v in expected.items():
            if config[k] != v:
                raise ValueError(f'Cau hinh {k} khong khop: CSDL={config[k]!r}, file 1={v!r}.')
        extra = {'n_mels': b.N_MELS, 'min_duration': b.MIN_DURATION,
                 'tempo_confidence_threshold': b.TEMPO_CONFIDENCE_THRESHOLD,
                 'vector_dtype': '<f4', 'spectral_input': 'power_spectrogram',
                 'chroma_input': 'power_spectrogram', 'std_ddof': 0,
                 'duration_policy': 'first_30_seconds', 'bandwidth_p': 2,
                 'pad_mode': 'constant', 'mfcc_dct_type': 2, 'mfcc_norm': 'ortho',
                 'mel_db_reference': 1.0, 'mel_top_db': 80.0, 'tempo_max_bpm': 300.0,
                 'vector_order': ['mfcc_mean','mfcc_std','chroma_mean','chroma_std',
                                  'centroid_mean','centroid_std','bandwidth_mean','bandwidth_std',
                                  'rolloff_mean','rolloff_std','rms_mean','rms_std','tempo',
                                  'onset_mean','onset_std']}
        for k, v in extra.items():
            if k in parameters and parameters[k] != v:
                raise ValueError(f'Tham so {k} trong CSDL khong phu hop file 1.')
        if config['library_version'] != librosa.__version__:
            raise ValueError(f'Librosa hien tai {librosa.__version__}, CSDL dung {config["library_version"]}. Hay dung dung venv cua file 1.')

    def path_for(self, idx):
        return self.dataset_dir / self.tracks[idx]['file_path']

    def first_available(self):
        for i in range(len(self.tracks)):
            if self.path_for(i).is_file():
                return self.path_for(i)
        raise FileNotFoundError('Khong tim thay file nhac mau. Kiem tra --dataset.')

    def query(self, path, crop_seconds=None, rng=None):
        started = time.perf_counter()
        y, sr, offset = self.prepare(path, crop_seconds, rng)
        raw = self.builder.extract_features(y, sr).astype(np.float64)
        z, scores, order = self.score(raw)
        return {'raw': raw, 'z': z, 'scores': scores, 'order': order,
                'offset': offset, 'duration': len(y)/sr,
                'seconds': time.perf_counter()-started}
