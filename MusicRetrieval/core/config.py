# -*- coding: utf-8 -*-
from pathlib import Path
import logging
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parents[1]

DATASET_DIR = Path(
    r"D:\HKI_26_27\CSDLĐPT\Bài Tập Lớn\CODE BTL\File Dữ Liệu Âm Thanh"
)

DB_PATH = SCRIPT_DIR / "music_features.db"

LOG_PATH = SCRIPT_DIR / "build_database.log"

SR = 22050

N_FFT = 2048

HOP_LENGTH = 512

FRAME_LENGTH = 2048

N_MFCC = 20

N_CHROMA = 12

N_MELS = 128

MIN_DURATION = 15

TARGET_DURATION = 30

ROLL_PERCENT = 0.85

VECTOR_DIM = 75

MIN_DATASET_SIZE = 500

EPSILON = 1e-8

TEMPO_CONFIDENCE_THRESHOLD = 0.20

VECTOR_DTYPE = np.dtype("<f4")

LOGGER = logging.getLogger("music_database")

CATEGORY_MAP = {
    "piano": ("Piano", None),
    "guitar": ("Guitar", None),
    "violin": ("Violin", None),
    "jazz": (None, "Jazz"),
    "edm": (None, "EDM"),
    "giao hưởng - hoà tấu": (
        None, "Giao hưởng - Hoà Tấu"
    ),
    "giao hưởng - hòa tấu": (
        None, "Giao hưởng - Hoà Tấu"
    ),
}
