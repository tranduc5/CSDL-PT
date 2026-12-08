# -*- coding: utf-8 -*-
import logging
import numpy as np
from core.config import SCRIPT_DIR as ROOT


DIM = 75

DTYPE = np.dtype('<f4')

TOP_K = 5

FEATURE_NAMES = (
    [f'MFCC_{i:02d}_mean' for i in range(1, 21)]
    + [f'MFCC_{i:02d}_std' for i in range(1, 21)]
    + [f'Chroma_{n}_mean' for n in ('C','C#','D','D#','E','F','F#','G','G#','A','A#','B')]
    + [f'Chroma_{n}_std' for n in ('C','C#','D','D#','E','F','F#','G','G#','A','A#','B')]
    + ['Centroid_mean','Centroid_std','Bandwidth_mean','Bandwidth_std',
       'Rolloff_mean','Rolloff_std','RMS_mean','RMS_std','Tempo_BPM',
       'Onset_mean','Onset_std']
)

assert len(FEATURE_NAMES) == DIM

LOGGER = logging.getLogger('music_search')
