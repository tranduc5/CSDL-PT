# -*- coding: utf-8 -*-
import argparse
import soundfile as sf
from pathlib import Path

from core.config import (
    SCRIPT_DIR, DATASET_DIR, DB_PATH, LOG_PATH,
    SR, N_FFT, HOP_LENGTH, FRAME_LENGTH,
    N_MFCC, N_CHROMA, N_MELS,
    MIN_DURATION, TARGET_DURATION,
    ROLL_PERCENT, VECTOR_DIM, MIN_DATASET_SIZE,
    EPSILON, TEMPO_CONFIDENCE_THRESHOLD,
    VECTOR_DTYPE, LOGGER, CATEGORY_MAP
)

from core.file_utils import (
    calculate_sha256, get_category, find_audio_files
)
from core.vector_utils import (
    vector_to_blob, blob_to_vector, array_to_json
)
from core.preprocessing import load_and_preprocess
from core.features import mean_std, extract_features
from core.tempo import estimate_tempo

from database.schema import initialize_database
from database.repository import (
    insert_feature_config, insert_track, insert_features
)
from database.normalization import normalize_features
from database.validation import validate_database
from database.reporting import setup_logging, print_summary
from database.builder import build_database


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Xay dung CSDL dac trung am thanh 75 chieu"
        )
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_DIR,
        help="Duong dan den thu muc du lieu am thanh"
    )

    parser.add_argument(
        "--db",
        type=Path,
        default=DB_PATH,
        help="Duong dan file SQLite dau ra"
    )

    parser.add_argument(
        "--replace",
        action="store_true",
        help="Cho phep thay the database da ton tai"
    )

    args = parser.parse_args()

    try:
        build_database(
            dataset_dir=args.dataset,
            db_path=args.db,
            replace=args.replace
        )

    except KeyboardInterrupt:

        print(
            "\nNguoi dung da dung chuong trinh."
        )

        raise SystemExit(130)

    except Exception as error:

        print(f"\n[LOI HE THONG] {error}")

        raise SystemExit(1)


if __name__ == "__main__":
    main()
