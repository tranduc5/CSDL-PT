# -*- coding: utf-8 -*-
import sqlite3
import tempfile
import time

from pathlib import Path
from collections import Counter
from tqdm import tqdm

from core.config import (
    DATASET_DIR, DB_PATH, LOG_PATH, LOGGER,
    SR, N_FFT, HOP_LENGTH, VECTOR_DIM
)

from core.file_utils import (
    calculate_sha256, get_category, find_audio_files
)
from core.preprocessing import load_and_preprocess
from core.features import extract_features

from database.schema import initialize_database
from database.repository import (
    insert_feature_config, insert_track, insert_features
)
from database.normalization import normalize_features
from database.validation import validate_database
from database.reporting import setup_logging, print_summary


def build_database(
    dataset_dir=DATASET_DIR,
    db_path=DB_PATH,
    replace=False
):

    start_time = time.perf_counter()

    dataset_dir = Path(dataset_dir).resolve()
    db_path = Path(db_path).resolve()

    if not dataset_dir.is_dir():
        raise FileNotFoundError(
            f"Khong tim thay thu muc:\n{dataset_dir}"
        )

    if db_path.exists() and not replace:
        raise FileExistsError(
            f"CSDL da ton tai: {db_path}\n"
            "Su dung --replace neu muon xay dung lai."
        )

    db_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    log_path = db_path.parent / LOG_PATH.name

    setup_logging(log_path)

    files = find_audio_files(dataset_dir)

    if not files:
        raise ValueError(
            "Khong tim thay file WAV trong thu muc"
        )

    print("=" * 78)
    print("       HE CSDL LUU TRU VA TIM KIEM DOAN NHAC")
    print("                  NHOM 13 - PTIT")
    print("=" * 78)

    print(f"Thu muc du lieu : {dataset_dir}")
    print(f"Tong so file WAV: {len(files)}")
    print(f"Sample rate     : {SR}")
    print(f"FFT size        : {N_FFT}")
    print(f"Hop length      : {HOP_LENGTH}")
    print(f"Vector dimension: {VECTOR_DIM}")

    print("\nPHAN BO DU LIEU DA TIM THAY:")

    detected_categories = Counter(
        get_category(path, dataset_dir)[0]
        for path in files
    )

    for category, count in sorted(
        detected_categories.items()
    ):
        print(f"  {category}: {count} file")

    LOGGER.info(
        "Bat dau xu ly %d file WAV", len(files)
    )

    success = 0
    failed = 0
    duplicates = 0

    seen_hashes = set()

    # Tao database tam.
    # Chi thay the database chinh sau khi xu ly,
    # chuan hoa va kiem tra thanh cong.
    temp_file = tempfile.NamedTemporaryFile(
        prefix="music_features_",
        suffix=".tmp.db",
        dir=str(db_path.parent),
        delete=False
    )

    temp_db = Path(temp_file.name)
    temp_file.close()

    conn = None

    try:
        conn = sqlite3.connect(str(temp_db))

        initialize_database(conn)

        config_id = insert_feature_config(
            conn,
            dataset_dir
        )

        print("\nBAT DAU TRICH XUAT DAC TRUNG...\n")

        progress = tqdm(
            files,
            total=len(files),
            desc="Trich xuat",
            unit="file",
            dynamic_ncols=True
        )

        for file_path in progress:

            # ------------------------------------------------
            # Xu ly ngoai le rieng cho tung file.
            # File hong khong lam dung toan bo chuong trinh.
            # ------------------------------------------------

            try:
                file_hash = calculate_sha256(
                    file_path
                )

                if file_hash in seen_hashes:

                    duplicates += 1

                    LOGGER.warning(
                        "DUPLICATE | %s",
                        file_path
                    )

                    progress.set_postfix(
                        ok=success,
                        error=failed,
                        duplicate=duplicates
                    )

                    continue

                y, sr, metadata = load_and_preprocess(
                    file_path
                )

                vector = extract_features(y, sr)

            except Exception as error:

                failed += 1

                LOGGER.exception(
                    "ERROR | %s | %s",
                    file_path,
                    error
                )

                tqdm.write(
                    f"[LOI] {file_path.name}: {error}"
                )

                progress.set_postfix(
                    ok=success,
                    error=failed,
                    duplicate=duplicates
                )

                continue

            # ------------------------------------------------
            # Luu CSDL.
            # Neu SQLite gap loi nghiem trong thi dung de
            # tranh bao thanh cong sai.
            # ------------------------------------------------

            track_id = f"M{success + 1:04d}"

            insert_track(
                conn,
                track_id,
                file_path,
                dataset_dir,
                file_hash,
                metadata
            )

            insert_features(
                conn,
                track_id,
                config_id,
                vector
            )

            success += 1

            seen_hashes.add(file_hash)

            LOGGER.info(
                "SUCCESS | %s | %s | shape=%s",
                track_id,
                file_path,
                vector.shape
            )

            # Ghi theo lo 25 file.
            if success % 25 == 0:
                conn.commit()

            progress.set_postfix(
                ok=success,
                error=failed,
                duplicate=duplicates
            )

        # Khong tao database rong.
        if success == 0:
            raise RuntimeError(
                "Khong co file am thanh hop le"
            )

        # ----------------------------------------------------
        # Chuan hoa Z-score toan bo tap du lieu
        # ----------------------------------------------------

        normalize_features(
            conn,
            config_id
        )

        conn.commit()

        # Kiem tra database truoc khi su dung.
        validate_database(conn)

        conn.close()
        conn = None

        # Thay database cu chi khi database moi hop le.
        if db_path.exists() and not replace:
            raise FileExistsError(
                "CSDL dich da ton tai"
            )

        temp_db.replace(db_path)

        elapsed = time.perf_counter() - start_time

        LOGGER.info(
            "FINISHED | total=%d | success=%d | "
            "failed=%d | duplicates=%d | elapsed=%.2fs",
            len(files),
            success,
            failed,
            duplicates,
            elapsed
        )

        print_summary(
            db_path=db_path,
            total=len(files),
            success=success,
            failed=failed,
            duplicates=duplicates,
            elapsed=elapsed,
            log_path=log_path
        )

    except BaseException:

        if conn is not None:
            conn.rollback()
            conn.close()

        LOGGER.exception(
            "Qua trinh xay dung CSDL bi dung"
        )

        if temp_db.exists():
            temp_db.unlink()

        raise
