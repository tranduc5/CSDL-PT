# -*- coding: utf-8 -*-
import json
import logging
import sqlite3
import numpy as np

from core.config import SR, VECTOR_DIM, MIN_DATASET_SIZE
from core.vector_utils import blob_to_vector


def setup_logging(log_path):
    """Khoi tao file ghi log UTF-8."""

    logging.basicConfig(
        filename=str(log_path),
        filemode="w",
        encoding="utf-8",
        level=logging.INFO,
        format=(
            "%(asctime)s | %(levelname)s | %(message)s"
        ),
        force=True
    )


def print_summary(
    db_path,
    total,
    success,
    failed,
    duplicates,
    elapsed,
    log_path
):

    print("\n" + "=" * 78)
    print("         KET QUA XAY DUNG CO SO DU LIEU AM THANH")
    print("=" * 78)

    print(f"Tong so file tim thay    : {total}")
    print(f"So file thanh cong       : {success}")
    print(f"So file loi              : {failed}")
    print(f"So file trung lap        : {duplicates}")
    print(f"Kich thuoc vector        : {VECTOR_DIM}")
    print(f"Kich thuoc ma tran       : ({success}, {VECTOR_DIM})")
    print(f"Thoi gian xu ly          : {elapsed:.2f} giay")
    print(f"Co so du lieu            : {db_path.name}")

    if total > 0:
        success_rate = success / total * 100

        print(
            f"Ty le xu ly thanh cong   : "
            f"{success_rate:.2f}%"
        )

    print(
        f"Ky thuat am thanh        : "
        f"Mono - {SR} Hz"
    )

    print("Trang thai CSDL          : Hop le")

    if success >= MIN_DATASET_SIZE:
        print(
            "Yeu cau >= 500 file     : DAT"
        )
    else:
        print(
            f"Yeu cau >= 500 file     : CHUA DAT "
            f"(thieu {MIN_DATASET_SIZE - success} file)"
        )

    conn = sqlite3.connect(str(db_path))

    try:
        # ----------------------------------------------------
        # Thong ke theo nhom
        # ----------------------------------------------------

        print("\n" + "-" * 78)
        print("THONG KE SO LUONG FILE THEO NHOM")
        print("-" * 78)

        print(f"{'Nhom am thanh':<45}{'So luong':>12}")
        print("-" * 78)

        groups = conn.execute("""
            SELECT category, COUNT(*)
            FROM tracks
            GROUP BY category
            ORDER BY category
        """).fetchall()

        for category, count in groups:
            print(f"{category:<45}{count:>12}")

        print("-" * 78)
        print(f"{'TONG CONG':<45}{success:>12}")

        # ----------------------------------------------------
        # Thong ke so chieu theo tung bo dac trung
        # ----------------------------------------------------

        print("\n" + "-" * 78)
        print("CAU TRUC VECTOR DAC TRUNG")
        print("-" * 78)

        feature_groups = [
            ("A - MFCC", 40),
            ("B - Chroma", 24),
            ("C - Spectral Features", 6),
            ("D - RMS Energy", 2),
            ("E - Tempo & Onset Strength", 3)
        ]

        for name, dimension in feature_groups:
            print(f"{name:<45}{dimension:>12}")

        print("-" * 78)
        print(f"{'TONG SO CHIEU':<45}{VECTOR_DIM:>12}")

        # ----------------------------------------------------
        # Hien thi 3 ban ghi mau
        # ----------------------------------------------------

        print("\n" + "=" * 78)
        print("                  3 BAN GHI MAU TRONG CSDL")
        print("=" * 78)

        samples = conn.execute("""
            SELECT
                t.track_id,
                t.file_name,
                t.file_path,
                t.category,
                t.duration,

                f.mfcc_mean,
                f.chroma_mean,

                f.centroid_mean,
                f.bandwidth_mean,
                f.rolloff_mean,
                f.rms_mean,
                f.tempo,
                f.onset_mean,

                f.raw_vector,
                f.normalized_vector

            FROM tracks AS t

            INNER JOIN audio_features AS f
                ON t.track_id = f.track_id

            ORDER BY t.track_id

            LIMIT 3
        """).fetchall()

        for index, row in enumerate(samples, start=1):

            (
                track_id,
                file_name,
                file_path,
                category,
                duration,
                mfcc_mean,
                chroma_mean,
                centroid,
                bandwidth,
                rolloff,
                rms,
                tempo,
                onset,
                raw_blob,
                normalized_blob
            ) = row

            raw_vector = blob_to_vector(raw_blob)

            normalized_vector = blob_to_vector(
                normalized_blob
            )

            print(f"\nBAN GHI {index}")
            print("-" * 78)

            print(f"Track ID          : {track_id}")
            print(f"Ten file          : {file_name}")
            print(f"Duong dan         : {file_path}")
            print(f"Nhom du lieu      : {category}")
            print(f"Thoi luong        : {duration:.2f} s")

            print(
                f"MFCC Mean (5 dau) : "
                f"{np.round(json.loads(mfcc_mean)[:5], 4)}"
            )

            print(
                f"Chroma Mean       : "
                f"{np.round(json.loads(chroma_mean), 4)}"
            )

            print(f"Centroid Mean     : {centroid:.4f} Hz")
            print(f"Bandwidth Mean    : {bandwidth:.4f} Hz")
            print(f"Rolloff Mean      : {rolloff:.4f} Hz")
            print(f"RMS Mean          : {rms:.6f}")
            print(f"Tempo             : {tempo:.2f} BPM")
            print(f"Onset Mean        : {onset:.6f}")

            print(f"Raw Vector Shape  : {raw_vector.shape}")

            print(
                f"Raw Vector (5 dau): "
                f"{np.round(raw_vector[:5], 4)}"
            )

            print(
                f"Z-score Shape     : "
                f"{normalized_vector.shape}"
            )

            print(
                f"Z-score (5 dau)   : "
                f"{np.round(normalized_vector[:5], 4)}"
            )

        print("\n" + "=" * 78)
        print("HOAN THANH XAY DUNG CO SO DU LIEU")
        print("=" * 78)

        print(f"Database : {db_path}")
        print(f"Log file : {log_path}")

        print(
            f"Dung luong CSDL : "
            f"{db_path.stat().st_size / 1024:.2f} KB"
        )

    finally:
        conn.close()
