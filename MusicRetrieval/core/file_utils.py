# -*- coding: utf-8 -*-
import hashlib
from core.config import CATEGORY_MAP


def calculate_sha256(file_path):
    """Tinh SHA-256 de phat hien file trung lap."""

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        while True:
            block = file.read(1024 * 1024)

            if not block:
                break

            sha256.update(block)

    return sha256.hexdigest()


def get_category(file_path, dataset_dir):
    """Lay nhan tu thu muc cap dau tien."""

    relative_path = file_path.relative_to(dataset_dir)

    if len(relative_path.parts) > 1:
        category = relative_path.parts[0]
    else:
        category = "Unknown"

    instrument, genre = CATEGORY_MAP.get(
        category.casefold(),
        (None, None)
    )

    return category, instrument, genre


def find_audio_files(dataset_dir):
    """Tim de quy tat ca file WAV."""

    return sorted(
        (
            path for path in dataset_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() == ".wav"
        ),
        key=lambda path: (
            path.relative_to(dataset_dir)
            .as_posix()
            .casefold()
        )
    )
