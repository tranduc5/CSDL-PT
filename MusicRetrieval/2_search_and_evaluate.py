# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from retrieval.config import (
    ROOT, DIM, DTYPE, TOP_K, FEATURE_NAMES, LOGGER
)
from retrieval.search_engine import (
    MusicSearch, builder_module, decode
)
from retrieval.export_results import write_csv, print_table


def main():
    parser = argparse.ArgumentParser(description='Muc 4: tim kiem Cosine Top 5 va danh gia he thong.')
    parser.add_argument('--db', type=Path, default=ROOT/'music_features.db')
    parser.add_argument('--dataset', type=Path, help='Ghi de duong dan goc cua tap nhac neu da di chuyen.')
    parser.add_argument('--query', type=Path, help='File am thanh truy van; mac dinh lay file dau tien trong CSDL.')
    parser.add_argument('--mode', choices=['all','search','evaluate'], default='all')
    parser.add_argument('--eval-mode', choices=['crop','full','both'], default='crop')
    parser.add_argument('--samples', type=int, default=20)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--crop-seconds', type=float, default=5.0)
    parser.add_argument('--exclude-self', action='store_true', help='Loai file trung SHA-256 trong demo, khong thay doi cach tinh danh gia.')
    parser.add_argument('--output', type=Path, default=ROOT/'search_results')
    args = parser.parse_args()
    if args.seed < 0:
        parser.error('--seed phai >= 0')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(filename=out/'search_and_evaluate.log', encoding='utf-8', level=logging.INFO,
                        format='%(asctime)s | %(levelname)s | %(message)s', force=True)
    try:
        engine = MusicSearch(args.db, args.dataset)
        if args.mode in ('all','search'):
            engine.demo(args.query or engine.first_available(), out, args.exclude_self)
        if args.mode in ('all','evaluate'):
            for mode in (('full','crop') if args.eval_mode=='both' else (args.eval_mode,)):
                engine.evaluate(out,args.samples,args.seed,mode,args.crop_seconds)
        print(f'\nHOAN THANH. Ket qua va log tai: {out}')
        return 0
    except Exception as exc:
        LOGGER.exception('System error')
        print(f'\n[LOI HE THONG] {exc}', file=sys.stderr)
        print(f'Chi tiet: {out / "search_and_evaluate.log"}', file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
