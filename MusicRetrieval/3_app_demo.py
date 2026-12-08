# -*- coding: utf-8 -*-
"""MIR Studio — dashboard cho MusicRetrieval. Không sửa thuật toán lõi/CSDL."""
from __future__ import annotations

import hashlib
import io
import json
import tempfile
import time
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.ticker import MaxNLocator

from core.config import DATASET_DIR
from retrieval.config import DIM, FEATURE_NAMES
from retrieval.search_engine import MusicSearch

ROOT = Path(__file__).resolve().parent
DB = ROOT / 'music_features.db'
NAMES = list(FEATURE_NAMES)
GROUPS = {
    'MFCC Mean': (0, 20), 'MFCC Std': (20, 40),
    'Chroma Mean (C–B)': (40, 52), 'Chroma Std (C–B)': (52, 64),
    'Spectral & Energy': (64, 72), 'Tempo & Onset': (72, 75),
}
ALL_FEATURES = 'Tất cả đặc trưng (75 chiều)'
DISPLAY_GROUPS = {ALL_FEATURES: (0, DIM), **GROUPS}
NOTES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
FEATURE_GROUP = [next(g for g, (a, b) in GROUPS.items() if a <= i < b) for i in range(DIM)]
SHORT_NAMES = [str(i) for i in range(1, 21)] * 2 + NOTES * 2 + [
    'Centroid μ', 'Centroid σ', 'Bandwidth μ', 'Bandwidth σ', 'Rolloff μ', 'Rolloff σ',
    'RMS μ', 'RMS σ', 'Tempo', 'Onset μ', 'Onset σ',
]
BLUE, TEAL, ORANGE = '#60a5fa', '#2dd4bf', '#fb923c'
STATE = 'mir_dashboard_query_v22'
SOURCE_STATE = 'mir_dashboard_source_v22'
CHARTS = 'mir_dashboard_charts_v22'


def setup():
    st.set_page_config(page_title='MIR Studio | Music Retrieval', page_icon='🎧', layout='wide')
    st.markdown('''<style>
    .block-container {padding-top: 1.6rem; padding-bottom: 1.5rem; max-width: 1550px;}
    [data-testid="stMetricValue"] {font-size: 1.45rem;}
    [data-testid="stMetricLabel"] {font-size: .84rem;}
    [data-testid="stVerticalBlockBorderWrapper"] {border-radius: 12px;}
    h1 {font-size: 2rem !important; letter-spacing: -.035em;}
    h2 {font-size: 1.30rem !important;} h3 {font-size: 1.05rem !important;}
    </style>''', unsafe_allow_html=True)


@st.cache_resource(show_spinner=False, max_entries=4)
def load_engine(db_path, db_stamp, dataset):
    # MusicSearch tự kiểm tra cấu hình, phiên bản Librosa và fit scaler trên raw.
    return MusicSearch(Path(db_path), Path(dataset) if dataset else None)


def default_dataset():
    for p in (ROOT / 'dataset', ROOT / 'File Dữ Liệu Âm Thanh', DATASET_DIR):
        if p.is_dir():
            return str(p.resolve())
    return ''


def read_metadata(path):
    """Chỉ đọc metadata phục vụ UI; thất bại không ngăn engine thử decode."""
    try:
        info = sf.info(str(path))
        return dict(duration=float(info.duration), sr=int(info.samplerate),
                    channels=int(info.channels), format=info.format, subtype=info.subtype)
    except Exception:
        return dict(duration=None, sr=None, channels=None, format=None, subtype=None)


def source_overview(data, suffix):
    """Đọc toàn file để vẽ envelope; không dùng tín hiệu này để trích đặc trưng."""
    with tempfile.TemporaryDirectory(prefix='mir_source_') as folder:
        path = Path(folder) / ('source' + suffix)
        path.write_bytes(data)
        metadata = read_metadata(path)
        try:
            with sf.SoundFile(str(path)) as f:
                sr, frames = int(f.samplerate), int(f.frames)
                if not frames or not sr:
                    raise ValueError('File âm thanh rỗng.')
                step = max(1, int(np.ceil(frames / 1400)))
                lo, hi = [], []
                for block in f.blocks(blocksize=step, dtype='float32', always_2d=True):
                    mono = block.mean(axis=1)
                    lo.append(float(np.min(mono)))
                    hi.append(float(np.max(mono)))
                x = np.arange(len(lo), dtype=float) * step / sr
                duration = frames / sr
        except Exception:
            # Backend Librosa dự phòng cho MP3 không được SoundFile hỗ trợ.
            y, sr = librosa.load(str(path), sr=2205, mono=True, dtype=np.float32)
            if not len(y):
                raise ValueError('Không đọc được tín hiệu âm thanh.')
            duration = len(y) / sr
            step = max(1, int(np.ceil(len(y) / 1400)))
            starts = np.arange(0, len(y), step)
            x = starts / sr
            lo, hi = np.minimum.reduceat(y, starts), np.maximum.reduceat(y, starts)
            try:
                metadata['sr'] = int(librosa.get_samplerate(str(path)))
            except Exception:
                pass
        metadata['duration'] = float(duration)
        lo, hi = np.asarray(lo), np.asarray(hi)
        if not np.isfinite(lo).all() or not np.isfinite(hi).all():
            raise ValueError('Tín hiệu chứa NaN/Inf.')
        peak = max(float(np.max(np.abs(lo))), float(np.max(np.abs(hi))), 1e-12)
        return dict(metadata=metadata, x=x, lo=lo/peak, hi=hi/peak)


def get_source_overview(data, suffix, digest):
    key = (digest, suffix)
    state = st.session_state.get(SOURCE_STATE)
    if state is None or state['key'] != key:
        # Reset widget khi đổi nội dung file, không tái sử dụng vị trí file cũ.
        for name in ('mir_segment_mode', 'mir_segment_duration', 'mir_segment_start'):
            st.session_state.pop(name, None)
        try:
            overview = source_overview(data, suffix)
            state = dict(key=key, overview=overview, error=None)
        except Exception as exc:
            state = dict(key=key, overview=None, error=str(exc))
        st.session_state[SOURCE_STATE] = state
    return state


def choose_segment(overview, max_duration):
    """Hiện trực tiếp điều khiển thời gian; giữ pipeline cũ ở vị trí mặc định."""
    st.subheader('Chọn đoạn âm thanh cần tìm kiếm')
    if overview is None:
        st.warning('Không đọc được thời lượng toàn file; chỉ dùng 30 giây đầu.')
        return None
    total = float(overview['metadata']['duration'])
    if not np.isfinite(total) or total < 1:
        raise ValueError('File truy vấn phải dài ít nhất 1 giây.')
    limit = float(min(total, max_duration))
    st.caption(f'File gốc: {total:.2f} giây · Chọn tối đa {max_duration:g} giây. Kết quả tự cập nhật.')
    if st.button('↺ Về đoạn mặc định (30 giây đầu)', key='mir_reset_segment'):
        st.session_state['mir_segment_duration'] = limit
        st.session_state['mir_segment_start'] = 0.0
    if limit <= 1.0:
        duration = 1.0
    else:
        duration = st.number_input('Thời lượng phân tích (giây)', min_value=1.0,
                                   max_value=limit, value=limit, step=0.5,
                                   format='%.2f', key='mir_segment_duration')
    max_start = max(0.0, total-float(duration))
    start = 0.0
    if max_start >= 0.01:
        previous = float(st.session_state.get('mir_segment_start', 0.0))
        if previous > max_start:
            st.session_state['mir_segment_start'] = max_start
        start = st.slider('Vị trí bắt đầu (giây)', min_value=0.0, max_value=max_start,
                          value=min(previous, max_start), step=0.01,
                          format='%.2f', key='mir_segment_start')
    else:
        st.session_state['mir_segment_start'] = 0.0
        st.caption('Muốn dịch vị trí bắt đầu, hãy giảm thời lượng phân tích.')
    st.markdown(f'**Đoạn được chọn: {start:.2f}–{start+duration:.2f} s**')
    if start == 0.0 and abs(duration-limit) < 1e-8:
        return None
    return float(start), float(duration)


def analyze(engine, data, suffix, segment=None, metadata=None):
    """Cùng pipeline với MusicSearch.query(), thêm waveform và thời gian từng pha."""
    if not data or suffix not in ('.wav', '.mp3'):
        raise ValueError('Cần file WAV/MP3 không rỗng.')
    with tempfile.TemporaryDirectory(prefix='mir_query_') as folder:
        path = Path(folder) / ('query' + suffix)
        path.write_bytes(data)
        metadata = metadata if metadata is not None else read_metadata(path)
        t0 = time.perf_counter()
        if segment is None:
            y, sr, offset = engine.prepare(path)
        else:
            y, sr, offset = engine.prepare_segment(path, *segment)
        t1 = time.perf_counter()
        raw = engine.builder.extract_features(y, sr).astype(np.float64)
        t2 = time.perf_counter()
        z, scores, order = engine.score(raw)
        t3 = time.perf_counter()
    return dict(y=y, sr=sr, offset=offset, raw=raw, z=z, scores=scores, order=order,
                metadata=metadata, segment_mode="Mặc định" if segment is None else "Tùy chọn", prepare_ms=(t1-t0)*1000, feature_ms=(t2-t1)*1000,
                score_ms=(t3-t2)*1000, total_ms=(t3-t0)*1000)


def top_indices(engine, result, digest, exclude, k):
    # Dùng thứ tự engine trả về, không tính lại hoặc sắp xếp theo bộ lọc đặc trưng.
    return [int(i) for i in result['order'] if not exclude or
            engine.tracks[int(i)]['file_hash'] != digest][:k]


def ranking_table(engine, result, indices, digest):
    rows = []
    for rank, idx in enumerate(indices, 1):
        t = engine.tracks[idx]
        score = float(result['scores'][idx])
        p = engine.path_for(idx)
        rows.append(dict(Rank=rank, Track_ID=t['track_id'], File_name=t['file_name'],
                         Category=t['category'], Duration_s=t['duration'],
                         Cosine_similarity=score, Similarity_percent=100*score,
                         SHA256_match=t['file_hash'] == digest, SHA256=t['file_hash'],
                         File_path=t['file_path'], Audio_available=p.is_file(),
                         Query_start_s=result['offset'], Query_end_s=result['offset']+len(result['y'])/result['sr'],
                         Query_duration_s=len(result['y'])/result['sr']))
    return pd.DataFrame(rows)


def cosine_details(q, v):
    """Phân rã Cosine; các nhóm dùng chung mẫu số của toàn bộ 75 chiều."""
    nq, nv = float(np.linalg.norm(q)), float(np.linalg.norm(v))
    denom = nq * nv
    if denom == 0:
        raise ValueError('Cosine không xác định với vector zero.')
    products = q * v
    parts = products / denom
    grouped = pd.DataFrame([dict(Group=g, Dimensions=b-a,
                                Dot_product=float(products[a:b].sum()),
                                Cosine_contribution=float(parts[a:b].sum()))
                            for g, (a, b) in GROUPS.items()])
    detail = pd.DataFrame(dict(Dimension=np.arange(1, DIM+1), Group=FEATURE_GROUP,
                               Feature=NAMES, Query_z=q, Result_z=v, Q_times_V=products,
                               Q_squared=q*q, V_squared=v*v, AbsDiff_z=np.abs(q-v),
                               Cosine_contribution=parts))
    return dict(dot=float(np.dot(q, v)), nq=nq, nv=nv, denom=denom,
                cosine=float(np.dot(q, v)/denom), grouped=grouped, detail=detail)


def chart_theme():
    # config.toml cung cấp dark theme; nếu không có, tôn trọng theme Streamlit.
    context_theme = getattr(getattr(st, 'context', None), 'theme', None)
    current = getattr(context_theme, 'type', None) or st.get_option('theme.base') or 'light'
    return 'dark' if str(current).lower() == 'dark' else 'light'


def new_figure(theme, width=7, height=2.5, axis='y'):
    dark = theme == 'dark'
    fg = '#dbe5f2' if dark else '#25344a'
    muted = '#94a3b8' if dark else '#64748b'
    fig = Figure(figsize=(width, height), dpi=145, layout='constrained')
    FigureCanvasAgg(fig)
    fig.patch.set_alpha(0)
    ax = fig.subplots()
    ax.patch.set_alpha(0)
    ax.spines[['top', 'right']].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(muted)
        ax.spines[side].set_alpha(.38)
    ax.tick_params(labelsize=8, colors=fg, length=0, pad=5)
    ax.xaxis.label.set_color(fg)
    ax.yaxis.label.set_color(fg)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=muted, alpha=.18, linewidth=.65)
    return fig, ax, fg


def display_chart(key, factory):
    # Cache PNG theo session, không cache audio truy vấn dùng chung giữa người dùng.
    cache = st.session_state.setdefault(CHARTS, {})
    key = (chart_theme(), key)
    if key not in cache:
        if len(cache) >= 32:
            cache.pop(next(iter(cache)))
        fig = factory(key[0])
        buffer = io.BytesIO()
        fig.savefig(buffer, format='png', transparent=True, dpi=145, bbox_inches='tight', pad_inches=.08)
        cache[key] = buffer.getvalue()
        fig.clear()
    st.image(cache[key], use_container_width=True)


def horizontal(theme, labels, values, xlabel, fmt, kind='count'):
    fig, ax, fg = new_figure(theme, 7.5, max(2.3, .32*len(labels)+.75), 'x')
    colors = [ORANGE if v < 0 else (TEAL if kind == 'rank' and i == 0 else BLUE)
              for i, v in enumerate(values)]
    bars = ax.barh(np.arange(len(labels)), values, color=colors, height=.60)
    ax.set_yticks(np.arange(len(labels)), labels)
    ax.invert_yaxis()
    ax.axvline(0, color=fg, alpha=.45, linewidth=.8)
    ax.bar_label(bars, labels=[fmt(v) for v in values], padding=4, fontsize=8, color=fg)
    if kind == 'count':
        ax.set_xlim(0, max(1, max(values))*1.24)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
    elif kind == 'rank':
        ax.set_xlim(-120 if min(values) < 0 else 0, 120)
        ax.set_xticks([-100, -50, 0, 50, 100] if min(values) < 0 else [0, 25, 50, 75, 100])
    else:
        limit = max(.001, max(abs(v) for v in values))
        ax.set_xlim(min(0, min(values))-limit*.24, max(0, max(values))+limit*.24)
    ax.set_xlabel(xlabel, fontsize=8)
    return fig


def waveform(theme, y, sr, offset=0.0):
    fig, ax, _ = new_figure(theme, 7.5, 1.35)
    step = max(1, int(np.ceil(len(y)/1400)))
    starts = np.arange(0, len(y), step)
    ax.fill_between(offset+starts/sr, np.minimum.reduceat(y, starts), np.maximum.reduceat(y, starts), color=BLUE, alpha=.9)
    ax.set(xlabel='Thời gian (s)', ylabel='Biên độ', xlim=(offset, offset+len(y)/sr), ylim=(-1.05, 1.05))
    return fig


def overview_chart(theme, overview, start, end):
    fig, ax, fg = new_figure(theme, 7.5, 1.35)
    total = overview['metadata']['duration']
    ax.fill_between(overview['x'], overview['lo'], overview['hi'], color=BLUE, alpha=.55)
    ax.axvspan(start, min(end, total), color=TEAL, alpha=.25, zorder=3)
    for x in (start, min(end, total)):
        ax.axvline(x, color=TEAL, linewidth=1.1, zorder=4)
    ax.set(xlabel='Thời gian file gốc (s)', ylabel='Biên độ', xlim=(0, total), ylim=(-1.05, 1.05))
    return fig


def all_feature_axis(ax, fg):
    # Chỉ số 1–75 theo đúng thứ tự vector; tách nhóm bằng vạch dọc.
    names = ['MFCC Mean', 'MFCC Std', 'Chroma Mean', 'Chroma Std',
             'Spectral / RMS', 'Tempo / Onset']
    for i, ((start, end), name) in enumerate(zip(GROUPS.values(), names)):
        if i % 2 == 0:
            ax.axvspan(start-.5, end-.5, color=BLUE, alpha=.055, zorder=0)
        if start:
            ax.axvline(start-.5, color=fg, alpha=.35, linewidth=.8, linestyle='--')
        ax.text((start+end-1)/2, 1.025, name, transform=ax.get_xaxis_transform(),
                ha='center', va='bottom', fontsize=8 if end-start > 3 else 7,
                color=fg, clip_on=False)
    ax.set_xlim(-.5, DIM-.5)
    ax.set_xlabel('Chỉ số chiều đặc trưng (1–75)', fontsize=9)


def grouped_chart(theme, q, v, labels, rank):
    full = len(q) == DIM
    fig, ax, fg = new_figure(theme, 15.5 if full else 10.5, 4.0 if full else 2.8)
    x = np.arange(len(q))
    ax.bar(x-.20, q, .38, label='Query', color=BLUE)
    ax.bar(x+.20, v, .38, label=f'Top {rank}', color=TEAL)
    ax.set_xticks(x, labels, rotation=25 if max(map(len, labels)) > 5 else 0,
                  ha='right' if max(map(len, labels)) > 5 else 'center')
    ax.axhline(0, color=fg, alpha=.45, linewidth=.8)
    ax.set_ylabel('Z-score')
    ax.legend(frameon=False, ncol=2, labelcolor=fg, fontsize=9, loc='best')
    if full:
        all_feature_axis(ax, fg)
        ax.tick_params(axis='x', labelsize=7, labelrotation=90)
    return fig


def difference_chart(theme, diff, labels):
    full = len(diff) == DIM
    fig, ax, fg = new_figure(theme, 15.5 if full else 10.5, 3.6 if full else 2.45)
    x = np.arange(len(diff))
    largest = set(int(i) for i in np.argsort(-diff, kind='stable')[:3] if diff[i] > 0)
    bars = ax.bar(x, diff, width=.65, color=[ORANGE if i in largest else BLUE for i in x])
    ax.set_xticks(x, labels, rotation=25 if max(map(len, labels)) > 5 else 0,
                  ha='right' if max(map(len, labels)) > 5 else 'center')
    ax.bar_label(bars, labels=[f'{d:.2f}' if i in largest else '' for i, d in enumerate(diff)],
                 padding=3, fontsize=8, color=fg)
    ax.set_ylim(0, max(.1, float(np.max(diff))*1.24))
    ax.set_ylabel('|Query − Top k|')
    if full:
        all_feature_axis(ax, fg)
        ax.tick_params(axis='x', labelsize=7, labelrotation=90)
    return fig


def audio(data, suffix):
    st.audio(data, format='audio/mpeg' if suffix.lower() == '.mp3' else 'audio/wav')


def csv_button(df, name, key):
    st.download_button('Tải CSV', df.to_csv(index=False).encode('utf-8-sig'),
                       file_name=name+'.csv', mime='text/csv', key=key)


def table(df, name, key, height=300):
    st.dataframe(df.round(6), hide_index=True, use_container_width=True, height=height)
    csv_button(df, name, key)


def diagnostic_panel(engine, available):
    with st.expander('Thông tin hệ thống & kiểm tra CSDL'):
        st.caption('MusicSearch đã kiểm tra SQLite quick_check, khóa ngoại, cấu hình và tính hữu hạn của vector.')
        items = [
            ('CSDL', str(engine.db_path)), ('Ma trận tham chiếu', str(engine.raw.shape)),
            ('Librosa', librosa.__version__), ('Sample Rate xử lý', str(engine.builder.SR)),
            ('N_FFT / Hop length', f'{engine.builder.N_FFT} / {engine.builder.HOP_LENGTH}'),
            ('Số chiều có phương sai 0', str(int(np.count_nonzero(engine.scaler.var_ == 0)))),
            ('Sai lệch Mean lớn nhất', f'{engine.mean_error:.3e}'),
            ('Sai lệch Std lớn nhất', f'{engine.std_error:.3e}'),
            ('Sai lệch Z-score lớn nhất', f'{engine.z_error:.3e}'),
            ('Thời gian nạp CSDL + fit scaler', f'{engine.load_seconds*1000:.2f} ms'),
            ('Vector có Cosine xác định', str(int(np.count_nonzero(np.linalg.norm(engine.z, axis=1) > 0)))),
            ('File audio tìm thấy', f'{len(available)}/{len(engine.tracks)}'),
        ]
        st.dataframe(pd.DataFrame(items, columns=['Thông số', 'Giá trị']), hide_index=True, use_container_width=True)
        if engine.z_error > 1e-3:
            st.warning('Z-score tính lại lệch đáng kể so với CSDL; kiểm tra file 1 và CSDL.')
        st.caption('Các sai lệch là chênh lệch số học với dữ liệu đã lưu, không phải tỷ lệ lỗi tìm kiếm.')


def render_query_header(name, data, suffix, meta, result=None):
    st.subheader('Âm thanh truy vấn')
    st.text(name)
    st.caption('Nghe file gốc')
    audio(data, suffix)
    a, b, c = st.columns(3)
    a.metric('Thời lượng gốc', f"{meta['duration']:.2f} s" if meta['duration'] is not None else 'N/A')
    b.metric('Sample Rate gốc', f"{meta['sr']:,} Hz" if meta['sr'] else 'N/A')
    bpm = result['raw'][72] if result is not None else 0
    c.metric('Tempo đoạn chọn', f'{bpm:.1f} BPM' if bpm > 0 else 'N/A')


def render_query(name, data, suffix, result, digest, overview):
    meta = result['metadata']
    y, sr = result['y'], result['sr']
    start = float(result['offset'])
    end = start + len(y)/sr
    st.markdown(f"**Đoạn dùng để tìm kiếm: {start:.2f}–{end:.2f} s**")
    st.audio(y, sample_rate=sr)
    display_chart(('wave', digest, suffix, sr, start, len(y)), lambda theme: waveform(theme, y, sr, start))
    st.caption(f'Tín hiệu phân tích: {len(y)/sr:.2f} s · {sr:,} Hz · Mono · Peak normalization')
    if overview is not None:
        with st.expander('Waveform toàn file & vùng được chọn', expanded=True):
            display_chart(('overview',digest,suffix,start,end), lambda theme: overview_chart(theme, overview, start, end))
            st.caption('Vùng màu xanh ngọc là đoạn được phân tích, không phải vùng trùng khớp trong file kết quả.')
    with st.expander('Thông số kỹ thuật & tín hiệu sau xử lý'):
        st.write(f"Định dạng: {meta['format'] or suffix.upper()} | Encoding: {meta['subtype'] or 'N/A'} | Kênh gốc: {meta['channels'] or 'N/A'} | Dung lượng: {len(data)/1024:,.1f} KiB")
        st.write('SHA-256:')
        st.code(digest, language=None)
        timings = pd.DataFrame({'Giai đoạn': ['Tiền xử lý', 'Trích xuất 75 chiều', 'Chuẩn hóa + Cosine + xếp hạng', 'Tổng pipeline'],
                                'Thời gian (ms)': [result['prepare_ms'], result['feature_ms'], result['score_ms'], result['total_ms']]})
        table(timings, 'thoi_gian_truy_van', 'csv_timing', height=180)
        st.caption('Thời gian không gồm đọc metadata, nạp CSDL, ghi file tạm và dựng UI. Lần đầu có thể chậm do khởi tạo Librosa/Numba.')


def result_waveform(engine, path):
    # Dùng đúng tiền xử lý của truy vấn. Chỉ vẽ waveform, không tính lại vector/điểm.
    def factory(theme):
        y, sr, _ = engine.prepare(path)
        return waveform(theme, y, sr)
    info = path.stat()
    key = ('result_wave', str(path.resolve()), info.st_mtime_ns, info.st_size,
           engine.builder.SR, engine.builder.TARGET_DURATION)
    display_chart(key, factory)


def render_ranking(engine, ranking, indices, query_id, show_waveforms=True):
    st.subheader(f'Top {len(indices)} kết quả tương đồng')
    left, right = st.columns([1, 1.05])
    rows = ranking.to_dict('records')
    with left:
        labels = [f"#{r['Rank']} {r['File_name'][:32]}" for r in rows]
        values = ranking.Similarity_percent.tolist()
        display_chart(('rank', query_id, tuple(indices)), lambda theme: horizontal(theme, labels, values, 'Cosine × 100 (%)', lambda v: f'{v:.2f}%', 'rank'))
        st.caption('Cosine × 100% có thể âm; không phải xác suất hoặc độ chính xác nhận diện.')
        csv_button(ranking, 'xep_hang_cosine', 'csv_rank_quick')
    with right:
        with st.container(height=560 if show_waveforms else 435, border=False):
            for r, idx in zip(rows, indices):
                with st.container(border=True):
                    a, b = st.columns([3, 1.2])
                    a.text(f"#{r['Rank']} · {r['File_name']}")
                    a.caption(f"🏷 {r['Category']} · {r['Track_ID']} · {r['Duration_s']:.2f} s · Cosine {r['Cosine_similarity']:.6f}")
                    b.metric('Cosine × 100', f"{r['Similarity_percent']:.2f}%")
                    if r['SHA256_match']:
                        st.warning('Trùng SHA-256 với file truy vấn.')
                    p = engine.path_for(idx)
                    if r['Audio_available']:
                        try:
                            audio(str(p), p.suffix)
                        except Exception as exc:
                            st.caption(f'Không phát được file: {exc}')
                        if show_waveforms:
                            try:
                                result_waveform(engine, p)
                                st.caption(f'Tín hiệu sau tiền xử lý · Mono · {engine.builder.SR:,} Hz · tối đa {engine.builder.TARGET_DURATION} s')
                            except Exception as exc:
                                st.caption(f'Không vẽ được waveform: {exc}')
                    else:
                        st.caption('Không tìm thấy file gốc tại dataset đã chọn; không thể phát audio hoặc vẽ waveform.')
                    with st.expander('Đường dẫn file'):
                        st.code(str(p), language=None)


def render_features(engine, result, idx, rank, group, query_id, detail):
    start, end = DISPLAY_GROUPS[group]
    q, v = result['z'][start:end], engine.z[idx, start:end]
    labels = [str(i+1) for i in range(DIM)] if group == ALL_FEATURES else SHORT_NAMES[start:end]
    key = (query_id, idx, group, rank)
    st.subheader('Đối chiếu trên không gian Z-score')
    st.caption(f'{group} · {end-start} chiều · Top {rank}. Bộ lọc chỉ thay đổi phần hiển thị.')
    display_chart(('group', key), lambda theme: grouped_chart(theme, q, v, labels, rank))
    diff = np.abs(q-v)
    st.subheader('Sai lệch tuyệt đối theo chiều')
    display_chart(('diff', key), lambda theme: difference_chart(theme, diff, labels))
    st.caption('Màu cam: tối đa 3 sai lệch dương lớn nhất trong phạm vi đang hiển thị. Nếu hai vector trùng nhau, không tô nổi bật.')
    if group == ALL_FEATURES:
        with st.expander('Tra cứu tên đầy đủ của 75 chiều'):
            st.dataframe(pd.DataFrame({'Chiều': np.arange(1, DIM+1), 'Nhóm': FEATURE_GROUP,
                                       'Đặc trưng': NAMES, 'Query Z-score': q,
                                       f'Top {rank} Z-score': v, 'Sai lệch': diff}).round(6),
                         hide_index=True, use_container_width=True, height=350)
    with st.expander('Đóng góp Cosine theo 6 nhóm đặc trưng', expanded=True):
        g = detail['grouped']
        display_chart(('contrib', query_id, idx), lambda theme: horizontal(theme, g.Group.tolist(), g.Cosine_contribution.tolist(), 'Đóng góp vào Cosine', lambda v: f'{v:+.4f}', 'contrib'))
        a, b = st.columns(2)
        a.metric('Tổng đóng góp', f"{g.Cosine_contribution.sum():.6f}")
        b.metric('Cosine từ engine', f"{result['scores'][idx]:.6f}")
        st.latex(r'C_G=\frac{\sum_{j\in G}q_jv_j}{\|Q\|\|V\|},\qquad \sum_G C_G=\cos(Q,V)')
        st.caption('Mỗi nhóm dùng chung mẫu số chuẩn của toàn bộ 75 chiều. Đóng góp âm làm giảm tổng Cosine; không phải trọng số hay độ chính xác của nhóm.')


def render_tables(engine, result, ranking, indices, rank, detail):
    q = result['z']
    query = pd.DataFrame(dict(Dimension=np.arange(1, DIM+1), Group=FEATURE_GROUP, Feature=NAMES,
                              Raw=result['raw'], Scaler_mean=engine.scaler.mean_,
                              Scaler_scale=engine.scaler.scale_, Z_score=q))
    comparison = query[['Dimension','Group','Feature','Raw','Z_score']].rename(columns={'Raw':'Query_raw','Z_score':'Query_z'})
    for n, i in enumerate(indices, 1):
        comparison[f'Top_{n}_raw'] = engine.raw[i]
        comparison[f'Top_{n}_z'] = engine.z[i]
        comparison[f'Top_{n}_AbsDiff_z'] = np.abs(q-engine.z[i])
    with st.expander('Thông tin đoạn truy vấn'):
        table(pd.DataFrame([dict(Mode=result['segment_mode'], Start_s=result['offset'],
                                End_s=result['offset']+len(result['y'])/result['sr'],
                                Duration_s=len(result['y'])/result['sr'], Sample_rate=result['sr'])]),
              'doan_truy_van', 'csv_query_segment', height=130)
    with st.expander('Bảng 1 · Vector truy vấn & tham số StandardScaler (75 chiều)', expanded=True):
        st.latex(r'z_j=\frac{x_j-\mu_j}{s_j}')
        st.caption('s_j = scale_ của StandardScaler; bằng 1 khi phương sai bằng 0. Fit trên tập tham chiếu, không fit lại trên truy vấn.')
        table(query, 'vector_truy_van_75', 'csv_query')
    with st.expander('Bảng 2 · Đối chiếu đủ 75 chiều với toàn bộ Top K'):
        table(comparison, 'so_sanh_top_k_75', 'csv_compare')
    with st.expander('Bảng 3 · Xếp hạng và thông tin file'):
        table(ranking, 'xep_hang_cosine', 'csv_rank')
    with st.expander(f'Bảng 4 · Minh họa tích vô hướng với Top {rank}'):
        idx = indices[rank-1]
        engine_score = float(result['scores'][idx])
        summary = pd.DataFrame({'Component': ['Q · V', '||Q||', '||V||', '||Q|| × ||V||', 'Cosine tính trực tiếp', 'Cosine engine', 'Sai lệch tuyệt đối'],
                                'Value': [detail['dot'], detail['nq'], detail['nv'], detail['denom'], detail['cosine'], engine_score, abs(detail['cosine']-engine_score)]})
        st.latex(r'\cos(Q,V)=\frac{\sum_{j=1}^{75}q_jv_j}{\sqrt{\sum_j q_j^2}\sqrt{\sum_j v_j^2}}')
        table(summary, f'cosine_top_{rank}_tong_hop', 'csv_cosine_summary', height=285)
        table(detail['detail'], f'cosine_top_{rank}_75_chieu', 'csv_cosine_detail')
    with st.expander('Bảng 5 · Đóng góp Cosine theo nhóm'):
        table(detail['grouped'], f'cosine_top_{rank}_theo_nhom', 'csv_contribution', height=250)


def evaluation_chart(theme, records, metric_names):
    fig, ax, fg = new_figure(theme, 10, 2.7)
    x = np.arange(len(metric_names))
    offsets = np.linspace(-.20,.20,len(records)) if len(records)>1 else [0]
    for (label, values), offset, color in zip(records, offsets, [BLUE, TEAL]):
        bars = ax.bar(x+offset, values, .36 if len(records)>1 else .55, color=color, label=label)
        ax.bar_label(bars, labels=[f'{v:.1f}%' if np.isfinite(v) else '' for v in values], fontsize=8, padding=3, color=fg)
    ax.set_xticks(x, metric_names)
    ax.set_ylim(0, 120)
    ax.set_ylabel('Hit rate (%)')
    ax.legend(frameon=False, labelcolor=fg, ncol=2, fontsize=8, loc='upper right')
    return fig


def render_evaluation(engine, available, stamp):
    st.subheader('Kiểm nghiệm trực tiếp — Hit@1 / Hit@5')
    st.caption('Chạy truy vấn trên audio thật trong dataset hiện tại. Không đọc CSV/JSON từ search_results/. '
               'Kết quả chỉ được tạo khi nhấn Chạy kiểm nghiệm; không tự chạy lại khi đổi Top K hoặc đoạn truy vấn.')
    n_tracks = len(engine.tracks)
    if len(available) < n_tracks:
        st.warning(f'Tìm thấy {len(available)}/{n_tracks} file audio. Mẫu vẫn chọn ngẫu nhiên trên toàn CSDL '
                   'như file 2; file thiếu được ghi nhận là truy vấn lỗi, không tự thay bằng mẫu khác.')
    c1, c2, c3 = st.columns(3)
    with c1:
        mode_label = st.selectbox('Chế độ kiểm nghiệm', ['Full & Crop', 'Full Audio', 'Crop'], key='live_eval_mode')
    with c2:
        samples = int(st.number_input('Số file kiểm nghiệm', min_value=1, max_value=n_tracks,
                                      value=min(20, n_tracks), step=1, key='live_eval_samples'))
    with c3:
        seed = int(st.number_input('Random seed', min_value=0, max_value=2147483647,
                                   value=42, step=1, key='live_eval_seed'))
    modes = ('full', 'crop') if mode_label == 'Full & Crop' else ('full',) if mode_label == 'Full Audio' else ('crop',)
    crop_seconds = 5.0
    if 'crop' in modes:
        crop_seconds = float(st.slider('Thời lượng đoạn Crop (giây)', 1.0, float(engine.builder.MIN_DURATION),
                                       5.0, step=0.5, key='live_eval_crop'))
        st.caption('Crop lấy đoạn ngẫu nhiên trong phần tối đa 30 giây đã được lưu đặc trưng. '
                   'Giới hạn Crop theo file 2 để mọi file hợp lệ (từ 15 giây) đều đủ độ dài.')
    st.caption('Hit@1 và Hit@5 luôn dùng K = 1 và K = 5. Tìm lại file gốc giữ chính file đó trong xếp hạng; '
               'tìm cùng nhóm loại bản ghi gốc theo Track ID. Không phụ thuộc checkbox SHA-256 hoặc Top K ở sidebar.')
    config = (stamp, str(engine.db_path), str(engine.dataset_dir), modes, samples, seed, crop_seconds, tuple(available))
    state_key = 'mir_live_eval_v24'
    current = st.session_state.get(state_key)
    if current is not None and current['config'] != config:
        st.session_state.pop(state_key, None)
        current = None
    if st.button('▶ Chạy kiểm nghiệm trực tiếp', type='primary', key='run_live_eval', disabled=not available):
        st.session_state.pop(state_key, None)
        current = None
        progress = st.progress(0.0, text='Đang khởi tạo và warm-up Librosa…')
        status = st.empty()
        runs = []
        started = time.perf_counter()
        try:
            for mode_index, mode in enumerate(modes):
                label = 'Full Audio' if mode == 'full' else f'Crop {crop_seconds:g} s'
                status.info(f'Đang chạy {label} — {samples} truy vấn (warm-up trước khi đo thời gian).')
                def on_progress(done, total, row):
                    fraction = (mode_index * samples + done) / (len(modes) * samples)
                    progress.progress(fraction, text=f'{label}: {done}/{total} truy vấn')
                    status.caption(f"Vừa xử lý: {row['Query_file']} · {row['Status']}")
                result = engine.evaluate_live(samples=samples, seed=seed, mode=mode,
                                              crop_seconds=crop_seconds, progress=on_progress)
                runs.append((label, result))
            current = dict(config=config, runs=runs, elapsed=time.perf_counter()-started,
                           finished_at=time.strftime('%Y-%m-%d %H:%M:%S'))
            st.session_state[state_key] = current
            progress.progress(1.0, text='Đã hoàn tất kiểm nghiệm.')
            status.empty()
        except Exception as exc:
            progress.empty()
            status.empty()
            st.error(f'Không hoàn thành kiểm nghiệm: {exc}. Kết quả lần trước đã được xóa.')
    if not available:
        st.info('Cần cung cấp đường dẫn dataset chứa audio gốc để chạy kiểm nghiệm trực tiếp.')
    if current is None:
        st.info('Chưa có kết quả kiểm nghiệm trực tiếp cho cấu hình này. Nhấn nút chạy để tạo dữ liệu mới.')
        return
    st.success(f"Kết quả phiên chạy: {current['finished_at']} · Tổng thời gian thực hiện {current['elapsed']:.2f} s")
    st.caption('Kết quả được giữ trong session hiện tại để không phải tính lại khi đổi giao diện. '
               'Nhấn Chạy kiểm nghiệm trực tiếp để tính mới; không nạp dữ liệu kiểm nghiệm cũ từ ổ đĩa.')
    records, frames, summaries = [], [], []
    labels = ['Gốc @1','Gốc @5','Cùng nhóm @1','Cùng nhóm @5']
    requested = sum(r['summary']['requested'] for _,r in current['runs'])
    successful = sum(r['summary']['successful'] for _,r in current['runs'])
    a,b,c = st.columns(3)
    a.metric('Tổng lượt truy vấn', requested)
    b.metric('Thành công', successful)
    c.metric('Lỗi', requested-successful)
    for label, result in current['runs']:
        summary = result['summary']
        frame = pd.DataFrame(result['metrics'])
        frame.insert(0, 'Mode', label)
        frames.append(frame)
        if summary['successful']:
            records.append((label, frame['Rate_valid_percent'].to_numpy(dtype=float)))
        else:
            st.warning(f'{label}: không có truy vấn hợp lệ, không vẽ tỷ lệ Hit trên mẫu hợp lệ.')
        summaries.append(dict(Mode=label, Requested=summary['requested'], Successful=summary['successful'],
                              Failed=summary['failed'], Coverage_percent=summary['coverage_percent'],
                              Seed=summary['seed'], Mean_ms=summary['mean_query_ms'],
                              Median_ms=summary['median_query_ms'], P95_ms=summary['p95_query_ms']))
        with st.expander(f'Chi tiết từng truy vấn — {label}'):
            st.write('Phân bố nhóm mẫu:', summary['sample_categories'])
            table(pd.DataFrame(result['details']), f'live_{summary["mode"]}_chi_tiet',
                  f'csv_live_detail_{summary["mode"]}', height=350)
            st.download_button('Tải JSON tổng hợp', json.dumps(summary, ensure_ascii=False, indent=2),
                               file_name=f'live_{summary["mode"]}_tong_hop.json', mime='application/json',
                               key=f'json_live_{summary["mode"]}')
    if records:
        inputs = tuple((label, tuple(values)) for label, values in records)
        display_chart(('live_eval', inputs), lambda theme: evaluation_chart(theme, records, labels))
    table(pd.concat(frames, ignore_index=True), 'live_kiem_nghiem_hit_rate', 'csv_live_metrics', height=310)
    table(pd.DataFrame(summaries), 'live_kiem_nghiem_tong_hop', 'csv_live_summary', height=150)
    st.caption('Rate_valid_percent = Hits / số truy vấn hợp lệ; Rate_all_percent = Hits / toàn bộ số mẫu yêu cầu '
               '(truy vấn lỗi tính như không trúng). Hit@5 là có ít nhất một kết quả đúng trong 5 kết quả, không phải Precision@5.')
    st.info('Đánh giá nội bộ trên chính tập tham chiếu dùng để fit StandardScaler. Full Audio có thể tự khớp; '
            'Crop kiểm tra khả năng tìm lại file từ đoạn ngắn. Cùng nhóm dựa vào nhãn thư mục, không chứng minh trùng giai điệu. '
            'Thời gian truy vấn không gồm warm-up, nạp CSDL và dựng giao diện.')


def main():
    setup()
    st.title('🎧 MIR Studio')
    st.caption('Hệ thống lưu trữ và tìm kiếm đoạn nhạc theo nội dung · Python / Librosa / SQLite')
    with st.sidebar:
        st.header('Truy vấn & điều khiển')
        source = st.radio('Nguồn truy vấn', ['Upload WAV/MP3', 'Chọn từ dataset'])
        upload = st.file_uploader('Tệp âm thanh', type=['wav','mp3']) if source.startswith('Upload') else None
        dataset = st.text_input('Thư mục dataset', value=default_dataset(), help='Đường dẫn chứa các nhóm audio. Để trống dùng đường dẫn lưu trong CSDL.').strip().strip('"')
        k = st.slider('Top K', 3, 10, 5)
        exclude = st.checkbox('Loại file trùng SHA-256', value=True)
        group = st.selectbox('Nhóm đặc trưng hiển thị', list(DISPLAY_GROUPS), index=0)
        show_waveforms = st.checkbox('Hiển thị waveform các kết quả', value=True,
                                     help='Tắt để giảm thời gian dựng giao diện. Không ảnh hưởng xếp hạng.')
        rerun = st.button('↻ Chạy lại truy vấn', use_container_width=True, type='primary')
        st.caption('Top K, SHA-256 và nhóm hiển thị không thay đổi điểm Cosine gốc.')
    try:
        stamp = (DB.stat().st_mtime_ns, DB.stat().st_size)
        engine = load_engine(str(DB), stamp, dataset)
    except Exception as exc:
        st.session_state.pop(STATE, None)
        st.session_state.pop(CHARTS, None)
        st.error(f'Không thể nạp CSDL: {exc}')
        st.stop()
    available = [i for i in range(len(engine.tracks)) if engine.path_for(i).is_file()]
    counts = pd.Series([t['category'] for t in engine.tracks]).value_counts()
    with st.sidebar:
        sample = None
        if source == 'Chọn từ dataset':
            sample = st.selectbox('Chọn nhanh file mẫu', [None]+available, disabled=not available,
                                  format_func=lambda i: '— Chọn mẫu —' if i is None else f"{engine.tracks[i]['category']} / {engine.tracks[i]['file_name']}")
        st.divider()
        st.success('CSDL đã nạp và kiểm tra')
        st.caption(f'{len(available)}/{len(engine.tracks)} file audio tìm thấy')
        if len(available)<len(engine.tracks):
            st.caption('Thiếu audio gốc không ảnh hưởng tìm kiếm bằng vector đã lưu; chỉ ảnh hưởng chọn mẫu và phát nhạc.')
        st.caption(str(engine.dataset_dir))
        diagnostic_panel(engine, available)
    a,b,c,d = st.columns(4)
    a.metric('Bản ghi âm thanh',len(engine.tracks)); b.metric('Nhóm âm thanh',len(counts))
    c.metric('Chiều vector',DIM); d.metric('Độ đo','Cosine')
    left,right = st.columns([1.1,1])
    with left:
        with st.container(border=True):
            query_header = st.container()
            segment_controls = st.container()
            query_output = st.container()
    data, name, result, digest, suffix, error, overview = None, None, None, None, None, None, None
    try:
        if upload is not None:
            data, name = upload.getvalue(), upload.name
        elif sample is not None:
            path = engine.path_for(sample)
            data, name = path.read_bytes(), path.name
        if data is not None:
            suffix = Path(name).suffix.lower()
            digest = hashlib.sha256(data).hexdigest()
            source_state = get_source_overview(data, suffix, digest)
            overview = source_state['overview']
            with segment_controls:
                st.divider()
                segment = choose_segment(overview, engine.builder.TARGET_DURATION)
            key = (digest, suffix, stamp, str(engine.dataset_dir), segment)
            state = st.session_state.get(STATE)
            if rerun or not state or state['key'] != key:
                st.session_state.pop(STATE,None)
                st.session_state.pop(CHARTS,None)
                with st.spinner('Đang tiền xử lý, trích xuất đặc trưng và tìm kiếm…'):
                    result = analyze(engine,data,suffix,segment, overview['metadata'] if overview is not None else None)
                st.session_state[STATE] = dict(key=key,result=result)
                st.session_state.pop('mir_compare_rank_v2',None)
            else:
                result = state['result']
        else:
            st.session_state.pop(STATE,None)
            st.session_state.pop(SOURCE_STATE,None)
            st.session_state.pop(CHARTS,None)
    except Exception as exc:
        st.session_state.pop(STATE,None)
        st.session_state.pop(CHARTS,None)
        error = str(exc)
    with query_header:
        if data is not None and (result is not None or overview is not None):
            meta = result['metadata'] if result is not None else overview['metadata']
            render_query_header(name, data, suffix, meta, result)
        else:
            st.subheader('Âm thanh truy vấn')
    with query_output:
        if result is not None:
            render_query(name,data,suffix,result,digest,overview)
        elif error:
            st.error(f'Truy vấn thất bại: {error}')
            st.caption('Kiểm tra file có thể giải mã, không im lặng và dài tối thiểu 1 giây. Kết quả cũ đã được xóa.')
        else:
            st.info('Upload WAV/MP3 hoặc chọn mẫu trong sidebar. Tìm kiếm tự động khi có file.')
    with right:
        with st.container(border=True):
            st.subheader('Phân bố nhóm âm thanh')
            count_key = tuple(zip(counts.index.tolist(),counts.tolist()))
            display_chart(('distribution',count_key),lambda theme: horizontal(theme,counts.index.tolist(),counts.tolist(),'Số bản ghi',lambda v:str(int(v))))
            st.caption('Category lấy từ CSDL, gồm cả nhạc cụ và thể loại.')
    indices = top_indices(engine,result,digest,exclude,k) if result is not None else []
    if result is not None and len(indices)<k:
        st.warning(f'Chỉ có {len(indices)} kết quả hợp lệ sau khi lọc SHA-256 và vector zero.')
    if indices:
        ranking = ranking_table(engine,result,indices,digest)
        query_id = st.session_state[STATE]['key']
        with st.sidebar:
            st.divider()
            # Track ID không phụ thuộc rank; giữ bài đối chiếu khi đổi Top K nếu còn trong kết quả.
            if st.session_state.get('mir_compare_rank_v2') not in indices:
                st.session_state['mir_compare_rank_v2'] = indices[0]
            idx = st.selectbox('Bài đối chiếu (Tab 2 & 3)', indices, key='mir_compare_rank_v2',
                               format_func=lambda i:f"Top {indices.index(i)+1} · {engine.tracks[i]['file_name']}")
            rank = indices.index(idx)+1
            st.caption(f"Pipeline: {result['total_ms']:.2f} ms")
        detail = cosine_details(result['z'], engine.z[idx])
        st.caption(f"Truy vấn thành công · {len(indices)} kết quả · Cosine tốt nhất {ranking.iloc[0].Cosine_similarity:.6f} · {result['total_ms']:.2f} ms")
    t1,t2,t3 = st.tabs(['🏆 Kết quả & xếp hạng','📊 Đối chiếu đặc trưng','📑 Dữ liệu & kiểm nghiệm'])
    with t1:
        if indices:
            render_ranking(engine,ranking,indices,query_id,show_waveforms)
        else:
            st.info('Chưa có kết quả tìm kiếm hợp lệ.')
    with t2:
        if indices:
            render_features(engine,result,idx,rank,group,query_id,detail)
        else:
            st.info('Cần một truy vấn thành công để đối chiếu 75 chiều.')
    with t3:
        if indices:
            render_tables(engine,result,ranking,indices,rank,detail)
            st.divider()
        render_evaluation(engine, available, stamp)
    st.caption('MIR Studio V2.4 · Nhóm 13 / PTIT · Vector 75 chiều · StandardScaler · Cosine Similarity')


if __name__ == '__main__':
    main()
