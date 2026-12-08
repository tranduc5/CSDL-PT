# -*- coding: utf-8 -*-
import csv
import numpy as np
from pathlib import Path
from retrieval.config import DIM, TOP_K, FEATURE_NAMES


def write_csv(path, headers, rows):
    """UTF-8 BOM de mo tieng Viet bang Excel tren Windows."""
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def print_table(headers, rows):
    """Bang text, khong can pandas/tabulate."""
    lines = [[str(v) for v in row] for row in rows]
    widths = [max(len(str(h)), *(len(row[i]) for row in lines))
              if lines else len(str(h)) for i, h in enumerate(headers)]
    fmt = ' | '.join('{:<'+str(w)+'}' for w in widths)
    print(fmt.format(*headers))
    print('-+-'.join('-'*w for w in widths))
    for row in lines:
        print(fmt.format(*row))


class ExportMixin:
    def demo(self, path, out, exclude_self=False):
        """Muc 4b: 3 bang so lieu, khong tao so lieu gia."""
        path = Path(path).resolve()
        result = self.query(path)
        order = result['order']
        if exclude_self:
            h = self.builder.calculate_sha256(path)
            order = np.asarray([i for i in order if self.tracks[i]['file_hash'] != h], dtype=int)
        top = order[:TOP_K]
        if len(top) < TOP_K:
            raise ValueError('Khong du 5 ket qua sau khi loai ban goc.')
        print('\n' + '='*88)
        print('MUC 4b - MINH HOA KET QUA TRUNG GIAN')
        print(f'File truy van: {path} | Thoi luong xu ly: {result["duration"]:.2f} s')
        print(f'Thoi gian truy van: {result["seconds"]:.4f} s | Vector: {DIM} chieu')
        print('Che do:', 'loai file trung SHA-256' if exclude_self else 'cho phep ket qua chinh file truy van')
        raw, z = result['raw'], result['z']
        rows1 = [(j, name, float(raw[j]), float(z[j])) for j, name in enumerate(FEATURE_NAMES)]
        h1 = ['Index','Feature','Raw','Z_score']
        print('\nBANG 1 - VECTOR TRUY VAN TRUOC VA SAU STANDARD SCALER')
        print_table(h1, [(i,n,f'{r:.6f}',f'{s:.6f}') for i,n,r,s in rows1])
        write_csv(out/'bang_1_vector_truy_van.csv', h1, rows1)
        a, b = int(top[0]), int(top[1])
        print(f'\nBANG 2 - SO SANH TRUY VAN VA TOP 2\nTop 1: {self.tracks[a]["file_name"]}\nTop 2: {self.tracks[b]["file_name"]}')
        print('So sanh tung chieu sau chuan hoa (cung thang do). CSV co ca gia tri goc.')
        h2 = ['Index','Feature','Query_Z','Top1_Z','Top2_Z','AbsDiff_Top1','AbsDiff_Top2','Query_raw','Top1_raw','Top2_raw']
        rows2 = [(j,name,float(z[j]),float(self.z[a,j]),float(self.z[b,j]),
                  float(abs(z[j]-self.z[a,j])),float(abs(z[j]-self.z[b,j])),
                  float(raw[j]),float(self.raw[a,j]),float(self.raw[b,j]))
                 for j,name in enumerate(FEATURE_NAMES)]
        print_table(h2[:7], [(r[0],r[1],*(f'{v:.6f}' for v in r[2:7])) for r in rows2])
        write_csv(out/'bang_2_so_sanh_top2.csv', h2, rows2)
        print('\nBANG 3 - TOP 5 DO TUONG DONG COSINE (GIAM DAN)')
        h3 = ['Rank','Track_ID','File_name','Category','Cosine_similarity','File_path']
        rows3 = [(rank,self.tracks[i]['track_id'],self.tracks[i]['file_name'],self.tracks[i]['category'],
                  float(result['scores'][i]),str(self.path_for(i))) for rank,i in enumerate(top,1)]
        print_table(h3[:5], [(*r[:4],f'{r[4]:.8f}') for r in rows3])
        write_csv(out/'bang_3_top5_cosine.csv', h3, rows3)
        print('\nDuong dan 5 file ket qua:')
        for r in rows3:
            print(f'{r[0]}. {r[-1]}')
        print('Cosine nam trong [-1, 1], khong phai xac suat hay do chinh xac %.')
        return result, top
