# -*- coding: utf-8 -*-
import json
import numpy as np

from collections import Counter
from tqdm import tqdm

from retrieval.config import TOP_K, LOGGER
from retrieval.export_results import write_csv, print_table


class EvaluationMixin:
    def evaluate(self, out, samples=20, seed=42, mode='crop', crop_seconds=5.0,
                 *, progress=None, return_details=False):
        """Muc 4c: random sample khong hoan lai; tach original hit va category hit.
        Cung nhom: loai ban goc khoi xep hang, tranh diem ao do tu khop.
        """
        # out=None: kiem nghiem truc tiep, khong doc/ghi file ket qua.
        # Giu nguyen cach chon mau, truy van, xep hang va tinh Hit cua CLI.
        if mode not in ('full', 'crop'):
            raise ValueError('mode phai la full hoac crop.')
        if not 1 <= samples <= len(self.tracks):
            raise ValueError(f'--samples phai tu 1 den {len(self.tracks)}.')
        if mode == 'crop' and not 1 <= crop_seconds <= self.builder.MIN_DURATION:
            raise ValueError(f'--crop-seconds phai tu 1 den {self.builder.MIN_DURATION}.')
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(self.tracks), size=samples, replace=False).tolist()
        # Offset tai lap doc lap voi viec warm-up/loi o file truoc.
        offsets_rng = np.random.default_rng(seed+1)
        crop_seeds = offsets_rng.integers(0, 2**32, size=samples)
        print('\n' + '='*88)
        print(f'MUC 4c - DANH GIA {samples} TRUY VAN | seed={seed} | mode={mode}')
        print('Tim ban goc: giu ban goc trong CSDL. Tim cung nhom: loai ban goc.')
        # Warm-up de khong dua chi phi JIT lan dau vao thoi gian trung binh.
        try:
            self.query(self.path_for(chosen[0]), crop_seconds if mode=='crop' else None,
                       np.random.default_rng(int(crop_seeds[0])))
        except Exception as exc:
            LOGGER.warning('Warm-up failed: %s', exc)
            print(f'[CANH BAO] Warm-up that bai: {exc}')
        rows = []
        failed = 0
        ok = []
        headers = ['Query_ID','Query_file','Category','Status','Offset_s','Duration_s','Query_ms',
                   'Original_rank','Original_Hit1','Original_Hit5','Category_Hit1_exclude_self',
                   'Category_Hit5_exclude_self','Top1_ID','Top1_score','Top5_IDs',
                   'Top5_without_self_IDs','Error']
        iterator = tqdm(chosen, desc=f'Danh gia {mode}', unit='query') if out is not None else chosen
        for pos, idx in enumerate(iterator):
            track = self.tracks[idx]
            try:
                result = self.query(self.path_for(idx), crop_seconds if mode=='crop' else None,
                                    np.random.default_rng(int(crop_seeds[pos])))
                order = result['order']
                ranks = np.flatnonzero(order == idx)
                rank = int(ranks[0])+1 if ranks.size else None
                top = order[:TOP_K]
                group_top = [int(i) for i in order if i != idx][:TOP_K]
                if len(group_top) < TOP_K:
                    raise ValueError('Khong du 5 ung vien sau khi loai ban goc.')
                group_hits = [self.tracks[i]['category'] == track['category'] for i in group_top]
                original1 = int(rank == 1)
                original5 = int(rank is not None and rank <= TOP_K)
                category1, category5 = int(group_hits[0]), int(any(group_hits))
                row = (track['track_id'], track['file_name'], track['category'], 'OK',
                       result['offset'], result['duration'], result['seconds']*1000,
                       rank if rank is not None else '', original1, original5, category1, category5,
                       self.tracks[top[0]]['track_id'], float(result['scores'][top[0]]),
                       ';'.join(self.tracks[i]['track_id'] for i in top),
                       ';'.join(self.tracks[i]['track_id'] for i in group_top), '')
                ok.append(row)
            except Exception as exc:
                failed += 1
                LOGGER.exception('Evaluation error: %s', track['file_name'])
                tqdm.write(f'[LOI] {track["file_name"]}: {exc}')
                row = (track['track_id'], track['file_name'], track['category'], 'ERROR',
                       '', '', '', '', '', '', '', '', '', '', '', '', str(exc))
            rows.append(row)
            if progress is not None:
                progress(pos + 1, samples, dict(zip(headers, row)))
        if out is not None:
            write_csv(out/f'danh_gia_chi_tiet_{mode}.csv', headers, rows)
        n = len(ok)
        print('\nKET QUA TUNG TRUY VAN')
        short_headers = ['ID','File','Nhom','Status','Offset(s)','ms','Rank goc','Goc@1','Goc@5','Nhom@1','Nhom@5']
        print_table(short_headers, [(r[0],r[1],r[2],r[3],f'{r[4]:.3f}' if r[3]=='OK' else '-',
                    f'{r[6]:.2f}' if r[3]=='OK' else '-', *r[7:12]) for r in rows])
        print('Phan bo mau ngau nhien:', dict(Counter(self.tracks[i]['category'] for i in chosen)))
        metric_headers = ['Metric','Hits','Valid','Rate_valid_percent','Rate_all_percent']
        names = ['Original Hit@1','Original Hit@5','Category Hit@1 (exclude self)','Category Hit@5 (exclude self)']
        if not n:
            if not return_details:
                raise RuntimeError('Tat ca truy van danh gia deu loi; xem log va CSV chi tiet.')
            summary = {'mode':mode, 'seed':seed, 'crop_seconds':crop_seconds if mode=='crop' else None,
                       'database_size':len(self.tracks), 'requested':samples, 'successful':0,
                       'failed':failed, 'coverage_percent':0.0, 'mean_query_ms':None,
                       'median_query_ms':None, 'p95_query_ms':None,
                       'metrics':{name:{'hits':0,'valid_rate_percent':None,'all_rate_percent':0.0} for name in names},
                       'sample_categories':dict(Counter(self.tracks[i]['category'] for i in chosen)),
                       'comments':['Tat ca truy van deu loi; khong the tinh Hit rate tren truy van hop le.']}
            return {'summary':summary, 'details':[dict(zip(headers,r)) for r in rows],
                    'metrics':[dict(zip(metric_headers,(name,0,0,None,0.0))) for name in names]}
        latencies = np.asarray([r[6] for r in ok])
        hits = [sum(r[j] for r in ok) for j in (8,9,10,11)]
        names = ['Original Hit@1','Original Hit@5','Category Hit@1 (exclude self)','Category Hit@5 (exclude self)']
        metrics = [(name, h, n, h/n*100, h/samples*100) for name,h in zip(names,hits)]
        print('\nBANG TONG HOP DANH GIA')
        print(f'Yeu cau: {samples} | Thanh cong: {n} | Loi: {failed} | Coverage: {n/samples*100:.2f}%')
        print(f'Thoi gian truy van TB: {latencies.mean():.3f} ms/luot; median: {np.median(latencies):.3f} ms; P95: {np.percentile(latencies,95):.3f} ms')
        print_table(['Metric','Hits','Valid','Rate_valid_%','Rate_all_%'],
                    [(name,h,count,f'{rate:.2f}',f'{all_rate:.2f}') for name,h,count,rate,all_rate in metrics])
        if out is not None:
            write_csv(out/f'danh_gia_chi_so_{mode}.csv', metric_headers, metrics)
        summary = {'mode':mode,'seed':seed,'crop_seconds':crop_seconds if mode=='crop' else None,
                   'database_size':len(self.tracks),'requested':samples,'successful':n,'failed':failed,
                   'coverage_percent':n/samples*100,'mean_query_ms':float(latencies.mean()),
                   'median_query_ms':float(np.median(latencies)),'p95_query_ms':float(np.percentile(latencies,95)),
                   'metrics':{name:{'hits':h,'valid_rate_percent':rate,'all_rate_percent':all_rate}
                              for name,h,_,rate,all_rate in metrics},
                   'sample_categories':dict(Counter(self.tracks[i]['category'] for i in chosen))}
        comments = [
            f'Tren {n}/{samples} truy van hop le, thoi gian trung binh la {latencies.mean():.3f} ms/luot.',
            f'Tim lai ban goc: Top-1 {hits[0]}/{n} ({hits[0]/n*100:.2f}%), Top-5 {hits[1]}/{n} ({hits[1]/n*100:.2f}%).',
            f'Tim cung nhom (da loai ban goc): Top-1 {hits[2]}/{n} ({hits[2]/n*100:.2f}%), Top-5 {hits[3]}/{n} ({hits[3]/n*100:.2f}%).',
            'Hit@5 tinh khi co it nhat mot ket qua dung trong 5 ket qua; khong phai Precision@5.',
            'Nhan category lay tu thu muc, gom ca nhac cu va the loai; khong phai nhan giai dieu da kiem chung.',
            'Thoi gian gom doc file, tien xu ly/cat, trich xuat, chuan hoa, tinh cosine va xep hang; khong gom nap CSDL, warm-up, in bang/ghi CSV.',
            'Danh gia noi bo: tap truy van duoc lay tu chinh CSDL dung de fit scaler. Khong suy rong thanh do chinh xac tren tap doc lap.',
            (f'Doan cat ngan {crop_seconds:g} giay la bai thu nhan dien doan con cua ban goc; '
             'khac thoi luong voi vector tham chieu. Offset va thoi luong thuc te co trong CSV.' if mode=='crop' else
             'Full-file la bai thu tu khop, diem cao co the do cung file; khong dai dien cho truy van moi.'),
            'Tap mau nho va so luong nhom khong can bang; can them truy van doc lap de danh gia tong quat.',
        ]
        if failed:
            comments.append('Co truy van loi: Rate_valid tinh tren truy van thanh cong; Rate_all tinh loi nhu khong trung.')
        summary['comments'] = comments
        if out is not None:
            (out/f'danh_gia_tong_hop_{mode}.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
            (out/f'nhan_xet_{mode}.txt').write_text('\n'.join(comments)+'\n', encoding='utf-8')
        print('\nNHAN XET')
        for line in comments:
            print('- '+line)
        if return_details:
            return {'summary':summary, 'details':[dict(zip(headers,r)) for r in rows],
                    'metrics':[dict(zip(metric_headers,r)) for r in metrics]}
        return summary

    def evaluate_live(self, samples=20, seed=42, mode='crop', crop_seconds=5.0, progress=None):
        """Ket qua vua tinh trong bo nho, dung chung logic voi file 2 (khong I/O bao cao)."""
        return self.evaluate(None, samples, seed, mode, crop_seconds,
                             progress=progress, return_details=True)
