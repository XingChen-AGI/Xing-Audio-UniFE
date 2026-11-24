#!/usr/bin/env python3
"""固定清单的准备、模型接入、旁路基线和独立评分。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import importlib
import importlib.metadata
from itertools import zip_longest
import json
import math
import multiprocessing
import os
from pathlib import Path
import platform
import random
import sys
import time
import warnings

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_name, '1')

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from scripts.dataset_layout import DATASET_NAMES, source_path, output_relpath
from scripts.enrollment import provided_path, validate_enrollment, rebuild_enrollment, copy_enrollment

from evaluation.metric_definitions import (REQUIRED_METRICS, NEURAL_METRICS, LOWER_IS_BETTER,
                                          SCORING_PROTOCOL, ASR_SETTINGS, llr, metric_value, asr_counts, apply_neural_result)
from evaluation.state import StateDB, Timer, code_identity, exclusive_lock, fingerprint, metadata_directory
from evaluation.progress import ProgressReporter

PROTOCOL = 'unife-offline-16k-v2'
PAIR_LIST_SHA256 = '8af812de551684b2306a760cbfded376fa66e23c0d82d8b0ff85120857ec5e60'
RATE = 16000
MAIN = ('libri2mix', 'ears_wham', 'ears_reverb', 'plc22', 'plc24', 'md')
OPTIONAL = ('wham', 'whamr')
COUNTS = {
    'libri2mix': {'mix_single': 3000, 'mix_clean': 3000, 'mix_both': 3000},
    'ears_wham': {'denoise': 886}, 'ears_reverb': {'dereverb': 886},
    'plc22': {'plc': 966}, 'plc24': {'plc': 800},
    'md': {condition: 125 for condition in ('denoising', 'dereverberation', 'interference',
                                          'bandwidth_limitation', 'clipping', 'packet_loss', 'combined')},
    'wham': {'mix_single': 3000, 'mix_clean': 3000, 'mix_both': 3000},
    'whamr': {'denoise_dereverb': 3000, 'dereverb': 3000,
              'mix_clean_reverb': 3000, 'mix_both_reverb': 3000},
}
TASK_NAMES = {
    'mix_single': '语音去噪',
    'mix_clean': '目标说话人提取',
    'mix_both': '带噪目标说话人提取',
    'denoise': '语音去噪',
    'dereverb': '语音去混响',
    'plc': '语音丢包补偿',
    'denoise_dereverb': '去噪与去混响',
    'mix_clean_reverb': '目标说话人提取与去混响',
    'mix_both_reverb': '带噪目标说话人提取与去混响',
    'denoising': '语音去噪',
    'dereverberation': '语音去混响',
    'interference': '干扰说话人抑制',
    'bandwidth_limitation': '语音带宽恢复',
    'clipping': '语音削波修复',
    'packet_loss': '语音丢包补偿',
    'combined': '联合失真修复',
}
AUX_METRICS = ('si_sdr', 'si_sdri', 'input_pesq_wb', 'input_stoi', 'input_si_sdr')
METRICS = REQUIRED_METRICS + AUX_METRICS
ENROLL_HASHES = {
    'libri2mix_mix_clean': 'c78208a00bad79f1525db6bbf7cc10bb41d807e443fddcae3955bb890fc6e9c5',
    'libri2mix_mix_both': '14bc86b520b58b4f9f26117e5049a4d2cdb41da9b8a844226b70bf1ad74d98be',
    'wham_mix_clean': 'b48ede0a69e081e25da64c0f55bcfb0a164b29274dbd2263197e8c0dcac43bc1',
    'wham_mix_both': 'ea35f875c7e452a38fa1ba9fcd168a7d5a79f3b8b513b73fc4a5d004ebc37aea',
    'whamr_mix_clean_reverb': '8d04746fd8ad27895b31d91c3dccc75cc199d7919987093ad254f36b8dc998a9',
    'whamr_mix_both_reverb': '693cba3981dc55f2344865ed9225018859723a77962056e1d6e59e807d898046',
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def checked_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f'文件指纹不符: {path}')


def dump_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def dump_jsonl(path, rows):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n')
    temporary.replace(path)


def frozen_pairs():
    path = BASE / 'dataset/metadata/pairs.csv'
    checked_hash(path, PAIR_LIST_SHA256)
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        row['id'] = f"{row['dataset']}/{row['condition']}/{row['file']}"
    return rows


def audio(path, rate=None, frames=None):
    x, sr = sf.read(path, dtype='float32')
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError(f'音频必须为非空、有限值单声道: {path}')
    if rate is not None and sr != rate:
        raise ValueError(f'采样率应为 {rate}，实际 {sr}: {path}')
    if frames is not None and len(x) != frames:
        raise ValueError(f'长度应为 {frames}，实际 {len(x)}: {path}')
    return x, sr


def canonical(x, sr):
    if sr == RATE:
        return x
    factor = math.gcd(sr, RATE)
    return resample_poly(x, RATE // factor, sr // factor,
                         window=('kaiser', 5.0), padtype='constant').astype(np.float32)


def data_roots(args):
    d = args.dataset_dir.resolve()
    roots = {key: d/name for key, name in DATASET_NAMES.items()}
    roots['md'] = roots['md'] / 'data'
    if args.roots:
        config = json.loads(args.roots.read_text())
        if set(config) - set(roots):
            raise ValueError('roots 配置包含未知数据集')
        for name, value in config.items():
            p = Path(value).expanduser()
            roots[name] = (p if p.is_absolute() else args.roots.resolve().parent / p).resolve()
    return roots


def enroll_tables(selected):
    result = {}
    for key, sha in ENROLL_HASHES.items():
        if not any(key.startswith(ds + '_') for ds in selected):
            continue
        path = BASE / 'dataset/metadata/enrollment' / (key + '.csv')
        checked_hash(path, sha)
        with path.open(newline='') as f:
            result[key] = {r['mixture_id']: r for r in csv.DictReader(f)}
    return result


def enrollment_source(args, roots, candidates, tables):
    """只检查当前清单实际使用的 Libri2Mix TSE enrollment。"""
    entries = [tables['libri2mix_'+row['condition']][Path(row['file']).stem]
               for row in candidates if row['dataset'] == 'libri2mix'
               and 'libri2mix_'+row['condition'] in tables]
    if not entries:
        return None
    mode = getattr(args, 'enrollment_mode', 'provided')
    if mode == 'provided':
        directory = (getattr(args, 'enroll_dir', None) or roots['libri2mix']/'enroll').expanduser().resolve()
        verified = set()
        for entry in entries:
            path = provided_path(directory, entry)
            key = (path, entry['saved_enroll_pcm16_sha256'])
            if key not in verified:
                validate_enrollment(path, entry)
                verified.add(key)
    elif mode == 'rebuild':
        if args.librispeech_root is None:
            raise ValueError('重建 enroll 需要 --librispeech-root，指向包含 test-clean/ 的目录')
        directory = args.librispeech_root.expanduser().resolve()
        for relative in {entry['enroll_source_relpath'] for entry in entries}:
            if not (directory/relative).is_file():
                raise FileNotFoundError(directory/relative)
    else:
        raise ValueError('enrollment-mode 只能为 provided 或 rebuild')
    return {'mode': mode, 'directory': str(directory)}


def selected_pairs(args):
    selected = list(MAIN) if args.datasets == ['main'] else list(MAIN + OPTIONAL) if args.datasets == ['all'] else args.datasets
    if not selected or set(selected) - set(COUNTS) or len(selected) != len(set(selected)):
        raise ValueError('--datasets 使用 main、all 或不重复的数据集名称列表')
    candidates = [r for r in frozen_pairs() if r['dataset'] in selected]
    conditions = getattr(args, 'conditions', None)
    if conditions:
        available = {condition for dataset in selected for condition in COUNTS[dataset]}
        if len(conditions) != len(set(conditions)) or set(conditions) - available:
            raise ValueError('--conditions 必须为所选数据集中的不重复条件名称')
        candidates = [row for row in candidates if row['condition'] in conditions]
        if any(not any(row['dataset'] == dataset for row in candidates) for dataset in selected):
            raise ValueError('--conditions 必须在每个所选数据集中至少匹配一个条件')
    per_dataset = getattr(args, 'limit_per_dataset', 0)
    if per_dataset:
        selected_ids = set()
        for dataset in selected:
            groups = [[r for r in candidates if r['dataset'] == dataset and r['condition'] == condition]
                      for condition in COUNTS[dataset]]
            chosen = (row for batch in zip_longest(*groups) for row in batch if row is not None)
            for _, pair in zip(range(per_dataset), chosen):
                selected_ids.add(pair['id'])
        candidates = [r for r in candidates if r['id'] in selected_ids]
    if args.limit:
        counts = {}
        limited = []
        for row in candidates:
            key = row['dataset'], row['condition']
            counts[key] = counts.get(key, 0)+1
            if counts[key] <= args.limit:
                limited.append(row)
        candidates = limited
    return selected, candidates


def prepare(args):
    args.work_dir.parent.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(args.work_dir.parent/(args.work_dir.name+'.prepare.lock')):
        return _prepare(args)


def write_float_wav(path, waveform):
    # libsndfile 的 FLOAT WAV 默认 PEAK 块可能带当前时间；固定文件头便于重建与续跑校验。
    from scipy.io import wavfile
    wavfile.write(str(path), RATE, np.asarray(waveform, dtype='<f4'))


def _prepare(args):
    selected, candidates = selected_pairs(args)
    roots = data_roots(args)
    tables = enroll_tables(selected)
    per_dataset = getattr(args, 'limit_per_dataset', 0)
    rows, inputs, seen, enroll_cache, verified = [], [], {}, {}, set()
    # Preflight before materializing inputs.
    for ds in selected:
        if not roots[ds].is_dir():
            hint = '；先运行 python dataset/MultiDistortion_evalset/build.py --workers 8' if ds == 'md' else ''
            raise FileNotFoundError(f'{ds} 数据根不存在: {roots[ds]}{hint}')
    for pair in candidates:
        if pair['dataset'] == 'md' and not source_path(roots['md'], 'md', pair['input_relpath']).is_file():
            raise FileNotFoundError('MD 数据尚未构建完整；先运行 python dataset/MultiDistortion_evalset/build.py --workers 8')
    enroll_source = enrollment_source(args, roots, candidates, tables)
    resume = getattr(args, 'resume', False)
    database = args.work_dir/'preparation.sqlite3'
    if args.work_dir.exists() and (not resume or not database.is_file()):
        raise FileExistsError('准备目录已存在；仅带有新格式运行记录的目录可用 --resume 续跑')
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with StateDB(database) as store:
        store.bind({'protocol': PROTOCOL, 'pairs': PAIR_LIST_SHA256,
                    'selected_ids': fingerprint([r['id'] for r in candidates]),
                    'datasets': selected, 'limit': args.limit, 'limit_per_dataset': per_dataset,
                    'roots': {key: str(roots[key]) for key in selected},
                    'librispeech_root': str(args.librispeech_root.resolve()) if args.librispeech_root else None,
                    'enrollment_source': enroll_source,
                    'code': code_identity([Path(__file__), BASE/'scripts/dataset_layout.py',
                                           BASE/'scripts/enrollment.py', BASE/'evaluation/state.py']),
                    'environment': environment_versions(())}, resume=resume)
        timer = Timer(store)
        for pair in candidates:
            ds, cond = pair['dataset'], pair['condition']
            key = (ds, cond)
            seen[key] = seen.get(key, 0) + 1
            if args.limit and seen[key] > args.limit:
                continue
            paths = {}
            for kind, sha_key in [('input', 'input_sha256'), ('reference', 'reference_sha256')]:
                p = source_path(roots[ds], ds, pair[kind + '_relpath'])
                if p not in verified:
                    checked_hash(p, pair[sha_key])
                    verified.add(p)
                paths[kind] = p
            sr, frames = int(pair['source_sample_rate']), int(pair['source_frames'])
            saved = store.get('prepared', pair['id'], {})
            if saved is not None:
                previous = saved['row']
                if Path(previous['input_path']).is_file() and digest(previous['input_path']) == previous['input_sha256']:
                    enrollment = previous['enrollment_path']
                    if enrollment is None or (Path(enrollment).is_file() and digest(enrollment) == saved['enrollment_sha256']):
                        rows.append(previous)
                        inputs.append({key: value for key, value in previous.items()
                                       if key not in ('input_sha256', 'source_input_path', 'reference_path')})
                        continue
            x, _ = audio(paths['input'], sr, frames)
            audio(paths['reference'], sr, frames)
            x = canonical(x, sr)
            dest = args.work_dir.resolve() / 'audio' / pair['id']
            dest.parent.mkdir(parents=True, exist_ok=True)
            write_float_wav(dest, x)
            public = {'id': pair['id'], 'dataset': ds, 'condition': cond,
                      'language': pair['language'],
                      'task': 'tse' if ds + '_' + cond in tables else 'restoration',
                      'input_path': str(dest), 'sample_rate': RATE, 'num_samples': len(x),
                      'output_relpath': output_relpath(pair), 'enrollment_path': None}
            table = tables.get(ds + '_' + cond)
            if table is not None:
                entry = table[Path(pair['file']).stem]
                use_provided = ds == 'libri2mix' and enroll_source['mode'] == 'provided'
                source_root = Path(enroll_source['directory']) if ds == 'libri2mix' else roots[ds]
                source = (provided_path(source_root, entry) if use_provided else
                          source_root/entry['enroll_source_relpath'] if ds == 'libri2mix' else
                          source_path(source_root, ds, entry['enroll_source_relpath']))
                cache_key = (str(source), entry['start_sample'], entry['end_sample'])
                if cache_key not in enroll_cache:
                    enrollment = args.work_dir.resolve() / 'enrollment' / ds / (entry['saved_enroll_pcm16_sha256'] + '.wav')
                    if use_provided:
                        copy_enrollment(source, enrollment, entry)
                    else:
                        rebuild_enrollment(source, enrollment, entry)
                    enroll_cache[cache_key] = str(enrollment)
                public['enrollment_path'] = enroll_cache[cache_key]
            rows.append({**public, 'input_sha256': digest(dest),
                         'source_input_path': str(paths['input']), 'reference_path': str(paths['reference'])})
            inputs.append(public)
            store.put('prepared', pair['id'], {}, {'row': rows[-1],
                      'enrollment_sha256': digest(public['enrollment_path']) if public['enrollment_path'] else None})
            timer.save()
        dump_jsonl(args.work_dir / 'inputs.jsonl', inputs)
        dump_jsonl(args.work_dir / 'scoring.jsonl', rows)
        dump_json(args.work_dir / 'preparation.json', {
            'protocol': PROTOCOL, 'pair_list_sha256': PAIR_LIST_SHA256,
            'datasets': selected, 'limit_per_condition': args.limit,
            'conditions': getattr(args, 'conditions', None),
            'enrollment_source': enroll_source,
            'limit_per_dataset': per_dataset,
            'count': len(rows), 'scoring_sha256': digest(args.work_dir / 'scoring.jsonl'),
            'elapsed_seconds': timer.seconds(),
        })
        timer.save()
        print(f'已准备 {len(rows)} 条输入: {args.work_dir / "inputs.jsonl"}', flush=True)


def prepared(work):
    info = json.loads((work / 'preparation.json').read_text())
    if info['protocol'] != PROTOCOL or info['pair_list_sha256'] != PAIR_LIST_SHA256:
        raise ValueError('准备目录的协议或固定清单版本不符')
    checked_hash(work / 'scoring.jsonl', info['scoring_sha256'])
    rows = [json.loads(line) for line in (work / 'scoring.jsonl').read_text().splitlines()]
    pairs = {r['id']: r for r in frozen_pairs()}
    ids = [r['id'] for r in rows]
    if not rows or len(ids) != len(set(ids)):
        raise ValueError('清单为空或有重复 ID')
    tables = enroll_tables({r['dataset'] for r in rows})
    verified_enrollments = set()
    for row in rows:
        pair = pairs[row['id']]
        if row['dataset'] != pair['dataset'] or row['condition'] != pair['condition'] or row['output_relpath'] not in (row['id'], output_relpath(pair)):
            raise ValueError(f'清单身份不符: {row["id"]}')
        if row.get('language') != pair['language']:
            raise ValueError(f'清单语言不符: {row["id"]}')
        expected = math.ceil(int(pair['source_frames']) * RATE / int(pair['source_sample_rate']))
        if row['num_samples'] != expected or row['sample_rate'] != RATE:
            raise ValueError(f'清单音频规格不符: {row["id"]}')
        table = tables.get(row['dataset'] + '_' + row['condition'])
        if (row['task'] == 'tse') != (table is not None):
            raise ValueError(f'清单任务不符: {row["id"]}')
        if table is not None:
            entry = table[Path(pair['file']).stem]
            enrollment = row['enrollment_path']
            key = (enrollment, entry['saved_enroll_pcm16_sha256'])
            if key not in verified_enrollments:
                audio(enrollment, RATE, 80000)
                if sf.info(enrollment).subtype != 'PCM_16':
                    raise ValueError(f'enrollment 必须为 PCM16: {enrollment}')
                pcm, _ = sf.read(enrollment, dtype='int16')
                if hashlib.sha256(np.asarray(pcm, dtype='<i2').tobytes()).hexdigest() != key[1]:
                    raise ValueError(f'enrollment 与固定 CSV 不符: {enrollment}')
                verified_enrollments.add(key)
        elif row['enrollment_path'] is not None:
            raise ValueError(f'非 TSE 任务不应附带 enrollment: {row["id"]}')
        row['_pair'] = pair
    return info, rows


def inference_identity(args, info):
    model = getattr(args, 'inference_identity', None)
    if model is None and args.adapter:
        module, function = args.adapter.split(':', 1)
        sys.path.insert(0, str(Path.cwd()))
        spec = importlib.util.find_spec(module)
        model = {'adapter': args.adapter, 'model_id': getattr(args, 'model_id', None),
                 'adapter_source': digest(spec.origin) if spec and spec.origin else None}
        if getattr(args, 'resume', False) and not model['model_id']:
            raise ValueError('自定义适配器续跑需 --model-id，明确绑定模型权重和推理配置版本')
    return {'protocol': PROTOCOL, 'manifest': info['scoring_sha256'],
            'model': model or {'name': 'identity'},
            'seed': getattr(args, 'seed', 0), 'num_shards': getattr(args, 'num_shards', 1),
            'device_type': str(getattr(args, 'device', 'cpu')).split(':')[0],
            'environment': environment_versions(()),
            'code': code_identity([Path(__file__), BASE/'evaluation/state.py', BASE/'scripts/model_data.py'])}


def seed_item(seed, item_id):
    seed = (seed + int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16)) % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    if 'torch' in sys.modules:
        sys.modules['torch'].manual_seed(seed)


def run(args, infer=None):
    info, all_rows = prepared(args.work_dir)
    shards, index = getattr(args, 'num_shards', 1), getattr(args, 'shard_index', 0)
    if shards < 1 or not 0 <= index < shards:
        raise ValueError('分片参数无效')
    rows = all_rows[index::shards]
    public_fields = ('id', 'dataset', 'condition', 'task', 'input_path', 'sample_rate',
                     'num_samples', 'output_relpath', 'enrollment_path')
    metadata_path = getattr(args, 'metadata_path', None) or metadata_directory(args.output_dir)/'inference.json'
    database = metadata_directory(args.output_dir)/'inference.sqlite3'
    resume = getattr(args, 'resume', False)
    if not database.exists() and any(args.output_dir.rglob('*.wav')):
        raise FileExistsError('已有音频缺少可校验的推理进度记录，请使用新的输出目录')
    identity = inference_identity(args, info)
    with exclusive_lock(database.parent/f'inference_{index:03d}.lock'), StateDB(database) as store:
        store.bind(identity, resume=resume)
        if args.adapter:
            module, func = args.adapter.split(':', 1)
            sys.path.insert(0, str(Path.cwd()))
            os.environ['BENCHMARK_DEVICE'] = getattr(args, 'device', 'cpu')
            infer = getattr(importlib.import_module(module), func)
        timer = Timer(store, f'elapsed/shard_{index}')
        status, records = 'running', []
        try:
            enrollment_hashes = {}
            for number, row in enumerate(rows, 1):
                checked_hash(row['input_path'], row['input_sha256'])
                enrollment = row['enrollment_path']
                if enrollment and enrollment not in enrollment_hashes:
                    enrollment_hashes[enrollment] = digest(enrollment)
                context = {'input': row['input_sha256'], 'enrollment': enrollment_hashes.get(enrollment)}
                destination = args.output_dir / row['output_relpath']
                saved = store.get('inference', row['id'], context)
                if saved is not None and destination.is_file() and digest(destination) == saved['output_sha256']:
                    records.append(saved)
                    continue
                seed_item(getattr(args, 'seed', 0), row['id'])
                started = time.perf_counter()
                result = (audio(row['input_path'], RATE, row['num_samples'])[0] if infer is None else
                          infer({key: row[key] for key in public_fields}))
                result = np.asarray(result)
                if result.ndim != 1 or len(result) != row['num_samples'] or not np.isfinite(result).all():
                    raise ValueError(f'模型输出必须为等长、有限值的一维波形: {row["id"]}')
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_name(destination.name+f'.{os.getpid()}.tmp')
                write_float_wav(temporary, result)
                output_hash = digest(temporary)
                temporary.replace(destination)
                model_record = (infer.records[-1] if infer is not None and getattr(infer, 'records', None) else {})
                record = {'id': row['id'], 'task': row['task'],
                          'inference_seconds': time.perf_counter()-started,
                          **model_record, 'output_sha256': output_hash}
                store.put('inference', row['id'], context, record)
                records.append(record)
                timer.save()
                if number % 100 == 0:
                    print(f'推理分片 {index}: {number}/{len(rows)}', flush=True)
            status = 'completed'
        except KeyboardInterrupt:
            status = 'interrupted'
            raise
        except BaseException:
            status = 'failed'
            raise
        finally:
            timer.save()
            metadata_path.parent.mkdir(parents=True, exist_ok=True)
            dump_json(metadata_path, {**getattr(args, 'metadata_base', {}),
                      'identity': identity, 'status': status, 'elapsed_seconds': timer.seconds(),
                      'num_shards': shards, 'shard_index': index, 'files': records})
        print(f'已输出并校验 {len(rows)} 条音频: {args.output_dir}', flush=True)
        return records


def si_sdr(reference, estimate):
    r = reference.astype(np.float64) - np.mean(reference, dtype=np.float64)
    e = estimate.astype(np.float64) - np.mean(estimate, dtype=np.float64)
    power = np.dot(r, r)
    if power <= 1e-20:
        raise ValueError('参考音频无有效能量')
    if np.dot(e, e) <= 1e-20:
        return -80.0
    projected = np.dot(e, r) / power * r
    ratio = np.dot(projected, projected) / max(np.dot(e-projected, e-projected), 1e-30)
    return float(np.clip(10 * np.log10(max(ratio, 1e-30)), -80, 80))


def validated_audio(row, output_dir, expected_hash=None):
    pair = row['_pair']
    checked_hash(row['source_input_path'], pair['input_sha256'])
    checked_hash(row['reference_path'], pair['reference_sha256'])
    sr, frames = int(pair['source_sample_rate']), int(pair['source_frames'])
    raw_input, _ = audio(row['source_input_path'], sr, frames)
    raw_ref, _ = audio(row['reference_path'], sr, frames)
    degraded, reference = canonical(raw_input, sr), canonical(raw_ref, sr)
    checked_hash(row['input_path'], row['input_sha256'])
    model_input, _ = audio(row['input_path'], RATE, row['num_samples'])
    if not np.array_equal(degraded, model_input):
        raise ValueError('准备输入与固定原始数据的 16 kHz 表示不符')
    path = Path(output_dir) / row['output_relpath']
    if sf.info(path).format not in ('WAV', 'WAVEX', 'RF64'):
        raise ValueError(f'输出必须为 WAV 文件: {path}')
    enhanced, _ = audio(path, RATE, row['num_samples'])
    output_hash = digest(path)
    if expected_hash is not None and output_hash != expected_hash:
        raise ValueError('评分过程中输出音频发生修改')
    return reference, enhanced, degraded, output_hash


def read_neural_pair(row, output_dir, output_hash):
    reference, enhanced, _, _ = validated_audio(row, output_dir, output_hash)
    return reference, enhanced


_BASIC_STORES = {}


def apply_pesq_fallbacks(result):
    """有效音频的 PESQ 计算异常按 1 计分，保留原始原因。"""
    if result.get('audio_error'):
        return
    for metric in ('pesq_wb', 'input_pesq_wb'):
        reason = result.get('metric_errors', {}).pop(metric, None)
        if reason is not None:
            result[metric] = 1.0
            result.setdefault('metric_fallbacks', {})[metric] = {'value': 1.0, 'reason': reason}


def apply_lps_fallback(result):
    """LPS 参考音素为空时记 0 分，其他异常保留失败原因。"""
    reason = result.get('metric_errors', {}).get('lps', '')
    if not result.get('audio_error') and '参考音素串为空' in reason:
        result['metric_errors'].pop('lps')
        result['lps'] = 0.0
        result.setdefault('metric_fallbacks', {})['lps'] = {'value': 0.0, 'reason': reason}


def score_one(job):
    row, output_dir = job[:2]
    selected = job[2] if len(job) > 2 else ('pesq_wb', 'stoi')
    progress = None
    if len(job) > 3:
        key = os.getpid(), str(job[3])
        if key not in _BASIC_STORES:
            _BASIC_STORES[key] = StateDB(job[3])
        progress = _BASIC_STORES[key]
    result = empty_result(row)
    try:
        reference, enhanced, degraded, output_hash = validated_audio(row, output_dir)
        result['output_sha256'] = output_hash
        if progress:
            saved = progress.get('basic', row['id'], output_hash)
            if saved is not None:
                return saved
    except Exception as exc:
        result['audio_error'] = result['error'] = f'{type(exc).__name__}: {exc}'
        if progress:
            progress.put('basic', row['id'], None, result, success=False)
        return result
    functions = {'si_sdr': lambda: si_sdr(reference, enhanced),
                 'input_si_sdr': lambda: si_sdr(reference, degraded)}
    if 'pesq_wb' in selected:
        from pesq import pesq
        functions.update(pesq_wb=lambda: pesq(RATE, reference, enhanced, 'wb'),
                         input_pesq_wb=lambda: pesq(RATE, reference, degraded, 'wb'))
    if 'stoi' in selected:
        from pystoi import stoi
        functions.update(stoi=lambda: stoi(reference, enhanced, RATE, extended=False),
                         input_stoi=lambda: stoi(reference, degraded, RATE, extended=False))
    if 'llr' in selected:
        functions['llr'] = lambda: llr(reference, enhanced)
    for key, function in functions.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', RuntimeWarning)
                value = float(function())
            if not math.isfinite(value):
                raise ValueError('指标出现非有限值')
            result[key] = value
        except Exception as exc:
            result['metric_errors'][key] = f'{type(exc).__name__}: {exc}'
    if result['si_sdr'] is not None and result['input_si_sdr'] is not None:
        result['si_sdri'] = result['si_sdr'] - result['input_si_sdr']
    apply_pesq_fallbacks(result)
    result['error'] = json.dumps(result['metric_errors'], ensure_ascii=False) if result['metric_errors'] else None
    if progress:
        progress.put('basic', row['id'], result['output_sha256'], result, success=result['error'] is None)
    return result


def aggregate_asr(results):
    """按样本语言确定词/字单位，再累计计数得到统一 WER/CER。"""
    totals = dict.fromkeys(('N', 'S', 'D', 'I'), 0)
    for result in results:
        if metric_value(result, 'wer') is None:
            continue
        counts = asr_counts(result)
        if counts is None or counts['N'] <= 0:
            continue
        for key in totals:
            totals[key] += counts[key]
    rate = (totals['S'] + totals['D'] + totals['I']) / totals['N'] if totals['N'] else None
    return {'wer_cer': rate, 'asr_counts': totals}


def aggregate(results, diagnostic=False, selected=REQUIRED_METRICS):
    conditions, datasets = {}, {}
    for ds, counts in COUNTS.items():
        for cond, expected in counts.items():
            subset = [r for r in results if r['dataset'] == ds and r['condition'] == cond]
            if not subset:
                continue
            valid = [r for r in subset if r['error'] is None and all(metric_value(r, k) is not None for k in selected)]
            def metric_valid(row, metric):
                unknown_error = row.get('error') is not None and not row.get('metric_errors')
                return (not row.get('audio_error') and not unknown_error and metric_value(row, metric) is not None
                        and not row.get('metric_errors', {}).get(metric))

            conditions[f'{ds}/{cond}'] = {
                'expected': expected, 'total': len(subset), 'valid': len(valid),
                'complete': len(subset) == expected and len(valid) == expected,
                'metric_complete': {key: len(subset) == expected and all(metric_valid(r, key) for r in subset)
                                    for key in METRICS},
                **aggregate_asr(subset),
                **{k: float(np.mean([r[k] for r in subset if r.get(k) is not None]))
                   if any(r.get(k) is not None for r in subset) else None for k in METRICS},
            }
            conditions[f'{ds}/{cond}']['cer'] = None
            for kind, unit in (('wer', 'words'), ('cer', 'characters')):
                rate_rows = [r for r in subset if r.get(kind) is not None
                             and r.get(kind+'_reference_'+unit, 0) > 0]
                if rate_rows:
                    units = sum(r[kind+'_reference_'+unit] for r in rate_rows)
                    errors = sum(r[kind+'_errors'] for r in rate_rows)
                    conditions[f'{ds}/{cond}'].update({kind: errors/units,
                                                       kind+'_reference_'+unit: units, kind+'_errors': errors})
        group = [conditions.get(f'{ds}/{cond}') for cond in counts]
        if any(g is not None for g in group):
            complete = all(g is not None and g['complete'] for g in group) and not diagnostic
            complete = complete and set(REQUIRED_METRICS) <= set(selected)
            metric_complete = {key: not diagnostic and all(g is not None and g['metric_complete'][key]
                                                           for g in group) for key in METRICS}
            score_complete = metric_complete['pesq_wb'] and set(REQUIRED_METRICS) <= set(selected)
            datasets[ds] = {'complete': complete,
                            'score_complete': score_complete, 'metric_complete': metric_complete,
                            **aggregate_asr([r for r in results if r['dataset'] == ds]),
                            **{k: float(np.mean([g[k] for g in group if g[k] is not None]))
                               if metric_complete[k] and any(g[k] is not None for g in group) else None for k in METRICS},
                            'cer': float(np.mean([g['cer'] for g in group if g and g['cer'] is not None]))
                            if metric_complete['wer'] and any(g and g['cer'] is not None for g in group) else None}
    eligible = all(ds in datasets and datasets[ds]['complete'] for ds in MAIN)
    score_eligible = all(ds in datasets and datasets[ds]['score_complete'] for ds in MAIN)
    return {
        'protocol': PROTOCOL, 'scoring_protocol': SCORING_PROTOCOL, 'diagnostic': diagnostic,
        'metrics': list(selected), 'required_metrics': list(REQUIRED_METRICS),
        'metric_directions': {k: 'lower' if k in (*LOWER_IS_BETTER, 'cer', 'wer_cer') else 'higher' for k in (*METRICS, 'cer', 'wer_cer')},
        'asr_languages': sorted({r.get('language', 'en') for r in results}),
        'final_score_metric': 'dataset_macro_PESQ_WB', 'higher_is_better': True,
        'main_complete': eligible,
        'main_score_complete': score_eligible,
        'final_score': float(np.mean([datasets[d]['pesq_wb'] for d in MAIN])) if score_eligible else None,
        'main_macro_metrics': {k: float(np.mean([datasets[d][k] for d in MAIN]))
                               if score_eligible and all(datasets[d]['metric_complete'][k]
                                                         and datasets[d][k] is not None for d in MAIN)
                               else None for k in METRICS},
        'optional_scores': {d: datasets[d]['pesq_wb'] if datasets[d]['score_complete'] else None
                            for d in OPTIONAL if d in datasets},
        'total': len(results), 'failed': sum(r['error'] is not None for r in results),
        'conditions': conditions, 'datasets': datasets,
    }


def environment_versions(metrics):
    """只记录使用的依赖；缺失的元数据不影响评分报告保存。"""
    packages = {'numpy', 'scipy', 'soundfile'}
    for metric, package in (('pesq_wb', 'pesq'), ('stoi', 'pystoi')):
        if metric in metrics:
            packages.add(package)
    neural = set(metrics) & set(NEURAL_METRICS)
    if neural:
        packages.add('torch')
    if 'dnsmos_ovrl' in neural:
        packages.add('onnxruntime')
    if 'utmos' in neural:
        packages.add('torchaudio')
    if neural & {'wer', 'speechbert_f1', 'lps', 'speaker_sim'}:
        packages.update(('transformers', 'huggingface-hub', 'tokenizers', 'safetensors'))
    if 'lps' in neural:
        packages.add('phonemizer')
    if 'wer' in neural:
        packages.add('sentencepiece')
    versions = {'python': platform.python_version(), 'libsndfile': sf.__libsndfile_version__}
    for package in sorted(packages):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def run_mode(info, selected):
    datasets = info.get('datasets', ())
    required_conditions = {condition for dataset in datasets for condition in COUNTS[dataset]}
    conditions = info.get('conditions')
    full = (not info.get('limit_per_condition', 0) and not info.get('limit_per_dataset', 0)
            and set(MAIN) <= set(datasets)
            and (not conditions or required_conditions <= set(conditions))
            and set(REQUIRED_METRICS) <= set(selected))
    return 'full' if full else 'trial'


def write_report(args, info, results, selected, model_hashes, details,
                 scoring_complete=True, completed_metrics=()):
    """每个指标阶段保存一次；中途失败的运行不会产生有效总分。"""
    for result in results:
        apply_pesq_fallbacks(result)
        apply_lps_fallback(result)
        result['error'] = result['audio_error'] or (
            json.dumps(result['metric_errors'], ensure_ascii=False) if result['metric_errors'] else None)
    summary = aggregate(results, diagnostic=bool(info['limit_per_condition'] or info.get('limit_per_dataset', 0)), selected=selected)
    summary['scoring_complete'] = scoring_complete
    summary['run_mode'] = run_mode(info, selected)
    summary['status'] = getattr(args, '_report_status', None) or (
        ('failed' if summary['failed'] else 'completed') if scoring_complete else 'running')
    timer = getattr(args, '_timer', None)
    summary['total_elapsed_seconds'] = timer.seconds() if timer is not None else 0.0
    summary['completed_metrics'] = list(completed_metrics)
    if not scoring_complete:
        summary['provisional_score'] = summary['final_score']
        summary['main_complete'] = False
        summary['main_score_complete'] = False
        summary['final_score'] = None
        summary['main_macro_metrics'] = {key: None for key in METRICS}
        for value in summary['datasets'].values():
            value['complete'] = False
            value['score_complete'] = False
        summary['optional_scores'] = {key: None for key in summary['optional_scores']}
    if 'wer' in selected:
        summary['asr_settings'] = dict(ASR_SETTINGS)
    summary['model_fingerprints'] = model_hashes
    summary['wer_reference'] = ('Whisper large-v3 clean ASR; fixed language per sample; '
                                'en: WER (MD: NFKC/casefold + word regex; other data: EnglishTextNormalizer); '
                                'zh: CER (NFKC/casefold + alphanumeric characters, no word segmentation); '
                                'WER/CER: pooled sum(S+D+I)/sum(N), en words and zh characters')
    summary['device'] = args.device
    dump_jsonl(args.report_dir / 'metric_details.jsonl', details)
    summary['pair_list_sha256'] = PAIR_LIST_SHA256
    summary['scoring_manifest_sha256'] = info['scoring_sha256']
    summary['environment'] = environment_versions(selected)
    dump_jsonl(args.report_dir / 'per_file.jsonl', results)
    write_per_file_csv(args.report_dir, results)
    write_overview(args.report_dir, summary)
    if scoring_complete:
        print(f"评测完成；失败: {summary['failed']}; 报告: {args.report_dir}")
    return summary


def write_per_file_csv(report_dir, results):
    report_dir = Path(report_dir)
    csv_temporary = report_dir / 'per_file.csv.tmp'
    with csv_temporary.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['id', 'dataset', 'condition', 'language', 'asr_metric', 'WER/CER', *METRICS[1:],
                                             'N', 'S', 'D', 'I', 'output_sha256', 'error', 'metric_fallbacks'])
        writer.writeheader()
        for row in results:
            exported = {**row, 'WER/CER': metric_value(row, 'wer'), **(asr_counts(row) or {})}
            writer.writerow({key: json.dumps(exported.get(key, {}), ensure_ascii=False) if key == 'metric_fallbacks'
                             else exported.get(key) for key in writer.fieldnames})
    csv_temporary.replace(report_dir / 'per_file.csv')


def write_overview(report_dir, summary, *, write_summary=True):
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    display = [('wer_cer', 'WER/CER ↓'), ('pesq_wb', 'PESQ-WB ↑'), ('stoi', 'STOI ↑'), ('llr', 'LLR ↓'),
               ('dnsmos_ovrl', 'DNSMOS OVRL ↑'), ('utmos', 'UTMOS ↑'), ('speechbert_f1', 'SpeechBERT-F1 ↑'),
               ('lps', 'LPS ↑'), ('speaker_sim', 'Speaker-sim ↑')]
    mode = '试跑' if summary.get('run_mode') == 'trial' else '完整评测'
    status = {'running': '运行中', 'completed': '完成', 'interrupted': '中断', 'failed': '存在失败'}[summary['status']]
    seconds = max(0, round(summary.get('total_elapsed_seconds', 0)))
    duration = f'{seconds//3600:02d}:{seconds%3600//60:02d}:{seconds%60:02d}'
    lines = ['# 评测结果', '', f'**{mode}｜{status}**', '',
             f'总耗时：{duration}；失败数量：{summary["failed"]}', '', f"数据协议：`{summary['protocol']}`；评分协议：`{summary.get('scoring_protocol', SCORING_PROTOCOL)}`", '',
             '| 任务名称 | 条件 | 有效 / 应有 | ' + ' | '.join(label for _, label in display) + ' |',
             '| --- | --- | --- | ' + ' | '.join(['---']*len(display)) + ' |']
    for key, value in summary.get('conditions', {}).items():
        formatted = [f'{value[k]:.4f}' if value.get(k) is not None else '—' for k,_ in display]
        task = TASK_NAMES.get(key.rsplit('/', 1)[-1], '—')
        lines.append(f"| {task} | {key} | {value['valid']} / {value['expected']} | " + ' | '.join(formatted) + ' |')
    if summary.get('run_error'):
        lines.extend(['', f"运行错误：{summary['run_error']}"])
    lines.extend(['', 'WER/CER：英文按词、中文按字计算 N/S/D/I，按累计 (S+D+I)/N 汇总；参考为 clean 的 Whisper large-v3 转写。',
                  '', 'PESQ 计算失败按 1 分、LPS 空参考按 0 分计入；条目及原因见逐条结果的 `metric_fallbacks`。'])
    report_temporary = report_dir / 'report.md.tmp'
    report_temporary.write_text('\n'.join(lines) + '\n')
    report_temporary.replace(report_dir / 'report.md')
    # 最后更新完成状态，避免其他结果尚未写完时先出现有效总分。
    if write_summary:
        dump_json(report_dir / 'summary.json', summary)



def select_metrics(names):
    aliases = {'pesq': 'pesq_wb', 'dnsmos': 'dnsmos_ovrl', 'dnsmos_ovl': 'dnsmos_ovrl',
               'speechbert': 'speechbert_f1', 'speaker_similarity': 'speaker_sim'}
    selected = REQUIRED_METRICS if names == ['all'] else ('pesq_wb', 'stoi', 'llr') if names == ['core'] else tuple(
        aliases.get(k.lower().replace('-', '_'), k.lower().replace('-', '_')) for k in names)
    if not selected or set(selected)-set(REQUIRED_METRICS) or len(selected) != len(set(selected)):
        raise ValueError('--metrics 使用 all、core 或不重复的九项指标名称')
    return tuple(metric for metric in REQUIRED_METRICS if metric in selected)


def numerical_context(device, neural):
    if not neural:
        return {'device': 'cpu'}
    import torch
    context = {'device': torch.device(device).type, 'cuda': torch.version.cuda,
               'cudnn': torch.backends.cudnn.version(),
               'matmul_precision': torch.get_float32_matmul_precision(),
               'matmul_tf32': torch.backends.cuda.matmul.allow_tf32,
               'cudnn_tf32': torch.backends.cudnn.allow_tf32}
    if context['device'] == 'cuda' and torch.cuda.is_available():
        context['gpu'] = torch.cuda.get_device_name(torch.device(device))
    return context


def empty_result(row):
    return {'id': row['id'], 'dataset': row['dataset'], 'condition': row['condition'],
            'language': row.get('language', 'en'), 'cer': None,
            'asr_metric': 'cer' if row.get('language') == 'zh' else 'wer',
            **{key: None for key in METRICS}, 'metric_errors': {}, 'audio_error': None, 'error': None}


def restore_results(rows, progress, selected, output_dir, completed=False):
    basic = progress.all('basic')
    results, details = [], []
    for row in rows:
        result = basic.get(row['id'], empty_result(row))
        path = output_dir/row['output_relpath']
        if result.get('output_sha256') and (not path.is_file() or digest(path) != result['output_sha256']):
            result = empty_result(row)
            result['audio_error'] = '输出内容已改变，尚未完成重新评分'
        for metric in selected:
            if metric not in NEURAL_METRICS or not result.get('output_sha256'):
                continue
            saved = progress.get('metric/'+metric, row['id'], result['output_sha256'], successful_only=False)
            if saved is None:
                continue
            if 'error' in saved:
                result['metric_errors'][metric] = saved['error']
            else:
                apply_neural_result(result, metric, saved['value'], saved['detail'])
                if saved['detail'].get('fallback_reason'):
                    result.setdefault('metric_fallbacks', {})[metric] = {
                        'value': saved['value'], 'reason': saved['detail']['fallback_reason']}
                details.append({'id': row['id'], 'metric': metric, **saved['detail']})
        if completed and not result['audio_error']:
            for metric in selected:
                if metric_value(result, metric) is None and metric not in result['metric_errors']:
                    result['metric_errors'][metric] = '未取得该指标结果'
        result['error'] = result['audio_error'] or (
            json.dumps(result['metric_errors'], ensure_ascii=False) if result['metric_errors'] else None)
        results.append(result)
    return results, details


def score_worker_command(args, report_dir, device, index, shards, progress_path):
    command = [sys.executable, str(Path(__file__).resolve()), 'score',
               '--work-dir', str(args.work_dir.resolve()), '--output-dir', str(args.output_dir.resolve()),
               '--report-dir', str(report_dir), '--device', device, '--workers', str(args.workers),
               '--torch-threads', str(args.torch_threads), '--metrics', *args.metrics,
               '--model-config', str(args.model_config.resolve()), '--resume',
               '--shard-index', str(index), '--num-shards', str(shards),
               '--progress-path', str(progress_path)]
    if getattr(args, 'reference_cache', None):
        command += ['--reference-cache', str(args.reference_cache.resolve())]
    if getattr(args, 'no_reference_cache', False):
        command += ['--no-reference-cache']
    return command


def evaluate(args):
    selected = select_metrics(args.metrics)
    neural = [metric for metric in selected if metric in NEURAL_METRICS]
    if 'wer' in selected:
        # cuBLAS 配置必须在本进程首次执行 CUDA 运算之前设置，并由子进程继承。
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ASR_SETTINGS['cublas_workspace_config']
    devices = getattr(args, 'devices', None)
    if devices:
        from evaluation.parallel import validate_devices
        validate_devices(devices)
        args.device = devices[0]
    shards = len(devices) if devices and len(devices) > 1 else getattr(args, 'num_shards', 1)
    index = getattr(args, 'shard_index', 0)
    if shards < 1 or not 0 <= index < shards:
        raise ValueError('评分分片参数无效')
    for metric, module in [('pesq_wb', 'pesq'), ('stoi', 'pystoi')]:
        if metric in selected:
            importlib.import_module(module)
    model_config, model_hashes = {}, {}
    if neural:
        from evaluation.neural_metrics import load_config, fingerprints
        import torch
        torch.set_num_threads(args.torch_threads)
        model_config = load_config(args.model_config, neural)
        model_hashes = fingerprints(model_config)
    info, all_rows = prepared(args.work_dir)
    parallel = bool(devices and len(devices) > 1)
    rows = all_rows if parallel else all_rows[index::shards]
    progress_path = getattr(args, 'progress_path', None) or args.report_dir/'progress.sqlite3'
    resume = getattr(args, 'resume', False)
    if args.report_dir.exists() and (not resume or not Path(progress_path).is_file()):
        overview = args.report_dir/'summary.json'
        pipeline_only = (resume and overview.is_file() and json.loads(overview.read_text()).get('pipeline_only')
                         and {path.name for path in args.report_dir.iterdir()} <= {'summary.json', 'report.md'})
        if not pipeline_only:
            raise FileExistsError('报告目录已存在；使用 --resume 继续有新格式进度记录的运行')
    args.report_dir.mkdir(parents=True, exist_ok=True)
    code = code_identity([Path(__file__), BASE/'evaluation/neural_metrics.py',
                          BASE/'evaluation/metric_definitions.py', BASE/'evaluation/state.py'])
    context = numerical_context(args.device, neural)
    if parallel and neural:
        if any(numerical_context(device, neural) != context for device in devices):
            raise ValueError('为保证缓存和续跑可比，多 GPU 评分需使用相同型号和数值设置的设备')
    if 'wer' in selected:
        context['asr'] = dict(ASR_SETTINGS)
    identity = {'protocol': PROTOCOL, 'scoring_protocol': SCORING_PROTOCOL,
                'manifest': info['scoring_sha256'], 'metrics': list(selected),
                'model_fingerprints': model_hashes, 'environment': environment_versions(selected),
                'numerics': context, 'torch_threads': args.torch_threads,
                'output_dir': str(args.output_dir.resolve()), 'code': code, 'num_shards': shards}
    lock_path = args.report_dir/'score.lock'
    with exclusive_lock(lock_path), StateDB(progress_path) as progress:
        progress.bind(identity, resume=resume)
        timer_key = 'elapsed_seconds' if parallel or shards == 1 else f'elapsed/shard_{index}'
        args._timer = Timer(progress, timer_key)
        args._report_status = 'running'
        expected = {row['output_relpath'] for row in all_rows}
        actual = {path.relative_to(args.output_dir).as_posix() for path in args.output_dir.rglob('*')
                  if path.is_file() and path.suffix.lower() in ('.wav', '.flac')}
        missing, extra = sorted(expected-actual), sorted(actual-expected)
        missing_main = [row['output_relpath'] for row in all_rows
                        if row['dataset'] in MAIN and row['output_relpath'] in missing]
        if missing_main or extra:
            results = [empty_result(row) for row in rows]
            for result in results:
                result['audio_error'] = '输出集合与固定清单不符'
            args._report_status = 'failed'
            summary = write_report(args, info, results, selected, model_hashes, [], scoring_complete=False)
            summary.update(missing=missing, extra=extra, run_error='输出集合与固定清单不符')
            write_overview(args.report_dir, summary)
            args._timer.save()
            return 2
        results, details = restore_results(rows, progress, selected, args.output_dir)
        completed_metrics = ()
        write_report(args, info, results, selected, model_hashes, details, scoring_complete=False)
        try:
            if parallel:
                from evaluation.parallel import run_workers
                commands = [score_worker_command(args, args.report_dir.resolve()/'shards'/f'{part:03d}',
                                                device, part, shards, Path(progress_path).resolve())
                            for part, device in enumerate(devices)]
                for part in range(shards):
                    (args.report_dir/'shards'/f'{part:03d}'/'summary.json').unlink(missing_ok=True)
                reporter = ProgressReporter(progress_path, len(all_rows), '指标评分', metrics=selected, timer=args._timer)
                codes = run_workers(commands, args.report_dir/'logs', on_tick=reporter)
                reporter.finish()
                complete = all((args.report_dir/'shards'/f'{part:03d}'/'summary.json').is_file() and
                               json.loads((args.report_dir/'shards'/f'{part:03d}'/'summary.json').read_text()).get('scoring_complete')
                               for part in range(shards))
                results, details = restore_results(rows, progress, selected, args.output_dir, completed=complete)
                if not complete or any(code != 0 for code in codes):
                    args._report_status = 'failed'
                else:
                    args._report_status = 'failed' if any(result['error'] for result in results) else 'completed'
                summary = write_report(args, info, results, selected, model_hashes, details,
                                       scoring_complete=complete, completed_metrics=selected if complete else ())
                if any(code not in (0, 2) for code in codes) or not complete:
                    summary['main_complete'] = False
                    summary['main_score_complete'] = False
                    summary['final_score'] = None
                    summary['run_error'] = f'评分分片未正常结束：{codes}；请查看 logs/ 下的分片日志并续跑。'
                    write_overview(args.report_dir, summary)
                return 0 if complete and not summary['failed'] and args._report_status == 'completed' else 2
            jobs = [(row, str(args.output_dir.resolve()), selected, str(progress_path)) for row in rows]
            results = []
            if args.workers == 1:
                iterator = map(score_one, jobs)
                for result in iterator:
                    results.append(result)
            else:
                with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
                    for number, result in enumerate(pool.map(score_one, jobs, chunksize=4), 1):
                        results.append(result)
                        if number % 100 == 0:
                            args._timer.save()
                            print(f'基础指标: {number}/{len(rows)}', flush=True)
            completed_basic = tuple(metric for metric in selected if metric not in NEURAL_METRICS)
            completed_metrics = completed_basic
            write_report(args, info, results, selected, model_hashes, [], scoring_complete=False,
                         completed_metrics=completed_basic)
            if neural:
                from evaluation.neural_metrics import augment_results, MODEL_KEYS
                reference_path = None if getattr(args, 'no_reference_cache', False) else (
                    getattr(args, 'reference_cache', None) or BASE/'work/cache/references.sqlite3')
                cache_identity = {metric: {'model': {key: model_hashes[key] for key in MODEL_KEYS[metric]},
                                           'environment': environment_versions(REQUIRED_METRICS),
                                           'numerics': context, 'torch_threads': args.torch_threads,
                                           'implementation': code}
                                  for metric in ('wer', 'lps', 'speaker_sim') if metric in selected}

                def checkpoint(current_details, completed_neural):
                    nonlocal completed_metrics
                    completed_metrics = completed_basic + completed_neural
                    args._timer.save()
                    write_report(args, info, results, selected, model_hashes, current_details,
                                 scoring_complete=False, completed_metrics=completed_metrics)

                details = augment_results(rows, results, args.output_dir.resolve(), selected, model_config,
                                          args.device, read_neural_pair, checkpoint=checkpoint,
                                          progress=progress, reference_cache=reference_path,
                                          reference_identity=cache_identity)
            args._report_status = None
            summary = write_report(args, info, results, selected, model_hashes, details,
                                   completed_metrics=selected)
            return 2 if summary['failed'] else 0
        except BaseException as exc:
            results, details = restore_results(rows, progress, selected, args.output_dir)
            args._report_status = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
            summary = write_report(args, info, results, selected, model_hashes, details,
                                   scoring_complete=False, completed_metrics=completed_metrics)
            if not isinstance(exc, KeyboardInterrupt):
                summary['run_error'] = f'{type(exc).__name__}: {exc}'
                write_overview(args.report_dir, summary)
            raise
        finally:
            args._timer.save()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    prep = sub.add_parser('prepare', help='核验固定数据，生成统一输入与 enrollment')
    prep.add_argument('--dataset-dir', type=Path, default=BASE / 'dataset')
    prep.add_argument('--roots', type=Path, help='覆盖数据根的 JSON；相对路径基于该配置文件目录')
    prep.add_argument('--librispeech-root', type=Path, help='rebuild 模式所需的 LibriSpeech 根目录')
    prep.add_argument('--enrollment-mode', choices=('provided', 'rebuild'), default='provided',
                      help='Libri2Mix enroll 来源；默认使用随包音频，rebuild 按 manifest 重建')
    prep.add_argument('--enroll-dir', type=Path, help='provided 模式的 enroll 目录，默认 Libri2Mix 数据根下的 enroll/')
    prep.add_argument('--datasets', nargs='+', default=['main'],
                      help='main：六套主数据（含 md）；all：另加 WHAM/WHAMR；或指定 md 等数据集 ID')
    prep.add_argument('--conditions', nargs='+', help='仅选指定条件，例如 mix_clean mix_both')
    limits = prep.add_mutually_exclusive_group()
    limits.add_argument('--limit', type=int, default=0, help='每条件前 N 条；仅诊断，不生成总分')
    limits.add_argument('--limit-per-dataset', type=int, default=0,
                        help='每数据集合计 N 条，按条件轮流取样；仅诊断，不生成总分')
    prep.add_argument('--work-dir', type=Path, required=True)
    prep.add_argument('--resume', action='store_true', help='校验并恢复未完成的数据准备')
    for name in ('identity', 'run'):
        runner = sub.add_parser(name, help='旁路基线' if name == 'identity' else '调用自定义模型适配器')
        runner.add_argument('--work-dir', type=Path, required=True)
        runner.add_argument('--output-dir', type=Path, required=True)
        runner.add_argument('--resume', action='store_true', help='校验输入和输出后复用已完成条目')
        runner.add_argument('--model-id', help='自定义模型权重及推理配置的稳定版本标识；适配器续跑时必需')
        runner.add_argument('--seed', type=int, default=0)
        runner.add_argument('--device', default='cpu', help='适配器可通过 BENCHMARK_DEVICE 读取该设备')
        runner.add_argument('--num-shards', type=int, default=1)
        runner.add_argument('--shard-index', type=int, default=0)
        runner.add_argument('--metadata-path', type=Path)
        if name == 'run':
            runner.add_argument('--adapter', required=True, help='Python 模块:函数，例如 my_adapter:enhance')
        else:
            runner.set_defaults(adapter=None)
    scoring = sub.add_parser('score', help='严格校验输出并评分')
    scoring.add_argument('--work-dir', type=Path, required=True)
    scoring.add_argument('--output-dir', type=Path, required=True)
    scoring.add_argument('--report-dir', type=Path, required=True)
    scoring.add_argument('--workers', type=int, default=4, help='基础指标 CPU 并行数')
    scoring.add_argument('--metrics', nargs='+', default=['all'], help='默认九项全部；core 为 PESQ-WB/STOI/LLR 调试')
    scoring.add_argument('--model-config', type=Path, default=BASE/'evaluation/models/models.json')
    scoring.add_argument('--device', default='cpu', help='深度模型计算设备，例如 cpu 或 cuda:0')
    scoring.add_argument('--torch-threads', type=int, default=4)
    scoring.add_argument('--resume', action='store_true', help='校验配置和输出后恢复逐文件指标进度')
    scoring.add_argument('--devices', nargs='+', help='多 GPU 评分，例如 cuda:0 cuda:1')
    scoring.add_argument('--reference-cache', type=Path, help='共享 clean 转写、音素及说话人向量缓存')
    scoring.add_argument('--no-reference-cache', action='store_true', help='禁用参考缓存，用于独立对照验证')
    scoring.add_argument('--num-shards', type=int, default=1, help=argparse.SUPPRESS)
    scoring.add_argument('--shard-index', type=int, default=0, help=argparse.SUPPRESS)
    scoring.add_argument('--progress-path', type=Path, help=argparse.SUPPRESS)
    return p


def main():
    args = parser().parse_args()
    if (getattr(args, 'limit', 0) < 0 or getattr(args, 'limit_per_dataset', 0) < 0
            or getattr(args, 'workers', 1) < 1 or getattr(args, 'torch_threads', 1) < 1):
        raise ValueError('样本限制必须非负，workers 和 torch-threads 必须为正')
    if args.command == 'prepare':
        prepare(args)
    elif args.command in ('identity', 'run'):
        run(args)
    else:
        return evaluate(args)
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, OSError, KeyError, ImportError) as exc:
        print(f'错误: {exc}', file=sys.stderr)
        sys.exit(2)
    except KeyboardInterrupt:
        print('运行已中断；可使用相同参数加 --resume 继续。', file=sys.stderr)
        sys.exit(130)
