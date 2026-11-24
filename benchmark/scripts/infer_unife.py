#!/usr/bin/env python3
"""使用 UniFE 独立发布包推理 benchmark 的固定清单。"""
import argparse
import importlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import sys
import time
import tomllib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation import evaluate as benchmark
from evaluation.state import StateDB, Timer, exclusive_lock, metadata_directory
from evaluation.progress import ProgressReporter

CHUNKING_POLICY = {
    'policy': 'single-3-15s-tail-10-15s-v1',
    'minimum_input_samples': 48000,
    'single_pass_limit_samples': 240000,
    'window_samples': 160000,
    'hop_samples': 80000,
    'final_window_min_samples_exclusive': 160000,
    'final_window_max_samples': 240000,
    'short_input_output': 'trim or right-pad to original input length',
}


class UniFEAdapter:
    """复用发布包的 15 秒单段阈值；TSE 使用清单指定的 enrollment。"""

    def __init__(self, args):
        self.args = args
        self.model = None
        self.records = []

    def __call__(self, item):
        if self.model is None:
            if self.args.unife_root is not None:
                root = self.args.unife_root.expanduser().resolve()
                if not (root/'unife/__init__.py').is_file():
                    raise FileNotFoundError(f'不是 UniFE 发布包根目录: {root}')
                sys.path.insert(0, str(root))
            print('加载 UniFE 发布模型……', flush=True)
            runtime = importlib.import_module('unife')
            source_dir = Path(runtime.__file__).resolve().parent
            project_file = source_dir.parent / 'pyproject.toml'
            self.model_identity = {
                'package_version': (tomllib.loads(project_file.read_text()).get('project', {}).get('version')
                                    if project_file.is_file() else None),
                'source_sha256': {path.relative_to(source_dir).as_posix(): benchmark.digest(path)
                                  for path in sorted(source_dir.rglob('*.py'))},
            }
            chunking = importlib.import_module('unife.chunking')
            if (getattr(chunking, 'CHUNKING_POLICY', None) != CHUNKING_POLICY['policy']
                    or getattr(chunking, 'SINGLE_PASS_LIMIT_SAMPLES', None) != 240000
                    or getattr(chunking, 'CHUNK_SAMPLES', None) != 160000
                    or getattr(chunking, 'HOP_SAMPLES', None) != 80000):
                raise RuntimeError('请更新 UniFE 发布包：需支持 3～15 秒单段、长音频 10 秒窗 / 5 秒步长、10～15 秒尾窗及短输入截回原长')
            self.chunking_policy = dict(CHUNKING_POLICY)
            self.model = runtime.UniFE(
                self.args.weights, device=self.args.device, precision=self.args.precision,
            )
        waveform, _ = benchmark.audio(item['input_path'], benchmark.RATE, item['num_samples'])
        enrollment = None
        if item['task'] == 'tse':
            if item['enrollment_path'] is None:
                raise ValueError(f'TSE 缺少 enrollment: {item["id"]}')
            enrollment, _ = benchmark.audio(item['enrollment_path'], benchmark.RATE, 80000)
        started = time.perf_counter()
        result = self.model.enhance(
            waveform, enrollment=enrollment, chunk_batch_size=self.args.chunk_batch_size,
        ).detach().float().cpu().numpy()
        if result.ndim != 1 or not len(result) or not np.isfinite(result).all():
            raise ValueError(f'UniFE 返回无效波形: {item["id"]}')
        generated = len(result)
        required = item['num_samples']
        # 只按已知输入长度处理末尾；不访问 clean、不平移或择优对齐。
        # 单段生成可能受 codec 帧边界、最短输入补零或提前停止影响。
        if generated < required:
            result = np.pad(result, (0, required-generated))
        else:
            result = result[:required]
        elapsed = time.perf_counter()-started
        self.records.append({'id': item['id'], 'task': item['task'],
                             'generated_samples': generated, 'output_samples': required,
                             'tail_trimmed_samples': max(0, generated-required),
                             'tail_padded_samples': max(0, required-generated),
                             'inference_seconds': elapsed})
        print(f'[{len(self.records)}] {item["id"]}: {generated} → {required} samples, '
              f'{elapsed:.2f}s', flush=True)
        return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work-dir', type=Path, required=True, help='evaluate.py prepare 的输出目录')
    p.add_argument('--output-dir', type=Path, required=True, help='本次模型输出目录')
    p.add_argument('--metadata-path', type=Path, help='推理参数记录，默认 output/metadata/<模型名>/inference.json')
    p.add_argument('--unife-root', type=Path, help='含 unife/ 的独立发布包根目录；已安装时可省略')
    p.add_argument('--weights', type=Path, required=True, help='发布权重目录，含 config.json、主模型、特征网络、WavLM 和 codec 权重')
    p.add_argument('--device', default='cpu', help='cpu 或 cuda:0')
    p.add_argument('--precision', choices=('fp32', 'bf16'), default='fp32')
    p.add_argument('--chunk-batch-size', type=int, default=1)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--resume', action='store_true', help='校验配置和音频后恢复推理')
    p.add_argument('--devices', nargs='+', help='多 GPU，例如 cuda:0 cuda:1')
    p.add_argument('--num-shards', type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument('--shard-index', type=int, default=0, help=argparse.SUPPRESS)
    return p


def describe_model(args):
    if args.unife_root is not None:
        args.unife_root = args.unife_root.expanduser().resolve()
        source_dir = args.unife_root/'unife'
    else:
        spec = importlib.util.find_spec('unife')
        if spec is None or spec.origin is None:
            raise ImportError('未找到 UniFE；请提供 --unife-root')
        source_dir = Path(spec.origin).resolve().parent
    if not (source_dir/'__init__.py').is_file():
        raise FileNotFoundError(f'不是 UniFE 发布包: {source_dir}')
    args.weights = args.weights.expanduser().resolve()
    weights = {}
    config_path = args.weights/'config.json'
    if not config_path.is_file():
        raise FileNotFoundError(f'发布权重缺失: {config_path}')
    weight_format = json.loads(config_path.read_text()).get('format_version')
    filenames = ['config.json', 'model.safetensors', 'extractor.safetensors', 'codec.safetensors']
    if weight_format == 2:
        filenames.append('wavlm.safetensors')
    elif weight_format != 1:
        raise ValueError(f'不支持的 UniFE 权重格式: {weight_format}')
    for name in filenames:
        if not (args.weights/name).is_file():
            raise FileNotFoundError(f'发布权重缺失: {args.weights/name}')
        weights[name] = benchmark.digest(args.weights/name)
    project = source_dir.parent/'pyproject.toml'
    version = tomllib.loads(project.read_text()).get('project', {}).get('version') if project.is_file() else None
    model_identity = {'package_version': version,
                      'source_sha256': {path.relative_to(source_dir).as_posix(): benchmark.digest(path)
                                       for path in sorted(source_dir.rglob('*.py'))}}
    versions = {name: importlib.metadata.version(name) for name in
                ('torch', 'torchaudio', 'transformers', 'numpy', 'soundfile', 'safetensors')}
    policy = dict(CHUNKING_POLICY)
    return {'model': 'UniFE', 'model_identity': model_identity, 'weights_sha256': weights,
            'precision': args.precision, 'seed': args.seed, 'threads': args.threads,
            'chunk_batch_size': args.chunk_batch_size, 'chunking_policy': policy,
            'generation': 'greedy; automatic max_steps from input chunk length',
            'length_policy': 'preserve origin; trim tail or right-pad zeros to input samples',
            'output_format': 'mono 16000 Hz FLOAT WAV', 'dependencies': versions,
            'numerics': benchmark.numerical_context(args.device, True)}


def verified_records(args, rows, store):
    result, hashes = [], {}
    for row in rows:
        benchmark.checked_hash(row['input_path'], row['input_sha256'])
        enrollment = row['enrollment_path']
        if enrollment and enrollment not in hashes:
            hashes[enrollment] = benchmark.digest(enrollment)
        record = store.get('inference', row['id'], {'input': row['input_sha256'], 'enrollment': hashes.get(enrollment)})
        path = args.output_dir/row['output_relpath']
        if record and path.is_file() and benchmark.digest(path) == record['output_sha256']:
            result.append(record)
    return result


def parallel_inference(args, descriptor):
    from evaluation.parallel import run_workers, validate_devices
    validate_devices(args.devices)
    _, rows = benchmark.prepared(args.work_dir)
    identity = benchmark.inference_identity(args, benchmark.prepared(args.work_dir)[0])
    directory = metadata_directory(args.output_dir)
    database = directory/'inference.sqlite3'
    if not database.exists() and any(args.output_dir.rglob('*.wav')):
        raise FileExistsError('已有输出没有可校验的进度，请使用新的运行名称')
    with exclusive_lock(directory/'inference_coordinator.lock'), StateDB(database) as store:
        store.bind(identity, resume=args.resume)
        timer = Timer(store, 'elapsed_total')
        status, codes = 'running', []
        try:
            commands = []
            for index, device in enumerate(args.devices):
                command = [sys.executable, str(Path(__file__).resolve()),
                           '--work-dir', str(args.work_dir.resolve()), '--output-dir', str(args.output_dir.resolve()),
                           '--weights', str(args.weights), '--device', device, '--precision', args.precision,
                           '--threads', str(args.threads), '--seed', str(args.seed),
                           '--chunk-batch-size', str(args.chunk_batch_size), '--resume',
                           '--num-shards', str(args.num_shards), '--shard-index', str(index),
                           '--metadata-path', str(directory/'shards'/f'{index:03d}'/'inference.json')]
                if args.unife_root is not None:
                    command += ['--unife-root', str(args.unife_root)]
                commands.append(command)
            reporter = ProgressReporter(database, len(rows), '模型推理', timer=timer)
            codes = run_workers(commands, directory/'logs', on_tick=reporter)
            reporter.finish()
            records = verified_records(args, rows, store)
            status = 'completed' if all(code == 0 for code in codes) and len(records) == len(rows) else 'failed'
            return 0 if status == 'completed' else 2
        except KeyboardInterrupt:
            status = 'interrupted'
            raise
        except BaseException:
            status = 'failed'
            raise
        finally:
            timer.save()
            records = verified_records(args, rows, store)
            args.metadata_path.parent.mkdir(parents=True, exist_ok=True)
            benchmark.dump_json(args.metadata_path, {**args.metadata_base, 'identity': identity,
                                'status': status, 'elapsed_seconds': timer.seconds(),
                                'devices': args.devices, 'num_shards': args.num_shards,
                                'files': records, 'failed': len(rows)-len(records), 'worker_exit_codes': codes})


def main():
    p = parser()
    args = p.parse_args()
    if args.threads < 1 or args.chunk_batch_size < 1 or args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        p.error('线程数、分块批大小和分片参数无效')
    if args.devices:
        from evaluation.parallel import validate_devices
        validate_devices(args.devices)
        args.device = args.devices[0]
        args.num_shards = len(args.devices)
    if args.precision == 'bf16' and not args.device.startswith('cuda'):
        p.error('bf16 仅用于 CUDA，CPU 请使用 fp32')
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    descriptor = describe_model(args)
    if args.devices and len(args.devices) > 1:
        if any(benchmark.numerical_context(device, True) != descriptor['numerics'] for device in args.devices):
            p.error('多 GPU 续跑需使用同型号、相同数值设置的设备')
    args.metadata_path = args.metadata_path or metadata_directory(args.output_dir)/'inference.json'
    args.inference_identity = descriptor
    args.metadata_base = {**descriptor, 'weights': str(args.weights),
                          'unife_root': str(args.unife_root) if args.unife_root else None,
                          'device': args.device}
    args.adapter = None
    if args.devices and len(args.devices) > 1:
        return parallel_inference(args, descriptor)
    benchmark.run(args, infer=UniFEAdapter(args))
    return 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('推理已中断；可用相同参数加 --resume 继续。', file=sys.stderr)
        sys.exit(130)
