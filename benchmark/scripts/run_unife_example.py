#!/usr/bin/env python3
"""UniFE 专用端到端示例：准备输入、模型推理和指标评分。"""
import argparse
import importlib
import importlib.metadata
import json
from pathlib import Path
import re
import sys
import time

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))

from evaluation import evaluate as benchmark
from evaluation.neural_metrics import load_config, fingerprints
from evaluation.parallel import run_workers, validate_devices
from evaluation.state import StateDB, Timer, code_identity, exclusive_lock, metadata_directory
from scripts.dataset_layout import source_path
from scripts.infer_unife import describe_model
from evaluation.progress import progress_message as describe_progress


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--name', required=True, help='运行名，统一用于 work、wav、metadata 和 reports')
    p.add_argument('--unife-root', type=Path)
    p.add_argument('--weights', type=Path, required=True, help='UniFE 发布权重目录')
    p.add_argument('--dataset-dir', type=Path, default=BASE/'dataset')
    p.add_argument('--roots', type=Path)
    p.add_argument('--librispeech-root', type=Path)
    p.add_argument('--enrollment-mode', choices=('provided', 'rebuild'), default='provided',
                   help='Libri2Mix enroll 来源；默认随包音频，rebuild 按 manifest 重建')
    p.add_argument('--enroll-dir', type=Path, help='随包 enroll 的自定义目录，默认 Libri2Mix 数据根下的 enroll/')
    p.add_argument('--datasets', nargs='+', default=['main'],
                   help='main：六套主数据（含 md）；all：另加 WHAM/WHAMR；或指定 md 等数据集 ID')
    p.add_argument('--conditions', nargs='+', help='仅选指定条件，例如 mix_clean mix_both')
    limits = p.add_mutually_exclusive_group()
    limits.add_argument('--limit', type=int, default=0, help='每条件前 N 条，试跑')
    limits.add_argument('--limit-per-dataset', type=int, default=0, help='每数据集合计 N 条，试跑')
    p.add_argument('--devices', nargs='+', default=['cuda:0'], help='例如 cuda:0 cuda:1；无 GPU 使用 cpu')
    p.add_argument('--precision', choices=('fp32', 'bf16'), default='fp32')
    p.add_argument('--chunk-batch-size', type=int, default=1)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--metrics', nargs='+', default=['all'])
    p.add_argument('--model-config', type=Path, default=BASE/'evaluation/models/models.json')
    p.add_argument('--reference-cache', type=Path, default=BASE/'work/cache/references.sqlite3')
    p.add_argument('--resume', action='store_true', help='校验完整运行配置后恢复相同名称的运行')
    p.add_argument('--check-only', action='store_true', help='只预检，不准备数据、不运行模型')
    return p


def preflight(args, selected):
    from packaging.requirements import Requirement
    for line in (BASE/'requirements-eval.txt').read_text().splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        requirement = Requirement(line)
        version = importlib.metadata.version(requirement.name)
        if not requirement.specifier.contains(version, prereleases=True):
            raise ValueError(f'评分环境版本不符：{requirement.name}={version}；需要 {requirement.specifier}')
    for module in ('numpy', 'scipy', 'soundfile', 'torch', 'torchaudio'):
        importlib.import_module(module)
    validate_devices(args.devices)
    if args.precision == 'bf16' and any(not name.startswith('cuda:') for name in args.devices):
        raise ValueError('bf16 仅用于 CUDA')
    if 'lps' in selected:
        from phonemizer.backend import EspeakBackend
        if not EspeakBackend.is_available():
            raise RuntimeError('缺少 eSpeak-NG 共享库；安装方法见 METRICS.md')
    _, pairs = benchmark.selected_pairs(args)
    args.progress_total = len(pairs)
    roots = benchmark.data_roots(args)
    for pair in pairs:
        for kind in ('input', 'reference'):
            path = source_path(roots[pair['dataset']], pair['dataset'], pair[kind+'_relpath'])
            if not path.is_file():
                raise FileNotFoundError(f'数据缺失: {path}；先按 README 获取对应数据')
    benchmark.enrollment_source(args, roots, pairs, benchmark.enroll_tables(['libri2mix'])
                                if any(pair['dataset'] == 'libri2mix' for pair in pairs) else {})
    config = load_config(args.model_config, selected)
    model = describe_model(args)
    print('资源路径检查通过，正在核对模型权重内容……', flush=True)
    metric_hashes = fingerprints(config)
    print(f'预检通过：{len(pairs)} 条输入，固定依赖、数据、模型路径和设备可用。', flush=True)
    return model, metric_hashes


def command_base(args):
    command = [sys.executable, str(BASE/'evaluation/evaluate.py'), 'prepare',
               '--work-dir', str(args.work_dir), '--dataset-dir', str(args.dataset_dir.resolve()),
               '--datasets', *args.datasets, '--enrollment-mode', args.enrollment_mode]
    if args.conditions:
        command += ['--conditions', *args.conditions]
    for flag, value in (('--roots', args.roots), ('--librispeech-root', args.librispeech_root),
                        ('--enroll-dir', args.enroll_dir)):
        if value is not None:
            command += [flag, str(value.resolve())]
    if args.limit:
        command += ['--limit', str(args.limit)]
    if args.limit_per_dataset:
        command += ['--limit-per-dataset', str(args.limit_per_dataset)]
    if args.resume:
        command += ['--resume']
    return command


def inference_commands(args):
    command = [sys.executable, str(BASE/'scripts/infer_unife.py'),
               '--work-dir', str(args.work_dir), '--output-dir', str(args.output_dir),
               '--weights', str(args.weights.resolve()), '--devices', *args.devices,
               '--precision', args.precision, '--chunk-batch-size', str(args.chunk_batch_size),
               '--seed', str(args.seed), '--threads', str(args.threads)]
    if args.unife_root:
        command += ['--unife-root', str(args.unife_root.resolve())]
    if args.resume:
        command += ['--resume']
    return [command]


def score_command(args):
    command = [sys.executable, str(BASE/'evaluation/evaluate.py'), 'score',
               '--work-dir', str(args.work_dir), '--output-dir', str(args.output_dir),
               '--report-dir', str(args.report_dir), '--devices', *args.devices,
               '--workers', str(args.workers), '--torch-threads', str(args.threads),
               '--metrics', *args.metrics, '--model-config', str(args.model_config.resolve()),
               '--reference-cache', str(args.reference_cache.resolve())]
    if args.resume:
        command += ['--resume']
    return command


def progress_message(args, stage):
    path = {'准备输入': args.work_dir/'preparation.sqlite3',
            '模型推理': args.metadata_dir/'inference.sqlite3',
            '指标评分': args.report_dir/'progress.sqlite3'}[stage]
    return describe_progress(path, args.progress_total, stage, benchmark.select_metrics(args.metrics))


def finish_report(args, timer, status, error=None):
    path = args.report_dir/'summary.json'
    if path.is_file():
        summary = json.loads(path.read_text())
    else:
        summary = benchmark.aggregate([], diagnostic=bool(args.limit or args.limit_per_dataset),
                                      selected=benchmark.select_metrics(args.metrics))
        summary.update(pipeline_only=True, scoring_complete=False,
                       run_mode=benchmark.run_mode({'datasets': benchmark.selected_pairs(args)[0],
                           'conditions': args.conditions,
                           'limit_per_condition': args.limit, 'limit_per_dataset': args.limit_per_dataset},
                           benchmark.select_metrics(args.metrics)))
    summary['scoring_elapsed_seconds'] = summary.get('scoring_elapsed_seconds', summary.get('total_elapsed_seconds', 0))
    summary.update(total_elapsed_seconds=timer.seconds(), status=status, elapsed_scope='pipeline')
    if not summary.get('scoring_complete'):
        summary['main_complete'] = False
        summary['main_score_complete'] = False
        summary['final_score'] = None
    if error:
        summary['run_error'] = error
    else:
        summary.pop('run_error', None)
    benchmark.write_overview(args.report_dir, summary)


def reset_report_for_resume(args, timer):
    """校验开始时更新报告状态，确保结果与本轮输出一致。"""
    if not (args.report_dir/'summary.json').is_file():
        return
    selected = benchmark.select_metrics(args.metrics)
    summary = benchmark.aggregate([], diagnostic=bool(args.limit or args.limit_per_dataset), selected=selected)
    summary.update(pipeline_only=not (args.report_dir/'progress.sqlite3').is_file(),
                   scoring_complete=False, status='running', total_elapsed_seconds=timer.seconds(),
                   run_mode=benchmark.run_mode({'datasets': benchmark.selected_pairs(args)[0],
                       'conditions': args.conditions,
                       'limit_per_condition': args.limit, 'limit_per_dataset': args.limit_per_dataset}, selected))
    benchmark.write_overview(args.report_dir, summary)


def main():
    started = time.perf_counter()
    p = parser()
    args = p.parse_args()
    if not re.fullmatch(r'[\w][\w.-]{0,95}', args.name) or args.name in ('.', '..'):
        p.error('--name 使用字母、数字、下划线、点或连字符，不含目录分隔符')
    if min(args.workers, args.threads, args.chunk_batch_size) < 1 or min(args.limit, args.limit_per_dataset) < 0:
        p.error('线程、进程及批大小须为正整数，样本限制须非负')
    args.device = args.devices[0]
    args.work_dir = BASE/'work'/args.name
    args.output_dir = BASE/'output/wav'/args.name
    args.metadata_dir = metadata_directory(args.output_dir)
    args.report_dir = BASE/'output/reports'/args.name
    selected = benchmark.select_metrics(args.metrics)
    print('正在预检固定环境、数据路径和 GPU……', flush=True)
    model, metric_hashes = preflight(args, selected)
    if args.check_only:
        return 0
    database = args.metadata_dir/'pipeline.sqlite3'
    if not database.is_file() and (args.work_dir.exists() or args.output_dir.exists() or args.report_dir.exists()):
        raise FileExistsError('运行名称已被已有目录占用，且没有 UniFE 串联示例的记录；请使用新名称')
    identity = {'name': args.name, 'model': model, 'metrics': list(selected),
                'metric_models': metric_hashes, 'num_shards': len(args.devices),
                'data': {'datasets': args.datasets, 'limit': args.limit,
                         'conditions': args.conditions,
                         'enrollment_mode': args.enrollment_mode,
                         'enroll_dir': str(args.enroll_dir.resolve()) if args.enroll_dir else None,
                         'limit_per_dataset': args.limit_per_dataset,
                         'roots': {key: str(value) for key, value in benchmark.data_roots(args).items()},
                         'librispeech_root': str(args.librispeech_root.resolve()) if args.librispeech_root else None},
                'seed': args.seed, 'threads': args.threads,
                'code': code_identity([Path(__file__), BASE/'scripts/infer_unife.py',
                                       BASE/'evaluation/evaluate.py', BASE/'evaluation/neural_metrics.py',
                                       BASE/'evaluation/metric_definitions.py', BASE/'scripts/model_data.py',
                                       BASE/'scripts/dataset_layout.py',
                                       BASE/'scripts/enrollment.py',
                                       BASE/'evaluation/progress.py',
                                       BASE/'evaluation/state.py', BASE/'evaluation/parallel.py'])}
    with exclusive_lock(BASE/'work/.locks'/f'{args.name}.lock'), StateDB(database) as store:
        store.bind(identity, resume=args.resume)
        timer = Timer(store)
        timer.started = started
        status, error = 'running', None
        try:
            reset_report_for_resume(args, timer)
            for stage_number, (stage, commands) in enumerate((('准备输入', [command_base(args)]),
                                    ('模型推理', inference_commands(args)),
                                    ('指标评分', [score_command(args)])), 1):
                print(f'[{stage_number}/3] 开始{stage}；日志位于 {args.metadata_dir/"pipeline_logs"/stage}', flush=True)
                last_print = [time.perf_counter()-5]

                def tick():
                    timer.save()
                    if time.perf_counter()-last_print[0] >= 5:
                        elapsed = int(time.perf_counter()-stage_started)
                        print(f'[{stage_number}/3] {progress_message(args, stage)}；本阶段 {elapsed//60:02d}:{elapsed%60:02d}', flush=True)
                        last_print[0] = time.perf_counter()

                stage_started = time.perf_counter()
                codes = run_workers(commands, args.metadata_dir/'pipeline_logs'/stage, on_tick=tick)
                print(f'[{stage_number}/3] {progress_message(args, stage)}', flush=True)
                if any(code != 0 for code in codes):
                    status = 'interrupted' if 130 in codes else 'failed'
                    error = f'{stage}未成功结束；退出码 {codes}，请查看对应日志和逐文件错误。'
                    return 130 if status == 'interrupted' else 2
            status = 'completed'
            print(f'评测完成：{args.report_dir/"report.md"}', flush=True)
            return 0
        except KeyboardInterrupt:
            status = 'interrupted'
            raise
        except BaseException as exc:
            status, error = 'failed', f'{type(exc).__name__}: {exc}'
            raise
        finally:
            timer.save()
            store.set_metadata('status', status)
            finish_report(args, timer, status, error)


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print('运行已中断；使用相同命令加 --resume 继续。', file=sys.stderr)
        sys.exit(130)
    except (ValueError, OSError, KeyError, ImportError, RuntimeError) as exc:
        print(f'错误: {exc}', file=sys.stderr)
        sys.exit(2)
