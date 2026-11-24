#!/usr/bin/env python3
"""安装固定素材并合成、校验 875 对 MultiDistortion_evalset 音频。"""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path

from common import (DEFAULT_DATA, METADATA, PACKAGE, atomic_copy, check_environment, digest,
                    lock, records, safe_path)


def install_materials(data_dir):
    items = records('materials.jsonl')
    for index, item in enumerate(items, 1):
        source = safe_path(PACKAGE / 'materials', item['file'])
        destination = safe_path(data_dir, item['file'])
        atomic_copy(source, destination, item['sha256'])
        if index % 200 == 0 or index == len(items):
            print(f'随包素材 {index}/{len(items)}', flush=True)
    for source_name, destination_name in [('manifest.jsonl', 'metadata.jsonl'),
                                          ('clean_manifest.jsonl', 'clean_manifest.jsonl'),
                                          ('degradation_config.json', 'degradation_config.json')]:
        source = METADATA / source_name
        atomic_copy(source, data_dir / destination_name, digest(source))
    from renderer import CONDITIONS, save_manifests
    rows = records('manifest.jsonl')
    for row in rows:
        safe_path(data_dir, row['noisy_file'])
        safe_path(data_dir, row['clean_file'])
        if not row.get('target_recipe'):
            source = safe_path(data_dir, 'clean/' + Path(row['clean_file']).name)
            atomic_copy(source, safe_path(data_dir, row['clean_file']), row['clean_file_sha256'])
    save_manifests(data_dir, rows)


def verify(data_dir, full_replay):
    from renderer import verify as verify_dataset
    # 详细结果留在本地 data/verification.json，终端只显示与使用有关的摘要。
    with redirect_stdout(io.StringIO()):
        verify_dataset(argparse.Namespace(root=data_dir, full_replay=full_replay))
    summary = json.loads((data_dir / 'verification.json').read_text())
    print(f'验证通过：{summary["clean_count"]} 条干声，{summary["target_count"]} 对样本，'
          f'{summary["early_target_count"]} 条早期混响目标；全部为 16 kHz 单声道 PCM16。', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--full-replay', action='store_true', help='验证时逐条重新计算全部输入，而非分层抽样')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers 必须为正整数')
    check_environment()
    args.data_dir = args.data_dir.resolve()
    with lock(args.data_dir / '.dataset.lock'):
        if not args.verify_only:
            install_materials(args.data_dir)
            from renderer import render, verify_asset
            for asset in records('noise_manifest.jsonl'):
                try:
                    verify_asset(args.data_dir, asset)
                except FileNotFoundError as exc:
                    raise FileNotFoundError('尚未准备全部外部噪声；先运行 build.py 或 prepare_noise.py。') from exc
            render(argparse.Namespace(root=args.data_dir, manifest=None, output_dir=None,
                                      conditions=None, limit=None, workers=args.workers, overwrite=False))
        verify(args.data_dir, args.full_replay)
    print(f'评测数据位置: {args.data_dir}', flush=True)


if __name__ == '__main__':
    main()
