#!/usr/bin/env python3
"""一键下载、预处理噪声并按固定清单合成 MultiDistortion_evalset。"""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'scripts'))
from common import check_environment, lock, records, safe_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--download-dir', type=Path, default=ROOT / 'work/downloads')
    parser.add_argument('--source-dir', type=Path, default=ROOT / 'work/sources')
    parser.add_argument('--demand-root', type=Path)
    parser.add_argument('--noisex-root', type=Path)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--download-workers', type=int, default=4)
    parser.add_argument('--skip-download', action='store_true', help='离线复用已有原始噪声或已完成下载')
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--full-replay', action='store_true')
    args = parser.parse_args()
    if min(args.workers, args.download_workers) < 1:
        parser.error('并行数必须为正整数')
    check_environment()
    data = ['--data-dir', str(args.data_dir.resolve())]
    download = ['--download-dir', str(args.download_dir.resolve())]
    synthesis = [sys.executable, str(ROOT / 'scripts/synthesize.py'), *data, '--workers', str(args.workers)]
    if args.full_replay:
        synthesis += ['--full-replay']
    if args.verify_only:
        subprocess.run([*synthesis, '--verify-only'], check=True)
        return
    with lock(args.data_dir.resolve() / '.pipeline.lock'):
        pending = {row['corpus'] for row in records('noise_manifest.jsonl')
                   if not safe_path(args.data_dir, row['file']).is_file()}
        needed = [corpus for corpus, supplied in [('DEMAND', args.demand_root), ('NoiseX92', args.noisex_root)]
                  if supplied is None and corpus in pending]
        if not args.skip_download and needed:
            print('[1/3] 从来源网站下载所需原始噪声', flush=True)
            subprocess.run([sys.executable, str(ROOT / 'scripts/download_noise.py'), *download,
                            '--workers', str(args.download_workers), '--corpora', *needed], check=True)
        else:
            print('[1/3] 复用已有原始噪声或下载缓存', flush=True)
        prepare = [sys.executable, str(ROOT / 'scripts/prepare_noise.py'), *download, *data,
                   '--source-dir', str(args.source_dir.resolve())]
        for flag, value in [('--demand-root', args.demand_root), ('--noisex-root', args.noisex_root)]:
            if value is not None:
                prepare += [flag, str(value.resolve())]
        print('[2/3] 解压、转换并恢复固定的 16 kHz 噪声片段', flush=True)
        subprocess.run(prepare, check=True)
        print('[3/3] 合成并校验 875 对音频', flush=True)
        subprocess.run(synthesis, check=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('构建已中断；再次执行原命令即可校验并复用已完成文件。', file=sys.stderr)
        sys.exit(130)
