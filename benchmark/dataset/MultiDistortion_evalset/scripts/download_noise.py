#!/usr/bin/env python3
"""从官方下载固定 MD 配方所需的 DEMAND ZIP 和 NoiseX92 MAT。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import time
from threading import Event
import urllib.error
import urllib.request

from common import DEFAULT_WORK, METADATA, digest, lock, safe_path


def resources(corpora):
    values = json.loads((METADATA / 'downloads.json').read_text())['resources']
    return [row for row in values if row['corpus'] in corpora]


def valid(path, record):
    if not path.is_file():
        return False
    if 'size' in record and path.stat().st_size != record['size']:
        return False
    if record.get('checksum'):
        algorithm, expected = record['checksum'].split(':', 1)
        return digest(path, algorithm) == expected
    receipt = path.with_suffix(path.suffix + '.complete.json')
    if not receipt.is_file():
        return False
    try:
        saved = json.loads(receipt.read_text())
        return saved['url'] == record['url'] and saved['sha256'] == digest(path)
    except (ValueError, KeyError):
        return False


def download(record, directory, stop=None):
    if stop is not None and stop.is_set():
        raise InterruptedError('下载已取消')
    path = safe_path(directory, record['corpus'] + '/' + record['filename'])
    with lock(path.with_suffix(path.suffix + '.lock')):
        return download_locked(record, directory, stop)


def download_locked(record, directory, stop=None):
    path = safe_path(directory, record['corpus'] + '/' + record['filename'])
    path.parent.mkdir(parents=True, exist_ok=True)
    if valid(path, record):
        print(f'复用下载: {record["corpus"]}/{path.name}', flush=True)
        return path
    if path.exists():
        raise ValueError(f'下载文件损坏或来源未记录，请移走该文件后重试: {path}')
    partial = path.with_suffix(path.suffix + '.part')
    opener = urllib.request.build_opener()
    for attempt in range(3):
        if stop is not None and stop.is_set():
            raise InterruptedError('下载已取消')
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {'User-Agent': 'UniFE-MultiDistortion/1.0', 'Accept-Encoding': 'identity'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        print(f'下载: {record["corpus"]}/{path.name}，已有 {offset / 1e6:.1f} MB', flush=True)
        try:
            request = urllib.request.Request(record['url'], headers=headers)
            with opener.open(request, timeout=60) as response:
                append = offset > 0 and response.status == 206
                if append and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                    raise ValueError('下载服务器返回了错误的续传起点')
                if response.status not in (200, 206):
                    raise ValueError(f'下载服务器返回异常状态: {response.status}')
                response_length = response.headers.get('Content-Length')
                expected_total = ((offset if append else 0) + int(response_length)
                                  if response_length is not None else None)
                last_print = time.monotonic()
                with partial.open('ab' if append else 'wb') as output:
                    for block in iter(lambda: response.read(64 * 1024), b''):
                        if stop is not None and stop.is_set():
                            raise InterruptedError('下载已取消；已保留部分文件')
                        output.write(block)
                        if time.monotonic() - last_print >= 10:
                            print(f'  {path.name}: {output.tell() / 1e6:.1f} MB', flush=True)
                            last_print = time.monotonic()
            if expected_total is not None and partial.stat().st_size != expected_total:
                raise OSError(f'连接提前结束，保留部分下载等待续传: {path.name}')
            if 'size' in record and partial.stat().st_size != record['size']:
                raise ValueError(f'下载长度与官方记录不符: {path.name}')
            if record.get('checksum'):
                algorithm, expected = record['checksum'].split(':', 1)
                if digest(partial, algorithm) != expected:
                    raise ValueError(f'官方下载校验不通过: {path.name}')
            if record.get('format') == 'mat':
                with partial.open('rb') as stream:
                    if not stream.read(128).startswith(b'MATLAB 5.0 MAT-file'):
                        raise ValueError(f'下载内容不是 SPIB MAT，可能是错误页面: {path.name}')
            receipt = {'url': record['url'], 'sha256': digest(partial)}
            os.replace(partial, path)
            path.with_suffix(path.suffix + '.complete.json').write_text(json.dumps(receipt) + '\n')
            print(f'完成下载: {path.name}，{path.stat().st_size / 1e6:.1f} MB', flush=True)
            return path
        except urllib.error.HTTPError as exc:
            if exc.code == 416:
                # 上次已收完但尚未提交的官方 ZIP 可直接核验；其他情况从头重试。
                if record.get('checksum') and 'size' in record and partial.stat().st_size == record['size']:
                    algorithm, expected = record['checksum'].split(':', 1)
                    if digest(partial, algorithm) == expected:
                        os.replace(partial, path)
                        return path
                partial.unlink(missing_ok=True)
            if attempt == 2:
                raise
            print(f'下载暂时失败，将重试: {exc}', flush=True)
        except (OSError, urllib.error.URLError):
            if stop is not None and stop.is_set():
                raise
            if attempt == 2:
                raise
            print(f'连接暂时失败，将从已下载位置重试: {path.name}', flush=True)
        time.sleep(2 ** attempt)
    raise RuntimeError(f'下载未完成: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download-dir', type=Path, default=DEFAULT_WORK / 'downloads')
    parser.add_argument('--corpora', nargs='+', choices=('DEMAND', 'NoiseX92'), default=['DEMAND', 'NoiseX92'])
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--list', action='store_true', help='只列出官方下载入口与缓存位置')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers 必须为正整数')
    items = resources(args.corpora)
    if args.list:
        for row in items:
            print(f'{row["corpus"]}/{row["filename"]}\n  {row["url"]}')
        return
    stop = Event()
    executor = ThreadPoolExecutor(max_workers=args.workers)
    try:
        list(executor.map(lambda row: download(row, args.download_dir, stop), items))
    except BaseException:
        stop.set()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)
    print(f'下载完成：{len(items)} 个文件；下一步运行 prepare_noise.py。', flush=True)


if __name__ == '__main__':
    main()
