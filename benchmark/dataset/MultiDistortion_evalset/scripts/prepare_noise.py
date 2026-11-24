#!/usr/bin/env python3
"""解压 DEMAND、转换 NoiseX92，并按固定起止点重建 166 条 16 kHz 噪声片段。"""
import argparse
import json
import math
from pathlib import Path, PurePosixPath
import stat
import tempfile
import os
import zipfile

from common import DEFAULT_DATA, DEFAULT_WORK, METADATA, check_environment, lock, records, safe_path


def unpack_demand(assets, download_dir, source_root):
    """仅提取配方实际使用的通道，保留官方原采样值；拒绝路径穿越和软链接。"""
    groups = {}
    for asset in assets:
        if asset['corpus'] == 'DEMAND':
            relative = PurePosixPath(asset['source_file'])
            groups.setdefault(relative.parts[2], set()).add(relative)
    for environment, files in sorted(groups.items()):
        missing = [relative for relative in files if not safe_path(source_root, str(relative)).is_file()]
        if not missing:
            continue
        archive = download_dir / 'DEMAND' / (environment + '.zip')
        if not archive.is_file():
            raise FileNotFoundError(f'缺少官方归档 {archive}；先运行 download_noise.py，或用 --demand-root 指定原始数据')
        with zipfile.ZipFile(archive) as stream:
            members = {}
            for member in stream.infolist():
                name = PurePosixPath(member.filename)
                if name.is_absolute() or '..' in name.parts or '\\' in member.filename:
                    raise ValueError(f'归档包含越界路径: {member.filename}')
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError(f'归档包含软链接: {member.filename}')
                if not member.is_dir():
                    members[name] = member
            for relative in missing:
                wanted = PurePosixPath(*relative.parts[3:])
                matches = [entry for name, entry in members.items()
                           if name == wanted or name.parts[-len(wanted.parts):] == wanted.parts]
                if len(matches) != 1:
                    raise ValueError(f'官方归档中无法唯一定位 {wanted}: {archive}')
                destination = safe_path(source_root, str(relative))
                destination.parent.mkdir(parents=True, exist_ok=True)
                fd, temporary = tempfile.mkstemp(prefix='.unpack_', dir=destination.parent)
                os.close(fd)
                try:
                    with stream.open(matches[0]) as input_stream, open(temporary, 'wb') as output:
                        while block := input_stream.read(1024 * 1024):
                            output.write(block)
                    os.chmod(temporary, 0o644)
                    os.replace(temporary, destination)
                finally:
                    Path(temporary).unlink(missing_ok=True)
        print(f'已解压所需通道: {environment}', flush=True)


def convert_noisex(asset, download_dir, source_root):
    import numpy as np
    from scipy.io import loadmat
    import soundfile as sf
    path = safe_path(source_root, asset['source_file'])
    if path.is_file():
        return path
    source = download_dir / 'NoiseX92' / (path.stem + '.mat')
    if not source.is_file():
        raise FileNotFoundError(f'缺少 {source}；先运行 download_noise.py，或用 --noisex-root 指定 19,980 Hz 原始 WAV')
    fields = loadmat(source)
    arrays = [value for name, value in fields.items() if not name.startswith('__')
              and isinstance(value, np.ndarray) and value.size > 10000 and 1 in value.shape]
    if len(arrays) != 1:
        raise ValueError(f'无法唯一识别 SPIB MAT 噪声向量: {source}')
    values = arrays[0].reshape(-1)
    description = next(row for row in json.loads((METADATA / 'downloads.json').read_text())['resources']
                       if row['corpus'] == 'NoiseX92' and row['filename'] == source.name)
    if values.size < description['minimum_native_frames']:
        raise ValueError(f'SPIB MAT 长度不足以覆盖固定片段: {source}')
    # SPIB MAT 将 PCM16 采样以浮点表示保存；也接受直接保存整数码值的版本。
    # 固定按 32768 恢复码值，不按文件峰值归一化，不改变幅度。
    if not np.isfinite(values).all():
        raise ValueError(f'SPIB MAT 包含非有限值: {source}')
    codes = values * 32768 if np.max(np.abs(values)) <= 1 else values
    if not np.allclose(codes, np.rint(codes), rtol=0, atol=1e-7):
        raise ValueError(f'SPIB MAT 不符合原始 PCM16 采样精度: {source}')
    if np.min(codes) < -32768 or np.max(codes) > 32767:
        raise ValueError(f'SPIB MAT 采样值越界: {source}')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.native_', suffix='.wav', dir=path.parent)
    os.close(fd)
    try:
        sf.write(temporary, np.rint(codes).astype(np.int16), int(asset['source_sample_rate']), subtype='PCM_16')
        os.chmod(temporary, 0o644)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    print(f'已转换原始 MAT: {path.name}，{asset["source_sample_rate"]} Hz', flush=True)
    return path


def restore_asset(asset, source, data_dir):
    import numpy as np
    from scipy.signal import resample_poly
    import soundfile as sf
    from renderer import SR, audio_hash, finalize_audio, save_audio, verify_asset
    destination = safe_path(data_dir, asset['file'])
    if destination.is_file():
        verify_asset(data_dir, asset)
        return '复用'
    native, rate = sf.read(source, start=asset['source_start_frame'], frames=asset['source_read_frames'],
                           dtype='float32', always_2d=True)
    if (rate != asset['source_sample_rate'] or len(native) != asset['source_read_frames']
            or asset['source_channel'] >= native.shape[1]):
        raise ValueError(f'原始采样率、长度或通道与配方不同: {source}')
    audio = native[:, asset['source_channel']]
    if audio_hash(audio) != asset['native_crop_audio_sha256']:
        raise ValueError(f'原始噪声采样值与固定版本不同: {source}；请使用文档指定的版本，勿提前重采样或归一化')
    wanted = math.ceil(asset['frames'] * rate / SR)
    if asset['repeated']:
        audio = np.tile(audio, math.ceil(wanted / len(audio)))[:wanted]
    if rate != SR:
        divisor = math.gcd(rate, SR)
        audio = resample_poly(audio, SR // divisor, rate // divisor,
                              window=('kaiser', 5.0), padtype='constant')
    audio = np.asarray(audio[:asset['frames']], dtype=np.float32)
    if len(audio) != asset['frames'] or audio_hash(audio) != asset['pre_pcm16_audio_sha256']:
        raise ValueError(f'重采样后的噪声与固定版本不同: {asset["file"]}')
    audio, processing = finalize_audio(audio)
    if processing != asset['storage_processing'] or audio_hash(audio) != asset['audio_sha256']:
        raise ValueError(f'量化后的噪声与固定版本不同: {asset["file"]}')
    save_audio(destination, audio)
    verify_asset(data_dir, asset)
    return '生成'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download-dir', type=Path, default=DEFAULT_WORK / 'downloads')
    parser.add_argument('--source-dir', type=Path, default=DEFAULT_WORK / 'sources')
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--demand-root', type=Path, help='已有 DEMAND 16k 根目录，含 OHALLWAY_16k/OHALLWAY/ch05.wav 等')
    parser.add_argument('--noisex-root', type=Path, help='已有 19,980 Hz NoiseX92 WAV 根目录，含 babble.wav 等')
    parser.add_argument('--corpora', nargs='+', choices=('DEMAND', 'NoiseX92'), default=['DEMAND', 'NoiseX92'])
    args = parser.parse_args()
    check_environment()
    assets = [asset for asset in records('noise_manifest.jsonl') if asset['corpus'] in args.corpora]
    with lock(args.data_dir / '.dataset.lock'):
        pending = [asset for asset in assets if not safe_path(args.data_dir, asset['file']).is_file()]
        if not args.demand_root:
            unpack_demand(pending, args.download_dir, args.source_dir)
        for index, asset in enumerate(assets, 1):
            destination = safe_path(args.data_dir, asset['file'])
            if destination.is_file():
                source = None
            elif asset['corpus'] == 'DEMAND':
                source = (safe_path(args.demand_root, '/'.join(PurePosixPath(asset['source_file']).parts[2:]))
                          if args.demand_root else safe_path(args.source_dir, asset['source_file']))
            else:
                source = (safe_path(args.noisex_root, PurePosixPath(asset['source_file']).name)
                          if args.noisex_root else convert_noisex(asset, args.download_dir, args.source_dir))
            status = restore_asset(asset, source, args.data_dir)
            if index % 10 == 0 or index == len(assets):
                print(f'噪声准备 {index}/{len(assets)}；{status} {asset["file"]}', flush=True)
    print(f'噪声片段准备完成：{len(assets)} 条，16 kHz、单声道、PCM16。', flush=True)


if __name__ == '__main__':
    main()
