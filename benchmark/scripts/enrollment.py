"""固定 Libri2Mix enrollment 的读取、重建及 PCM16 内容校验。"""
import hashlib
import os
from pathlib import Path
import shutil

import numpy as np
import soundfile as sf


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def provided_path(directory, entry):
    return Path(directory) / (entry['enroll_utterance_id'] + '.wav')


def validate_enrollment(path, entry):
    """比较 PCM16 采样值，不依赖 WAV 文件头。"""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'固定 enroll 缺失：{path}；可使用 scripts/prepare_enrollment.py 从 test-clean 恢复')
    info = sf.info(path)
    if (info.format != 'WAV' or info.subtype != 'PCM_16' or info.channels != 1
            or info.samplerate != 16000 or info.frames != 80000):
        raise ValueError(f'固定 enroll 必须为 5 秒、16 kHz、单声道 PCM16 WAV：{path}')
    pcm, _ = sf.read(path, dtype='int16')
    actual = hashlib.sha256(np.asarray(pcm, dtype='<i2').tobytes()).hexdigest()
    if actual != entry['saved_enroll_pcm16_sha256']:
        raise ValueError(f'enroll 采样值与 manifest 不符：{path}')
    return pcm


def rebuild_enrollment(source, destination, entry):
    """按固定源文件与采样区间重建；完整验证后再安装目标文件。"""
    source, destination = Path(source), Path(destination)
    if file_digest(source) != entry['source_file_sha256']:
        raise ValueError(f'enrollment 源文件内容与 manifest 不符：{source}')
    start, end = int(entry['start_sample']), int(entry['end_sample'])
    waveform, rate = sf.read(source, start=start, frames=end-start, dtype='float32')
    if rate != 16000 or waveform.ndim != 1 or len(waveform) != 80000 or not np.isfinite(waveform).all():
        raise ValueError(f'enrollment 源片段格式错误：{source}')
    actual = hashlib.sha256(np.asarray(waveform, dtype='<f4').tobytes()).hexdigest()
    if actual != entry['source_segment_float32_sha256']:
        raise ValueError(f'enrollment 源片段采样值与 manifest 不符：{source}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f'.{os.getpid()}.tmp')
    try:
        sf.write(temporary, waveform, rate, subtype='PCM_16', format='WAV')
        validate_enrollment(temporary, entry)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def copy_enrollment(source, destination, entry):
    source, destination = Path(source), Path(destination)
    validate_enrollment(source, entry)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f'.{os.getpid()}.tmp')
    try:
        shutil.copyfile(source, temporary)
        validate_enrollment(temporary, entry)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
