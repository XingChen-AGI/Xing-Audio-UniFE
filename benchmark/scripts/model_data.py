"""模型侧数据接口：只加载固定输入及 enrollment，不读取评分参考。"""
import numpy as np
import soundfile as sf


def _load_waveform(path, expected_samples):
    waveform, sample_rate = sf.read(path, dtype='float32')
    if sample_rate != 16000 or waveform.ndim != 1:
        raise ValueError(f'模型输入必须为 16 kHz 单声道: {path}')
    if len(waveform) != expected_samples or not np.isfinite(waveform).all():
        raise ValueError(f'模型输入长度不符或存在非有限值: {path}')
    return waveform


def load_model_input(item):
    """接受 inputs.jsonl 的一条记录，返回 float32 波形和模型所需元信息。"""
    if item['sample_rate'] != 16000 or item['num_samples'] < 1:
        raise ValueError('清单必须指定 16 kHz 和正的 num_samples')
    if item['task'] not in ('restoration', 'tse'):
        raise ValueError(f'未知任务: {item["task"]}')
    waveform = _load_waveform(item['input_path'], item['num_samples'])
    enrollment = None
    enrollment_path = item.get('enrollment_path')
    if item['task'] == 'tse':
        if enrollment_path is None:
            raise ValueError('TSE 必须使用清单指定的 enrollment')
        if sf.info(enrollment_path).subtype != 'PCM_16':
            raise ValueError('固定 enrollment 必须为 PCM16 WAV')
        enrollment = _load_waveform(enrollment_path, 80000)
    elif enrollment_path is not None:
        raise ValueError('非 TSE 条件不应提供 enrollment')
    return {'id': item['id'], 'task': item['task'], 'waveform': waveform,
            'language': item.get('language', 'en'),
            'enrollment': enrollment, 'sample_rate': 16000,
            'num_samples': item['num_samples'], 'output_relpath': item['output_relpath']}
