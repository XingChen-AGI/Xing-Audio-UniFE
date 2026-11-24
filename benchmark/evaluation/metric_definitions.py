"""完整评测的固定指标集合与基础算法。"""
import re
import unicodedata

import numpy as np
from scipy.linalg import solve_toeplitz, toeplitz

SCORING_PROTOCOL = 'unife-nine-metrics-v7'
REQUIRED_METRICS = ('wer', 'pesq_wb', 'stoi', 'llr', 'dnsmos_ovrl', 'utmos',
                    'speechbert_f1', 'lps', 'speaker_sim')
NEURAL_METRICS = ('dnsmos_ovrl', 'utmos', 'speechbert_f1', 'lps', 'speaker_sim', 'wer')
LOWER_IS_BETTER = ('wer', 'llr')
ASR_SETTINGS = {
    'seed': 0, 'dtype': 'float32', 'do_sample': False, 'num_beams': 1, 'temperature': 0.0,
    'deterministic_algorithms': True, 'cudnn_benchmark': False, 'cudnn_deterministic': True,
    'matmul_tf32': False, 'cudnn_tf32': False, 'float32_matmul_precision': 'highest',
    'cublas_workspace_config': ':4096:8',
}


def edit_counts(reference, hypothesis):
    """在词或字符序列上计算 S/D/I，平局依次选择替换、删除、插入。"""
    previous = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, ref in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, hyp in enumerate(hypothesis, 1):
            cost, substitutions, deletions, insertions = previous[j-1]
            diagonal = (cost + (ref != hyp), substitutions + (ref != hyp), deletions, insertions)
            cost, substitutions, deletions, insertions = previous[j]
            delete = (cost + 1, substitutions, deletions + 1, insertions)
            cost, substitutions, deletions, insertions = current[j-1]
            insert = (cost + 1, substitutions, deletions, insertions + 1)
            current.append(min((diagonal, delete, insert), key=lambda item: item[0]))
        previous = current
    distance, substitutions, deletions, insertions = previous[-1]
    return {'substitutions': substitutions, 'deletions': deletions, 'insertions': insertions,
            'reference_words': len(reference), 'errors': distance}


def word_error(reference, hypothesis):
    """输入为固定 normalizer 处理后的文本；按空白分词，WER 可大于 1。"""
    counts = edit_counts(reference.split(), hypothesis.split())
    if not counts['reference_words']:
        raise ValueError('clean 的 ASR 参考转写为空，WER 无定义；不能记为 0')
    return counts['errors'] / counts['reference_words'], counts


def md_asr_tokens(text, language):
    """MD 数据集转写分词：中文按字符，英文按单词。"""
    text = unicodedata.normalize('NFKC', text).casefold().replace('’', "'")
    if language == 'zh':
        return [character for character in text if character.isalnum()]
    if language == 'en':
        return re.findall(r"[^\W_]+(?:'[^\W_]+)*", text, re.UNICODE)
    raise ValueError(f'未定义的 ASR 语言: {language}')


def metric_value(result, metric):
    """按样本语言读取英文 WER 或中文 CER。"""
    field = 'cer' if metric == 'wer' and result.get('language') == 'zh' else metric
    return result.get(field)


def asr_counts(result):
    """统一为 N/S/D/I；英文的单位是词，中文的单位是字符。"""
    kind = 'cer' if result.get('language') == 'zh' else 'wer'
    unit = 'characters' if kind == 'cer' else 'words'
    reference = result.get(kind+'_reference_'+unit)
    if reference is None:
        return None
    return {'N': reference, 'S': result[kind+'_substitutions'],
            'D': result[kind+'_deletions'], 'I': result[kind+'_insertions']}


def apply_neural_result(result, metric, value, detail):
    if metric != 'wer':
        result[metric] = value
        return
    kind = detail['error_rate_type']
    result['asr_metric'] = kind
    result[kind] = value
    result['cer' if kind == 'wer' else 'wer'] = None
    result.update({kind+'_'+key: count for key, count in detail[kind+'_counts'].items()})


def phoneme_similarity(reference, hypothesis):
    # 移除空格后，对 Unicode 音素串计算编辑距离。
    ref, hyp = reference.replace(' ', ''), hypothesis.replace(' ', '')
    if not ref:
        return 0.0
    return 1.0 - edit_counts(ref, hyp)['errors'] / len(ref)


def llr(reference, estimate, rate=16000):
    """30 ms Hann 窗、7.5 ms 步长、16 阶 LPC；参考在前，不交换参数。"""
    reference = np.asarray(reference, dtype=np.float64)
    estimate = np.asarray(estimate, dtype=np.float64)
    if reference.shape != estimate.shape or reference.ndim != 1:
        raise ValueError('LLR 需要等长的一维音频')
    size, hop, order = round(.03 * rate), round(.0075 * rate), 16
    window = .5 * (1 - np.cos(2 * np.pi * np.arange(1, size+1) / (size+1)))
    scores = []
    for start in range(0, len(reference)-size+1, hop):
        r = reference[start:start+size] * window
        e = estimate[start:start+size] * window
        correlations = [np.array([np.dot(x[:size-k], x[k:]) for k in range(order+1)]) for x in (r, e)]
        if correlations[0][0] <= 1e-20:
            continue
        coefficients = []
        for correlation in correlations:
            regularized = correlation.copy()
            regularized[0] += max(correlation[0] * 1e-8, 1e-20)
            coefficients.append(np.r_[1., -solve_toeplitz(regularized[:order], correlation[1:], check_finite=False)])
        matrix = toeplitz(correlations[0])
        denominator = coefficients[0] @ matrix @ coefficients[0]
        numerator = coefficients[1] @ matrix @ coefficients[1]
        if denominator <= 0 or numerator <= 0:
            raise ValueError('LLR LPC 数值退化')
        scores.append(max(0.0, float(np.log(numerator / denominator))))
    if not scores:
        raise ValueError('LLR 没有非静音参考帧')
    return float(np.mean(scores))
