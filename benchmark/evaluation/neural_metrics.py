"""离线深度指标；逐项加载，所有模型路径由配置给出。"""
from contextlib import contextmanager, ExitStack
import gc
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

from evaluation.metric_definitions import (ASR_SETTINGS, NEURAL_METRICS, word_error, phoneme_similarity,
                                          md_asr_tokens, edit_counts, apply_neural_result)
from evaluation.state import StateDB, fingerprint

MODEL_KEYS = {'dnsmos_ovrl': ('dnsmos',), 'utmos': ('utmos_source', 'utmos_checkpoint'),
              'speechbert_f1': ('speechbert',), 'lps': ('lps',),
              'speaker_sim': ('speaker',), 'wer': ('whisper',)}


def load_config(path, metrics):
    config = json.loads(path.read_text())
    keys = {key for metric in metrics for key in MODEL_KEYS.get(metric, ())}
    resolved = {}
    for key in keys:
        value = Path(config[key]).expanduser()
        resolved[key] = value if value.is_absolute() else path.resolve().parent / value
        if not resolved[key].exists():
            raise FileNotFoundError(f'评分模型缺失 {key}: {resolved[key]}；先运行 evaluation/download_models.py')
    return resolved


def fingerprints(config):
    result = {}
    for key, value in config.items():
        if value.is_file():
            files = [value]
        else:
            files = sorted(p for p in value.rglob('*') if p.is_file() and '.cache' not in p.parts
                           and p.suffix in ('.json', '.txt', '.py', '.bin', '.safetensors'))
        records = {}
        for path in files:
            h = hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda: f.read(1024*1024), b''):
                    h.update(block)
            records[path.name if value.is_file() else path.relative_to(value).as_posix()] = h.hexdigest()
        result[key] = records
    return result


@contextmanager
def offline():
    # No downloads or arbitrary remote model code are permitted during scoring.
    import os
    keys = ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')
    previous = {k: os.environ.get(k) for k in keys}
    for key in keys:
        os.environ[key] = '1'
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@contextmanager
def deterministic_asr():
    """在 ASR 阶段使用 seed=0 和严格确定性设置。"""
    import os
    import random
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ASR_SETTINGS['cublas_workspace_config']
    import torch
    previous = {
        'deterministic': torch.are_deterministic_algorithms_enabled(),
        'warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
        'benchmark': torch.backends.cudnn.benchmark,
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'matmul_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_tf32': torch.backends.cudnn.allow_tf32,
        'precision': torch.get_float32_matmul_precision(),
    }
    try:
        random.seed(ASR_SETTINGS['seed'])
        np.random.seed(ASR_SETTINGS['seed'])
        torch.manual_seed(ASR_SETTINGS['seed'])
        torch.cuda.manual_seed_all(ASR_SETTINGS['seed'])
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.use_deterministic_algorithms(previous['deterministic'], warn_only=previous['warn_only'])
        torch.backends.cudnn.benchmark = previous['benchmark']
        torch.backends.cudnn.deterministic = previous['cudnn_deterministic']
        torch.set_float32_matmul_precision(previous['precision'])
        torch.backends.cuda.matmul.allow_tf32 = previous['matmul_tf32']
        torch.backends.cudnn.allow_tf32 = previous['cudnn_tf32']


class NeuralMetric:
    def __init__(self, metric, config, device='cpu'):
        import torch
        self.metric, self.config, self.device = metric, config, torch.device(device)
        self.model = None
        self.processor = None
        self.normalizer = None
        self.reference_cache = None
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA 不可用；改用 --device cpu')
        with offline():
            if metric == 'dnsmos_ovrl':
                import onnxruntime as ort
                options = ort.SessionOptions()
                options.intra_op_num_threads = options.inter_op_num_threads = 1
                self.model = ort.InferenceSession(str(config['dnsmos']), sess_options=options,
                                                  providers=['CPUExecutionProvider'])
            elif metric == 'utmos':
                sys.path.insert(0, str(config['utmos_source']))
                try:
                    from speechmos.utmos22.strong.model import UTMOS22Strong
                    self.model = UTMOS22Strong()
                finally:
                    sys.path.pop(0)
                self.model.load_state_dict(torch.load(config['utmos_checkpoint'], map_location='cpu', weights_only=True), strict=True)
                self.model.eval().to(self.device)
            else:
                from transformers import (WavLMModel, Wav2Vec2ForCTC, Wav2Vec2Processor,
                                          WavLMForXVector, Wav2Vec2FeatureExtractor,
                                          WhisperForConditionalGeneration, WhisperProcessor)
                if metric == 'speechbert_f1':
                    self.model = WavLMModel.from_pretrained(config['speechbert'], local_files_only=True)
                elif metric == 'lps':
                    self.processor = Wav2Vec2Processor.from_pretrained(config['lps'], local_files_only=True)
                    self.model = Wav2Vec2ForCTC.from_pretrained(config['lps'], local_files_only=True)
                elif metric == 'speaker_sim':
                    self.processor = Wav2Vec2FeatureExtractor.from_pretrained(config['speaker'], local_files_only=True)
                    self.model = WavLMForXVector.from_pretrained(config['speaker'], local_files_only=True)
                elif metric == 'wer':
                    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer
                    self.processor = WhisperProcessor.from_pretrained(config['whisper'], local_files_only=True)
                    self.model = WhisperForConditionalGeneration.from_pretrained(config['whisper'], local_files_only=True,
                                                                                   dtype=torch.float32)
                    self.normalizer = EnglishTextNormalizer(self.processor.tokenizer.english_spelling_normalizer)
                else:
                    raise ValueError(metric)
                self.model.eval().to(self.device)

    def tensor(self, waveform):
        import torch
        return torch.from_numpy(np.asarray(waveform, dtype=np.float32)).unsqueeze(0).to(self.device)

    def phonemes(self, waveform):
        inputs = self.processor(waveform, sampling_rate=16000, return_tensors='pt').input_values.to(self.device)
        ids = self.model(inputs).logits.argmax(-1)
        return self.processor.batch_decode(ids)[0]

    def transcribe(self, waveform, language='en', md_protocol=False):
        # MD 数据集短音频先补静音至 30 秒，再提取特征。
        short_md = md_protocol and len(waveform) <= 30*16000
        inputs = self.processor(waveform, sampling_rate=16000, return_tensors='pt',
                                truncation=False, padding='max_length' if short_md else 'longest',
                                **({'max_length': 30*16000} if short_md else {}),
                                return_attention_mask=True)
        tokens = self.model.generate(input_features=inputs.input_features.to(self.device, dtype=self.model.dtype),
                                     attention_mask=inputs.attention_mask.to(self.device),
                                     language=language, task='transcribe', do_sample=False, num_beams=1,
                                     temperature=0.0,
                                     return_timestamps=len(waveform)>30*16000)
        return self.processor.batch_decode(tokens, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0].strip()

    def features(self, waveform):
        import torch.nn.functional as F
        output = self.model(self.tensor(waveform), output_hidden_states=True)
        return F.normalize(output.hidden_states[14].squeeze(0), dim=-1, eps=1e-12)

    def speaker(self, waveform):
        import torch.nn.functional as F
        inputs = self.processor(waveform, sampling_rate=16000, return_tensors='pt')
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        return F.normalize(self.model(**inputs).embeddings, dim=-1)

    def configure_cache(self, path, identity):
        self.reference_cache = StateDB(path)
        self.reference_identity = identity

    def cached_reference(self, waveform, kind, compute):
        """只缓存文本、音素和说话人向量，不保存大体积逐帧特征。"""
        cache = self.reference_cache
        if cache is None:
            return compute()
        import torch
        audio_hash = hashlib.sha256(np.asarray(waveform, dtype='<f4').tobytes()).hexdigest()
        key = fingerprint({'identity': self.reference_identity, 'audio': audio_hash, 'kind': kind})
        payload = cache.get('reference', key, {})
        if payload is None:
            value = compute()
            payload = {'tensor': isinstance(value, torch.Tensor),
                       'value': value.detach().cpu().tolist() if isinstance(value, torch.Tensor) else value}
            cache.put('reference', key, {}, payload)
        if payload['tensor']:
            return torch.tensor(payload['value'], dtype=torch.float32, device=self.device)
        return payload['value']

    def score(self, reference, enhanced, language='en', dataset=None):
        import torch
        with torch.inference_mode():
            if self.metric == 'dnsmos_ovrl':
                x = enhanced.copy()
                while len(x) < 144160:
                    x = np.concatenate([x, x])
                values = []
                # Preserve the official 9.01 s / 1 s window protocol exactly.
                hops = int(np.floor(len(x)/16000)-9.01)+1
                for index in range(hops):
                    segment = x[index*16000:index*16000+144160]
                    raw = self.model.run(None, {self.model.get_inputs()[0].name: segment[None].astype(np.float32)})[0][0][2]
                    values.append(float(np.polyval([-0.06766283, 1.11546468, 0.04602535], raw)))
                return float(np.mean(values)), {}
            if self.metric == 'utmos':
                return float(self.model(self.tensor(enhanced), 16000).item()), {}
            if self.metric == 'speechbert_f1':
                ref, hyp = self.features(reference), self.features(enhanced)
                # Blockwise maxima avoid a full T_hyp x T_ref allocation.
                ref_max = torch.full((len(ref),), -float('inf'), device=self.device)
                precision_sum = 0.0
                for start in range(0, len(hyp), 512):
                    similarities = hyp[start:start+512] @ ref.T
                    precision_sum += float(similarities.max(dim=1).values.sum())
                    ref_max = torch.maximum(ref_max, similarities.max(dim=0).values)
                precision, recall = precision_sum/len(hyp), float(ref_max.mean())
                return 2*precision*recall/(precision+recall+1e-12), {'speechbert_precision': precision, 'speechbert_recall': recall}
            if self.metric == 'lps':
                ref = self.cached_reference(reference, 'phonemes', lambda: self.phonemes(reference))
                hyp = self.phonemes(enhanced)
                detail = {'reference_phonemes': ref, 'output_phonemes': hyp}
                if not ref.replace(' ', ''):
                    detail['fallback_reason'] = '参考音素串为空；按 benchmark 约定记 0 分'
                return phoneme_similarity(ref, hyp), detail
            if self.metric == 'speaker_sim':
                ref = self.cached_reference(reference, 'speaker', lambda: self.speaker(reference))
                return float((ref*self.speaker(enhanced)).sum()), {}
            if language not in ('en', 'zh'):
                raise ValueError(f'未定义的 ASR 语言: {language}')
            md_protocol = dataset == 'md'
            ref = self.cached_reference(reference, 'transcript/'+language+('/md' if md_protocol else ''),
                                        lambda: self.transcribe(reference, language, md_protocol))
            hyp = self.transcribe(enhanced, language, md_protocol)
            kind = 'cer' if language == 'zh' else 'wer'
            if md_protocol or language == 'zh':
                ref_tokens, hyp_tokens = md_asr_tokens(ref, language), md_asr_tokens(hyp, language)
                norm_ref, norm_hyp = (' '.join(tokens) for tokens in (ref_tokens, hyp_tokens))
                counts = edit_counts(ref_tokens, hyp_tokens)
                if not counts['reference_words']:
                    raise ValueError(f'clean 的 ASR 参考转写为空，{kind.upper()} 无定义；不能记为 0')
                value = counts['errors'] / counts['reference_words']
            else:
                norm_ref, norm_hyp = self.normalizer(ref), self.normalizer(hyp)
                value, counts = word_error(norm_ref, norm_hyp)
            if kind == 'cer':
                counts['reference_characters'] = counts.pop('reference_words')
            tokenization = 'characters' if language == 'zh' else ('md-word-regex' if md_protocol else 'EnglishTextNormalizer-whitespace')
            return value, {'language': language, 'error_rate_type': kind, 'tokenization': tokenization,
                           'reference_text': ref, 'output_text': hyp,
                           'normalized_reference': norm_ref, 'normalized_output': norm_hyp, kind+'_counts': counts}

    def close(self):
        import torch
        self.model = self.processor = None
        if self.reference_cache is not None:
            self.reference_cache.close()
        gc.collect()
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()


def augment_results(rows, results, output_dir, metrics, config, device, read_pair, checkpoint=None,
                    progress=None, reference_cache=None, reference_identity=None):
    details = []
    completed = []
    for metric in NEURAL_METRICS:
        if metric not in metrics:
            continue
        pending = []
        for row, result in zip(rows, results):
            if result.get('audio_error'):
                continue
            result['metric_errors'].pop(metric, None)
            saved = progress.get('metric/'+metric, row['id'], result['output_sha256']) if progress else None
            if saved is None:
                pending.append((row, result))
            else:
                apply_neural_result(result, metric, saved['value'], saved['detail'])
                if saved['detail'].get('fallback_reason'):
                    result.setdefault('metric_fallbacks', {})[metric] = {
                        'value': saved['value'], 'reason': saved['detail']['fallback_reason']}
                details.append({'id': row['id'], 'metric': metric, **saved['detail']})
        if not pending:
            completed.append(metric)
            if checkpoint is not None:
                checkpoint(details, tuple(completed))
            print(f'{metric}: 已校验并复用完成结果', flush=True)
            continue
        with ExitStack() as stack:
            if metric == 'wer':
                stack.enter_context(deterministic_asr())
            print(f'加载并计算 {metric}', flush=True)
            try:
                scorer = NeuralMetric(metric, config, device)
            except Exception as exc:
                message = f'模型初始化失败: {type(exc).__name__}: {exc}'
                print(f'{metric}: {message}', file=sys.stderr, flush=True)
                for row, result in pending:
                    result['cer' if metric == 'wer' and row.get('language') == 'zh' else metric] = None
                    result['metric_errors'][metric] = message
                    if progress:
                        progress.put('metric/'+metric, row['id'], result['output_sha256'],
                                     {'error': message}, success=False)
                details.append({'metric': metric, 'stage': 'initialization', 'error': message})
                completed.append(metric)
                if checkpoint is not None:
                    checkpoint(details, tuple(completed))
                continue
            try:
                if reference_cache is not None and metric in ('wer', 'lps', 'speaker_sim'):
                    scorer.configure_cache(reference_cache, {'metric': metric, **reference_identity[metric]})
                for index, (row, result) in enumerate(pending, 1):
                    try:
                        reference, enhanced = read_pair(row, output_dir, result['output_sha256'])
                        value, detail = scorer.score(reference, enhanced, language=row.get('language', 'en'),
                                                     dataset=row['dataset'])
                        if not math.isfinite(value):
                            raise ValueError('指标为非有限值')
                        apply_neural_result(result, metric, float(value), detail)
                        if detail.get('fallback_reason'):
                            result.setdefault('metric_fallbacks', {})[metric] = {
                                'value': float(value), 'reason': detail['fallback_reason']}
                        details.append({'id': row['id'], 'metric': metric, **detail})
                        if progress:
                            progress.put('metric/'+metric, row['id'], result['output_sha256'],
                                         {'value': float(value), 'detail': detail})
                    except Exception as exc:
                        result['cer' if metric == 'wer' and row.get('language') == 'zh' else metric] = None
                        result['metric_errors'][metric] = f'{type(exc).__name__}: {exc}'
                        if progress:
                            progress.put('metric/'+metric, row['id'], result['output_sha256'],
                                         {'error': result['metric_errors'][metric]}, success=False)
                    if index % 100 == 0:
                        print(f'{metric}: {index}/{len(pending)}', flush=True)
                        if checkpoint is not None:
                            checkpoint(details, tuple(completed))
            except BaseException:
                if checkpoint is not None:
                    checkpoint(details, tuple(completed))
                raise
            finally:
                scorer.close()
        completed.append(metric)
        if checkpoint is not None:
            checkpoint(details, tuple(completed))
    return details
