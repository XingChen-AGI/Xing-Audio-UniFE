"""只读取本地进度记录，供独立推理、评分与 UniFE 示例显示进度。"""
from pathlib import Path
import sqlite3
import time


METRIC_LABELS = {'dnsmos_ovrl': 'DNSMOS', 'utmos': 'UTMOS', 'speechbert_f1': 'SpeechBERT-F1',
                 'lps': 'LPS', 'speaker_sim': 'Speaker-sim', 'wer': 'WER/CER'}


def progress_message(path, total, stage, metrics=()):
    path = Path(path)
    if not path.is_file():
        return f'{stage}：正在初始化或加载模型；共 {total} 条'
    try:
        with sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=1) as connection:
            rows = connection.execute('SELECT namespace,COUNT(*),SUM(success=0) FROM records GROUP BY namespace').fetchall()
        counts = {name: (number, failed) for name, number, failed in rows}
        if stage != '指标评分':
            namespace = 'prepared' if stage == '准备输入' else 'inference'
            number, failed = counts.get(namespace, (0, 0))
            number -= failed
            fraction = min(1.0, number/total) if total else 0.0
            filled = int(20*fraction)
            bar = '='*filled + '.'*(20-filled)
            return f'{stage}：[{bar}] {number}/{total} ({fraction:.1%})'
        names = [('basic', '基础检查')] + [('metric/'+key, label) for key, label in METRIC_LABELS.items()
                                         if key in metrics]
        parts = []
        for namespace, label in names:
            number, failed = counts.get(namespace, (0, 0))
            text = f'{label} {number}/{total}'
            if failed:
                text += f'（失败 {failed}）'
            parts.append(text)
        return stage+'：'+'；'.join(parts)
    except sqlite3.Error:
        return f'{stage}：正在初始化进度记录；共 {total} 条'


class ProgressReporter:
    """进程协调器的定时输出；不加载模型，也不修改指标或音频。"""

    def __init__(self, path, total, stage, *, metrics=(), timer=None, interval=5):
        self.path, self.total, self.stage = path, total, stage
        self.metrics, self.timer, self.interval = metrics, timer, interval
        self.started = time.perf_counter()
        self.last_print = self.started-interval

    def __call__(self):
        if self.timer is not None:
            self.timer.save()
        if time.perf_counter()-self.last_print >= self.interval:
            self.finish()

    def finish(self):
        elapsed = int(time.perf_counter()-self.started)
        print(f'{progress_message(self.path, self.total, self.stage, self.metrics)}；'
              f'本阶段 {elapsed//60:02d}:{elapsed%60:02d}', flush=True)
        self.last_print = time.perf_counter()
