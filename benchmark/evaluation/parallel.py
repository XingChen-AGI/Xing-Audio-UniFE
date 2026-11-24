"""多设备分片进程管理；所有工作进程使用同一固定清单。"""
import os
from pathlib import Path
import signal
import subprocess
import time


def validate_devices(devices):
    if not devices or len(devices) != len(set(devices)):
        raise ValueError('--devices 必须是非空且不重复的设备列表')
    if len(devices) > 1 and any(not device.startswith('cuda:') for device in devices):
        raise ValueError('多设备运行请列出不同的 cuda:N；CPU 使用单设备 cpu')
    import torch
    for name in devices:
        device = torch.device(name)
        if device.type not in ('cpu', 'cuda'):
            raise ValueError('支持的设备为 cpu 或 cuda:N')
        if device.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('CUDA 不可用')
            if device.index is None or device.index >= torch.cuda.device_count() or device.index < 0:
                raise ValueError(f'无效的 GPU: {name}')


def run_workers(commands, log_dir, on_tick=None):
    """返回退出码；中断时先让子进程保存进度，再回收全部子进程。"""
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    workers, logs = [], []
    # 串联示例的子任务再分片时，共用最外层工作进程的进程组。
    # 这样即使中间的协调进程异常退出，也能回收其全部后代。
    owns_groups = os.environ.get('_UNIFE_BENCHMARK_CHILD') != '1'
    environment = {**os.environ, '_UNIFE_BENCHMARK_CHILD': '1'}

    def signal_group(worker, sig):
        try:
            if owns_groups:
                os.killpg(worker.pid, sig)
            else:
                worker.send_signal(sig)
        except ProcessLookupError:
            pass

    try:
        for index, command in enumerate(commands):
            log = (log_dir/f'worker_{index:03d}.log').open('a', buffering=1)
            logs.append(log)
            workers.append(subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                            start_new_session=owns_groups, env=environment))
        while any(worker.poll() is None for worker in workers):
            if on_tick is not None:
                on_tick()
            time.sleep(1)
        return [worker.returncode for worker in workers]
    finally:
        for worker in workers:
            if owns_groups or worker.poll() is None:
                signal_group(worker, signal.SIGINT)
        # 所有分片共用宽限时间，不按分片数累加等待。
        deadline = time.monotonic()+10
        while any(worker.poll() is None for worker in workers) and time.monotonic() < deadline:
            time.sleep(.05)
        for worker in workers:
            if worker.poll() is None:
                signal_group(worker, signal.SIGTERM)
        deadline = time.monotonic()+2
        while any(worker.poll() is None for worker in workers) and time.monotonic() < deadline:
            time.sleep(.05)
        for worker in workers:
            if owns_groups or worker.poll() is None:
                signal_group(worker, signal.SIGKILL)
            worker.wait()
        for log in logs:
            log.close()
