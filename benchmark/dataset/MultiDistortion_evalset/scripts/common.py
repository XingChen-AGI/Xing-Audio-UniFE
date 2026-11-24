"""构建包的路径、校验、原子写入和运行锁。"""
from contextlib import contextmanager
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tempfile

PACKAGE = Path(__file__).resolve().parents[1]
METADATA = PACKAGE / 'metadata'
DEFAULT_DATA = PACKAGE / 'data'
DEFAULT_WORK = PACKAGE / 'work'
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
os.environ.setdefault('NUMBA_CACHE_DIR', str(DEFAULT_WORK / 'cache/numba'))


def records(name):
    return [json.loads(line) for line in (METADATA / name).read_text().splitlines() if line.strip()]


def digest(path, algorithm='sha256'):
    result = hashlib.new(algorithm)
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def safe_path(root, relative):
    relative = PurePosixPath(relative)
    if relative.is_absolute() or '..' in relative.parts or '\\' in str(relative):
        raise ValueError(f'清单路径越界: {relative}')
    root = Path(root).resolve()
    path = root.joinpath(*relative.parts)
    if not path.resolve().is_relative_to(root):
        raise ValueError(f'清单路径越界: {relative}')
    return path


def atomic_copy(source, destination, expected):
    source, destination = Path(source), Path(destination)
    if digest(source) != expected:
        raise ValueError(f'随包素材或清单已被修改: {source}')
    if destination.exists():
        if digest(destination) != expected:
            raise ValueError(f'已有文件与固定协议不符，请使用新的 data 目录: {destination}')
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.copy_', dir=destination.parent)
    os.close(fd)
    try:
        shutil.copyfile(source, temporary)
        os.chmod(temporary, 0o644)
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return True


def check_environment():
    missing = []
    for line in (PACKAGE / 'requirements.txt').read_text().splitlines():
        if not line or line.startswith('#'):
            continue
        name, expected = line.split('==')
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = '未安装'
        if actual != expected:
            missing.append(f'{name}: 当前 {actual}，需要 {expected}')
    if missing:
        raise RuntimeError('合成环境不匹配：\n' + '\n'.join(missing)
                           + '\n请在独立 Conda 环境安装本目录 requirements.txt。')


@contextmanager
def lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'该数据目录正在被另一构建进程使用: {path}') from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)
