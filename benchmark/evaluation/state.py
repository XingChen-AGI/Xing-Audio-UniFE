"""运行进度与参考缓存：标准库 SQLite 持久化，按内容标识校验复用。"""
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import sqlite3
import time


def json_text(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(json_text(value).encode('utf-8')).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def code_identity(paths):
    return {str(Path(path).name): file_hash(path) for path in paths}


class StateDB:
    """各进程独立建立连接；WAL 和事务避免多 GPU 写入互相覆盖。"""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, timeout=60)
        self.connection.execute('PRAGMA busy_timeout=60000')
        # journal_mode 首次切换时可能直接返回 SQLITE_BUSY，忽略 busy_timeout。
        deadline = time.monotonic()+60
        while True:
            try:
                self.connection.execute('PRAGMA journal_mode=WAL')
                break
            except sqlite3.OperationalError as exc:
                if 'locked' not in str(exc).lower() or time.monotonic() >= deadline:
                    self.connection.close()
                    raise
                time.sleep(.05)
        self.connection.execute('PRAGMA synchronous=FULL')
        self.connection.executescript('''
            CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS records (
                namespace TEXT NOT NULL, item TEXT NOT NULL, context TEXT NOT NULL,
                payload TEXT NOT NULL, checksum TEXT NOT NULL, success INTEGER NOT NULL,
                PRIMARY KEY(namespace, item));
        ''')

    def bind(self, identity, resume=False):
        encoded = json_text(identity)
        try:
            self.connection.execute('BEGIN IMMEDIATE')
            previous = self.connection.execute('SELECT value FROM metadata WHERE key=?', ('identity',)).fetchone()
            if previous is not None:
                if not resume:
                    raise FileExistsError(f'运行记录已存在；继续本次运行请添加 --resume: {self.path}')
                if previous[0] != encoded:
                    raise ValueError('续跑配置不一致：输入、代码、模型、依赖或分片数发生变化，请使用新运行名称')
            else:
                self.connection.execute('INSERT INTO metadata VALUES (?,?)', ('identity', encoded))
            self.connection.commit()
        except BaseException:
            self.connection.rollback()
            raise

    def metadata(self, key, default=None):
        row = self.connection.execute('SELECT value FROM metadata WHERE key=?', (key,)).fetchone()
        return json.loads(row[0]) if row is not None else default

    def set_metadata(self, key, value):
        with self.connection:
            self.connection.execute('INSERT OR REPLACE INTO metadata VALUES (?,?)', (key, json_text(value)))

    def get(self, namespace, item, context, successful_only=True):
        row = self.connection.execute('''SELECT context,payload,checksum,success FROM records
                                         WHERE namespace=? AND item=?''', (namespace, item)).fetchone()
        if row is None or row[0] != fingerprint(context) or (successful_only and not row[3]):
            return None
        if hashlib.sha256(row[1].encode('utf-8')).hexdigest() != row[2]:
            return None
        return json.loads(row[1])

    def put(self, namespace, item, context, payload, success=True):
        encoded = json_text(payload)
        with self.connection:
            self.connection.execute('INSERT OR REPLACE INTO records VALUES (?,?,?,?,?,?)', (
                namespace, item, fingerprint(context), encoded,
                hashlib.sha256(encoded.encode('utf-8')).hexdigest(), int(success)))

    def all(self, namespace):
        rows = self.connection.execute('SELECT item,payload,checksum FROM records WHERE namespace=?', (namespace,))
        return {item: json.loads(payload) for item, payload, checksum in rows
                if hashlib.sha256(payload.encode('utf-8')).hexdigest() == checksum}

    def close(self):
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class Timer:
    """累计实际运行的墙钟时间，续跑时不计入两次运行之间的等待。"""

    def __init__(self, store, key='elapsed_seconds'):
        self.store, self.key = store, key
        self.previous = float(store.metadata(key, 0.0))
        self.started = time.perf_counter()

    def seconds(self):
        return self.previous + time.perf_counter()-self.started

    def save(self):
        self.store.set_metadata(self.key, self.seconds())


@contextmanager
def exclusive_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f'同一运行或分片已在执行: {path}') from exc
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def metadata_directory(output_dir):
    output_dir = Path(output_dir).resolve()
    if output_dir.parent.name == 'wav':
        return output_dir.parent.parent/'metadata'/output_dir.name
    return output_dir.parent/(output_dir.name + '.metadata')
