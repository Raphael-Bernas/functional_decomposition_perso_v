"""Resumable, per-run records and prompt-specific caches of physical model responses."""
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import numpy as np


def clean(value):
    if isinstance(value, dict):
        return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def atomic(path, write, mode):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False) as f:
        try:
            write(f)
            f.flush()
            os.fsync(f.fileno())
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def save(path, data):
    atomic(path, lambda f:json.dump(clean(data), f, allow_nan=False, sort_keys=True), 'w')


def arrays(path, data):
    atomic(path, lambda f:np.savez_compressed(f, **data), 'wb')


def identity(row):
    return sha256(json.dumps(clean(row),sort_keys=True).encode()).hexdigest()


class Records:
    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=60)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('CREATE TABLE IF NOT EXISTS fits (key TEXT PRIMARY KEY, payload TEXT NOT NULL)')
        self.db.execute('CREATE TABLE IF NOT EXISTS done (key TEXT PRIMARY KEY)')
        self.db.commit()

    def finished(self, key):
        return self.db.execute('SELECT 1 FROM done WHERE key=?',(key,)).fetchone() is not None

    def commit(self, key, rows):
        with self.db:
            for i, row in enumerate(rows):
                self.db.execute('INSERT OR REPLACE INTO fits VALUES (?,?)',
                                (f'{key}.{i}', json.dumps(clean(row),allow_nan=False)))
            self.db.execute('INSERT OR REPLACE INTO done VALUES (?)',(key,))


class Responses(dict):
    """One coordinate system per prompt. Stored keys are compact model input IDs."""
    def __init__(self, file):
        self.db = sqlite3.connect(file)
        self.db.execute('CREATE TABLE IF NOT EXISTS outputs (k BLOB PRIMARY KEY, y BLOB NOT NULL)')
        super().__init__((k, np.frombuffer(v,'<f8')) for k,v in self.db.execute('SELECT k,y FROM outputs'))
        self.dirty = {}

    def __setitem__(self,k,value):
        self.dirty[k] = value
        super().__setitem__(k,value)
        if len(self.dirty)>=128:
            self.flush()

    def flush(self):
        if self.dirty:
            with self.db:
                self.db.executemany('INSERT OR REPLACE INTO outputs VALUES (?,?)',
                                    ((k,np.asarray(v,dtype='<f8').tobytes()) for k,v in self.dirty.items()))
            self.dirty.clear()

    def close(self):
        self.flush()
        self.db.close()
