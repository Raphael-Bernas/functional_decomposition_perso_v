"""Isolate the official shapiq 1.9.0 ProxySHAP from the pinned 1.4.1 comparators.

Only NumPy arrays cross the pipe. The child never sees the model or the audit
answers; the parent evaluates and meters the official sampled masks. Raw tree
predictions are calculated on the small Boolean cube, without neural-model calls.
"""
import atexit
from functools import lru_cache
from importlib.metadata import version
import io
import json
import os
import resource
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np


def _send(pipe, **values):
    with io.BytesIO() as data:
        np.savez(data, **values)
        size = data.tell()
        pipe.write(struct.pack('>Q', size))
        pipe.write(data.getbuffer())
    pipe.flush()


def _receive(pipe):
    header = pipe.read(8)
    if not header:
        raise EOFError('ProxySHAP worker closed its pipe')
    size, = struct.unpack('>Q', header)
    raw = pipe.read(size)
    if len(raw) != size:
        raise EOFError('Truncated local ProxySHAP worker response')
    with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
        result = dict(arrays)
    if 'error' in result:
        raise RuntimeError(str(result['error']))
    return result


def _interpreter():
    override = os.getenv('FRONTIER_PROXY_PYTHON')
    if override:
        return Path(override).expanduser().absolute()
    root = Path(__file__).resolve().parent
    for path in (root/'.venv-proxy/bin/python', root.parent/'.cache/frontier-proxy-env/bin/python'):
        if path.is_file():
            return path
    raise FileNotFoundError('Set FRONTIER_PROXY_PYTHON to the interpreter with requirements-frontier-proxy.txt installed')


@lru_cache(maxsize=1)
def _worker():
    python = _interpreter()
    env = os.environ.copy()
    env.pop('PYTHONPATH', None)
    for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS'):
        env[key] = '1'
    env.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'local-frontier-mpl'))
    if sys.platform == 'darwin':
        # The macOS XGBoost wheel needs libomp. The isolated sklearn wheel ships it.
        libraries = list((python.parent.parent/'lib').glob('python*/site-packages/sklearn/.dylibs/libomp.dylib'))
        if libraries:
            env['DYLD_LIBRARY_PATH'] = os.pathsep.join(filter(None, (str(libraries[0].parent), env.get('DYLD_LIBRARY_PATH'))))
    proc = subprocess.Popen([str(python), '-u', str(Path(__file__).resolve()), '--worker'],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
    atexit.register(proc.terminate)
    return proc


def reset_worker():
    # A timeout during IPC can leave an unread response. Start a fresh protocol.
    if _worker.cache_info().currsize:
        proc = _worker()
        proc.kill()
        proc.wait()
        proc.stdin.close()
        proc.stdout.close()
        _worker.cache_clear()


def fit_proxy(d, order, game, budget, seed):
    proc = _worker()
    _send(proc.stdin, op='design', d=d, order=order, budget=budget, seed=seed)
    design = _receive(proc.stdout)['masks']
    # The worker may retain an unfinished design if this call is censored.
    # Its next 'design' message starts fresh and discards the old one.
    values = np.asarray(game(design.tolist()), dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or len(values) != len(design) or not np.isfinite(values).all():
        raise ValueError('ProxySHAP needs finite coalition-by-output responses')
    _send(proc.stdin, op='fit', values=values)
    result = _receive(proc.stdout)
    info = json.loads(str(result['metadata']))
    info.update(coalitions=len(design), sampled_masks=design.tolist(), game_exact=False)
    return result['support'], result['coefficients'], result['raw_cube'], info


def warm_proxy():
    """Import the isolated library before timing loaded-model fits."""
    proc = _worker()
    _send(proc.stdin, op='warm')
    return str(_receive(proc.stdout)['version'])


def _serve():
    from shapiq.approximator import ProxySHAP
    from shapiq.approximator.proxy._routes import _extract_proxy_interactions, fit_proxy as fit_native
    from xgboost import XGBRegressor
    if version('shapiq') != '1.9.0':
        raise RuntimeError('Proxy worker requires shapiq==1.9.0')
    state = None
    reader, writer = sys.stdin.buffer, sys.stdout.buffer
    while True:
        try:
            message = _receive(reader)
        except EOFError:
            return
        try:
            op = str(message['op'])
            if op == 'warm':
                _send(writer, version=version('shapiq'))
                continue
            if op == 'design':
                d, order, budget, seed = [int(message[k]) for k in ('d','order','budget','seed')]
                # Explicit estimator prevents the library's missing-XGBoost fallback to a CART tree.
                estimator = ProxySHAP(d, max_order=order, index='SV' if order == 1 else 'k-SII',
                                      proxy_model=XGBRegressor(n_jobs=1, random_state=seed), hpo=False,
                                      adjustment=False, random_state=seed)
                estimator._sampler.sample(budget)
                bits = estimator._sampler.coalitions_matrix
                masks = bits @ (1 << np.arange(d))
                state = (estimator, bits, d, order)
                _send(writer, masks=masks)
                continue
            if op != 'fit' or state is None:
                raise ValueError('A ProxySHAP fit requires a design')
            estimator, bits, d, order = state
            state = None
            values = message['values']
            baseline = values[estimator._sampler.empty_coalition_index]
            width = values.shape[1]
            full_bits = ((np.arange(1 << d)[:, None] >> np.arange(d)) & 1).astype(bool)
            raw = np.empty((1 << d, width))
            coef = {0: baseline.copy()}
            training_seconds = extraction_seconds = raw_seconds = 0.
            native_interactions_per_channel = []
            for i in range(width):
                start = perf_counter()
                fitted = fit_native(estimator.proxy_model, bits, values[:, i]-baseline[i], max_order=order)
                training_seconds += perf_counter()-start
                start = perf_counter()
                # These are precisely the route, grand query, empty baseline and
                # final intercept assignment used by public ProxySHAP.approximate.
                interactions = _extract_proxy_interactions(
                    fitted, baseline_value=float(baseline[i]), max_order=order,
                    approximation_index=estimator.approximation_index, target_index=estimator.index,
                    budget=len(bits), n_players=d)
                native_interactions_per_channel.append(sum(bool(key) for key in interactions.interactions))
                for subset, value in interactions.interactions.items():
                    if not subset:
                        continue
                    mask = sum(1 << int(bit) for bit in subset)
                    if mask not in coef:
                        coef[mask] = np.zeros(width)
                    coef[mask][i] = value
                extraction_seconds += perf_counter()-start
                start = perf_counter()
                raw[:, i] = fitted.predict(full_bits).astype(float) + baseline[i]
                raw_seconds += perf_counter()-start
            support = np.array(sorted(coef))
            info = dict(backend='shapiq.ProxySHAP/XGBoost/native sample+fit+tree readout',
                        version=version('shapiq'), xgboost=version('xgboost'), threads=1,
                        hpo=False, adjustment=False, pairing=True, fitted_scalar_models=width,
                        index=estimator.index, represented_union_count=len(support)-1,
                        native_interactions_per_channel=native_interactions_per_channel,
                        worker_high_water_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                            (1 if sys.platform == 'darwin' else 1024),
                        tree_training_seconds=training_seconds,
                        tree_extraction_seconds=extraction_seconds, raw_tree_audit_seconds=raw_seconds)
            _send(writer, support=support, coefficients=np.stack([coef[m] for m in support]),
                  raw_cube=raw, metadata=json.dumps(info))
        except Exception as exc:
            _send(writer, error=f'{type(exc).__name__}: {exc}')


if __name__ == '__main__':
    _serve()
