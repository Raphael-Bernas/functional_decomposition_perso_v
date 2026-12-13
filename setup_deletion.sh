#!/usr/bin/env bash
# Install the two pinned estimator environments in the DEEL checkout.
set -eu
cd -- "$(dirname -- "$0")"
if [[ ! -x .venv/bin/python ]]; then
    echo "Create the main .venv with Python 3.11+ and your site's CUDA PyTorch first." >&2
    exit 1
fi
# The checkout may be shared by multiple GPU hosts.
exec 9>.venv/.deletion-install.lock
flock 9
.venv/bin/python -m pip install -r requirements-acl.txt
if [[ ! -x .venv-proxy/bin/python ]]; then
    if command -v python3.12 >/dev/null 2>&1; then
        python3.12 -m venv .venv-proxy
    else
        .venv/bin/python -m pip install uv
        .venv/bin/uv venv --seed --python 3.12 .venv-proxy
    fi
fi
.venv-proxy/bin/python -m pip --version >/dev/null 2>&1 || .venv-proxy/bin/python -m ensurepip
.venv-proxy/bin/python -m pip install -r requirements-frontier-proxy.txt
.venv/bin/python -c 'from importlib.metadata import version; from frontier_proxy import warm_proxy; assert version("shapiq") == "1.4.1" and warm_proxy() == "1.9.0"; print("Both estimator environments are ready.")'
