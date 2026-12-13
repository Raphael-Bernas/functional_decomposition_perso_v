#!/usr/bin/env bash
set -eu
exec "$(dirname -- "$0")/start_extended.sh" qwen2b "$@"
