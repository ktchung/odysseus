#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec python3 scripts/macos_hybrid.py "$@"
