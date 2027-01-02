#!/bin/bash
set -eu
cd "$(dirname "$0")"
exec python3 -m scripts.stop_macos_hybrid "$@"
