#!/usr/bin/env bash
# Совместимость: то же, что диск.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
exec "${ROOT}/диск.sh" "$@"
