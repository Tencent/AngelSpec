#!/usr/bin/env bash
set -euo pipefail

: "${HY41_FLASH_TARGET_MODEL:?set HY41_FLASH_TARGET_MODEL to the BF16 checkpoint}"
: "${ANGELSPEC_RUN_DIR:?set ANGELSPEC_RUN_DIR to a shared run directory}"

config=configs/vllm_hy_v4_1_flash_dfly21.yaml
if [[ -f "${1:-}" ]]; then
    config="$(realpath -- "$1")"
    shift
fi

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
exec python3 -m angelspec.train_entry --config "$config" "$@"
