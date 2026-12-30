#!/usr/bin/env bash
set -Eeuo pipefail

base="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
datasets=(ETTh2 ETTm1 ETTm2 Weather Solar-Energy Traffic PEMS03 PEMS04 EWELD NEM Carpark Wind Current WaterQuality)
for name in "${datasets[@]}"; do
    if [[ ! -f "$base/download_$name.sh" ]]; then
        echo "Missing dataset/download_$name.sh. Download the complete dataset directory." >&2
        exit 1
    fi
done
for i in "${!datasets[@]}"; do
    name="${datasets[i]}"
    echo "[$((i+1))/${#datasets[@]}] $name"
    if ! bash "$base/download_$name.sh"; then
        echo "Download failed for $name. Rerun download_all.sh to retry." >&2
        exit 1
    fi
done
echo "All 14 STMNet datasets are ready."
