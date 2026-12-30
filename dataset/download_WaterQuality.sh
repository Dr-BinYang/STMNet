#!/usr/bin/env bash
set -Eeuo pipefail

# STMNet: WaterQuality. SHA-256 identifies the exact benchmark file.
base="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
dest="$base/TIME-ProcessedCSV/Water_Quality_Darwin/15T/item_3.csv"
url="https://huggingface.co/datasets/Real-TSF/TIME-ProcessedCSV/resolve/683bb21b470f5a26586e1ab2295f0a2a1529ef0f/Water_Quality_Darwin/15T/item_3.csv"
expected="88c2ecea7de863fee76daba68392ca8209122d87a1832d0c37f43bb775b9b186"

verify() {
    local actual
    if command -v sha256sum >/dev/null 2>&1; then
        actual="$(sha256sum < "$1")"
    elif command -v shasum >/dev/null 2>&1; then
        actual="$(shasum -a 256 < "$1")"
    else
        echo "Install sha256sum or shasum to verify WaterQuality." >&2
        exit 1
    fi
    [[ "${actual%% *}" == "$expected" ]]
}

mkdir -p "$(dirname -- "$dest")"
if [[ -f "$dest" ]] && verify "$dest"; then
    echo "WaterQuality already verified: $dest"
    exit 0
fi

tmp="$(mktemp "$dest.part.XXXXXX")"
trap 'rm -f -- "$tmp"' EXIT
echo "Downloading WaterQuality..."
if command -v curl >/dev/null 2>&1; then
    curl -fLsS --retry 5 --retry-delay 5 --connect-timeout 30 -o "$tmp" "$url"
elif command -v wget >/dev/null 2>&1; then
    wget --tries=5 --timeout=60 -O "$tmp" "$url"
else
    echo "Install curl or wget to download WaterQuality." >&2
    exit 1
fi
if ! verify "$tmp"; then
    echo "SHA-256 mismatch for WaterQuality. No file was installed." >&2
    exit 1
fi
mv -f -- "$tmp" "$dest"
echo "Verified WaterQuality: $dest"
