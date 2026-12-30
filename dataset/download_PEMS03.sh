#!/usr/bin/env bash
set -Eeuo pipefail

# STMNet: PEMS03. SHA-256 identifies the exact benchmark file.
base="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
dest="$base/PEMS/PEMS03.npz"
url="https://huggingface.co/datasets/dunzane/time-series-dataset/resolve/c791cfc7726f1ceb0e47259950f069a75142e0bd/LSF/PEMS/PEMS03.npz"
expected="34859517425eded66a0014db63de54b95d0428c38890741a1710ed4d3b043de8"

verify() {
    local actual
    if command -v sha256sum >/dev/null 2>&1; then
        actual="$(sha256sum < "$1")"
    elif command -v shasum >/dev/null 2>&1; then
        actual="$(shasum -a 256 < "$1")"
    else
        echo "Install sha256sum or shasum to verify PEMS03." >&2
        exit 1
    fi
    [[ "${actual%% *}" == "$expected" ]]
}

mkdir -p "$(dirname -- "$dest")"
if [[ -f "$dest" ]] && verify "$dest"; then
    echo "PEMS03 already verified: $dest"
    exit 0
fi

tmp="$(mktemp "$dest.part.XXXXXX")"
trap 'rm -f -- "$tmp"' EXIT
echo "Downloading PEMS03..."
if command -v curl >/dev/null 2>&1; then
    curl -fLsS --retry 5 --retry-delay 5 --connect-timeout 30 -o "$tmp" "$url"
elif command -v wget >/dev/null 2>&1; then
    wget --tries=5 --timeout=60 -O "$tmp" "$url"
else
    echo "Install curl or wget to download PEMS03." >&2
    exit 1
fi
if ! verify "$tmp"; then
    echo "SHA-256 mismatch for PEMS03. No file was installed." >&2
    exit 1
fi
mv -f -- "$tmp" "$dest"
echo "Verified PEMS03: $dest"
