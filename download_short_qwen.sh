#!/usr/bin/env bash
# Run on the computer that should receive the compressed results.
set -eu
host=${1:-deel16}
dest=${2:-"$HOME/Downloads/qwen2b-deletion-results-verified.tar.gz"}
repo=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$(dirname -- "$dest")"
if [[ -f "$dest" ]]; then
    echo "Checking existing archive at $dest"
    python3 "$repo/deletion_export.py" --verify "$dest"
    exit 0
fi
part=$(mktemp "$dest.part.XXXXXX")
trap 'rm -f -- "$part"' EXIT
ssh -T "$host" 'cd ~/VSC && python3 - qwen2b --work-dir token_decomposition_study_results' \
    < "$repo/deletion_export.py" > "$part"
python3 "$repo/deletion_export.py" --verify "$part"
mv -- "$part" "$dest"
echo "Saved $dest"
