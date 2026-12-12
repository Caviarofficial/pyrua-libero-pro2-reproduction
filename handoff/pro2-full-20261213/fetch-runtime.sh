#!/usr/bin/env bash
# Download and assemble the released Linux x86_64 runtime. No model execution.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
root="${1:?Usage: fetch-runtime.sh /path/to/runtime [/path/to/download-cache]}"
mkdir -p "$root"
root="$(cd "$root" && pwd)"
cache="${2:-$root/.download-cache}"
mkdir -p "$cache" "$root/official" "$root/weights/pi05/physical-intelligence/libero" "$root/openpi-data/big_vision" "$root/hf-cache"
cache="$(cd "$cache" && pwd)"
github=https://github.com/Caviarofficial/pyrua-libero-pro2-reproduction/releases/download/runtime-20261213
official=https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro2.0-Eval/resolve/d1933228f8be59f5d8fa1d8e2e251b463dfb64bc
pi05=https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT/resolve/6222623f635769bfc73c9472e29fab9b7fd8e027
fetch() {
    local out="$2"
    if [[ -s "$out" ]]; then return; fi
    mkdir -p "$(dirname "$out")"
    curl -fLSs --retry 4 -C - "$1" -o "$out.partial"
    mv -- "$out.partial" "$out"
}
verify() {
    local directory="$1" checksum="$2"
    (cd "$directory" && sha256sum -c "$checksum")
}
download_parts() {
    local group="$1" name part
    fetch "$github/$group.parts.sha256" "$cache/$group.parts.sha256"
    while read -r _ name; do
        part="${name#\*}"
        [[ "$part" =~ ^[a-z0-9.-]+$ ]]
        fetch "$github/$part" "$cache/$part"
        printf '%s\n' "$cache/$part"
    done < "$cache/$group.parts.sha256"
    verify "$cache" "$cache/$group.parts.sha256" >&2
}
install_group() {
    local group="$1"
    if [[ -e "$root/.$group-ready" ]]; then return; fi
    download_parts "$group" > "$cache/$group.list"
    mapfile -t parts < "$cache/$group.list"
    cat -- "${parts[@]}" | zstd -q -dc | tar -xf - --no-same-owner -C "$root"
    touch "$root/.$group-ready"
}
if [[ -e "$root/.complete" ]]; then
    echo "Run package already assembled: $root"
    exit 0
fi
for group in tools formal simenv pyenv vendor; do install_group "$group"; done
if [[ ! -e "$root/.sam3-ready" ]]; then
    download_parts sam3 > "$cache/sam3.list"
    mapfile -t parts < "$cache/sam3.list"
    cat -- "${parts[@]}" > "$root/weights/sam3.pt.partial"
    mv -- "$root/weights/sam3.pt.partial" "$root/weights/sam3.pt"
    fetch "$github/sam3.sha256" "$cache/sam3.sha256"
    fetch "$github/SAM-LICENSE.txt" "$root/weights/SAM-LICENSE.txt"
    verify "$root/weights" "$cache/sam3.sha256"
    touch "$root/.sam3-ready"
fi
for path in model.safetensors metadata.pt physical-intelligence/libero/norm_stats.json; do
    fetch "$pi05/$path" "$root/weights/pi05/$path"
done
verify "$root/weights/pi05" "$here/pi05.sha256"
fetch https://storage.googleapis.com/big_vision/paligemma_tokenizer.model "$root/openpi-data/big_vision/paligemma_tokenizer.model"
printf '%s  %s\n' 8986bb4f423f07f8c7f70d0dbe3526fb2316056c17bae71b1ea975e77a168fc6 "$root/openpi-data/big_vision/paligemma_tokenizer.model" | sha256sum -c -
if [[ ! -e "$root/official/install" ]]; then
    release="$cache/pro2-official"
    for path in assets.zip evaluation.zip manifests/assets_manifest.json manifests/evaluation_manifest.json scripts/prepare_evaluation.py; do
        fetch "$official/$path" "$release/$path"
    done
    printf '%s  %s\n' \
        1d9b1a256708b3e1906cd2730bdf980ff96a38930ae297c3cf950be794a04c08 "$release/assets.zip" \
        473def4e586eeee7e413092e93205d602c45551623746a5fc05893812acc1db2 "$release/evaluation.zip" \
        12f52ca5bb68d987d26c483aff0488adcddbdf6b8c5965bebf6df687dd6491c0 "$release/manifests/assets_manifest.json" \
        12682d7d644067f54f02534b93212599633b916d834dddf78f7eb3a7829ccebc "$release/manifests/evaluation_manifest.json" \
        46a50b03e7b6cece30c36a32ec99e1a94e945a8114263b8b7aa5c6e54f9d04e2 "$release/scripts/prepare_evaluation.py" | sha256sum -c -
    work="$(mktemp -d "$root/official/release-unpack.XXXXXX")"
    python3 "$release/scripts/prepare_evaluation.py" --download-dir "$release" --output-dir "$work/output"
    mv -- "$work/output/LIBERO-Pro-evaluation" "$root/official/install"
    rmdir -- "$work/output" "$work"
fi
cat > "$root/origin-prefixes.json" <<'JSON'
{
  "py311": "/media/caviar/CB11C1184414F5E2/agentic robot/rpent-reproduction/envs/probe-ubuntu22-py311",
  "simulator": "/media/caviar/CB11C1184414F5E2/agentic robot/third-benchmarks/LIBERO-Pro2.0/envs/libero-pro"
}
JSON
printf 'runtime assembled from release\n' > "$root/.complete"
echo "Run package assembled: $root"
