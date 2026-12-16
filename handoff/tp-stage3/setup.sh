#!/usr/bin/env bash
set -euo pipefail
kit="$(cd "$(dirname "$0")" && pwd)"
runtime="${1:?Usage: setup.sh RUNTIME_DIRECTORY}"
mkdir -p "$runtime"
runtime="$(cd "$runtime" && pwd)"
mkdir -p "$runtime"/{downloads,weights/pi05/physical-intelligence/libero,openpi-data/big_vision}
cache="$runtime/downloads"
official=https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro2.0-Eval/resolve/d1933228f8be59f5d8fa1d8e2e251b463dfb64bc
pi05=https://huggingface.co/RLinf/RLinf-Pi05-LIBERO-130-fullshot-SFT/resolve/6222623f635769bfc73c9472e29fab9b7fd8e027
fetch() {
    local url="$1" dest="$2"
    if [[ -s "$dest" ]]; then return; fi
    mkdir -p "$(dirname "$dest")"
    curl -fLSs --retry 4 -C - "$url" -o "$dest.partial"
    mv "$dest.partial" "$dest"
}
for prog in uv curl sha256sum tar bwrap; do command -v "$prog" >/dev/null; done
if [[ ! -f "$runtime/official/install/service-source/assets/task_manifest.json" ]]; then
    input="$cache/official"
    for path in assets.zip evaluation.zip manifests/assets_manifest.json manifests/evaluation_manifest.json scripts/prepare_evaluation.py; do
        fetch "$official/$path" "$input/$path"
    done
    (cd "$input" && sha256sum -c "$kit/official.sha256")
    mkdir -p "$runtime/official"
    work="$(mktemp -d "$runtime/official/unpack.XXXXXXXX")"
    python3 "$input/scripts/prepare_evaluation.py" --download-dir "$input" --output-dir "$work/out"
    mv "$work/out/LIBERO-Pro-evaluation" "$runtime/official/install"
    rmdir "$work/out" "$work"
fi
for path in model.safetensors metadata.pt physical-intelligence/libero/norm_stats.json; do
    fetch "$pi05/$path" "$runtime/weights/pi05/$path"
done
(cd "$runtime/weights/pi05" && sha256sum -c "$kit/../pro2-full-20261213/pi05.sha256")
fetch https://storage.googleapis.com/big_vision/paligemma_tokenizer.model "$runtime/openpi-data/big_vision/paligemma_tokenizer.model"
(cd "$runtime/openpi-data" && sha256sum -c "$kit/tokenizer.sha256")
if [[ ! -x "$runtime/model-env/bin/python" ]]; then uv venv --python 3.11 "$runtime/model-env"; fi
if [[ ! -f "$runtime/.model-deps-ready" ]]; then
    uv pip install --python "$runtime/model-env/bin/python" --no-deps --index https://download.pytorch.org/whl/cu128 'torch==2.7.1+cu128'
    uv pip install --python "$runtime/model-env/bin/python" --no-deps --index https://download.pytorch.org/whl/cu126 'torchvision==0.22.1+cu126'
    uv pip install --python "$runtime/model-env/bin/python" --no-deps -r "$kit/model-requirements.txt"
    touch "$runtime/.model-deps-ready"
fi
if [[ ! -x "$runtime/sim-env/bin/python" ]]; then uv venv --python 3.8 "$runtime/sim-env"; fi
if [[ ! -f "$runtime/.sim-deps-ready" ]]; then
    uv pip install --python "$runtime/sim-env/bin/python" --no-deps --index https://download.pytorch.org/whl/cpu \
        'torch==1.11.0+cpu' 'torchvision==0.12.0+cpu'
    uv pip install --python "$runtime/sim-env/bin/python" --no-deps -r "$kit/simulator-requirements.txt"
    touch "$runtime/.sim-deps-ready"
fi
if [[ ! -x "$runtime/node/bin/node" ]]; then
    node=node-v24.22.0-linux-x64
    fetch "https://nodejs.org/dist/v24.22.0/$node.tar.xz" "$cache/$node.tar.xz"
    (cd "$cache" && sha256sum -c "$kit/node.sha256")
    tar -xJf "$cache/$node.tar.xz" -C "$runtime"
    mv "$runtime/$node" "$runtime/node"
fi
if [[ ! -f "$runtime/codex/node_modules/@openai/codex/bin/codex.js" ]]; then
    mkdir -p "$runtime/codex"
    cp "$kit"/package*.json "$runtime/codex/"
    PATH="$runtime/node/bin:$PATH" npm ci --prefix "$runtime/codex" --omit=dev --ignore-scripts
fi
sam3="${TP68_SAM3:-$runtime/weights/sam3.pt}"
if [[ -s "$sam3" ]]; then
    expected="$(cut -d' ' -f1 "$kit/sam3.sha256")"
    actual="$(sha256sum "$sam3" | cut -d' ' -f1)"
    [[ "$expected" == "$actual" ]] || { echo 'SAM3 checkpoint digest differs.' >&2; exit 1; }
else
    echo 'Provide the official facebook/sam3 sam3.pt, or export TP68_SAM3 to the existing checkpoint.'
fi
echo "Setup complete. Run launch.sh check with this runtime directory."
