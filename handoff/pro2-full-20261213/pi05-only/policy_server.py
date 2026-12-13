"""One private stdin/stdout session for the frozen LIBERO Pi0.5 policy."""
import base64
import hashlib
import io
import os
import json
import random
import sys
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rpent.robots.components.pi05_vla_client import Pi05VLAClient
from rpent.robots.components.pi05_vla_server import Pi05VLAFacade


def send(payload):
    print("PI05_REPLY " + json.dumps(payload, allow_nan=False), flush=True)


def main():
    from rlinf.models.embodiment.openpi.openpi_action_model import OpenPi0ForRLActionPrediction

    weights = Path(os.environ["PI05_CHECKPOINT_PATH"]).resolve()
    digest = hashlib.sha256()
    with (weights / "model.safetensors").open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != "4d9089c941793f170b625c2ed0ac7a3aa09b6f103e52dbbc82e67301529d6683":
        raise ValueError("Unexpected Pi0.5 weight digest")
    client = Pi05VLAClient(None, embodiment="libero")
    load_audit = {}
    original_init = OpenPi0ForRLActionPrediction.__init__

    def capture_keys(module, incompatible):
        load_audit["missing_keys"] = list(incompatible.missing_keys)
        load_audit["unexpected_keys"] = list(incompatible.unexpected_keys)
        named = dict(module.named_parameters(remove_duplicate=False))
        aliases = {k: [name for name, value in named.items()
                       if name not in incompatible.missing_keys and value is named.get(k)]
                   for k in incompatible.missing_keys}
        if incompatible.unexpected_keys or any(not names for names in aliases.values()):
            raise RuntimeError(f"Checkpoint has unmatched model parameters: {incompatible}")
        load_audit["loaded_aliases"] = aliases

    def initialize_on_device(module, *args, **kwargs):
        # Allocate model parameters on the selected GPU to fit the host RAM budget.
        with torch.device("cuda:0"):
            original_init(module, *args, **kwargs)
        module.register_load_state_dict_post_hook(capture_keys)

    with patch.object(OpenPi0ForRLActionPrediction, "__init__", initialize_on_device):
        policy = Pi05VLAFacade(model_path=str(weights), embodiment="libero")
    if not load_audit:
        raise RuntimeError("Checkpoint load was not observed")
    send({"ready": True, "device": torch.cuda.get_device_name(), "torch": torch.__version__,
          "cuda": torch.version.cuda, "python": sys.version.split()[0],
          "transformers": version("transformers"), "jax": version("jax"),
          "checkpoint_sha256": digest.hexdigest(),
          "load_audit": load_audit})
    for line in sys.stdin.buffer:
        message = json.loads(line)
        if message["step"] == 0:
            seed = message["seed"]
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        with np.load(io.BytesIO(base64.b64decode(message["sample"])), allow_pickle=False) as arrays:
            obs = {key: arrays[key] for key in ("main_images", "wrist_images", "states")}
        obs.update(task_descriptions=message["task"], extra_view_images=None)
        encoded = client.encode_obs(obs)
        actions = np.asarray(policy.predict(encoded, options={"mode": "eval"}))
        if actions.shape != (1, 5, 7) or not np.isfinite(actions).all():
            raise ValueError(f"Invalid action chunk {actions.shape}")
        send({"step": message["step"], "actions": actions[0].tolist()})


if __name__ == "__main__":
    main()
