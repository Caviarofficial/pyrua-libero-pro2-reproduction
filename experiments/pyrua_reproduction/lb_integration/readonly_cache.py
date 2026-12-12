"""Single-episode cache for explicitly deterministic, read-only provider responses."""
import copy
import dataclasses
import hashlib
import json
import math
import time


def encode_binary(value):
    if isinstance(value,bytes):
        return {"binary_sha256":hashlib.sha256(value).hexdigest(),"length":len(value)}
    raise TypeError(f"Unsupported response component {type(value).__name__}")


def response_digest(value):
    payload=dataclasses.asdict(value) if dataclasses.is_dataclass(value) else value
    encoded=json.dumps(payload,sort_keys=True,separators=(",",":"),default=encode_binary).encode()
    return hashlib.sha256(encoded).hexdigest()


class ReadonlyCache:
    def __init__(self, ttl_s=1., clock=time.monotonic):
        if not math.isfinite(ttl_s) or ttl_s<=0:
            raise ValueError("TTL must be positive")
        self.ttl_s=ttl_s
        self.clock=clock
        self.entries={}

    def lookup_or_call(self, *, episode, revision, camera, target, tool, kwargs,
                       provider_version, local_safe, readonly, provider):
        allowed=local_safe and readonly and tool in {"back_project","view_env_state"}
        if not allowed:
            return provider(),False
        # Every change to the visible scene or implementation gives a different key.
        key=json.dumps([episode,revision,camera,target,tool,kwargs,provider_version],
                       sort_keys=True,separators=(",",":"))
        now=self.clock()
        entry=self.entries.get(key)
        if entry is not None and now-entry["created"]<=self.ttl_s:
            if response_digest(entry["value"])==entry["sha256"]:
                return copy.deepcopy(entry["value"]),True
        value=provider()
        digest=response_digest(value)
        # Keep just the current scene to bound memory and prevent stale reuse.
        self.entries={k:v for k,v in self.entries.items() if v["lineage"]==(episode,revision)}
        self.entries[key]=dict(value=copy.deepcopy(value),created=self.clock(),
                               sha256=digest,lineage=(episode,revision))
        return value,False
