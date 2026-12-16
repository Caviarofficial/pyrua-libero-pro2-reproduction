"""Input transformations with untouched transport bytes when no change is safe."""
import gzip
import io
import json

from .prefix import move_guide
from .tools import select_tools


def decode(data, encoding):
    if encoding == 'gzip':
        data = gzip.decompress(data)
    elif encoding == 'zstd':
        import zstandard
        try:
            with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(data)) as stream:
                data = stream.read()
        except zstandard.ZstdError as exc:
            raise ValueError('Invalid zstd body') from exc
    elif encoding != 'identity':
        raise ValueError('Unsupported encoding')
    return json.loads(data)


def rewrite(data, encoding, *, tools=None, guide=None, stable_developer_prefix=False,
            expected_developer=None):
    if tools is None and guide is None:
        return data, encoding, 'disabled'
    try:
        payload = decode(data, encoding)
        if not isinstance(payload, dict):
            raise ValueError('Expected request object')
        changed = payload
        if tools is not None:
            changed = select_tools(changed, *tools)
        if guide is not None:
            changed = move_guide(changed, guide, stable_developer_prefix=stable_developer_prefix,
                                 expected_developer=expected_developer)
        if changed == payload:
            return data, encoding, 'unchanged'
        return json.dumps(changed, ensure_ascii=False, separators=(',', ':')).encode(), 'identity', 'rewritten'
    except (ValueError, TypeError, KeyError, AttributeError, OSError, EOFError, ImportError):
        return data, encoding, 'unsupported'
