"""Shared helpers for stable JSON fingerprints."""

import hashlib
import json


def digest(value):
    """Hash sorted JSON using ASCII escapes and the default JSON separators.

    These serialization defaults preserve existing RRL selections and caches,
    including Unicode inputs. The embedding cache uses a separate UTF-8 JSON
    convention and intentionally retains its own digest function.
    """
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
