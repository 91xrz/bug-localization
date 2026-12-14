"""Verify frozen RRL implementations across the shared-digest extraction.

Only the exact reviewed import/provenance change may match the historical
runner. All other edits, including changes to the extracted helper, fail closed.
New runs record the actual source hashes, including utils.py.
"""

from pathlib import Path

from .snapshot import sha256_file

LEGACY_RRL_SHA256 = 'cee35e857b6fc097eeeed0d84f8be1e96d30de9b8d2857920ed7b80a9928c7ab'
EXTRACTED_RRL_SHA256 = 'e21375b680c56db21d91969bbb8c83360bd25407d7a22a95a5cf2f549f3e6bb4'
EXTRACTED_UTILS_SHA256 = 'f8eee2190476da6db696eddb81736f21d4aead4b1b4ec5e293156ae509cd5a35'


def verify_reference_implementation(reference, source=None):
    source = Path(source) if source is not None else Path(__file__).parent
    for name, expected in reference.items():
        actual = sha256_file(source / name)
        if actual == expected:
            continue
        if (name == 'rrl.py' and expected == LEGACY_RRL_SHA256
                and actual == EXTRACTED_RRL_SHA256
                and sha256_file(source / 'utils.py') == EXTRACTED_UTILS_SHA256):
            continue
        raise ValueError('Historical RRL implementation changed: ' + name)
