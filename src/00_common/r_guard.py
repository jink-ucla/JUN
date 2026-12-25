"""Inert compatibility shim (standard library only).

On the original server, the analysis plan was specified before the final evaluation (with knowledge of how earlier versions
of JUN had scored on the same benchmarks), and an open() hook plus a private, append-only record of declarations enforced
the order of declaration and readout: label files opened only after the test declaration listed the reading script and its
sha256. That record is not released, and it pinned the sha256 of the as-run files, so no cleaned copy could pass it. The
public pipeline therefore carries no such firewall; docs/PROVENANCE.md, section 3, lists which outputs record hashes.

No shipped script imports this module. It exists so that a harmless call left in a user's own script keeps working:
  install()            no-op
  exempt(path)         no-op
  require(*a, **k)     no-op, returns None
  gopen                the builtin open
  checked(path)        returns path
  denied(path)         returns False
  sha256_file(path)    sha256 hex digest of a file
  HEX                  regular expression of a 64-hex digest
Any other attribute (a function of the removed declaration record) raises AttributeError, so such a call fails loudly
instead of passing silently.
"""
import hashlib
import re

HEX = re.compile(r'[0-9a-f]{64}')
gopen = open


def install():
    """No-op (the open() hook of the original server is not part of this release)."""
    return None


def exempt(path):
    """No-op."""
    return None


def require(*args, **kwargs):
    """No-op: the public pipeline has no declaration record to check."""
    return None


def checked(path):
    """The path itself."""
    return path


def denied(path):
    """Never denied."""
    return False


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()
