"""Bootstrap: load vendored pymedphys 0.41.0 (pure-python wheel unpacked to
/vault/agent/data/cache/scratch/pmp/x) without its heavy package __init__.
Exposes `gamma` == pymedphys.gamma from 0.41.0."""
import sys, types, importlib

ROOT = "/vault/agent/data/cache/scratch/pmp/x"
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if "pymedphys" not in sys.modules:
    pkg = types.ModuleType("pymedphys")
    pkg.__path__ = [ROOT + "/pymedphys"]
    sys.modules["pymedphys"] = pkg


def get_gamma():
    """Public 3-D gamma of pymedphys 0.41.0 = _gamma.implementation.gamma_shell
    (improved-shell method, Lowley 2010 / Biggs 2008 ref; no Vorlos filtering —
    directly comparable to our exhaustive lower-bound KD-tree search)."""
    impl = importlib.import_module("pymedphys._gamma.implementation")
    return impl.gamma_shell
