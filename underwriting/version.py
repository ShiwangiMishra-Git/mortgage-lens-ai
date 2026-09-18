"""Source fingerprint captured once at process startup; never includes secrets."""
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_source_files = [ROOT / 'app.py', *sorted((ROOT / 'underwriting').glob('*.py'))]
_digest = sha256()
for _path in _source_files:
    _digest.update(str(_path.relative_to(ROOT)).encode())
    _digest.update(_path.read_bytes())
BUILD_ID = _digest.hexdigest()[:12]
