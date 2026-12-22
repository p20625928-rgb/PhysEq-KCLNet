"""
Automatic SHA-256-verified reassembly of chunked Hard-InvDG data archives.

To keep every repository blob compact across git hosts without requiring Git LFS,
`data/hard_invdg_benchmark.npz` and `data/hard_invdg_28class.mat` are stored as
3-MB chunks under `data/parts/` and transparently reassembled on first use.
"""
import hashlib
from pathlib import Path

EXPECTED_SHA256 = {
    "hard_invdg_benchmark.npz": "c336faaf9348b6265f01294828c3316b9d3a1fc62c123cda8f6208ecc59e2bc6",
    "hard_invdg_28class.mat": "b96c6fe643eec5c0c2a3439c00c001992c59d1b506c8ef3b6672b90039e9849d",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ensure_data_file(data_dir: Path, filename: str) -> Path:
    data_dir = Path(data_dir)
    target = data_dir / filename
    expected = EXPECTED_SHA256.get(filename)
    if target.is_file():
        if expected is None or _sha256_file(target) == expected:
            return target
    parts = sorted((data_dir / "parts").glob(f"{filename}.part*"))
    if not parts:
        raise FileNotFoundError(
            f"Neither {target} nor chunked files under {data_dir / 'parts'} were found."
        )
    tmp = data_dir / f".{filename}.reassembling"
    h = hashlib.sha256()
    with tmp.open("wb") as out_f:
        for p in parts:
            buf = p.read_bytes()
            h.update(buf)
            out_f.write(buf)
    digest = h.hexdigest()
    if expected is not None and digest != expected:
        tmp.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch reassembling {filename}: got {digest}, expected {expected}"
        )
    tmp.replace(target)
    return target


if __name__ == "__main__":
    default_data_dir = Path(__file__).resolve().parent.parent / "data"
    for name in EXPECTED_SHA256:
        out_path = ensure_data_file(default_data_dir, name)
        print(f"Verified {out_path} ({out_path.stat().st_size / 1048576:.2f} MB)")
