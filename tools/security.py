"""Ed25519 cryptographic signing and verification for firmware and TFLite model blobs."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
    load_pem_private_key,
    load_pem_public_key,
)


def generate_keypair(priv_path: str | Path, pub_path: str | Path) -> tuple[Path, Path]:
    """Generate an Ed25519 signing keypair in PEM format."""
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key()

    p_priv = Path(priv_path)
    p_pub = Path(pub_path)
    p_priv.parent.mkdir(parents=True, exist_ok=True)
    p_pub.parent.mkdir(parents=True, exist_ok=True)

    p_priv.write_bytes(
        priv.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption())
    )
    p_pub.write_bytes(pub.public_bytes(Encoding.PEM, PublicFormat.SubjectPublicKeyInfo))
    return p_priv, p_pub


def sign_blob(
    blob_path: str | Path,
    priv_key_path: str | Path,
    manifest_path: str | Path | None = None,
) -> dict[str, str]:
    """Compute SHA-256 and Ed25519 signature over `blob_path` and optionally write manifest JSON."""
    data = Path(blob_path).read_bytes()
    priv = load_pem_private_key(Path(priv_key_path).read_bytes(), password=None)
    if not isinstance(priv, Ed25519PrivateKey):
        raise TypeError("Expected Ed25519 private key.")

    digest_hex = hashlib.sha256(data).hexdigest()
    sig = priv.sign(data)
    manifest = {
        "file": Path(blob_path).name,
        "size_bytes": str(len(data)),
        "sha256": digest_hex,
        "algorithm": "Ed25519",
        "signature_b64": base64.b64encode(sig).decode("ascii"),
    }
    if manifest_path is not None:
        mp = Path(manifest_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_blob(
    blob_path: str | Path,
    pub_key_path: str | Path,
    manifest: dict[str, str] | str | Path,
) -> bool:
    """Verify SHA-256 and Ed25519 signature of `blob_path` against `manifest`."""
    data = Path(blob_path).read_bytes()
    pub = load_pem_public_key(Path(pub_key_path).read_bytes())
    if not isinstance(pub, Ed25519PublicKey):
        raise TypeError("Expected Ed25519 public key.")

    if isinstance(manifest, (str, Path)):
        manifest_dict = json.loads(Path(manifest).read_text(encoding="utf-8"))
    else:
        manifest_dict = manifest

    if hashlib.sha256(data).hexdigest() != manifest_dict.get("sha256"):
        return False

    try:
        sig = base64.b64decode(manifest_dict["signature_b64"])
        pub.verify(sig, data)
        return True
    except (InvalidSignature, KeyError, ValueError):
        return False
