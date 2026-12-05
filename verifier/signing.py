"""Pure-Python RFC 8032 Ed25519 signing and verification (zero external dependencies).

Produces standard 64-byte Ed25519 signatures compatible byte-for-byte with
Deno WebCrypto (`crypto.subtle.verify("Ed25519", ...)`) and modern browser
Web Crypto APIs so Tier 1 GPU verifier receipts can be cryptographically verified
client-side without trusting any server.

License: Apache-2.0
"""

from __future__ import annotations

import hashlib
import json
import math
import secrets
from typing import Any

# RFC 8032 Ed25519 curve constants (Curve25519 twisted Edwards form)
_P = (1 << 255) - 19
_L = (1 << 252) + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)

_Point = tuple[int, int, int, int]  # Extended coordinates (X, Y, Z, T)


def _recover_x(y: int, sign: int) -> int:
    if y >= _P:
        raise ValueError("Invalid Ed25519 y coordinate")
    x2 = ((y * y - 1) * pow(_D * y * y + 1, _P - 2, _P)) % _P
    if x2 == 0:
        if sign:
            raise ValueError("Invalid Ed25519 point encoding")
        return 0
    x = pow(x2, (_P + 3) // 8, _P)
    if (x * x - x2) % _P != 0:
        x = (x * _I) % _P
    if (x * x - x2) % _P != 0:
        raise ValueError("Point is not on Ed25519 curve")
    if (x & 1) != sign:
        x = _P - x
    return x


_BY = (4 * pow(5, _P - 2, _P)) % _P
_BX = _recover_x(_BY, 0)
_BASE: _Point = (_BX, _BY, 1, (_BX * _BY) % _P)
_IDENTITY: _Point = (0, 1, 1, 0)


def _point_add(p1: _Point, p2: _Point) -> _Point:
    x1, y1, z1, t1 = p1
    x2, y2, z2, t2 = p2
    a = ((y1 - x1) * (y2 - x2)) % _P
    b = ((y1 + x1) * (y2 + x2)) % _P
    c = (2 * t1 * t2 * _D) % _P
    d = (2 * z1 * z2) % _P
    e = (b - a) % _P
    f = (d - c) % _P
    g = (d + c) % _P
    h = (b + a) % _P
    return ((e * f) % _P, (g * h) % _P, (f * g) % _P, (e * h) % _P)


def _point_mul(scalar: int, point: _Point) -> _Point:
    acc = _IDENTITY
    addend = point
    k = scalar
    while k > 0:
        if k & 1:
            acc = _point_add(acc, addend)
        addend = _point_add(addend, addend)
        k >>= 1
    return acc


def _encode_point(point: _Point) -> bytes:
    x, y, z, _t = point
    z_inv = pow(z, _P - 2, _P)
    x_aff = (x * z_inv) % _P
    y_aff = (y * z_inv) % _P
    encoded = bytearray(y_aff.to_bytes(32, "little"))
    encoded[31] |= (x_aff & 1) << 7
    return bytes(encoded)


def _decode_point(raw: bytes) -> _Point:
    if len(raw) != 32:
        raise ValueError("Ed25519 point must be 32 bytes")
    y_int = int.from_bytes(raw, "little")
    sign = (y_int >> 255) & 1
    y = y_int & ((1 << 255) - 1)
    x = _recover_x(y, sign)
    return (x, y, 1, (x * y) % _P)


def _clamp_seed(seed: bytes) -> tuple[int, bytes]:
    if len(seed) != 32:
        raise ValueError("Ed25519 private seed must be exactly 32 bytes")
    digest = hashlib.sha512(seed).digest()
    a_bytes = bytearray(digest[:32])
    a_bytes[0] &= 248
    a_bytes[31] &= 127
    a_bytes[31] |= 64
    return int.from_bytes(a_bytes, "little"), digest[32:]


def derive_public_key_hex(private_seed_hex: str) -> str:
    """Derive 32-byte raw Ed25519 public key hex from a 32-byte seed hex."""
    seed = bytes.fromhex(private_seed_hex.strip())
    a, _prefix = _clamp_seed(seed)
    return _encode_point(_point_mul(a, _BASE)).hex()


def generate_ed25519_keypair() -> tuple[str, str]:
    """Generate a fresh `(private_seed_hex, public_key_hex)` Ed25519 keypair."""
    seed_hex = secrets.token_hex(32)
    return seed_hex, derive_public_key_hex(seed_hex)


def ed25519_sign(private_seed_hex: str, message: bytes) -> str:
    """Compute a deterministic RFC 8032 Ed25519 signature hex (128 hex chars)."""
    seed = bytes.fromhex(private_seed_hex.strip())
    a, prefix = _clamp_seed(seed)
    pub_bytes = _encode_point(_point_mul(a, _BASE))

    r = int.from_bytes(hashlib.sha512(prefix + message).digest(), "little") % _L
    r_enc = _encode_point(_point_mul(r, _BASE))
    k = int.from_bytes(hashlib.sha512(r_enc + pub_bytes + message).digest(), "little") % _L
    s = (r + k * a) % _L
    return (r_enc + s.to_bytes(32, "little")).hex()


def ed25519_verify(public_key_hex: str, signature_hex: str, message: bytes) -> bool:
    """Verify an RFC 8032 Ed25519 signature against a 32-byte public key hex."""
    try:
        pub_bytes = bytes.fromhex(public_key_hex.strip())
        sig_bytes = bytes.fromhex(signature_hex.strip())
        if len(pub_bytes) != 32 or len(sig_bytes) != 64:
            return False
        pub_point = _decode_point(pub_bytes)
        r_bytes = sig_bytes[:32]
        r_point = _decode_point(r_bytes)
        s = int.from_bytes(sig_bytes[32:], "little")
        if s >= _L:
            return False
        k = int.from_bytes(hashlib.sha512(r_bytes + pub_bytes + message).digest(), "little") % _L
        lhs = _encode_point(_point_mul(s, _BASE))
        rhs = _encode_point(_point_add(r_point, _point_mul(k, pub_point)))
        return secrets.compare_digest(lhs, rhs)
    except Exception:
        return False


def _normalize_canonical_json(value: Any) -> Any:
    """Normalize integer floats (e.g. 0.0 -> 0) to match JS JSON.stringify and Postgres jsonb."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        return value
    if isinstance(value, dict):
        return {k: _normalize_canonical_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_canonical_json(v) for v in value]
    return value


def canonical_manifest_bytes(manifest: dict[str, Any]) -> bytes:
    """Serialize manifest JSON canonically to match Deno & browser WebCrypto verification."""
    normalized = _normalize_canonical_json(manifest)
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def sign_manifest(private_seed_hex: str, manifest: dict[str, Any]) -> str:
    """Sign a canonical verification manifest JSON object with Ed25519."""
    return ed25519_sign(private_seed_hex, canonical_manifest_bytes(manifest))


def verify_manifest(
    public_key_hex: str,
    signature_hex: str,
    manifest: dict[str, Any],
) -> bool:
    """Verify an Ed25519 signature over a canonical verification manifest."""
    return ed25519_verify(public_key_hex, signature_hex, canonical_manifest_bytes(manifest))
