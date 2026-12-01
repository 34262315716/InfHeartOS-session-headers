"""AES-GCM for the Tripo API-key envelope, with a pure-Python fallback.

Blender 4.2 ships Python 3.11 without ``cryptography``; newer Blender builds
have it. The envelope plaintext is ~70 bytes, so a straightforward table-free
AES + GHASH in Python is fast enough (a handful of blocks per request) and
keeps the add-on free of a platform wheel. ``cryptography`` is preferred when
importable; both paths produce ``ciphertext || tag`` like ``AESGCM.encrypt``.

Only 96-bit nonces are supported, which is what the adapter mandates.
"""

from __future__ import annotations

import hmac

try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM as _AESGCM
except ImportError:  # Blender 4.2 bundled Python
    _AESGCM = None

NONCE_BYTES = 12
TAG_BYTES = 16
_BLOCK = 16
# GCM reduction polynomial x^128 + x^7 + x^2 + x + 1 in the bit-reflected form GHASH uses.
_GF_R = 0xE1000000000000000000000000000000


class AuthenticationError(ValueError):
    """Tag mismatch: the data was tampered with or the key / nonce is wrong."""


# AES ------------------------------------------------------------------------
def _rotl8(value: int, shift: int) -> int:
    return ((value << shift) | (value >> (8 - shift))) & 0xFF


def _build_sbox() -> tuple[int, ...]:
    """Forward S-box from GF(2^8) inverses via the 3 / (1/3) generator walk."""
    sbox = [0] * 256
    p = q = 1
    while True:
        p = p ^ ((p << 1) & 0xFF) ^ (0x1B if p & 0x80 else 0)
        q ^= (q << 1) & 0xFF
        q ^= (q << 2) & 0xFF
        q ^= (q << 4) & 0xFF
        if q & 0x80:
            q ^= 0x09
        sbox[p] = q ^ _rotl8(q, 1) ^ _rotl8(q, 2) ^ _rotl8(q, 3) ^ _rotl8(q, 4) ^ 0x63
        if p == 1:
            break
    sbox[0] = 0x63
    return tuple(sbox)


_SBOX = _build_sbox()


def _xtime(value: int) -> int:
    value <<= 1
    return (value ^ 0x1B) & 0xFF if value & 0x100 else value


def _expand_key(key: bytes) -> list[list[int]]:
    """Round keys as 4-byte words; AES-128/192/256 by key length."""
    if len(key) not in (16, 24, 32):
        raise ValueError("AES key must be 16, 24 or 32 bytes")
    words_per_key = len(key) // 4
    rounds = words_per_key + 6
    words = [list(key[index:index + 4]) for index in range(0, len(key), 4)]
    rcon = 1
    for index in range(words_per_key, 4 * (rounds + 1)):
        word = list(words[index - 1])
        if index % words_per_key == 0:
            word = word[1:] + word[:1]
            word = [_SBOX[byte] for byte in word]
            word[0] ^= rcon
            rcon = _xtime(rcon)
        elif words_per_key > 6 and index % words_per_key == 4:
            word = [_SBOX[byte] for byte in word]
        words.append([a ^ b for a, b in zip(words[index - words_per_key], word)])
    return words


def _add_round_key(state: list[int], words: list[list[int]], round_index: int) -> None:
    for column in range(4):
        word = words[round_index * 4 + column]
        for row in range(4):
            state[column * 4 + row] ^= word[row]


def _mix_column(column: list[int]) -> list[int]:
    a0, a1, a2, a3 = column
    return [
        _xtime(a0) ^ (_xtime(a1) ^ a1) ^ a2 ^ a3,
        a0 ^ _xtime(a1) ^ (_xtime(a2) ^ a2) ^ a3,
        a0 ^ a1 ^ _xtime(a2) ^ (_xtime(a3) ^ a3),
        (_xtime(a0) ^ a0) ^ a1 ^ a2 ^ _xtime(a3),
    ]


def _encrypt_block(words: list[list[int]], block: bytes) -> bytes:
    """One AES forward block; ``state`` is column-major like the standard."""
    rounds = len(words) // 4 - 1
    state = list(block)
    _add_round_key(state, words, 0)
    for round_index in range(1, rounds + 1):
        state = [_SBOX[byte] for byte in state]
        # ShiftRows: row r rotates left by r; state index = column * 4 + row.
        shifted = state[:]
        for row in range(1, 4):
            for column in range(4):
                shifted[column * 4 + row] = state[((column + row) % 4) * 4 + row]
        state = shifted
        if round_index != rounds:
            mixed: list[int] = []
            for column in range(4):
                mixed.extend(_mix_column(state[column * 4:column * 4 + 4]))
            state = mixed
        _add_round_key(state, words, round_index)
    return bytes(state)


# GCM ------------------------------------------------------------------------
def _gf_multiply(x: int, y: int) -> int:
    z = 0
    v = x
    for bit in range(128):
        if (y >> (127 - bit)) & 1:
            z ^= v
        v = (v >> 1) ^ _GF_R if v & 1 else v >> 1
    return z


def _ghash(h: int, aad: bytes, ciphertext: bytes) -> int:
    def absorb(y: int, data: bytes) -> int:
        for offset in range(0, len(data), _BLOCK):
            block = data[offset:offset + _BLOCK].ljust(_BLOCK, b"\0")
            y = _gf_multiply(y ^ int.from_bytes(block, "big"), h)
        return y

    y = absorb(0, aad)
    y = absorb(y, ciphertext)
    lengths = (len(aad) * 8).to_bytes(8, "big") + (len(ciphertext) * 8).to_bytes(8, "big")
    return _gf_multiply(y ^ int.from_bytes(lengths, "big"), h)


def _counter_transform(words: list[list[int]], j0: bytes, data: bytes) -> bytes:
    prefix = j0[:12]
    counter = int.from_bytes(j0[12:], "big")
    out = bytearray()
    for offset in range(0, len(data), _BLOCK):
        counter = (counter + 1) & 0xFFFFFFFF
        keystream = _encrypt_block(words, prefix + counter.to_bytes(4, "big"))
        chunk = data[offset:offset + _BLOCK]
        out.extend(a ^ b for a, b in zip(chunk, keystream))
    return bytes(out)


def _require_nonce(nonce: bytes) -> None:
    if len(nonce) != NONCE_BYTES:
        raise ValueError(f"AES-GCM nonce must be {NONCE_BYTES} bytes")


def _pure_encrypt(key: bytes, nonce: bytes, plaintext: bytes, aad: bytes) -> bytes:
    _require_nonce(nonce)
    words = _expand_key(key)
    h = int.from_bytes(_encrypt_block(words, bytes(_BLOCK)), "big")
    j0 = nonce + (1).to_bytes(4, "big")
    ciphertext = _counter_transform(words, j0, plaintext)
    tag = _ghash(h, aad, ciphertext) ^ int.from_bytes(_encrypt_block(words, j0), "big")
    return ciphertext + tag.to_bytes(TAG_BYTES, "big")


def _pure_decrypt(key: bytes, nonce: bytes, data: bytes, aad: bytes) -> bytes:
    _require_nonce(nonce)
    if len(data) < TAG_BYTES:
        raise AuthenticationError("ciphertext shorter than the authentication tag")
    words = _expand_key(key)
    h = int.from_bytes(_encrypt_block(words, bytes(_BLOCK)), "big")
    j0 = nonce + (1).to_bytes(4, "big")
    ciphertext, tag = data[:-TAG_BYTES], data[-TAG_BYTES:]
    expected = _ghash(h, aad, ciphertext) ^ int.from_bytes(_encrypt_block(words, j0), "big")
    if not hmac.compare_digest(expected.to_bytes(TAG_BYTES, "big"), tag):
        raise AuthenticationError("authentication tag mismatch")
    return _counter_transform(words, j0, ciphertext)


# Public API ---------------------------------------------------------------
def encrypt(key: bytes, nonce: bytes, plaintext: bytes, aad: bytes = b"") -> bytes:
    """``ciphertext || 16-byte tag`` (same layout as ``AESGCM.encrypt``)."""
    if _AESGCM is not None:
        _require_nonce(nonce)
        return _AESGCM(key).encrypt(nonce, plaintext, aad or None)
    return _pure_encrypt(key, nonce, plaintext, aad)


def decrypt(key: bytes, nonce: bytes, data: bytes, aad: bytes = b"") -> bytes:
    """Inverse of :func:`encrypt`; raises :class:`AuthenticationError` on a bad tag."""
    if _AESGCM is not None:
        _require_nonce(nonce)
        try:
            return _AESGCM(key).decrypt(nonce, data, aad or None)
        except Exception as exc:  # cryptography.exceptions.InvalidTag
            raise AuthenticationError("authentication tag mismatch") from exc
    return _pure_decrypt(key, nonce, data, aad)


def pure_python_encrypt(key: bytes, nonce: bytes, plaintext: bytes, aad: bytes = b"") -> bytes:
    """The fallback implementation, exposed so tests can cross-check it."""
    return _pure_encrypt(key, nonce, plaintext, aad)


def pure_python_decrypt(key: bytes, nonce: bytes, data: bytes, aad: bytes = b"") -> bytes:
    return _pure_decrypt(key, nonce, data, aad)


def using_cryptography() -> bool:
    return _AESGCM is not None


__all__ = [
    "NONCE_BYTES",
    "TAG_BYTES",
    "AuthenticationError",
    "decrypt",
    "encrypt",
    "pure_python_decrypt",
    "pure_python_encrypt",
    "using_cryptography",
]
