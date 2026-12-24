"""Password hashing with scrypt from the standard library.

A stored hash is `scrypt$N$r$p$salt$key` (salt and key in base64), so the cost
can be raised later and old hashes still verify. Checking is constant time.

A hash that starts with `scrypt-once` instead is that of a one-time password: it
signs in like any other, but only to choose a new password (see access.py).
"""
import base64
import binascii
import hashlib
import hmac
import secrets

N = 2 ** 15             # CPU/memory cost: 32 MiB with r=8 (OWASP: N=2^15, r=8, p=3)
R = 8
P = 3
SALT_BYTES = 16
KEY_BYTES = 32
_MAX_MEMORY = 256 * 1024 * 1024
_MAX_COST = 2 ** 17     # a stored hash may not ask verification for more than this

SCHEME = "scrypt"
ONE_TIME = "scrypt-once"
_LETTERS = "abcdefghjkmnpqrstuvwxyz23456789"    # without those that look alike on paper: i l o 0 1

MIN_LENGTH = 10
MAX_LENGTH = 128


def check_strength(password):
    """The password if it is acceptable, else a ValueError saying why."""
    if not MIN_LENGTH <= len(password) <= MAX_LENGTH:
        raise ValueError(f"A password must be {MIN_LENGTH} to {MAX_LENGTH} characters long.")
    return password


def _derive(password, salt, n, r, p):
    return hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=n, r=r, p=p, dklen=KEY_BYTES,
        maxmem=_MAX_MEMORY)


def new_one_time() -> str:
    """A random password to hand out, such as k7wm-x2hp-9dcf: 59 bits, and never a number to a spreadsheet."""
    return "-".join("".join(secrets.choice(_LETTERS) for _ in range(4)) for _ in range(3))


def hash_password(password, n=N, one_time=False):
    salt = secrets.token_bytes(SALT_BYTES)
    key = _derive(password, salt, n, R, P)
    return "$".join([ONE_TIME if one_time else SCHEME, str(n), str(R), str(P),
                     base64.b64encode(salt).decode(), base64.b64encode(key).decode()])


def is_one_time(stored: str) -> bool:
    return stored.startswith(ONE_TIME + "$")


def verify_password(password, stored):
    """True when `password` produced `stored`; False for a wrong or unreadable hash."""
    try:
        scheme, n, r, p, salt, key = stored.split("$")
        n, r, p = int(n), int(r), int(p)
        salt, key = base64.b64decode(salt, validate=True), base64.b64decode(key, validate=True)
        if scheme not in (SCHEME, ONE_TIME) or not (2 <= n <= _MAX_COST and 1 <= r <= 16 and 1 <= p <= 16):
            return False
        candidate = _derive(password, salt, n, r, p)
    except (ValueError, binascii.Error, MemoryError):
        return False
    return hmac.compare_digest(candidate, key)
