# D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\core\security.py
"""Password hashing with PBKDF2-HMAC-SHA256 from the standard library (no extra dependency).

Stored format: pbkdf2_sha256$<iterations>$<salt hex>$<hash hex>. 600,000 iterations follows the
OWASP Password Storage Cheat Sheet recommendation for PBKDF2-HMAC-SHA256 [VERIFY current value].
"""

from __future__ import annotations

import hashlib
import hmac
import secrets

ITERATIONS = 600_000


def hash_password(password: str, iterations: int = ITERATIONS) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations, salt_hex, digest_hex = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations))
    except (ValueError, AttributeError):
        return False
    return hmac.compare_digest(digest.hex(), digest_hex)
