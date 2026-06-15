"""
Encryption utilities for securely storing API keys at rest.
"""

from cryptography.fernet import Fernet
from app.config import get_settings


def get_fernet() -> Fernet:
    """Returns a Fernet instance keyed by the app's encryption_key."""
    settings = get_settings()
    return Fernet(settings.encryption_key.encode("utf-8"))


def encrypt_string(plaintext: str) -> str:
    """Encrypt a string and return the base64-encoded URL-safe ciphertext."""
    f = get_fernet()
    return f.encrypt(plaintext.encode("utf-8")).decode("utf-8")


def decrypt_string(ciphertext: str) -> str:
    """Decrypt a base64-encoded URL-safe ciphertext back to plaintext."""
    f = get_fernet()
    return f.decrypt(ciphertext.encode("utf-8")).decode("utf-8")
