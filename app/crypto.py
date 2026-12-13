import base64
import binascii
import hashlib
import hmac
import os
import unicodedata

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


class UserIdCryptoError(ValueError):
    pass


class UserIdCrypto:
    _AAD = b"personal-ai-chat:user-id:v1"

    def __init__(self, encryption_key: bytes, lookup_key: bytes) -> None:
        if len(encryption_key) != 32 or len(lookup_key) != 32:
            raise ValueError("User ID encryption and lookup keys must each be 32 bytes.")
        self._aes = AESGCM(encryption_key)
        self._lookup_key = lookup_key

    @staticmethod
    def decode_key(value: str) -> bytes:
        try:
            decoded = bytes.fromhex(value)
        except ValueError:
            raise ValueError("A cryptographic key is not valid hexadecimal.") from None
        if len(decoded) != 32:
            raise ValueError("Cryptographic keys must each be 32 bytes.")
        return decoded

    @staticmethod
    def normalize_user_id(user_id: str) -> str:
        return unicodedata.normalize("NFKC", user_id).strip().casefold()

    def lookup_hash(self, user_id: str) -> str:
        normalized = self.normalize_user_id(user_id)
        return hmac.new(
            self._lookup_key,
            normalized.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

    def encrypt_user_id(self, user_id: str) -> str:
        nonce = os.urandom(12)
        encrypted = self._aes.encrypt(nonce, user_id.encode("utf-8"), self._AAD)
        return base64.urlsafe_b64encode(nonce + encrypted).decode("ascii")

    def decrypt_user_id(self, encrypted_user_id: str) -> str:
        try:
            payload = base64.b64decode(
                encrypted_user_id.encode("ascii"),
                altchars=b"-_",
                validate=True,
            )
            if len(payload) < 12 + 16:
                raise UserIdCryptoError("Encrypted user ID is truncated.")
            plaintext = self._aes.decrypt(payload[:12], payload[12:], self._AAD)
            return plaintext.decode("utf-8")
        except (binascii.Error, InvalidTag, UnicodeDecodeError, UnicodeEncodeError, ValueError):
            raise UserIdCryptoError("Encrypted user ID could not be authenticated.") from None

    @staticmethod
    def matches(left: str, right: str) -> bool:
        return hmac.compare_digest(left, right)
