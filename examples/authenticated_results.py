"""Bind a returned score to one authenticated job. Requires cryptography>=42.

Use a separate, provisioned result key for each client and TFHE key version.
The evaluator gets the job and its input over an authenticated channel. It
selects the result key from the authenticated account and registered key
version. It never gets a TFHE secret key. Keep all client errors local.
"""

import json
import secrets
from threading import Lock

from cryptography.hazmat.primitives.ciphers.aead import AESGCMSIV

import veyl_tfhe


MAX_RESULT = 256 * 1024
NONCE_SIZE = 12
TAG_SIZE = 16


def binding(client_id: str, key_version: int, request_id: str) -> bytes:
    """Both ends construct this from the registered account and the original job."""
    return json.dumps(['score-v1', client_id, key_version, request_id],
                      separators=(',', ':')).encode('ascii')


def protect_result(result_key: bytes, job: bytes, data: bytes) -> bytes:
    """Evaluator side. The data is the complete decrypt-only file."""
    nonce = secrets.token_bytes(NONCE_SIZE)
    return nonce + AESGCMSIV(result_key).encrypt(nonce, data, job)


class PendingScore:
    """Keep this on the client. Never recreate the job from an incoming reply."""

    def __init__(self, client_id: str, key_version: int, result_key: bytes):
        self.job = binding(client_id, key_version, secrets.token_hex(16))
        self._cipher = AESGCMSIV(result_key)
        self._lock = Lock()
        self._used = False

    def receive(self, ctx: veyl_tfhe.Context, reply: bytes) -> veyl_tfhe.DecryptOnlyInteger:
        # Also bound the response in the transport before buffering it.
        if not NONCE_SIZE + TAG_SIZE < len(reply) <= NONCE_SIZE + TAG_SIZE + MAX_RESULT:
            raise ValueError('Invalid reply length')
        with self._lock:
            if self._used:
                raise ValueError('Job already completed')
            data = self._cipher.decrypt(reply[:NONCE_SIZE], reply[NONCE_SIZE:], self.job)
            score = ctx.load_decrypt_only_integer(
                data, max_bytes=MAX_RESULT, expected_batch_shape=(1,),
                expected_bit_width=8, expected_signed=False)
            self._used = True
            return score


def main():
    # Simulate provisioning and an encrypted result locally, without a GPU.
    result_key = AESGCMSIV.generate_key(bit_length=256)
    with veyl_tfhe.Context(api='CPU') as ctx:
        secret = ctx.make_secret_key(security_profile='integer-128')
        pending = PendingScore('client-a', 1, result_key)
        data = ctx.encrypt_integer(secret, [42], 8).to_decrypt_only().dumps()
        reply = protect_result(result_key, pending.job, data)
        score = pending.receive(ctx, reply)
        print(ctx.decrypt_integer(secret, score).tolist())


if __name__ == '__main__':
    main()
