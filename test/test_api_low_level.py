import io
import random

import pytest

from veyl_tfhe import *


@pytest.fixture(scope='module', params=[False, True], ids=['to_file', 'to_string'])
def to_file(request):
    return request.param


def test_serialize_secret_key(thread, key_pair, to_file):
    secret_key, cloud_key = key_pair

    if to_file:
        file_obj = io.BytesIO()
        secret_key.dump(file_obj)
        file_obj.seek(0)
        secret_key_loaded = VeylSecretKey.load(file_obj, thread)
    else:
        s = secret_key.dumps()
        secret_key_loaded = VeylSecretKey.loads(s, thread)

    assert secret_key_loaded == secret_key


def test_serialize_cloud_key(thread, key_pair, to_file):
    secret_key, cloud_key = key_pair

    if to_file:
        file_obj = io.BytesIO()
        cloud_key.dump(file_obj)
        file_obj.seek(0)
        cloud_key_loaded = VeylCloudKey.load(file_obj, thread)
    else:
        s = cloud_key.dumps()
        cloud_key_loaded = VeylCloudKey.loads(s, thread)

    assert cloud_key_loaded == cloud_key


def test_serialize_ciphertext(thread, key_pair, to_file):

    secret_key, cloud_key = key_pair
    size = 32
    rng = DeterministicRNG()
    bits = [random.choice([False, True]) for i in range(size)]
    ciphertext = encrypt(thread, rng, secret_key, bits)

    if to_file:
        file_obj = io.BytesIO()
        ciphertext.dump(file_obj)
        file_obj.seek(0)
        ciphertext_loaded = LweSampleArray.load(file_obj, thread)
    else:
        s = ciphertext.dumps()
        ciphertext_loaded = LweSampleArray.loads(s, thread)

    assert ciphertext_loaded == ciphertext
