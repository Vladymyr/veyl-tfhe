"""Use the installed wheel as a client without a GPU.

Install only the wheel in a new virtual environment. Then run, outside the checkout:
/path/to/env/bin/python -I /path/to/check_installed_wheel.py /path/to/veyl_tfhe-*.whl
"""

from importlib.util import find_spec
from pathlib import Path
import sys

import numpy

import veyl_tfhe

BITS = [True, False, True, True]
NUMBERS = [0, 7, 255]


def check(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    version = Path(sys.argv[1]).name.split('-')[1]
    package = Path(veyl_tfhe.__file__).resolve()
    check(package.is_relative_to(Path(sys.prefix).resolve()), f'imported from {package}, not from the environment')
    check(find_spec('cupy') is None, 'CuPy is installed, so this is not a client environment')
    check(veyl_tfhe.__version__ == version, f'installed {veyl_tfhe.__version__}, expected {version}')

    for compact in (False, True):
        with veyl_tfhe.Context(api='CPU') as client:
            secret_key, cloud_key = client.make_key_pair(security_profile='integer-128', compact=compact)
            secret_file = secret_key.dumps()
            cloud_file = cloud_key.dumps()
            bits_file = client.encrypt(secret_key, BITS, compact=compact).dumps()
            numbers_file = client.encrypt_integer(secret_key, NUMBERS, 8, compact=compact).dumps()

        with veyl_tfhe.Context(api='CPU') as client:
            secret_key = client.load_secret_key(secret_file)
            client.load_cloud_key(cloud_file)
            bits = client.decrypt(secret_key, client.load_ciphertext(bits_file))
            numbers = client.decrypt_integer(secret_key, client.load_integer(numbers_file))
        check(numpy.array_equal(bits, BITS), f'decrypted bits {bits}, compact={compact}')
        check(numpy.array_equal(numbers, NUMBERS), f'decrypted integers {numbers}, compact={compact}')

    print(f'veyl-tfhe {version} works from {package.parent}')


if __name__ == '__main__':
    main()
