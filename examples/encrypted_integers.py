#!/usr/bin/env python3
"""Cap encrypted prices: the client encrypts without a GPU, the server computes on a GPU.

Each function receives and returns bytes, as if the client and the server were
two computers. The server never sees the secret key, the prices or the results.
"""

import numpy as np
import veyl_tfhe
from veyl_tfhe import integer

PRICES = np.array([40, 85, 95, 120])
SHIPPING = np.array([10, 10, 20, 20])
LIMIT = 100  # public: the server can read it


def client_encrypt(client, secret_key):
    prices = client.encrypt_integer(secret_key, PRICES, bit_width=8)
    shipping = client.encrypt_integer(secret_key, SHIPPING, bit_width=8)
    return prices.dumps(), shipping.dumps()


def server_compute(cloud_key_bytes, prices_bytes, shipping_bytes):
    with veyl_tfhe.Context() as server:
        evaluator = server.make_integer_evaluator(server.load_cloud_key(cloud_key_bytes))
        prices = server.load_integer(prices_bytes)
        shipping = server.load_integer(shipping_bytes)

        total = integer.add_uint(evaluator, prices, shipping)
        over_limit = integer.lt_uint(evaluator, LIMIT, total)
        to_pay = integer.select(evaluator, over_limit, LIMIT, total)
        return over_limit.dumps(), to_pay.dumps()


def client_decrypt(client, secret_key, over_limit_bytes, to_pay_bytes):
    over_limit = client.decrypt(secret_key, client.load_integer(over_limit_bytes))
    to_pay = client.decrypt_integer(secret_key, client.load_integer(to_pay_bytes))
    return over_limit, to_pay


def main():
    client = veyl_tfhe.Context(api='CPU')
    secret_key, cloud_key = client.make_key_pair(security_profile='integer-128')
    results = server_compute(cloud_key.dumps(), *client_encrypt(client, secret_key))
    over_limit, to_pay = client_decrypt(client, secret_key, *results)

    np.testing.assert_array_equal(over_limit, PRICES + SHIPPING > LIMIT)
    np.testing.assert_array_equal(to_pay, np.minimum(PRICES + SHIPPING, LIMIT))
    print('price  shipping  over limit  to pay')
    for row in zip(PRICES, SHIPPING, over_limit, to_pay):
        print('{:5d}  {:8d}  {!s:>10}  {:6d}'.format(*row))


if __name__ == '__main__':
    main()
