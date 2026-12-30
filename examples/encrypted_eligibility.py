#!/usr/bin/env python3
"""Evaluate (member AND paid) OR exempt in separate local processes."""

import argparse
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import veyl_tfhe


def _write_private_text(path, text):
    target = os.fspath(path)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, 'O_NOFOLLOW'):
        flags |= os.O_NOFOLLOW
    fd = os.open(target, flags, 0o600)
    try:
        try:
            stream = os.fdopen(fd, 'w', encoding='utf-8')
        except BaseException:
            os.close(fd)
            raise
        with stream:
            stream.write(text)
    except BaseException:
        try:
            os.unlink(target)
        except OSError:
            pass
        raise


def prepare(client_dir, evaluator_dir, degree, security_profile='balanced-128'):
    if security_profile == 'research':
        security_profile = None
    client_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    evaluator_dir.mkdir(parents=True, exist_ok=True)
    inputs = np.array(list(itertools.product([False, True], repeat=3)))
    with veyl_tfhe.Context(api='CPU') as ctx:
        start = time.perf_counter()
        secret_key, cloud_key = ctx.make_key_pair(
            tlwe_polynomial_degree=degree, security_profile=security_profile)
        keygen_ms = (time.perf_counter() - start) * 1000
        secret_key.save_private(client_dir / 'secret.bin')
        with (evaluator_dir / 'cloud.bin').open('wb') as stream:
            cloud_key.dump(stream)
        for column, name in enumerate(('member', 'paid', 'exempt')):
            with (evaluator_dir / f'{name}.bin').open('wb') as stream:
                ctx.encrypt(secret_key, inputs[:, column]).dump(stream)
    _write_private_text(client_dir / 'inputs.json', json.dumps(inputs.tolist()))
    print(f'Client: encrypted 8 cases; key generation {keygen_ms:.2f} ms', flush=True)


def evaluate(evaluator_dir):
    with veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=False) as ctx:
        with (evaluator_dir / 'cloud.bin').open('rb') as stream:
            cloud_key = ctx.load_cloud_key(stream, max_bytes=2**31)
        vm = ctx.make_virtual_machine(cloud_key)
        ciphertexts = []
        for name in ('member', 'paid', 'exempt'):
            with (evaluator_dir / f'{name}.bin').open('rb') as stream:
                ciphertexts.append(vm.load_ciphertext(stream, max_bytes=2**20, expected_shape=(8,)))
        ctx.thread.synchronize()
        start = time.perf_counter()
        result = vm.gate_or(vm.gate_and(*ciphertexts[:2]), ciphertexts[2])
        ctx.thread.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000
        with (evaluator_dir / 'result.bin').open('wb') as stream:
            result.dump(stream)
    print(f'Evaluator: processed ciphertexts without secret key; {elapsed_ms:.2f} ms', flush=True)


def verify(client_dir, evaluator_dir):
    inputs = np.array(json.loads((client_dir / 'inputs.json').read_text()), dtype=np.bool_)
    expected = (inputs[:, 0] & inputs[:, 1]) | inputs[:, 2]
    with veyl_tfhe.Context(api='CPU') as ctx:
        with (client_dir / 'secret.bin').open('rb') as stream:
            secret_key = ctx.load_secret_key(stream, max_bytes=2**20)
        with (evaluator_dir / 'result.bin').open('rb') as stream:
            result = ctx.load_ciphertext(stream, max_bytes=2**20, expected_shape=(8,))
        actual = ctx.decrypt(secret_key, result)
    np.testing.assert_array_equal(actual, expected)
    print('Client: decrypted and verified all 8 cases', flush=True)
    print('member  paid  exempt  eligible')
    print('------  ----  ------  --------')
    for row, answer in zip(inputs, actual):
        print(f'{int(row[0]):6d}  {int(row[1]):4d}  {int(row[2]):6d}  {int(answer):8d}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        'stage', nargs='?', choices=['run', 'prepare', 'evaluate', 'verify'], default='run',
        help='workflow stage to run (default: run)')
    parser.add_argument(
        '--client-dir', type=Path,
        help='directory for client secret key and inputs')
    parser.add_argument(
        '--evaluator-dir', type=Path,
        help='directory for cloud key and ciphertexts')
    parser.add_argument(
        '--degree', type=int, choices=[1024, 2048],
        help='ring degree (1024 or 2048)')
    parser.add_argument(
        '--security-profile', choices=['balanced-128', 'conservative-128', 'research'],
        default='balanced-128',
        help='security profile name or research (default: balanced-128)')
    args = parser.parse_args()
    if args.stage == 'run':
        with tempfile.TemporaryDirectory(prefix='veyl-tfhe-eligibility-') as directory:
            client_dir = Path(directory) / 'client'
            evaluator_dir = Path(directory) / 'evaluator'
            script = str(Path(__file__).resolve())
            for stage in ('prepare', 'evaluate', 'verify'):
                command = [sys.executable, script, stage, '--evaluator-dir', str(evaluator_dir)]
                if stage != 'evaluate':
                    command.extend(['--client-dir', str(client_dir)])
                if stage == 'prepare':
                    if args.degree is not None:
                        command.extend(['--degree', str(args.degree)])
                    if args.security_profile:
                        command.extend(['--security-profile', args.security_profile])
                subprocess.run(command, check=True)
        return
    if args.evaluator_dir is None or (args.stage != 'evaluate' and args.client_dir is None):
        parser.error('Specify --evaluator-dir and, for client stages, --client-dir')
    if args.stage == 'prepare':
        prepare(args.client_dir, args.evaluator_dir, args.degree, args.security_profile)
    elif args.stage == 'evaluate':
        evaluate(args.evaluator_dir)
    else:
        verify(args.client_dir, args.evaluator_dir)


if __name__ == '__main__':
    main()
