"""Run the programs of the README and the recipes, and compare their output with the comments."""

from contextlib import redirect_stdout
import io
from pathlib import Path
import re

import pytest

import veyl_tfhe
from veyl_tfhe.integer import PlaintextSignedEvaluator


INTEGER_RECIPES = ['Setup', 'Total and count', 'Decision', 'Join small jobs',
                   'Run different operations together', 'Public table', 'Signed numbers']


def run_programs(path, *sections):
    """Run the Python blocks of the ``## sections`` as one program and return its variables."""
    text = (Path(__file__).parents[1] / path).read_text(encoding='utf-8')
    code, expected = [], []
    for section in sections:
        body, = re.findall(rf'^## {section}$(.*?)(?=^## |\Z)', text, re.M | re.S)
        for language, block in re.findall(r'^```(\w+)\n(.*?)^```$', body, re.M | re.S):
            if language == 'python':
                code.append(block)
                expected += re.findall(r'^ *print\(.*\)  # (.+)$', block, re.M)
            elif language == 'text':
                expected += block.splitlines()
    names, output = {}, io.StringIO()
    with redirect_stdout(output):
        exec(''.join(code), names)
    assert expected and output.getvalue().splitlines() == expected
    return names


class PlaintextContext:
    """Stands for ``Context`` in integer programs. Computes exact phases on the CPU."""

    def __init__(self):
        self.evaluator = PlaintextSignedEvaluator()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def make_key_pair(self, *, security_profile):
        assert security_profile == 'integer-128'
        return None, None

    def make_integer_evaluator(self, cloud_key):
        return self.evaluator

    def encrypt_integer(self, secret_key, values, bit_width, *, signed=False):
        return self.evaluator.encrypt_integer(values, bit_width, signed=signed)

    def decrypt_integer(self, secret_key, ciphertext):
        return self.evaluator.decrypt_integer(ciphertext)

    def decrypt(self, secret_key, ciphertext):
        return self.evaluator.decrypt_bits(ciphertext)


@pytest.mark.parametrize('path, sections', [
    ('README.md', ['Work with integers']), ('docs/recipes.md', INTEGER_RECIPES)])
def test_integer_programs_on_exact_phases(monkeypatch, path, sections):
    monkeypatch.setattr(veyl_tfhe, 'Context', PlaintextContext)
    run_programs(path, *sections)


@pytest.mark.gpu
@pytest.mark.parametrize('path, sections', [
    ('README.md', ['Evaluate encrypted Boolean gates']),
    ('README.md', ['Work with integers']),
    ('README.md', ['Use a client without a GPU']),
    ('docs/recipes.md', INTEGER_RECIPES),
    ('docs/recipes.md', ['Client and server']),
    ('docs/recipes.md', ['Read an encrypted table and download the result']),
], ids=['gates', 'integers', 'client', 'recipes', 'server', 'encrypted_table_download'])
def test_programs_on_the_gpu(path, sections):
    names = run_programs(path, *sections)
    if 'ctx' in names:
        names['ctx'].close()


def _make_fake_example_context(events):
    import numpy

    class FakeContext:
        def __init__(self, **kwargs):
            events.append('context')
            self.thread = self

        def __enter__(self):
            events.append('enter')
            return self

        def __exit__(self, *exc):
            events.append('close')

        def close(self):
            events.append('close')

        def synchronize(self):
            events.append('synchronize')

        def wait_current_stream(self):
            events.append('synchronize')

        def make_key_pair(self):
            events.append('keys')
            return self, self

        def encrypt(self, *args):
            events.append('encrypt')
            return self

        def __getitem__(self, index):
            return self

        def dumps(self):
            events.append('dump')
            return b''

        def load_cloud_key(self, data):
            return self

        def load_ciphertext(self, data):
            return self

        def make_virtual_machine(self, key):
            return self

        def gate_nand(self, *args):
            events.append('gate')
            return self

        gate_and = gate_or = gate_xor = gate_nand

        def decrypt(self, *args):
            events.append('decrypt')
            return numpy.zeros(16, dtype=bool)

    return FakeContext


def test_gpu_examples_lifecycle_and_errors(monkeypatch):
    import runpy

    root = Path(__file__).parents[1] / 'examples'
    events = []
    FakeContext = _make_fake_example_context(events)

    # 1. multi_gpu.py skips on a single GPU before creating any Context or keys.
    monkeypatch.setattr(veyl_tfhe, 'Context', FakeContext)
    monkeypatch.setattr(veyl_tfhe, 'find_devices', lambda: (events.append('discover') or [0]))
    with pytest.raises(SystemExit) as exit_info, redirect_stdout(io.StringIO()):
        runpy.run_path(str(root / 'multi_gpu.py'), run_name='__main__')
    assert exit_info.value.code == 0
    assert events == ['discover']

    # 2. multi_gpu.py propagates worker exceptions without hanging (bounded subprocess).
    import subprocess
    import sys

    probe_code = (
        "import runpy, veyl_tfhe\n"
        "class Fake:\n"
        "    def __init__(self, **kw):\n"
        "        if 'device_id' in kw: raise RuntimeError('probe')\n"
        "    def __enter__(self): return self\n"
        "    def __exit__(self, *exc): pass\n"
        "    def make_key_pair(self): return self, self\n"
        "    def encrypt(self, *a): return self\n"
        "    def __getitem__(self, i): return self\n"
        "    def dumps(self): return b''\n"
        "veyl_tfhe.Context = Fake\n"
        "veyl_tfhe.find_devices = lambda: [0, 1]\n"
        f"runpy.run_path({str(root / 'multi_gpu.py')!r}, run_name='__main__')\n"
    )
    proc = subprocess.run(
        [sys.executable, '-c', probe_code], timeout=5, capture_output=True, text=True)
    assert proc.returncode != 0 and 'RuntimeError: probe' in proc.stderr

    # 3. gate_nand.py closes its Context via with even when gate_nand fails.
    events.clear()

    class FailingGateContext(FakeContext):
        def gate_nand(self, *args):
            events.append('gate')
            raise RuntimeError('gate-boom')

    monkeypatch.setattr(veyl_tfhe, 'Context', FailingGateContext)
    with pytest.raises(RuntimeError, match='gate-boom'):
        runpy.run_path(str(root / 'gate_nand.py'), run_name='__main__')
    assert 'close' in events


def test_demo_all_features_lifecycle_and_errors(monkeypatch):
    pytest.importorskip('cupy')
    import runpy

    root = Path(__file__).parents[1] / 'examples'
    events = []
    FakeContext = _make_fake_example_context(events)

    # demo_all_features.py propagates exceptions, fails on mismatch, synchronizes, and closes.
    def boom():
        raise RuntimeError('probe')

    monkeypatch.setattr(veyl_tfhe, 'find_devices', boom)
    out = io.StringIO()
    with pytest.raises(RuntimeError, match='probe'), redirect_stdout(out):
        runpy.run_path(str(root / 'demo_all_features.py'), run_name='__main__')
    assert 'All API checks passed.' not in out.getvalue()

    events.clear()
    monkeypatch.setattr(veyl_tfhe, 'Context', FakeContext)
    out = io.StringIO()
    with pytest.raises(RuntimeError), redirect_stdout(out):
        runpy.run_path(str(root / 'demo_all_features.py'))['demo_high_level_api']()
    assert 'close' in events and 'synchronize' in events


def test_cpu_plaintext_recipe_runs_standalone():
    text = (Path(__file__).parents[1] / 'docs/recipes.md').read_text(encoding='utf-8')
    setup, = re.findall(r'^## Setup$(.*?)(?=^## |\Z)', text, re.M | re.S)
    blocks = re.findall(r'^```python\n(.*?)^```$', setup, re.M | re.S)
    cpu_block = next(b for b in blocks if 'PlaintextSignedEvaluator' in b)
    output = io.StringIO()
    with redirect_stdout(output):
        exec(cpu_block, {})
    assert output.getvalue().splitlines() == ['[2 3]']
    run_programs('docs/recipes.md', 'Shift and divide by encrypted values')


def test_authenticated_score_rejects_misrouted_modified_and_replayed_results(monkeypatch):
    pytest.importorskip('cryptography', minversion='42')
    from cryptography.exceptions import InvalidTag
    from examples import authenticated_results as results

    key = results.AESGCMSIV.generate_key(bit_length=256)
    monkeypatch.setattr(results.secrets, 'token_hex', lambda size: 'fixed-request')
    pending = results.PendingScore('one', 5, key)
    with veyl_tfhe.Context(api='CPU') as ctx:
        secret = ctx.make_secret_key(security_profile='integer-128')
        data = ctx.encrypt_integer(secret, [42], 8).to_decrypt_only().dumps()
        reply = results.protect_result(key, pending.job, data)
        with monkeypatch.context() as patch:
            patch.setattr(ctx, 'load_decrypt_only_integer', lambda *a, **k: pytest.fail('parsed reply'))
            for job in (results.binding('two', 5, 'fixed-request'),
                        results.binding('one', 4, 'fixed-request'),
                        results.binding('one', 5, 'other')):
                with pytest.raises(InvalidTag):
                    pending.receive(ctx, results.protect_result(key, job, data))
            with pytest.raises(InvalidTag):
                pending.receive(ctx, reply[:-1] + bytes([reply[-1] ^ 1]))
            with pytest.raises(ValueError, match='length'):
                pending.receive(ctx, bytes(results.MAX_RESULT + 29))
        other = ctx.encrypt_integer(secret, [42], 8, signed=True).to_decrypt_only().dumps()
        with pytest.raises(ValueError):
            pending.receive(ctx, results.protect_result(key, pending.job, other))
        assert ctx.decrypt_integer(secret, pending.receive(ctx, reply)).tolist() == [42]
        with pytest.raises(ValueError, match='completed'):
            pending.receive(ctx, reply)
