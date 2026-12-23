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
], ids=['gates', 'integers', 'client', 'recipes', 'server'])
def test_programs_on_the_gpu(path, sections):
    names = run_programs(path, *sections)
    if 'ctx' in names:
        names['ctx'].close()
