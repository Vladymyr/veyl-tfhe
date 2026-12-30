#!/usr/bin/env bash
set -euo pipefail

constraints="constraints/ci-py$1.txt"
shift
python -m build --no-isolation --outdir dist
python -m twine check --strict dist/*
python test/distribution/check_distributions.py dist "$@"

# Import from the installed wheel outside the checkout with only NumPy available.
root=$PWD
grep '^numpy==' "$constraints" > "$RUNNER_TEMP/numpy.txt"
cd "$RUNNER_TEMP"
python -m venv client
client/bin/python -m pip install --only-binary=:all: --require-hashes -r numpy.txt
client/bin/python -m pip install --no-deps "$root"/dist/*.whl
client/bin/python -I "$root/test/distribution/check_installed_wheel.py" "$root"/dist/*.whl
