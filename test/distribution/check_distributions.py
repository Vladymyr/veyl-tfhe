"""Check the built wheel and source distribution against this checkout.

Usage: python test/distribution/check_distributions.py dist [--tag v1.2.3]

Needs Git and the `packaging` package, which `build` installs.
"""

import argparse
import configparser
import email
from pathlib import Path
import re
import subprocess
import tarfile
import zipfile

from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]
NOT_IN_SDIST = {'.gitignore'}


def read_wheel(path):
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise SystemExit(f'{path.name}: duplicate archive entry')
        return {name: archive.read(name) for name in names if not name.endswith('/')}


def read_sdist(path):
    files = {}
    with tarfile.open(path) as archive:
        for member in archive:
            if member.isdir():
                continue
            if not member.isfile():
                raise SystemExit(f'{path.name}: {member.name} is not a regular file')
            prefix = path.name.removesuffix('.tar.gz') + '/'
            if not member.name.startswith(prefix) or member.name in files:
                raise SystemExit(f'{path.name}: unexpected or repeated entry {member.name}')
            files[member.name] = archive.extractfile(member).read()
    return files


def compare(archive, actual, expected):
    """Return one message for each file that is missing, extra or changed."""
    errors = [f'{archive}: missing {name}' for name in sorted(expected.keys() - actual.keys())]
    errors += [f'{archive}: unexpected {name}' for name in sorted(actual.keys() - expected.keys())]
    errors += [f'{archive}: {name} differs from the checkout'
               for name in sorted(expected.keys() & actual.keys()) if actual[name] != expected[name]]
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('dist', type=Path)
    parser.add_argument('--tag', help='release tag that must match the version')
    args = parser.parse_args()

    names = sorted(path.name for path in args.dist.iterdir())
    sdists = [name for name in names if name.endswith('.tar.gz')]
    if len(sdists) != 1:
        raise SystemExit(f'expected one source distribution, found {names}')
    stem = sdists[0].removesuffix('.tar.gz')
    version = stem.removeprefix('veyl_tfhe-')
    wheel_name = f'{stem}-py3-none-any.whl'
    if names != sorted([sdists[0], wheel_name]):
        raise SystemExit(f'expected only {sdists[0]} and {wheel_name}, found {names}')

    listing = subprocess.run(
        ['git', 'ls-files', '-z'], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    tracked = {name: (ROOT / name).read_bytes() for name in listing.split('\0') if name}

    wheel = read_wheel(args.dist / wheel_name)
    sdist = {name.removeprefix(f'{stem}/'): data
             for name, data in read_sdist(args.dist / sdists[0]).items()}

    info = f'{stem}.dist-info/'
    errors = compare(
        wheel_name,
        {name: data for name, data in wheel.items() if not name.startswith(info)},
        {name: data for name, data in tracked.items() if name.startswith('veyl_tfhe/')})
    if wheel.get(f'{info}licenses/LICENSE.md') != tracked['LICENSE.md']:
        errors.append(f'{wheel_name}: license is missing or differs from the checkout')
    errors += compare(
        sdists[0],
        {name: data for name, data in sdist.items()
         if name not in ('PKG-INFO', 'setup.cfg') and not name.startswith('veyl_tfhe.egg-info/')},
        {name: data for name, data in tracked.items() if name not in NOT_IN_SDIST})

    bumpversion = configparser.RawConfigParser()
    bumpversion.read_string(tracked['.bumpversion.cfg'].decode())
    project = re.search(r'^version = "(.+)"$', tracked['pyproject.toml'].decode(), re.MULTILINE)
    versions = {
        'pyproject.toml': project[1],
        '.bumpversion.cfg': bumpversion['bumpversion']['current_version'],
        'wheel metadata': email.message_from_bytes(wheel[f'{info}METADATA'])['Version'],
        'source metadata': email.message_from_bytes(sdist['PKG-INFO'])['Version'],
    }
    errors += [f'{source} has version {found}, the file names have {version}'
               for source, found in versions.items() if Version(found) != Version(version)]

    if args.tag is not None:
        if args.tag != f'v{project[1]}':
            errors.append(f'tag {args.tag} does not match version {project[1]}')
        if f'## {project[1]}' not in tracked['CHANGELOG.md'].decode().splitlines():
            errors.append(f'CHANGELOG.md has no section for {project[1]}')

    if errors:
        raise SystemExit('\n'.join(errors))
    print(f'{wheel_name} and {sdists[0]} match the checkout')


if __name__ == '__main__':
    main()
