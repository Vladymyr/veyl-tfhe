#!/usr/bin/env python3
"""Export actual scheme parameters, or estimate them with SageMath."""

import argparse
from datetime import datetime, timezone
import json
import hashlib
import math
from pathlib import Path
import subprocess
import sys


ESTIMATOR_COMMIT = '53da5982597709ba0fdf94ea37a84d822310fd84'
ESTIMATOR_TREE_SHA256 = '11fc323e05f163626ee738fe1ae2d81a1b4619e306291a54c246a4e1adcc2bb0'
ATTACK_COVERAGE = 'LWE.estimate with default attacks and no exclusions'


def export_parameters(degrees, security_profile=None):
    """Export a named profile, or research parameters when the profile is None."""
    import veyl_tfhe

    instances = []
    for degree in degrees:
        params = veyl_tfhe.VeylParameters(
            tlwe_polynomial_degree=degree, security_profile=security_profile)
        tlwe = params.tgsw_params.tlwe_params
        instances.append({
            'degree': degree,
            'lwe_dimension': params.in_out_params.size,
            'tlwe_dimension': tlwe.mask_size * degree,
            'modulus': 2**32,
            'secret_distribution': 'binary',
            'lwe_noise_stddev_torus': params.in_out_params.min_noise,
            'tlwe_noise_stddev_torus': tlwe.min_noise,
            'bootstrap_decomp_length': params.tgsw_params.decomp_length,
            'bootstrap_log2_base': params.tgsw_params.bs_log2_base,
            'keyswitch_decomp_length': params.ks_decomp_length,
        })
    return {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_commit': subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'estimator_commit': ESTIMATOR_COMMIT,
        'security_profile': security_profile,
        'instances': instances,
    }


def instance_key(instance, key, model):
    if instance['secret_distribution'] != 'binary':
        raise ValueError('Only binary-secret audits are supported')
    return (instance[f'{key}_dimension'], instance['modulus'],
            instance[f'{key}_noise_stddev_torus'], model)


def cached_estimates(report):
    if (report.get('estimator_commit') != ESTIMATOR_COMMIT
            or report.get('estimator_tree_sha256') != ESTIMATOR_TREE_SHA256
            or report.get('sage_version') != '10.7'
            or report.get('sample_count') != 'unbounded'
            or report.get('attack_coverage', ATTACK_COVERAGE) != ATTACK_COVERAGE):
        raise ValueError('Cached estimates do not match the pinned audit method')
    instances = {i['degree']: i for i in report['instances']}
    cached = {}
    for result in report['results']:
        model = result['model']
        if model not in ('classical', 'quantum') or result['reduction_cost_model'] != f'ADPS16({model})':
            raise ValueError('Cached reduction-cost model differs')
        costs = result['attacks']
        required = {'bkw', 'usvp', 'bdd', 'bdd_hybrid', 'bdd_mitm_hybrid', 'dual', 'dual_hybrid'}
        if not required.issubset(costs) or any(not math.isfinite(v['log2_rop']) for v in costs.values()):
            raise ValueError('Cached attack costs must include the full finite lattice/BKW set')
        cached[instance_key(instances[result['degree']], result['key'], model)] = costs
    return cached


def estimate(manifest, estimator_path, reuse_path=None):
    digest = hashlib.sha256()
    for path in sorted((estimator_path / 'estimator').rglob('*.py')):
        digest.update(str(path.relative_to(estimator_path)).encode())
        digest.update(path.read_bytes())
    if digest.hexdigest() != ESTIMATOR_TREE_SHA256:
        raise ValueError('Estimator source does not match the pinned audit version')
    sys.path.insert(0, str(estimator_path.resolve()))
    from estimator import LWE, ND
    from estimator.reduction import ADPS16
    from sage.all import oo
    from sage.env import SAGE_VERSION

    results = []
    cached = {}
    reused = set()
    if reuse_path is not None:
        if SAGE_VERSION != '10.7':
            raise ValueError('Reusing this audit requires SageMath 10.7')
        cached = cached_estimates(json.loads(reuse_path.read_text()))
        reused = set(cached)
        reuse_sha256 = hashlib.sha256(reuse_path.read_bytes()).hexdigest()
    for instance in manifest['instances']:
        for key in ('lwe', 'tlwe'):
            params = LWE.Parameters(
                n=instance[f'{key}_dimension'], q=instance['modulus'],
                Xs=ND.Uniform(0, 1),
                Xe=ND.DiscreteGaussian(
                    instance[f'{key}_noise_stddev_torus'] * instance['modulus']),
                m=oo,
                tag=f"{instance['degree']}-{key}")
            for model in ('classical', 'quantum'):
                cache_key = instance_key(instance, key, model)
                if cache_key not in cached:
                    print(f'Estimating {key.upper()} n={params.n} ({model})', flush=True)
                    attacks = LWE.estimate(
                        params, red_cost_model=ADPS16(mode=model), jobs=1,
                        catch_exceptions=False)
                    cached[cache_key] = {
                        name: {'log2_rop': float(math.log2(cost['rop'])), 'details': str(cost)}
                        for name, cost in attacks.items() if 'rop' in cost and cost['rop'] != oo}
                costs = cached[cache_key]
                print(f"Finished {key.upper()} ({model}): min={min(v['log2_rop'] for v in costs.values()):.2f} log2 rop", flush=True)
                results.append({
                    'degree': instance['degree'], 'key': key, 'model': model,
                    **({'reused_from_sha256': reuse_sha256} if cache_key in reused else {}),
                    'reduction_cost_model': f'ADPS16({model})',
                    'attacks': costs,
                    'minimum_log2_rop': min(v['log2_rop'] for v in costs.values()),
                })
    return {
        **manifest,
        'estimated_at_utc': datetime.now(timezone.utc).isoformat(),
        'estimator_commit': ESTIMATOR_COMMIT,
        'sage_version': SAGE_VERSION,
        'estimator_tree_sha256': ESTIMATOR_TREE_SHA256,
        'sample_count': 'unbounded',
        'attack_coverage': ATTACK_COVERAGE,
        'ring_model': 'TLWE flattened to an LWE instance; ring structure is not assessed',
        'results': results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--export', action='store_true',
        help='export scheme parameters without running SageMath')
    parser.add_argument(
        '--degrees', nargs='+', type=int,
        help='ring degrees to export')
    parser.add_argument(
        '--security-profile',
        choices=['balanced-128', 'conservative-128', 'integer-128'],
        help='security profile name; omit to export research parameters')
    parser.add_argument(
        '--input', type=Path,
        help='input parameter manifest JSON path')
    parser.add_argument(
        '--estimator-path', type=Path,
        help='path to the lattice-estimator checkout')
    parser.add_argument(
        '--reuse-estimates', type=Path,
        help='reuse matching instances from a pinned audit JSON path')
    parser.add_argument(
        '--output', type=Path, required=True,
        help='output JSON report path')
    args = parser.parse_args()
    if args.export:
        degrees = args.degrees or ([2048] if args.security_profile
                                   else [1024, 2048])
        payload = export_parameters(degrees, args.security_profile)
    else:
        if args.input is None or args.estimator_path is None:
            parser.error('--input and --estimator-path are required for estimation')
        payload = estimate(json.loads(args.input.read_text()), args.estimator_path, args.reuse_estimates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
