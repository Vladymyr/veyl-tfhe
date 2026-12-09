import pickle

import numpy
import pytest

from veyl_tfhe.tgsw import TGswParams
from veyl_tfhe.tgsw_cpu import tgsw_polynomial_decomp_trf_reference
from veyl_tfhe.tlwe import TLweParams


@pytest.mark.parametrize('mask_size', [1, 2])
@pytest.mark.parametrize('length, base_log', [(2, 10), (3, 8), (4, 8)])
def test_reconstruction_error_is_at_most_half_the_discarded_interval(mask_size, length, base_log):
    params = TGswParams(TLweParams(64, mask_size, 1e-9, 0.01, 'NTT'), length, base_log)
    rng = numpy.random.default_rng(19)
    sample = rng.integers(-(2**31), 2**31, size=(mask_size+1, 64), dtype=numpy.int32)
    interval = 1 << (32-length*base_log)
    sample[0, :8] = [0, interval//2-1, interval//2, interval-1,
                     -1, -(interval//2), -(interval//2)-1, -(2**31)]
    digits = numpy.empty((mask_size+1, length, 64), dtype=numpy.int32)
    tgsw_polynomial_decomp_trf_reference(params, ())(digits, sample)
    weights = 2**(32-numpy.arange(1, length+1)*base_log)
    reconstructed = (digits.astype(numpy.int64)*weights[None, :, None]).sum(axis=1)
    residual = (sample.astype(numpy.int64)-reconstructed).astype(numpy.int32).astype(numpy.int64)
    assert numpy.abs(residual).max() <= interval//2


def test_old_pickle_uses_rounded_decomposition_after_load():
    params = TGswParams(TLweParams(64, 1, 1e-9, 0.01, 'NTT'), 2, 10)
    rounded = params.offset
    params.offset -= 2048
    restored = pickle.loads(pickle.dumps(params))
    assert restored.offset == rounded
