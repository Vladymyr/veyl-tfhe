"""Tests for adaptive transform selection and benchmark caching."""

import builtins
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from veyl_tfhe.cuda_env import CUDA_API_ID
from veyl_tfhe.performance import choose_transform
from veyl_tfhe.transform_bench import (
    benchmark_fft_ntt,
    benchmark_polynomial_multiplication,
    get_cached_or_benchmark_transform,
)


def _mock_device():
    return SimpleNamespace(name='TestDevice', api_id='cuda', device='TestDevice')


def test_choose_transform_selection_and_caching():
    with patch('veyl_tfhe.transform_bench.benchmark_fft_ntt') as mock_bench:
        mock_bench.return_value = {'fft': (100.0, 10.0), 'ntt': (200.0, 15.0)}
        choose_transform.cache_clear()
        assert choose_transform(1024, 'cuda') == 'FFT'
        mock_bench.assert_called_once_with(1024, 'cuda', runs=50)

        mock_bench.reset_mock()
        mock_bench.return_value = {'fft': (200.0, 15.0), 'ntt': (100.0, 10.0)}
        choose_transform.cache_clear()
        assert choose_transform(1024, 'cuda') == 'NTT'
        assert choose_transform(1024, 'cuda') == 'NTT'
        assert mock_bench.call_count == 1
        assert choose_transform(2048, 'cuda') == 'NTT'
        assert mock_bench.call_count == 2


def test_choose_transform_fallbacks_and_unexpected_errors():
    choose_transform.cache_clear()
    with patch('veyl_tfhe.transform_bench.benchmark_fft_ntt', side_effect=RuntimeError("GPU failed")):
        assert choose_transform(1024, 'cuda') == 'FFT'

    choose_transform.cache_clear()
    real_import = builtins.__import__

    def raising_import(name, *args, **kwargs):
        if name == 'veyl_tfhe.transform_bench':
            raise ImportError("simulated import failure")
        return real_import(name, *args, **kwargs)

    with patch('builtins.__import__', side_effect=raising_import):
        assert choose_transform(1024, 'cuda') == 'FFT'

    choose_transform.cache_clear()
    with patch('veyl_tfhe.transform_bench.benchmark_fft_ntt', side_effect=KeyboardInterrupt("interrupted")):
        with pytest.raises(RuntimeError, match="Unexpected error in transform benchmarking"):
            choose_transform(1024, 'cuda')


def test_benchmark_polynomial_multiplication_and_fft_ntt():
    mock_thread = SimpleNamespace(device_params=SimpleNamespace(api_id=CUDA_API_ID))
    with patch('veyl_tfhe.transform_bench._nvidia_backend_available', return_value=True) as mock_avail, \
            patch('veyl_tfhe.transform_bench._benchmark_nvidia_polynomial_multiplication', return_value=(80.0, 8.0)) as mock_nv:
        assert benchmark_polynomial_multiplication(mock_thread, 'NTT', 1024, runs=10) == (80.0, 8.0)
        mock_avail.assert_called_once_with()
        mock_nv.assert_called_once_with('NTT', 1024, 10)

    for fft_res, ntt_res in (
        ((100.0, 10.0), (200.0, 15.0)),
        ((150.0, 12.0), (80.0, 8.0)),
        ((100.0, 10.0), (float('inf'), float('inf'))),
    ):
        with patch('veyl_tfhe.transform_bench._nvidia_backend_available', return_value=True), \
                patch('veyl_tfhe.transform_bench.benchmark_polynomial_multiplication', side_effect=[fft_res, ntt_res]) as mock_bm:
            results = benchmark_fft_ntt(1024, 'cuda', runs=10)
            assert results == {'fft': fft_res, 'ntt': ntt_res} and mock_bm.call_count == 2


def test_cached_or_benchmark_transform_miss_hit_and_fallback():
    device = _mock_device()
    with patch('veyl_tfhe.transform_bench.load_benchmark_cache', return_value={}), \
            patch('veyl_tfhe.transform_bench.save_benchmark_cache') as mock_save, \
            patch('veyl_tfhe.transform_bench.benchmark_fft_ntt',
                  return_value={'fft': (200.0, 15.0), 'ntt': (100.0, 10.0)}) as mock_bench:
        assert get_cached_or_benchmark_transform(device, 1024) == 'NTT'
        mock_bench.assert_called_once()
        mock_save.assert_called_once()

    cached = {'TestDevice_cuda_1024_cuda': {'optimal_transform': 'FFT', 'fft_mean_us': 100.0, 'ntt_mean_us': 200.0}}
    with patch('veyl_tfhe.transform_bench.load_benchmark_cache', return_value=cached):
        assert get_cached_or_benchmark_transform(device, 1024) == 'FFT'

    with patch('veyl_tfhe.transform_bench.load_benchmark_cache', return_value={}), \
            patch('veyl_tfhe.transform_bench._nvidia_backend_available', return_value=True), \
            patch('veyl_tfhe.transform_bench._benchmark_nvidia_polynomial_multiplication',
                  side_effect=RuntimeError("benchmark error")):
        assert get_cached_or_benchmark_transform(device, 1024) == 'FFT'
