import time
import numpy
from typing import Dict, Tuple

from .cuda_env import CUDA_API_ID


def _nvidia_backend_available() -> bool:
    try:
        from .nvidia import NvidiaRuntime
        return NvidiaRuntime.device_count() > 0
    except Exception:
        return False


def _benchmark_nvidia_polynomial_multiplication(
        transform_type: str, polynomial_degree: int, runs: int = 100) -> Tuple[float, float]:
    from .nvidia import NegacyclicCuFFTMultiplier, NegacyclicNTT, NvidiaRuntime, RingConfig

    ring = RingConfig(polynomial_degree)
    coeff_limit = (
        min(ring.max_exact_coefficient, 32)
        if transform_type == 'FFT'
        else min(ring.max_exact_ntt_coefficient, 32))

    rng = numpy.random.default_rng(12345)
    lhs = rng.integers(-coeff_limit, coeff_limit + 1, size=polynomial_degree, dtype=numpy.int64)
    rhs = rng.integers(-coeff_limit, coeff_limit + 1, size=polynomial_degree, dtype=numpy.int64)

    multiplier = (
        NegacyclicCuFFTMultiplier(ring)
        if transform_type == 'FFT'
        else NegacyclicNTT(ring))
    runtime = NvidiaRuntime()

    for _ in range(min(max(1, runs // 10), 10)):
        multiplier.multiply(lhs, rhs, return_device=True)
    runtime.synchronize()

    times = []
    for _ in range(runs):
        start_time = time.perf_counter_ns()
        multiplier.multiply(lhs, rhs, return_device=True)
        runtime.synchronize()
        end_time = time.perf_counter_ns()
        times.append((end_time - start_time) / 1000.0)

    times_array = numpy.asarray(times, dtype=numpy.float64)
    return float(times_array.mean()), float(times_array.std())


def benchmark_polynomial_multiplication(thr, transform_type: str, polynomial_degree: int, runs: int = 100) -> Tuple[float, float]:
    """
    Benchmark polynomial multiplication using the NVIDIA backends.

    :param thr: NVIDIA-compatible thread object
    :param transform_type: 'FFT' or 'NTT'
    :param polynomial_degree: Polynomial degree (typically 1024)
    :param runs: Number of benchmark runs
    :return: Tuple of (mean_time_us, stddev_us)
    """
    try:
        if getattr(getattr(thr, 'device_params', None), 'api_id', None) == CUDA_API_ID:
            if _nvidia_backend_available():
                return _benchmark_nvidia_polynomial_multiplication(transform_type, polynomial_degree, runs)
            return float('inf'), float('inf')

        return float('inf'), float('inf')

    except (ImportError, ModuleNotFoundError):
        return float('inf'), float('inf')
    except (RuntimeError, MemoryError, OSError) as e:
        return float('inf'), float('inf')
    except (ValueError, TypeError, AttributeError) as e:
        return float('inf'), float('inf')
    except Exception as e:
        import sys
        print(f"Warning: unexpected error in benchmark for {transform_type}: {e}", file=sys.stderr)
        return float('inf'), float('inf')


def benchmark_fft_ntt(size: int, backend: str, runs: int = 100) -> Dict[str, Tuple[float, float]]:
    """
    Benchmark both FFT and NTT polynomial multiplication pipelines and return timing results.
    Uses the NVIDIA polynomial multipliers for self-contained benchmarking.

    :param size: Polynomial degree to benchmark
    :param backend: 'cuda' for NVIDIA
    :param runs: Number of runs for each benchmark
    :return: Dictionary with 'fft' and 'ntt' keys containing (mean_us, stddev_us) tuples
    """
    if backend != 'cuda':
        raise ValueError(f"Only the NVIDIA CUDA backend is supported, got {backend!r}")
    try:
        if not _nvidia_backend_available():
            return {'fft': (float('inf'), float('inf')), 'ntt': (float('inf'), float('inf'))}
        device_params = type('BenchmarkDeviceParams', (), {
            'api_id': CUDA_API_ID, 'device': 'nvidia-cuda'})()
        thr = type('BenchmarkThread', (), {'device_params': device_params})()

        return {
            'fft': benchmark_polynomial_multiplication(thr, 'FFT', size, runs),
            'ntt': benchmark_polynomial_multiplication(thr, 'NTT', size, runs),
            }

    except (ImportError, ModuleNotFoundError):
        return {
            'fft': (float('inf'), float('inf')),
            'ntt': (float('inf'), float('inf'))
        }
    except (RuntimeError, MemoryError, OSError) as e:
        return {
            'fft': (float('inf'), float('inf')),
            'ntt': (float('inf'), float('inf'))
        }
    except Exception as e:
        # Unexpected exceptions should be logged
        import sys
        print(f"Warning: unexpected error in GPU benchmark setup: {e}", file=sys.stderr)
        return {
            'fft': (float('inf'), float('inf')),
            'ntt': (float('inf'), float('inf'))
        }
