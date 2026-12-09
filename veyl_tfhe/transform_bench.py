import time
import numpy
import json
import os
from pathlib import Path
from typing import Dict, Tuple

from .cuda_env import CUDA_API_ID


def get_cache_dir() -> Path:
    """Get the cache directory for storing benchmark results."""
    cache_dir = Path.home() / '.cache' / 'veyl-tfhe'
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def get_cache_file() -> Path:
    """Get the cache file path for transform benchmark results."""
    return get_cache_dir() / 'transform_cache.json'


def load_benchmark_cache() -> Dict:
    """Load benchmark results from cache file."""
    cache_file = get_cache_file()
    if cache_file.exists():
        try:
            with open(cache_file, 'r') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return {}
    return {}


def save_benchmark_cache(cache: Dict) -> None:
    """Save benchmark results to cache file."""
    cache_file = get_cache_file()
    try:
        with open(cache_file, 'w') as f:
            json.dump(cache, f, indent=2)
    except IOError:
        pass  # Silently ignore cache write failures


def make_cache_key(device_params, polynomial_degree: int, backend: str) -> str:
    """Generate a unique cache key for benchmark results."""
    device_id = str(device_params.device) if hasattr(device_params, 'device') else 'unknown_device'
    return f"{device_id}_{device_params.api_id}_{polynomial_degree}_{backend}"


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


def get_cached_or_benchmark_transform(device_params, polynomial_degree: int = 1024,
                                    force_benchmark: bool = False) -> str:
    """
    Get the optimal transform (FFT or NTT) for given parameters using cached benchmarks.

    :param device_params: NVIDIA device parameters object
    :param polynomial_degree: Polynomial degree (default 1024)
    :param force_benchmark: If True, ignore cache and run fresh benchmarks
    :return: 'FFT' or 'NTT' depending on which is faster
    """
    if device_params.api_id != CUDA_API_ID:
        raise ValueError(
            f"Only the NVIDIA CUDA backend is supported, got {device_params.api_id!r}")
    backend = 'cuda'

    cache_key = make_cache_key(device_params, polynomial_degree, backend)

    # Check environment variable for forced re-benchmarking
    if os.environ.get('VEYL_BENCH_WARMUP', '').lower() in ('1', 'true', 'yes'):
        force_benchmark = True

    # Load cached results
    if not force_benchmark:
        cache = load_benchmark_cache()
        if cache_key in cache:
            cached_result = cache[cache_key]
            return cached_result.get('optimal_transform', 'FFT')  # Default to FFT if cached data is malformed

    # Run benchmarks if not cached or forced
    try:
        benchmark_results = benchmark_fft_ntt(polynomial_degree, backend, runs=50)

        # Determine optimal transform
        fft_time = benchmark_results['fft'][0]
        ntt_time = benchmark_results['ntt'][0]

        if fft_time == float('inf') and ntt_time == float('inf'):
            optimal = 'FFT'  # Default fallback
        elif fft_time == float('inf'):
            optimal = 'NTT'
        elif ntt_time == float('inf'):
            optimal = 'FFT'
        else:
            optimal = 'FFT' if fft_time < ntt_time else 'NTT'

        # Cache the results
        device_id = str(device_params.device) if hasattr(device_params, 'device') else 'unknown_device'
        cache = load_benchmark_cache()
        cache[cache_key] = {
            'optimal_transform': optimal,
            'fft_mean_us': fft_time,
            'fft_std_us': benchmark_results['fft'][1],
            'ntt_mean_us': ntt_time,
            'ntt_std_us': benchmark_results['ntt'][1],
            'polynomial_degree': polynomial_degree,
            'backend': backend,
            'device_name': device_id
        }
        save_benchmark_cache(cache)

        return optimal

    except (IOError, OSError, PermissionError) as e:
        # Cache I/O errors - fall back to FFT
        return 'FFT'
    except (RuntimeError, MemoryError) as e:
        # Benchmarking system failures - fall back to FFT
        return 'FFT'
    except (ValueError, TypeError, KeyError) as e:
        # Data corruption or API misuse - fall back to FFT
        return 'FFT'
    except Exception as e:
        # Unexpected exceptions should be logged but still fall back
        import sys
        print(f"Warning: unexpected error in transform selection: {e}", file=sys.stderr)
        return 'FFT'
