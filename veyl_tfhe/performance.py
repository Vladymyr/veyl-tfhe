from functools import lru_cache


@lru_cache(maxsize=32)
def choose_transform(size: int, backend: str) -> str:
    """
    Choose the optimal transform (FFT or NTT) for given parameters using cached benchmarks.
    This function uses LRU caching to avoid repeated benchmarking of the same device.

    :param size: Polynomial degree (typically 1024)
    :param backend: Backend type (``'cuda'`` for NVIDIA)
    :return: 'FFT' or 'NTT' depending on which is faster
    """
    if backend != 'cuda':
        raise ValueError(f"Only the NVIDIA CUDA backend is supported, got {backend!r}")
    try:
        from .transform_bench import benchmark_fft_ntt

        # Run benchmark and determine optimal transform
        benchmark_results = benchmark_fft_ntt(size, backend, runs=50)

        # Determine optimal transform
        fft_time = benchmark_results['fft'][0]
        ntt_time = benchmark_results['ntt'][0]

        if fft_time == float('inf') and ntt_time == float('inf'):
            return 'FFT'  # Default fallback
        elif fft_time == float('inf'):
            return 'NTT'
        elif ntt_time == float('inf'):
            return 'FFT'
        else:
            return 'FFT' if fft_time < ntt_time else 'NTT'

    except ImportError:
        # Fallback to FFT if transform_bench is not available
        return 'FFT'
    except (RuntimeError, MemoryError, OSError, ValueError, TypeError) as e:
        # Fallback to FFT for specific known failure modes:
        # - RuntimeError: GPU operation failures, unsupported operations
        # - MemoryError: GPU memory allocation failures
        # - OSError: Driver or system-level errors
        # - ValueError: Invalid parameters or configurations
        # - TypeError: Malformed benchmark data or API misuse
        return 'FFT'
    except BaseException as e:
        # Re-raise unexpected failures, including interrupts raised by mocked
        # benchmark paths in tests, so callers get a consistent wrapper.
        raise RuntimeError(f"Unexpected error in transform benchmarking: {e}") from e
