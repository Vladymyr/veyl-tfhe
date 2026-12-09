from __future__ import annotations

from dataclasses import dataclass

from cuda.bindings import runtime

from ..cuda_env import ensure_cuda_path


def _cuda_error_code(err) -> int:
    return int(getattr(err, 'value', err))


def _check_cuda(err, call: str):
    if _cuda_error_code(err) != 0:
        raise RuntimeError(f"{call} failed with {err!r}")


@dataclass(frozen=True)
class NvidiaDeviceInfo:
    device_id: int
    name: str
    major: int
    minor: int
    multiprocessors: int
    total_global_mem: int
    max_threads_per_block: int
    warp_size: int

    @property
    def compute_capability(self) -> tuple[int, int]:
        return self.major, self.minor


@dataclass(frozen=True)
class NvidiaMemoryInfo:
    device_id: int
    free_bytes: int
    total_bytes: int


class NvidiaRuntime:
    def __init__(self, device_id: int = 0):
        ensure_cuda_path()
        self.device_id = device_id

        device_count = self.device_count()
        if not 0 <= device_id < device_count:
            raise ValueError(f"device_id must be in [0, {device_count}), got {device_id}")

    @staticmethod
    def device_count() -> int:
        err, count = runtime.cudaGetDeviceCount()
        _check_cuda(err, 'cudaGetDeviceCount')
        return count

    @staticmethod
    def get_device_info(device_id: int = 0) -> NvidiaDeviceInfo:
        err, props = runtime.cudaGetDeviceProperties(device_id)
        _check_cuda(err, 'cudaGetDeviceProperties')

        name = bytes(props.name).split(b'\x00', 1)[0].decode()
        return NvidiaDeviceInfo(
            device_id=device_id,
            name=name,
            major=props.major,
            minor=props.minor,
            multiprocessors=props.multiProcessorCount,
            total_global_mem=props.totalGlobalMem,
            max_threads_per_block=props.maxThreadsPerBlock,
            warp_size=props.warpSize,
            )

    @staticmethod
    def get_memory_info(device_id: int = 0) -> NvidiaMemoryInfo:
        err, current_device = runtime.cudaGetDevice()
        _check_cuda(err, 'cudaGetDevice')

        switched = current_device != device_id
        if switched:
            err = runtime.cudaSetDevice(device_id)[0]
            _check_cuda(err, 'cudaSetDevice')

        try:
            err, free_bytes, total_bytes = runtime.cudaMemGetInfo()
            _check_cuda(err, 'cudaMemGetInfo')
            return NvidiaMemoryInfo(
                device_id=device_id,
                free_bytes=int(free_bytes),
                total_bytes=int(total_bytes))
        finally:
            if switched:
                err = runtime.cudaSetDevice(current_device)[0]
                _check_cuda(err, 'cudaSetDevice')

    def synchronize(self, stream=None):
        if stream is None:
            result = runtime.cudaDeviceSynchronize()
            err = result[0]
            _check_cuda(err, 'cudaDeviceSynchronize')
        else:
            result = runtime.cudaStreamSynchronize(stream)
            err = result[0]
            _check_cuda(err, 'cudaStreamSynchronize')
