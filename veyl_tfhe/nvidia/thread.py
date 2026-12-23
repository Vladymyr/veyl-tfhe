from __future__ import annotations

from dataclasses import dataclass

from ..cuda_env import CUDA_API_ID

from .runtime import NvidiaRuntime, ensure_cuda_path

ensure_cuda_path()

import cupy


@dataclass(frozen=True)
class NvidiaDeviceParams:
    api_id: str
    device: str
    compute_units: int
    max_work_group_size: int
    local_mem_size: int
    warp_size: int

    @classmethod
    def from_device_id(cls, device_id: int = 0):
        runtime = NvidiaRuntime.get_device_info(device_id)
        attributes = cupy.cuda.Device(device_id).attributes
        return cls(
            api_id=CUDA_API_ID,
            device=runtime.name,
            compute_units=runtime.multiprocessors,
            max_work_group_size=attributes.get('MaxThreadsPerBlock', runtime.max_threads_per_block),
            local_mem_size=attributes.get('MaxSharedMemoryPerBlock', 48 * 1024),
            warp_size=runtime.warp_size)


class NvidiaThread:
    nvidia_backend = True

    class _API:
        is_nvidia_api = True

        @staticmethod
        def get_id():
            return CUDA_API_ID

    api = _API()

    def __init__(self, device_id: int = 0):
        self.device_id = device_id
        self.runtime = NvidiaRuntime(device_id)
        self._closed = False
        cupy.cuda.Device(device_id).use()
        self.device_params = NvidiaDeviceParams.from_device_id(device_id)

    def array(self, shape, dtype):
        if isinstance(shape, int):
            shape = (shape,)
        with cupy.cuda.Device(self.device_id):
            return cupy.empty(shape, dtype=dtype)

    def to_device(self, array):
        with cupy.cuda.Device(self.device_id):
            return cupy.asarray(array)

    def synchronize(self):
        with cupy.cuda.Device(self.device_id):
            self.runtime.synchronize()

    def wait_current_stream(self):
        with cupy.cuda.Device(self.device_id):
            event = cupy.cuda.Event(block=True, disable_timing=True)
            cupy.cuda.get_current_stream().record(event)
            event.synchronize()

    def close(self):
        self._closed = True


class NvidiaAPI:
    is_nvidia_api = True

    @staticmethod
    def get_id():
        return CUDA_API_ID

    class Thread:
        def __new__(cls, device=None):
            device_id = getattr(device, 'device_id', 0) if device is not None else 0
            return NvidiaThread(device_id=device_id)

        @staticmethod
        def create(interactive=False, device_filters=None):
            from ..api_high_level import find_devices

            devices = find_devices(api='NVIDIA', **(device_filters or {}))
            selected = 0
            if interactive and len(devices) > 1:
                for index, device in enumerate(devices):
                    print(f'[{index}] {device.device_name}')
                selected = int(input('Select device [0]: ').strip() or '0')
                if not 0 <= selected < len(devices):
                    raise ValueError(f'Device selection must be in [0, {len(devices)}), got {selected}')
            return NvidiaThread(device_id=devices[selected].device_id)
