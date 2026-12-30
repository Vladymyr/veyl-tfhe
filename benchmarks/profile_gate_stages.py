#!/usr/bin/env python3
"""Profile NAND stages or expose one checked gate to Nsight Compute."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
import traceback


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
GROUPS = {
    "phase_and_accumulator_init": ("fused_gate_phases_init_accum",),
    "blind_rotation_compute": ("blind_rotation_compute",),
    "extraction": ("tlwe_to_lwe_extraction",),
    "key_switch": ("key_switch",),
}
CONTROLS = (
    "VEYL_NVIDIA_PROFILE", "VEYL_NVIDIA_LOG", "VEYL_NVIDIA_FUSED_GATE_PHASES",
    "VEYL_NVIDIA_DIRECT_ACCUMULATOR", "VEYL_NVIDIA_COOP_BLIND_ROTATE",
    "VEYL_MONOLITHIC_CHUNK_SIZE", "VEYL_NVIDIA_FUSED_LARGE_NTT", "VEYL_NVIDIA_COOP_LARGE",
    "VEYL_WORKSPACE_CACHE_MB", "VEYL_WORKSPACE_CACHE_GROUPS", "CUDA_VISIBLE_DEVICES",
    "VEYL_NVIDIA_GROUPED_2048",
    "VEYL_NVIDIA_COOP_2048",
    "VEYL_NVIDIA_COOP_2048_MAX_BATCH",
    "VEYL_NVIDIA_NTT2048_FIELD",
)


def command(argv):
    try:
        result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=15)
        return {"command": argv, "returncode": result.returncode,
                "stdout": result.stdout.strip(), "stderr": result.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"command": argv, "returncode": None, "error": str(exc)}


def telemetry():
    # NVML is not installed in the selected environment. Keep this query outside timing.
    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **command([
        "nvidia-smi", "--query-gpu=index,name,driver_version,clocks.current.sm,"
        "clocks.current.memory,temperature.gpu,power.draw,memory.used,memory.total",
        "--format=csv,nounits",
    ])}


def stats(values):
    if not values:
        return None
    ordered = sorted(values)
    return {"count": len(values), "median": statistics.median(values),
            "p90": ordered[math.ceil(0.9 * len(values)) - 1],
            "min": ordered[0], "max": ordered[-1]}


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def metadata(args):
    packages = {}
    for name in ("veyl-tfhe", "numpy", "cupy-cuda12x", "cuda-bindings", "nvidia-cuda-runtime-cu12"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    paths = [Path(__file__).resolve(), ROOT / "pyproject.toml"]
    for directory in ("veyl_tfhe", "benchmarks"):
        paths.extend(sorted((ROOT / directory).rglob("*.py")))
    return {
        "schema_version": 2, "status": "running",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_commit": command(["git", "rev-parse", "HEAD"]),
        "source_status": command(["git", "status", "--porcelain"]),
        "source_files_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths
        },
        "python": sys.version, "executable": os.path.relpath(sys.executable, ROOT),
        "platform": platform.platform(), "packages": packages,
        "arguments": {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()},
        "environment": {name: os.getenv(name) for name in CONTROLS},
        "compilation": {"lineinfo_requested": args.lineinfo, "modules": []},
        "method": {
            "gate": "nand", "rng": "SecureRNG; seed controls synthetic plaintexts only",
            "allocation": "public VM gate allocates output; no dest buffer",
            "pair_order": "unprofiled/profiled on even pairs; reversed on odd pairs",
            "timed_block": ("all pairs for one batch" if args.mode == "paired" else
                            "one synchronized gate inside cudaProfilerStart/Stop"),
            "host_timing": ("gate dispatch, output allocation, end-event record, device synchronization"
                            if args.mode == "paired" else
                            "cudaProfilerStart through cudaProfilerStop; includes profiler replay"),
            "event_timing": ("same-stream interval around public gate; may include host enqueue gaps"
                             if args.mode == "paired" else "no CUDA events inside the capture window"),
            "unprofiled": "stage profiling disabled; outer CUDA events remain enabled",
            "verification": "every setup, warmup and measured output decrypted outside timing/capture",
            "stage_groups": GROUPS, "percentile": "nearest rank",
            "residual": "profiled event total minus disjoint groups; never normalized",
            "launch_counts": "derived from dispatch/code; annotations are retained separately",
            "static_occupancy": "theoretical maximum; not achieved occupancy or GPU utilization",
            "memory_scope": "whole device after Context creation through final batch; sampled peak",
            "limits": ["One secure key pair per invocation; no rare-failure estimate.",
                       "Warmup duration alone does not establish stable clocks.",
                       "Counters mode JSON records the capture window; external ncu stores counters.",
                       "Capture wall time includes profiler replay and is not gate latency.",
                       "No phase ablations or clock64 instrumentation."],
        },
        "batches": [], "warnings": [],
    }


@contextmanager
def lineinfo_compilation(args, report):
    """Override only the TGSW compiler alias, before its first cached compilation."""
    if not args.lineinfo:
        yield
        return
    from veyl_tfhe.nvidia import _driver, tgsw

    if tgsw._compile_tgsw_kernels.cache_info().currsize:
        raise RuntimeError("--lineinfo requires an empty TGSW compiler cache; use a fresh process")
    original = tgsw._compile_module

    def compile_with_lines(device_id, arch, source, file_name, options=_driver.DEFAULT_NVRTC_OPTIONS):
        # The production source is a concatenated string, not a CUDA file on disk.
        source_path = (args.output.parent / (args.output.stem + "-sources") /
                       Path(file_name).name).resolve()
        source_path.parent.mkdir(parents=True, exist_ok=True)
        encoded = source.encode()
        if source_path.exists() and source_path.read_bytes() != encoded:
            raise FileExistsError(f"Generated CUDA source differs: {source_path}")
        source_path.write_bytes(encoded)
        compile_options = (*options, b"--generate-line-info")
        report["compilation"]["modules"].append({
            "device_id": device_id, "arch": arch, "source_path": str(source_path),
            "source_sha256": hashlib.sha256(encoded).hexdigest(),
            "nvrtc_options": [f"--gpu-architecture={arch}",
                              *[option.decode() for option in compile_options]],
            "driver_jit_options": {"CU_JIT_GENERATE_LINE_INFO": 1},
            "scope": "TGSW module only; source bytes and arithmetic unchanged",
        })
        original_driver = _driver.driver

        class DriverWithLines:
            def __getattr__(self, name):
                return getattr(original_driver, name)

            def cuModuleLoadData(self, image):
                return original_driver.cuModuleLoadDataEx(
                    image, 1, [original_driver.CUjit_option.CU_JIT_GENERATE_LINE_INFO], [1])

        # compile_module emits PTX, so also retain line information during driver JIT.
        _driver.driver = DriverWithLines()
        try:
            return original(device_id, arch, source, str(source_path), options=compile_options)
        finally:
            _driver.driver = original_driver

    tgsw._compile_module = compile_with_lines
    try:
        yield
    finally:
        tgsw._compile_module = original


def cuda_value(result, name):
    if int(result[0]) != 0:
        raise RuntimeError(f"{name} failed: {result[0]}")
    return int(result[1])


def static_attributes(backend, params, device_id):
    from cuda.bindings import driver
    from veyl_tfhe.nvidia import primitives, tgsw

    bundle = backend._external_product_kernel
    try:
        primitive_bundle = primitives._primitives_for_device(device_id)._kernels
        primitive_error = None
    except Exception as exc:
        primitive_bundle, primitive_error = None, str(exc)
    def primitive_kernel(attr, key=None):
        if primitive_bundle is None:
            return None
        obj = getattr(primitive_bundle, attr, None)
        return obj.get(key) if key is not None and isinstance(obj, dict) else obj

    kernels = (
        (bundle, "blind_rotate_chunk_2048_2x2", None, tgsw._MONOLITHIC_2048_BLOCK_SIZE, 65536),
        (bundle, "blind_rotate_chunk_2048_2x2_grouped", None, tgsw._MONOLITHIC_2048_BLOCK_SIZE, 65536),
        (bundle, "blind_rotate_2048_2x2_coop2", None, tgsw._COOP_2048_BLOCK_SIZE, 0),
        (bundle, "blind_rotate_chunk_2048_2x2_grouped_fused", None, tgsw._MONOLITHIC_2048_BLOCK_SIZE,
         65536),
        (bundle, "blind_rotate_2048_2x2_coop2_fused", None, tgsw._COOP_2048_BLOCK_SIZE, 0),
        (bundle, "blind_rotate_chunk_2048_2x2_grouped_fused_crt28", None,
         tgsw._MONOLITHIC_2048_BLOCK_SIZE, 65536),
        (bundle, "blind_rotate_chunk_2048_2x2_grouped256_fused_crt28", None,
         tgsw._GROUPED256_2048_BLOCK_SIZE, 0),
        (bundle, "blind_rotate_2048_2x2_coop2_fused_crt28", None, tgsw._COOP_2048_BLOCK_SIZE, 0),
        (bundle, "transform_tgsw_2048_crt28", None, 256, 0),
        (bundle, "blind_rotate_chunk_1024_2x2", None, tgsw._MONOLITHIC_BLOCK_SIZE, 0),
        (bundle, "blind_rotate_1024_2x2_coop2", None, tgsw._COOP_1024_BLOCK_SIZE, 0),
        (bundle, "blind_rotate_chunk_1024_2x2_fused", None, tgsw._MONOLITHIC_BLOCK_SIZE, 0),
        (bundle, "blind_rotate_1024_2x2_coop2_fused", None, tgsw._COOP_1024_BLOCK_SIZE, 0),
        (bundle, "blind_rotate_4096_3x2_coop16_fused", None, tgsw._COOP_4096_BLOCK_SIZE, 0),
        (bundle, "blind_rotate_8192_3x2_coop16_fused", None, tgsw._COOP_8192_BLOCK_SIZE, 0),
        (primitive_bundle, "lwe_keyswitch_naf", primitive_kernel("lwe_keyswitch_naf"),
         primitives._BLOCK_SIZE, 0),
        (primitive_bundle, "lwe_keyswitch_naf_small_1_v4",
         primitive_kernel("lwe_keyswitch_naf_small", (1, True)), primitives._BLOCK_SIZE, 0),
        (primitive_bundle, "lwe_keyswitch_naf_small_4_v4",
         primitive_kernel("lwe_keyswitch_naf_small", (4, True)), primitives._BLOCK_SIZE, 0),
        (primitive_bundle, "lwe_keyswitch_naf_gemm_8_v4",
         primitive_kernel("lwe_keyswitch_naf_gemm", (8, True)), primitives._KEYSWITCH_BATCH_BLOCK_OUT, 0),
        (primitive_bundle, "lwe_keyswitch_naf_gemm_16_v4",
         primitive_kernel("lwe_keyswitch_naf_gemm", (16, True)), primitives._KEYSWITCH_BATCH_BLOCK_OUT, 0),
        (primitive_bundle, "lwe_keyswitch_naf_gemm_32_v4",
         primitive_kernel("lwe_keyswitch_naf_gemm", (32, True)), primitives._KEYSWITCH_BATCH_BLOCK_OUT, 0),
    )
    attributes = ("NUM_REGS", "SHARED_SIZE_BYTES", "MAX_THREADS_PER_BLOCK", "LOCAL_SIZE_BYTES")
    # The backend loads only the kernels of its own ring degree.
    degree = params.tgsw_params.tlwe_params.polynomial_degree
    records = {}
    for owner, name, explicit_function, threads, dynamic_bytes in kernels:
        if owner is bundle and f"_{degree}_" not in name:
            continue
        # A CRT28 key does not load the Goldilocks rotations.
        if (owner is bundle and getattr(backend, "_goldilocks_2048_pending", False)
                and not name.endswith("_crt28")):
            continue
        record = {"block_threads": threads, "dynamic_shared_bytes": dynamic_bytes,
                  "handle_source": "backend._external_product_kernel" if owner is bundle
                  else "_primitives_for_device(device_id)._kernels", "errors": {}}
        function = explicit_function if owner is not bundle else getattr(owner, name, None)
        if function is None:
            record["errors"]["handle"] = primitive_error or "Loaded kernel handle unavailable"
        else:
            for attribute in attributes:
                try:
                    enum = getattr(driver.CUfunction_attribute, "CU_FUNC_ATTRIBUTE_" + attribute)
                    record[attribute] = cuda_value(driver.cuFuncGetAttribute(enum, function),
                                                   "cuFuncGetAttribute(" + attribute + ")")
                except Exception as exc:
                    record[attribute] = None
                    record["errors"][attribute] = str(exc)
            try:
                record["max_active_blocks_per_sm"] = cuda_value(
                    driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                        function, threads, dynamic_bytes),
                    "cuOccupancyMaxActiveBlocksPerMultiprocessor")
            except Exception as exc:
                record["max_active_blocks_per_sm"] = None
                record["errors"]["occupancy"] = str(exc)
        record["status"] = "complete" if not record["errors"] else "unknown_or_partial"
        records[name] = record
    return records


def rotation_path(backend, params, batch):
    steps = params.in_out_params.size
    degree = params.tgsw_params.tlwe_params.polynomial_degree
    variant = backend._last_blind_rotate_variant
    mode = backend._last_blind_rotate_mode
    # The phase kernel clears the cooperative counters, so the rotation is one launch.
    common = {"counter_clear_operations": 0, "profile_launch_annotation": 1,
              "extraction_fused": backend._last_blind_rotate_extracted}
    if mode == "cooperative" and variant in (
            "1024_coop2", "1024_coop2_fused", "2048_coop2", "2048_coop2_fused", "2048_coop2_fused_crt28"):
        suffix = {
            "1024_coop2_fused": "_fused",
            "2048_coop2_fused": "_fused",
            "2048_coop2_fused_crt28": "_fused_crt28",
        }.get(variant, "")
        return {"mode": "cooperative", "kernel": f"blind_rotate_{degree}_2x2_coop2{suffix}",
                "kernel_nodes": 1, "graph_submissions": 0, "grid_blocks": batch * 2, **common}
    if mode == "cooperative" and variant in ("generic_coop16_4096_fused", "generic_coop16_8192_fused"):
        return {"mode": "cooperative", "kernel": f"blind_rotate_{degree}_3x2_coop16_fused",
                "kernel_nodes": 1, "graph_submissions": 0, "grid_blocks": batch * 16, **common}
    if mode == "graph":
        suffix = {"1024_fused": "_fused", "2048_grouped": "_grouped", "2048_grouped_fused": "_grouped_fused",
                  "2048_grouped_fused_crt28": "_grouped_fused_crt28",
                  "2048_grouped256_fused_crt28": "_grouped256_fused_crt28",
                  "2048_48k": "_48k"}.get(variant, "")
        return {"mode": "graph", "kernel": f"blind_rotate_chunk_{degree}_2x2{suffix}",
                "fallback": backend._last_blind_rotate_fallback,
                "kernel_nodes": math.ceil(steps / backend._monolithic_chunk_size),
                "graph_submissions": 1, "grid_blocks": batch, **common}
    return {"mode": "explicit_fallback", "kernel_nodes": None, "graph_submissions": 0,
            "profile_launch_annotation": None,
            "issue": "Existing blind_rotation_compute events exclude explicit fallback work"}


def group_sample(raw, event_ms, path):
    by_name = {}
    for sample in raw:
        by_name.setdefault(sample["stage"], []).append(sample)
    issues = []
    groups = {}
    for group, names in GROUPS.items():
        if group == "extraction" and path.get("extraction_fused"):
            names = ()
        if any(len(by_name.get(name, [])) != 1 for name in names):
            issues.append(f"Missing or repeated stage in {group}")
        else:
            groups[group] = sum((by_name[name][0]["milliseconds"] for name in names), 0.0)
    compute = by_name.get("blind_rotation_compute", [])
    if path["mode"] == "explicit_fallback":
        issues.append(path["issue"])
    elif len(compute) == 1 and compute[0]["launches"] != path["profile_launch_annotation"]:
        issues.append("Compute annotation disagrees with dispatch state")
    valid = not issues
    stage_sum = sum(groups.values()) if valid else None
    residual = event_ms - stage_sum if valid else None
    return {"valid": valid, "issues": issues, "groups_ms": groups if valid else None,
            "stage_sum_ms": stage_sum, "residual_ms": residual,
            "residual_fraction": residual / event_ms if valid and event_ms else None,
            "stage_shares_of_profiled_event": {
                name: value / event_ms for name, value in groups.items()
            } if valid and event_ms else None}


def run_once(ctx, vm, secret, case, profiled, backend, params, cupy, profiling):
    profiling.clear()
    profiling.set_enabled(profiled)
    start, end = cupy.cuda.Event(), cupy.cuda.Event()
    ctx.thread.synchronize()
    try:
        start.record()
        begin = time.perf_counter()
        output = vm.gate_nand(case[0], case[1])
        end.record()
        ctx.thread.synchronize()
        host_ms = (time.perf_counter() - begin) * 1000
        event_ms = float(cupy.cuda.get_elapsed_time(start, end))
        raw = profiling.snapshot(reset=True) if profiled else []
    finally:
        profiling.set_enabled(False)
        profiling.clear()
    if not (ctx.decrypt(secret, output) == case[2]).all():
        raise RuntimeError("NAND correctness failure")
    path = rotation_path(backend, params, len(case[2]))
    record = {"host_ms": host_ms, "event_ms": event_ms, "correctness": "passed",
              "rotation_path": path}
    if profiled:
        record.update({"raw_stages": raw, "split": group_sample(raw, event_ms, path)})
    return record


def capture_once(ctx, vm, secret, case, backend, params, profiling):
    from cuda.bindings import runtime

    profiling.set_enabled(False)
    profiling.clear()
    path_before = rotation_path(backend, params, len(case[2]))
    if path_before["mode"] == "explicit_fallback":
        raise RuntimeError("Counter capture requires the warmed graph or cooperative path")
    degree = params.tgsw_params.tlwe_params.polynomial_degree
    if degree == 1024 and len(case[2]) <= 4 and path_before["mode"] != "cooperative":
        raise RuntimeError("Requested small-batch 1024 control is not cooperative")

    def check(result, name):
        if int(result[0]) != 0:
            raise RuntimeError(f"{name} failed: {result[0]}")

    ctx.thread.synchronize()
    begin = time.perf_counter()
    check(runtime.cudaProfilerStart(), "cudaProfilerStart")
    try:
        output = vm.gate_nand(case[0], case[1])
        ctx.thread.synchronize()
    finally:
        check(runtime.cudaProfilerStop(), "cudaProfilerStop")
    elapsed_ms = (time.perf_counter() - begin) * 1000
    if not (ctx.decrypt(secret, output) == case[2]).all():
        raise RuntimeError("Captured NAND correctness failure")
    path_after = rotation_path(backend, params, len(case[2]))
    if path_before != path_after:
        raise RuntimeError("Blind-rotation dispatch changed during counter capture")
    return {"gate_calls_in_window": 1, "capture_wall_ms": elapsed_ms,
            "timing_scope": "includes profiler replay; not a gate latency measurement",
            "correctness": "passed", "rotation_path": path_after,
            "counter_results": "stored by external ncu, not collected by this JSON writer"}


def make_cases(ctx, secret, batch, seed, numpy):
    rng = numpy.random.default_rng(seed + batch)
    left = numpy.array([False, False, True, True])
    right = numpy.array([False, True, False, True])
    cases = []
    for index in range(4 if batch == 1 else 1):
        lhs = rng.integers(0, 2, batch, dtype=numpy.int8).astype(numpy.bool_)
        rhs = rng.integers(0, 2, batch, dtype=numpy.int8).astype(numpy.bool_)
        count = min(batch, 4)
        lhs[:count], rhs[:count] = left[index:index + count], right[index:index + count]
        cases.append((ctx.encrypt(secret, lhs), ctx.encrypt(secret, rhs), ~(lhs & rhs)))
    return cases


def summarize(pairs):
    summary = {}
    for mode in ("unprofiled", "profiled"):
        calls = [pair[mode] for pair in pairs]
        summary[mode] = {key: stats([call[key] for call in calls])
                         for key in ("host_ms", "event_ms")}
    valid = [pair["profiled"]["split"] for pair in pairs if pair["profiled"]["split"]["valid"]]
    summary["valid_profiled_calls"] = len(valid)
    summary["groups_ms"] = {name: stats([split["groups_ms"][name] for split in valid])
                            for name in GROUPS}
    summary["stage_shares_of_profiled_event"] = {
        name: stats([split["stage_shares_of_profiled_event"][name] for split in valid])
        for name in GROUPS
    }
    for key in ("stage_sum_ms", "residual_ms", "residual_fraction"):
        summary[key] = stats([split[key] for split in valid])
    summary["instrumentation_overhead"] = {
        key: {"delta_ms": stats([pair["profiled"][key] - pair["unprofiled"][key]
                                 for pair in pairs]),
              "fraction": stats([pair["profiled"][key] / pair["unprofiled"][key] - 1
                                 for pair in pairs])}
        for key in ("host_ms", "event_ms")
    }
    return summary


def launch_counts(params, batch, path):
    from veyl_tfhe.nvidia import primitives

    input_size = params.tgsw_params.tlwe_params.extracted_lweparams.size
    plan = primitives._select_keyswitch_plan(
        batch, input_size, params.in_out_params.size, params.ks_decomp_length)
    if plan.mode.startswith("naf_batch_tiled_"):
        variant = "small" if plan.b_tile in (1, 4) else "gemm"
        suffix = "v4" if plan.vec4 else "v1"
        kernel = f"lwe_keyswitch_naf_{variant}_{plan.b_tile}_{suffix}"
        blocks = plan.num_batch_tiles * plan.num_out_blocks * plan.num_tiles
        init_ops = 3 if plan.num_tiles > 1 else 0
    else:
        kernel = "lwe_keyswitch_naf"
        blocks = math.ceil(batch * params.in_out_params.size / plan.block_out)
        init_ops = 0
    return {"scope": "per gate; expected from dispatch/code, not a CUDA trace",
            "phase_and_accumulator_init_kernel_nodes": 1,
            "blind_rotation": path,
            "extraction_kernel_nodes": 0 if path.get("extraction_fused") else 1,
            "key_switch": {"kernel": kernel, "kernel_nodes": 1, "grid_blocks": blocks,
                           "initialization_operations": init_ops}}


def pool_info(cupy):
    pool = cupy.get_default_memory_pool()
    return {"used_bytes": pool.used_bytes(), "total_bytes": pool.total_bytes()}


def execute(args, report):
    import numpy
    import veyl_tfhe
    import cupy
    from benchmarks.collect_cuda_report import _MemorySampler
    from veyl_tfhe.nvidia import NvidiaRuntime, profiling, tgsw
    from veyl_tfhe.tgsw import _nvidia_tgsw_backend

    profiling.set_enabled(False)
    profiling.clear()
    for name in ("VEYL_NVIDIA_FUSED_GATE_PHASES", "VEYL_NVIDIA_DIRECT_ACCUMULATOR",
                 "VEYL_NVIDIA_COOP_BLIND_ROTATE"):
        if os.getenv(name, "1").lower() in ("0", "false", "no", "off"):
            raise ValueError(f"{name} disables the required default path; unset it")
    kwargs = ({"security_profile": args.security_profile} if args.security_profile
              else {"tlwe_polynomial_degree": args.degree, "security_profile": None})
    params = veyl_tfhe.VeylParameters(**kwargs)
    tlwe = params.tgsw_params.tlwe_params
    report["parameters"] = {
        "security_profile": args.security_profile, "lwe_dimension": params.in_out_params.size,
        "lwe_noise_stddev_torus": params.in_out_params.min_noise,
        "tlwe_degree": tlwe.polynomial_degree, "tlwe_mask_size": tlwe.mask_size,
        "tlwe_noise_stddev_torus": tlwe.min_noise,
        "bootstrap_decomp_length": params.tgsw_params.decomp_length,
        "bootstrap_log2_base": params.tgsw_params.bs_log2_base,
        "keyswitch_decomp_length": params.ks_decomp_length,
    }
    with veyl_tfhe.Context(api="NVIDIA", rng=veyl_tfhe.SecureRNG(), enable_memory_pool=False) as ctx:
        device_id = ctx.thread.device_id
        report["device"] = asdict(NvidiaRuntime.get_device_info(device_id))
        plan = ctx.plan_cuda_fullstack(parameters=params, batch_size=max(args.batches),
                                      memory_fraction=args.memory_fraction,
                                      reserved_memory_mb=args.reserved_memory_mb)
        report["planner"] = asdict(plan)
        write_report(args.output, report)
        if not plan.can_build_keys or not plan.fits_requested_batch:
            raise RuntimeError("Actual parameter memory plan does not fit; keys were not generated")
        memory = _MemorySampler(device_id)
        try:
            with memory:
                begin = time.perf_counter()
                secret, cloud = ctx.make_key_pair(**kwargs)
                ctx.thread.synchronize()
                report["keygen_ms"] = (time.perf_counter() - begin) * 1000
                report["cupy_pool_after_keygen"] = pool_info(cupy)
                vm = ctx.make_virtual_machine(cloud)
                backend = _nvidia_tgsw_backend(cloud.bootstrap_key.tgsw.params, device_id=device_id)
                expected_chunk = tgsw._default_monolithic_chunk_size(str(tlwe.polynomial_degree))
                diagnostic = backend.diagnostics()
                report["backend_initial"] = diagnostic
                if (diagnostic["monolithic_blind_rotate_variant"] != str(tlwe.polynomial_degree)
                        or diagnostic["monolithic_chunk_size"] != expected_chunk):
                    raise RuntimeError("Default monolithic variant/chunk size unavailable; see backend_initial")
                for batch in args.batches:
                    entry = {"batch_size": batch, "status": "running", "pairs": []}
                    report["batches"].append(entry)
                    cases = make_cases(ctx, secret, batch, args.seed, numpy)
                    checks = []
                    for case in cases:
                        for profiled in (False, True):
                            checks.append(run_once(ctx, vm, secret, case, profiled,
                                                   backend, params, cupy, profiling))
                    entry["setup_checks"] = checks
                    entry["truth_table"] = "all four input combinations checked in both profiling settings"
                    if "static_kernel_attributes" not in report:
                        report["static_kernel_attributes"] = static_attributes(backend, params, device_id)
                    before = telemetry()
                    begin = time.perf_counter()
                    warmups = 0
                    while time.perf_counter() - begin < args.warmup_seconds:
                        run_once(ctx, vm, secret, cases[warmups % len(cases)], False,
                                 backend, params, cupy, profiling)
                        warmups += 1
                    entry["warmup"] = {"calls": warmups, "wall_seconds": time.perf_counter() - begin,
                                       "telemetry_before": before}
                    entry["telemetry_before_timed_block"] = telemetry()
                    entry["backend_before_timed_block"] = backend.diagnostics()
                    begin = time.perf_counter()
                    try:
                        if args.mode == "counters":
                            entry["capture"] = capture_once(
                                ctx, vm, secret, cases[0], backend, params, profiling)
                        else:
                            for index in range(args.pairs):
                                order = (False, True) if index % 2 == 0 else (True, False)
                                pair = {"index": index, "case_index": index % len(cases),
                                        "order": ["profiled" if mode else "unprofiled" for mode in order]}
                                for profiled in order:
                                    pair["profiled" if profiled else "unprofiled"] = run_once(
                                        ctx, vm, secret, cases[index % len(cases)], profiled,
                                        backend, params, cupy, profiling)
                                entry["pairs"].append(pair)
                    finally:
                        entry["timed_block_wall_seconds"] = time.perf_counter() - begin
                        entry["telemetry_after_timed_block"] = telemetry()
                        entry["backend_after_timed_block"] = backend.diagnostics()
                        entry["cupy_pool_after_timed_block"] = pool_info(cupy)
                        if entry["pairs"]:
                            entry["summary"] = summarize(entry["pairs"])
                    path = (entry["capture"]["rotation_path"] if args.mode == "counters" else
                            entry["pairs"][-1]["profiled"]["rotation_path"])
                    entry["expected_launch_counts"] = launch_counts(params, batch, path)
                    warnings = []
                    if args.mode == "paired":
                        if entry["summary"]["valid_profiled_calls"] != args.pairs:
                            warnings.append("Invalid stage split; inspect raw calls and graph state")
                        splits = [pair["profiled"]["split"] for pair in entry["pairs"]]
                        if any(split["valid"] and abs(split["residual_fraction"]) > 0.05 for split in splits):
                            warnings.append("Some disjoint stage sums differ from event totals by more than 5%")
                        overhead = entry["summary"]["instrumentation_overhead"]["event_ms"]["fraction"]["median"]
                        if abs(overhead) > 0.05:
                            warnings.append("Median paired event instrumentation effect exceeds 5%")
                    if batch <= 4 and tlwe.polynomial_degree == 1024 and path["mode"] != "cooperative":
                        warnings.append("Expected cooperative 1024 control did not run")
                    for sample in (before, entry["telemetry_before_timed_block"],
                                   entry["telemetry_after_timed_block"]):
                        if sample["returncode"] != 0:
                            warnings.append("Clock/temperature telemetry unavailable; inspect command result")
                            break
                    entry["warnings"] = warnings
                    entry["status"] = "complete" if not warnings else "needs_review"
                    write_report(args.output, report)
                    if args.mode == "counters":
                        print(f"batch={batch} captured_gate_calls=1 correctness=passed", flush=True)
                    else:
                        print(f"batch={batch} unprofiled_host_median_ms="
                              f"{entry['summary']['unprofiled']['host_ms']['median']:.3f} "
                              f"valid_profiles={entry['summary']['valid_profiled_calls']}/{args.pairs}",
                              flush=True)
        finally:
            report["whole_device_memory"] = memory.metrics()
            profiling.set_enabled(False)
            profiling.clear()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parameters = parser.add_mutually_exclusive_group(required=True)
    parameters.add_argument(
        "--security-profile",
        choices=("balanced-128", "conservative-128", "integer-128"),
        help="security profile name")
    parameters.add_argument(
        "--degree", type=int, choices=(1024, 2048),
        help="ring degree for research parameters (1024 or 2048)")
    parser.add_argument(
        "--mode", choices=("paired", "counters"), default="paired",
        help="paired stage timings or single checked gate counter capture (default: paired)")
    parser.add_argument(
        "--lineinfo", action="store_true",
        help="add NVRTC line info to TGSW kernels and save generated CUDA source")
    parser.add_argument(
        "--batches", type=int, nargs="+", choices=(1, 4, 32), default=[1, 4, 32],
        help="batch sizes to profile (default: 1 4 32)")
    parser.add_argument(
        "--pairs", type=int, default=40,
        help="alternating profiled and unprofiled pairs per batch size (default: 40)")
    parser.add_argument(
        "--warmup-seconds", type=float, default=5,
        help="wall-time warmup per batch size in seconds (default: 5)")
    parser.add_argument(
        "--reserved-memory-mb", type=int, default=512,
        help="VRAM reserved for driver and display in MiB (default: 512)")
    parser.add_argument(
        "--memory-fraction", type=float, default=0.8,
        help="fraction of free VRAM available to the memory planner (default: 0.8)")
    parser.add_argument(
        "--seed", type=int, default=123,
        help="random seed for synthetic plaintexts; keys use SecureRNG (default: 123)")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "artifacts/r01" / f"profile-{stamp}.json",
        help="output JSON report path")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be at least 1")
    if not math.isfinite(args.warmup_seconds) or args.warmup_seconds <= 0:
        parser.error("--warmup-seconds must be finite and positive")
    if not 0 < args.memory_fraction <= 1:
        parser.error("--memory-fraction must be in (0, 1]")
    if args.reserved_memory_mb < 0:
        parser.error("--reserved-memory-mb must be non-negative")
    if len(set(args.batches)) != len(args.batches):
        parser.error("--batches must not contain duplicates")
    if args.mode == "counters" and len(args.batches) != 1:
        parser.error("--mode counters requires exactly one --batches value")
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.output.exists():
        parser.error("--output already exists; select a new report path")
    return args


def main():
    args = parse_args()
    report = metadata(args)
    report["telemetry_at_start"] = telemetry()
    if args.mode == "counters":
        report["nsight_compute"] = command(["ncu", "--version"])
    write_report(args.output, report)
    try:
        with lineinfo_compilation(args, report):
            execute(args, report)
        attributes = report["static_kernel_attributes"]
        if any(record["errors"] for record in attributes.values()):
            report["warnings"].append("Some static kernel attributes or occupancy limits are unknown")
        if report["whole_device_memory"]["error"]:
            report["warnings"].append("Whole-device memory sampler reported an error")
        report["status"] = ("complete" if not report["warnings"] and all(
            batch["status"] == "complete" for batch in report["batches"]) else "needs_review")
    except Exception:
        report["status"] = "failed"
        report["error"] = traceback.format_exc()
        print(report["error"], file=sys.stderr)
    finally:
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_report(args.output, report)
    print(args.output)
    return 1 if report["status"] == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
