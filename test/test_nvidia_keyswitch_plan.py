import pytest

cupy = pytest.importorskip('cupy')
from veyl_tfhe.nvidia.primitives import (  # noqa: E402
    _KEYSWITCH_BATCH_BLOCK_OUT,
    _KEYSWITCH_BATCH_SMEM_BUDGET,
    _select_keyswitch_plan,
    )


@pytest.mark.parametrize(
    'batch_len,input_size,output_size,decomp_length,expected_mode,expected_vec4',
    [
        (1, 2048, 992, 14, 'naf_batch_tiled_1', True),
        (1, 2048, 1152, 14, 'naf_batch_tiled_1', True),
        (1, 2048, 131, 14, 'naf_batch_tiled_1', False),
        (2, 2048, 992, 14, 'naf_batch_tiled_4', True),
        (4, 2048, 992, 14, 'naf_batch_tiled_4', True),
        (4, 2048, 259, 15, 'naf_batch_tiled_4', False),
        (5, 2048, 992, 14, 'naf_batch_tiled_8', True),
        (8, 2048, 992, 14, 'naf_batch_tiled_8', True),
        (9, 2048, 992, 14, 'naf_batch_tiled_16', True),
        (16, 2048, 992, 14, 'naf_batch_tiled_16', True),
        (17, 2048, 992, 14, 'naf_batch_tiled_32', True),
        (32, 2048, 992, 14, 'naf_batch_tiled_32', True),
        (33, 2048, 257, 14, 'naf_batch_tiled_32', False),
        (256, 2048, 992, 14, 'naf_batch_tiled_32', True),
        (1, 1024, 500, 12, 'naf_batch_tiled_1', True),
    ])
def test_select_naf_keyswitch_plan_modes_and_invariants(
        batch_len, input_size, output_size, decomp_length, expected_mode, expected_vec4):
    plan = _select_keyswitch_plan(
        batch_len, input_size, output_size, decomp_length,
        batch_tiled_enabled=True)
    assert plan.mode == expected_mode
    assert plan.vec4 is expected_vec4
    assert plan.block_threads in (128, 256)
    assert plan.shared_mem_bytes <= _KEYSWITCH_BATCH_SMEM_BUDGET
    assert plan.shared_mem_bytes % 16 == 0
    assert plan.num_tiles >= 1
    assert plan.num_tiles * plan.tile_j >= input_size
    assert (plan.num_tiles - 1) * plan.tile_j < input_size
    assert plan.num_out_blocks * plan.block_out >= output_size
    assert plan.num_batch_tiles * plan.b_tile >= batch_len
    if plan.b_tile in (1, 4):
        assert plan.chunk_j >= 1
        assert plan.shared_mem_bytes >= 352
        if expected_vec4:
            assert plan.block_out == plan.block_threads * 4
            assert plan.chunk_j * decomp_length <= 4095
        else:
            assert plan.block_out == plan.block_threads
    else:
        assert plan.block_out == _KEYSWITCH_BATCH_BLOCK_OUT
        assert plan.block_threads == _KEYSWITCH_BATCH_BLOCK_OUT


def test_select_naf_keyswitch_plan_env_override_and_large_batch(monkeypatch):
    monkeypatch.setenv('VEYL_NVIDIA_KEYSWITCH_BATCH_TILED', '0')
    assert _select_keyswitch_plan(32, 2048, 992, 14).mode == 'naf_flat'
    assert _select_keyswitch_plan(1, 2048, 992, 14).mode == 'naf_flat'

    monkeypatch.setenv('VEYL_NVIDIA_KEYSWITCH_BATCH_TILED', '1')
    plan_b1 = _select_keyswitch_plan(1, 2048, 992, 14)
    assert plan_b1.mode == 'naf_batch_tiled_1'
    assert plan_b1.vec4 is True
    assert plan_b1.num_out_blocks == 1
    assert plan_b1.block_threads == 256
    assert plan_b1.num_tiles == 64
    assert plan_b1.chunk_j == plan_b1.tile_j == 32

    plan_unaligned = _select_keyswitch_plan(
        4, 2048, 992, 14, batch_tiled_enabled=True, vec4_aligned=False)
    assert plan_unaligned.mode == 'naf_batch_tiled_4'
    assert plan_unaligned.vec4 is False

    plan_b256 = _select_keyswitch_plan(256, 2048, 992, 14, batch_tiled_enabled=True)
    assert plan_b256.mode == 'naf_batch_tiled_32'
    assert plan_b256.num_tiles == 1
    assert plan_b256.tile_j == 2048
