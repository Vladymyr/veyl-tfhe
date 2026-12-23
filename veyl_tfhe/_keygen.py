"""Batch sizing shared by key generation and the CUDA memory estimate."""

from contextlib import contextmanager
import os


SEEDED_KEYSWITCH_ENV = "VEYL_SEEDED_KEYSWITCH"
KEYSWITCH_CHUNK_BYTES = 16 * 1024**2
BOOTSTRAP_CHUNK_BYTES = 64 * 1024**2
BOOTSTRAP_LOAD_CHUNK_BYTES = 4 * 1024**2


def keygen_chunk_size(rows, row_bytes, budget_bytes):
    return min(rows, max(1, budget_bytes // row_bytes))


def keyswitch_chunk_row_bytes(decomp_length, output_size):
    # Each level needs a mask upload and its widened product, or
    # the product and the int64 dot product output.
    return decomp_length * max(12 * output_size, 8 * (output_size + 1))


def bootstrap_chunk_row_bytes(degree, mask_size):
    # At inverse NTT: two transformed inputs, their product, inverse
    # workspace and result. With multiple masks, flattening the broadcast
    # ring key also keeps a dense int64 copy alive through the multiply.
    arrays = 5 + (mask_size > 1)
    return arrays * mask_size * degree * 8


def seeded_keyswitch_enabled():
    return os.getenv(SEEDED_KEYSWITCH_ENV) == "1"


@contextmanager
def keygen_scratch(xp):
    """Release the keygen-only pool without flushing unrelated gate buffers."""
    if not hasattr(xp, 'cuda'):
        yield
        return
    pool = xp.get_default_memory_pool()
    if xp.cuda.get_allocator() != pool.malloc or pool.get_limit():
        yield
        return
    scratch = xp.cuda.MemoryPool()

    def malloc(size):
        try:
            return scratch.malloc(size)
        except xp.cuda.memory.OutOfMemoryError:
            # The default pool may still hold a reusable idle block.
            return pool.malloc(size)

    try:
        with xp.cuda.using_allocator(malloc):
            yield
    finally:
        scratch.free_all_blocks()
