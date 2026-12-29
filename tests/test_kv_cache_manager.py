import pytest

from src.memory.kv_cache_config import KVCacheConfig
from src.memory.kv_cache_manager import KVCacheManager


@pytest.fixture
def config():
    return KVCacheConfig(
        num_layers=28,
        num_kv_heads=2,
        head_dim=128,
        dtype_bytes=2,
        max_batch_size=2,
        max_sequence_length=1024
    )


@pytest.fixture
def manager(config):
    return KVCacheManager(config)


def test_bytes_per_token(config):
    assert config.bytes_per_token == 28672


def test_max_memory(config):
    expected = 2 * 1024 * 28672
    assert config.max_memory_bytes == expected


def test_allocate_sequence(manager):
    manager.allocate("seq-1", 100)

    assert manager.get_sequence_length("seq-1") == 100
    assert manager.get_stats().allocated_tokens == 100


def test_append_tokens(manager):
    manager.allocate("seq-1", 100)
    manager.append_tokens("seq-1", 20)

    assert manager.get_sequence_length("seq-1") == 120
    assert manager.get_stats().allocated_tokens == 120


def test_release_sequence(manager):
    manager.allocate("seq-1", 100)
    manager.release("seq-1")

    assert manager.get_stats().allocated_tokens == 0
    assert manager.get_stats().active_sequences == 0


def test_duplicate_allocation_fails(manager):
    manager.allocate("seq-1", 100)

    with pytest.raises(ValueError):
        manager.allocate("seq-1", 50)


def test_missing_sequence_fails(manager):
    with pytest.raises(KeyError):
        manager.append_tokens("missing")


def test_max_sequence_length(manager):
    manager.allocate("seq-1", 1024)

    with pytest.raises(MemoryError):
        manager.append_tokens("seq-1")


def test_max_batch_size(manager):
    manager.allocate("seq-1", 100)
    manager.allocate("seq-2", 100)

    with pytest.raises(MemoryError):
        manager.allocate("seq-3", 100)


def test_memory_accounting(manager):
    manager.allocate("seq-1", 128)

    stats = manager.get_stats()

    assert stats.used_bytes == 128 * 28672
    assert stats.active_sequences == 1
    assert stats.allocated_tokens == 128