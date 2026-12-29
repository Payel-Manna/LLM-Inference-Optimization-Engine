from src.config import EngineConfig


def test_default_model():
    config = EngineConfig()

    assert config.model_id == "Qwen/Qwen2.5-1.5B-Instruct"


def test_cpu_device():
    config = EngineConfig(device="cpu")

    assert config.resolved_device == "cpu"


def test_cpu_dtype():
    config = EngineConfig(device="cpu")

    assert config.model_dtype is not None


def test_generation_defaults():
    config = EngineConfig()

    assert config.max_new_tokens == 128
    assert config.do_sample is False