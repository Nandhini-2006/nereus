from neuromind.model.config import NeuroMindConfig
from neuromind.model.transformer import NeuroMindLM
from neuromind.utils.hardware import audit_hardware, estimate_training_memory_mib


def test_hardware_audit_fields():
    report = audit_hardware()
    assert report.logical_cpus >= 1
    assert report.ram_total_gib > 0
    assert report.recommended_device in ("cpu", "cuda")
    assert report.recommended_precision in ("fp32", "fp16", "bf16")


def test_model_configs_estimate_matches_actual():
    for path in (
        "configs/model/neuromind_micro.yaml",
        "configs/model/neuromind_small.yaml",
    ):
        cfg = NeuroMindConfig.from_yaml(path)
        model = NeuroMindLM(cfg)
        assert cfg.estimate_params() == model.count_parameters()


def test_memory_estimator_scales_with_params():
    small = estimate_training_memory_mib(14_000_000, 4, 512, 6, 384, 6, precision="fp16")
    large = estimate_training_memory_mib(100_000_000, 4, 512, 12, 768, 12, precision="fp16")
    assert small["total_estimated_mib"] < large["total_estimated_mib"]
    assert large["static_mib"] > 1500
