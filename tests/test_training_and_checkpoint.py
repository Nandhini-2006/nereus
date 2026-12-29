import torch

from neuromind.model.transformer import NeuroMindLM
from neuromind.training.optimizer import build_adamw
from neuromind.training.schedulers import WarmupCosineScheduler
from neuromind.utils.checkpoints import CheckpointManager


def test_one_batch_overfit_and_gradient_flow(tiny_model_cfg):
    torch.manual_seed(0)
    model = NeuroMindLM(tiny_model_cfg)
    opt = build_adamw(model, learning_rate=3e-3, weight_decay=0.0)
    x = torch.randint(0, tiny_model_cfg.vocab_size, (2, 16))
    y = torch.roll(x, shifts=-1, dims=1)

    initial_loss = model(x, labels=y)["loss"].item()
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        loss = model(x, labels=y)["loss"]
        loss.backward()
        opt.step()
    final_loss = model(x, labels=y)["loss"].item()
    assert final_loss < initial_loss * 0.5


def test_scheduler_warmup_and_cosine_decay():
    sched = WarmupCosineScheduler(max_lr=1e-3, min_lr=1e-4, warmup_steps=10, max_steps=100)
    assert sched.get_lr(0) < sched.get_lr(9)
    assert abs(sched.get_lr(9) - 1e-3) < 1e-9
    assert abs(sched.get_lr(100) - 1e-4) < 1e-9


def test_atomic_checkpoint_save_and_resume(tmp_path, tiny_model_cfg):
    model = NeuroMindLM(tiny_model_cfg)
    opt = build_adamw(model, learning_rate=1e-3)
    mgr = CheckpointManager(tmp_path / "ckpts", max_to_keep=2)

    p = mgr.save(
        model=model,
        optimizer=opt,
        scheduler_state={"max_lr": 1e-3, "min_lr": 1e-4, "warmup_steps": 5, "max_steps": 50},
        scaler=None,
        step=25,
        val_loss=1.23,
        model_config=tiny_model_cfg.to_dict(),
        is_best=True,
    )
    assert p.exists()
    loaded = mgr.load(mgr.find_best(), device="cpu")
    assert loaded["step"] == 25
    assert abs(loaded["val_loss"] - 1.23) < 1e-6

    rebuilt = NeuroMindLM(tiny_model_cfg)
    rebuilt.load_state_dict(loaded["model_state_dict"])
    for k, v in model.state_dict().items():
        assert torch.equal(v, rebuilt.state_dict()[k])
