"""Reproduce Radford et al. (2018) Table 5 ablations, Fig. 2(left) layer transfer, and zero-shot probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neuromind.config import load_yaml
from neuromind.evaluation.zero_shot_gpt1 import zero_shot_acceptability, zero_shot_multiple_choice
from neuromind.model.config import NeuroMindConfig
from neuromind.model.transformer import NeuroMindLM
from neuromind.tokenizer.wrapper import NeuroTokenizer
from neuromind.training.gpt1_finetuner import GPT1FineTuner
from neuromind.utils.checkpoints import CheckpointManager
from neuromind.utils.io_utils import write_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GPT-1 neurological ablations and zero-shot probes.")
    parser.add_argument("--config", default="configs/training/gpt1_finetune.yaml")
    parser.add_argument("--task", default="entailment", choices=["classification", "evidence", "entailment", "similarity", "multiple_choice"])
    parser.add_argument("--output", default="artifacts/reports/gpt1_ablations.json")
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    cfg["task"] = args.task
    ckpt_path = cfg.get("pretrained_checkpoint", "")
    if not Path(ckpt_path).exists():
        raise FileNotFoundError(f"Pretrained checkpoint not found: {ckpt_path}")

    payload = CheckpointManager.load(ckpt_path, device="cpu")
    model_cfg = NeuroMindConfig.from_dict(payload["model_config"])
    n_layers = model_cfg.n_layers

    # 1. Table 5 Ablations: full (pretrained + aux LM), no aux LM (lambda=0), no pretraining
    ablation_results = []
    for label, use_pt, lam in (
        ("transformer_full_aux_lm", True, 0.5),
        ("transformer_no_aux_lm", True, 0.0),
        ("transformer_no_pretraining", False, 0.5),
    ):
        tuner = GPT1FineTuner(cfg, model_cfg=NeuroMindConfig.from_dict(model_cfg.to_dict()))
        res = tuner.train(
            use_pretrained=use_pt,
            aux_lm_lambda=lam,
            save_checkpoint=False,
        )
        res["experiment"] = label
        ablation_results.append(res)

    # 2. Figure 2(left): Impact of number of pre-trained layers transferred
    layer_curve = []
    step_sz = max(1, n_layers // 4)
    ks = sorted({0, *range(step_sz, n_layers, step_sz), n_layers})
    for k in ks:
        tuner = GPT1FineTuner(cfg, model_cfg=NeuroMindConfig.from_dict(model_cfg.to_dict()))
        res = tuner.train(
            use_pretrained=True,
            layers_to_transfer=k,
            aux_lm_lambda=0.5,
            save_checkpoint=False,
        )
        layer_curve.append({"layers_transferred": k, "train_acc": res["train_acc"], "val_acc": res["val_acc"]})

    # 3. Section 5 Zero-Shot Behaviors (no fine-tuning)
    tok = NeuroTokenizer.load(cfg["tokenizer_dir"])
    pt_model = NeuroMindLM(model_cfg)
    pt_model.load_state_dict(payload["model_state_dict"])
    pt_model.eval()

    zs_mcqa = zero_shot_multiple_choice(
        pt_model,
        tok,
        items=[
            {
                "context": "Degeneration of dopaminergic neurons in the substantia nigra with Lewy bodies.",
                "question": "Which disorder is this?",
                "choices": ["Parkinson's disease", "Ischemic stroke", "Epilepsy"],
                "answer_index": 0,
            },
            {
                "context": "Expanded CAG trinucleotide repeat in the HTT gene causing chorea and striatal atrophy.",
                "question": "Which disorder is this?",
                "choices": ["Multiple sclerosis", "Huntington's disease", "Alzheimer's disease"],
                "answer_index": 1,
            },
        ],
    )
    zs_acc = zero_shot_acceptability(
        pt_model,
        tok,
        pairs=[
            (
                "Alzheimer's disease is characterized by amyloid-beta plaques and tau tangles.",
                "Alzheimer's disease is caused by fractures in the femoral bone shaft.",
            ),
            (
                "Acute ischemic stroke requires immediate non-contrast head CT before thrombolysis.",
                "Acute ischemic stroke requires immediate levodopa injections for chorea.",
            ),
        ],
    )

    report = {
        "paper": "Radford et al. (2018) - Improving Language Understanding by Generative Pre-Training",
        "task": args.task,
        "pretrained_checkpoint": ckpt_path,
        "table5_ablations": ablation_results,
        "figure2_layer_transfer": layer_curve,
        "zero_shot_probes": {"mcqa": zs_mcqa, "acceptability": zs_acc},
    }
    write_json(report, args.output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
