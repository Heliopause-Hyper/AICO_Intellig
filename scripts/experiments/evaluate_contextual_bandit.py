"""Test offline one-step policy gradients for budgeted algorithm switching."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.paper_experiments.compare_selector_generalization import (
    ALGOS, DEFAULT_ALGO, DEFAULT_DIRS, load_replay, replay_gain,
)
from scripts.paper_experiments.evaluate_budgeted_switching import (
    PROBES, design_keys, features, record_policy, split_designs, summarize,
)
from scripts.paper_experiments.evaluate_problem_curve_selector import load_tasks


def reward_table(tasks, outcomes, probe):
    return np.asarray([
        [replay_gain(task, algo, outcomes, probe) for algo in ALGOS]
        for task in tasks
    ], dtype=np.float32)


def feature_matrix(train, test):
    names = tuple(features(train[0], "normalized"))
    def matrix(tasks):
        return np.asarray([
            [features(task, "normalized")[name] for name in names]
            for task in tasks
        ], dtype=np.float32)

    x_train, x_test = matrix(train), matrix(test)
    center = np.median(x_train, axis=0)
    scale = np.maximum(np.std(x_train, axis=0), 1e-6)
    return (
        np.clip((x_train - center) / scale, -5, 5),
        np.clip((x_test - center) / scale, -5, 5),
    )


def policy_probabilities(train, test, outcomes, probe, objective="reinforce",
                         risk_penalty=0.0, target_ids=frozenset(), seed=42,
                         epochs=180):
    if objective not in ("reinforce", "full_info"):
        raise ValueError(f"Unknown policy objective: {objective}")
    if not train or not test:
        raise ValueError("Policy needs nonempty training and test sets")
    torch.manual_seed(seed)
    x_train, x_test = feature_matrix(train, test)
    x = torch.from_numpy(x_train)
    rewards = torch.from_numpy(np.clip(reward_table(train, outcomes, probe), -1, 1))
    rewards = rewards - risk_penalty * torch.clamp(-rewards, min=0)
    n_target = sum(task["instance_id"] in target_ids for task in train)
    n_source = len(train) - n_target
    weights = torch.tensor([
        n_source / n_target if n_source and n_target and task["instance_id"] in target_ids
        else 1.0 for task in train
    ], dtype=torch.float32)
    weights = weights / weights.sum()
    model = nn.Sequential(
        nn.Linear(x.shape[1], 16), nn.Tanh(), nn.Linear(16, len(ALGOS))
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-3)
    for _ in range(epochs):
        logits = model(x)
        log_probs = torch.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)
        if objective == "reinforce":
            sampled = torch.multinomial(probs.detach(), 1)
            advantage = rewards.gather(1, sampled).squeeze(1) - rewards.mean(dim=1)
            utility = advantage.detach() * log_probs.gather(1, sampled).squeeze(1)
        else:
            utility = (probs * rewards).sum(dim=1)
        entropy = -(probs * log_probs).sum(dim=1)
        loss = -(weights * (utility + 0.005 * entropy)).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        probabilities = torch.softmax(model(torch.from_numpy(x_test)), dim=1).numpy()
    if not np.isfinite(probabilities).all():
        raise ValueError("Policy produced non-finite probabilities")
    return probabilities


def policy_scores(probabilities):
    scores = probabilities - probabilities[:, [ALGOS.index(DEFAULT_ALGO)]]
    scores[:, ALGOS.index(DEFAULT_ALGO)] = 0.0
    return scores


def evaluate(views, outcomes, designs, seed=42, epochs=180):
    records, splits = [], []
    for probe in PROBES:
        tasks = views[probe]
        for family in sorted({task["family"] for task in tasks}):
            source = [task for task in tasks if task["family"] != family]
            target = [task for task in tasks if task["family"] == family]
            split = {
                "protocol": "zero_shot_family", "family": family, "fold": None,
                "probe_evals": probe, "source_n": len(source),
                "adapt_n": 0, "test_n": len(target),
            }
            splits.append(split)
            for objective in ("reinforce", "full_info"):
                probabilities = policy_probabilities(
                    source, target, outcomes, probe, objective=objective,
                    seed=seed, epochs=epochs,
                )
                record_policy(
                    records, target, outcomes, probe, split,
                    f"bandit_{objective}_source", policy_scores(probabilities),
                )
            for fold, adapt, test in split_designs(target, designs):
                split = {
                    "protocol": "held_out_design", "family": family, "fold": fold,
                    "probe_evals": probe, "source_n": len(source),
                    "adapt_n": len(adapt), "test_n": len(test),
                    "adapt_designs": len({designs[t["instance_id"]] for t in adapt}),
                    "test_designs": len({designs[t["instance_id"]] for t in test}),
                }
                splits.append(split)
                methods = (
                    ("bandit_reinforce_target", adapt, "reinforce", 0.0, frozenset()),
                    ("bandit_full_info_target", adapt, "full_info", 0.0, frozenset()),
                    ("bandit_full_info_target_risk2", adapt, "full_info", 2.0, frozenset()),
                    ("bandit_full_info_pooled", source + adapt, "full_info", 0.0,
                     {task["instance_id"] for task in adapt}),
                )
                for method, train, objective, penalty, target_ids in methods:
                    probabilities = policy_probabilities(
                        train, test, outcomes, probe, objective=objective,
                        risk_penalty=penalty, target_ids=target_ids,
                        seed=seed + fold, epochs=epochs,
                    )
                    record_policy(
                        records, test, outcomes, probe, split, method,
                        policy_scores(probabilities), adapt_n=len(adapt),
                    )
    return records, splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=180)
    parser.add_argument(
        "--baseline_metrics", type=Path,
        default=Path(__file__).resolve().parents[2]
        / "results/budgeted_switching_risk_20261111/metrics.json",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    views = {
        probe: load_tasks(DEFAULT_DIRS, probe_evals=probe, skip_short=True)
        for probe in PROBES
    }
    available = {
        probe: {task["instance_id"] for task in tasks}
        for probe, tasks in views.items()
    }
    shared = set.intersection(*available.values())
    views = {
        probe: [task for task in tasks if task["instance_id"] in shared]
        for probe, tasks in views.items()
    }
    designs, outcomes = design_keys(DEFAULT_DIRS), load_replay(DEFAULT_DIRS)
    if not shared or not {(iid, algo) for iid in shared for algo in ALGOS} <= set(outcomes):
        raise ValueError("Incomplete shared tasks or action rewards")
    baseline = json.loads(args.baseline_metrics.read_text(encoding="utf-8"))
    if baseline["common_task_count"] != len(shared):
        raise ValueError("Reference baseline uses a different task set")
    records, splits = evaluate(views, outcomes, designs, seed=args.seed, epochs=args.epochs)
    report = {
        "protocol": "Offline full-information one-step contextual bandit; 30-call independent-restart replay, shared 530-task cohort.",
        "seed": args.seed, "epochs": args.epochs, "n_tasks": len(shared),
        "source_directories": [str(path) for path in DEFAULT_DIRS],
        "reference_baseline": str(args.baseline_metrics),
        "baseline_results": [
            row for row in baseline["results"]
            if row["method"] in (
                "default", "fixed_source_schedule", "fixed_target_schedule",
                "target_replay_model", "pooled_replay_model",
                "pooled_replay_model_threshold_005",
            )
        ],
        "limitations": [
            "One decision only; no observed state transition after actual optimizer switch",
            "Training uses all nine candidate seed-0 replay rewards; labels are not free",
            "Candidate optimizer restarts independently; no warm start or deployed online RL",
            "Action rewards clipped to [-1, 1] for training, raw log gains used for evaluation",
            "Only two families and 15 designs per family; target adaptation uses two labeled designs",
            "One fixed network and training schedule; no held-out family for hyperparameter tuning",
        ],
        "splits": splits, "results": summarize(records),
    }
    args.out_dir.mkdir(parents=True, exist_ok=False)
    (args.out_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.out_dir / "predictions.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
        encoding="utf-8",
    )
    print(f"Saved {len(records)} predictions and {len(report['results'])} summaries to {args.out_dir}")


if __name__ == "__main__":
    main()
