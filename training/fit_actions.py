"""Reproduce the action classifier from image-conditioned training observations."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from queryground.query_policy import as_arrays, decision_logits

HERE = Path(__file__).resolve().parent


def sample_weights(labels, sources, groups):
    weights = np.zeros(len(labels))
    for domain, mass in (("course", .26), ("sun", .40), ("lvis", .34)):
        source_mask = np.char.startswith(sources, "sun_") if domain == "sun" else sources == domain
        for stage in range(4):
            indices = np.flatnonzero(source_mask & (labels == stage))
            if len(indices):
                _, inverse, counts = np.unique(groups[indices], return_inverse=True, return_counts=True)
                sample = 1 / np.sqrt(counts[inverse])
                weights[indices] = .25 * mass * sample / sample.sum()
    return weights * (len(labels) / weights.sum())


def serialize_trees(model):
    trees = []
    for layer in model._predictors:
        for stage, tree in enumerate(layer):
            nodes = []
            for node in tree.nodes:
                if node["is_leaf"]:
                    nodes.append([-1, round(float(node["value"]), 8), 0, 0])
                else:
                    nodes.append([int(node["feature_idx"]), float(node["num_threshold"]),
                                  int(node["left"]), int(node["right"])])
            trees.append([stage, nodes])
    return trees


def fit(data_path):
    with np.load(data_path, allow_pickle=False) as data:
        x, y = data["features"], data["labels"]
        w = sample_weights(y, data["source"], data["group"])
    mean = np.average(x, axis=0, weights=w)
    scale = np.maximum(np.sqrt(np.average((x - mean) ** 2, axis=0, weights=w)), .09)
    normalized = (x - mean) / scale
    with threadpool_limits(limits=2):
        linear = LogisticRegression(max_iter=350, C=.16).fit(normalized, y, sample_weight=w)
        trees = HistGradientBoostingClassifier(
            max_iter=62, max_leaf_nodes=9, min_samples_leaf=45, learning_rate=.10,
            l2_regularization=5., early_stopping=False, random_state=811,
        ).fit(x, y, sample_weight=w)
        indices = np.random.default_rng(1841).choice(len(x), min(len(x), 100), replace=False)
        expected = .48 * linear.decision_function(normalized[indices]) + .52 * trees.decision_function(x[indices])
    routing = json.loads((HERE / "routing.json").read_text(encoding="utf-8"))
    policy = dict(mean=mean.tolist(), scale=scale.tolist(), coef=linear.coef_.tolist(),
                  bias=linear.intercept_.tolist(), tree_bias=trees._baseline_prediction.ravel().tolist(),
                  trees=serialize_trees(trees), **routing)
    runtime = as_arrays(policy.copy())
    actual = np.stack([decision_logits(row, runtime) for row in x[indices]])
    np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-4)
    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE / "data/action_features.npz")
    parser.add_argument("--output", type=Path, default=Path("outputs/training/actions.json"))
    args = parser.parse_args()
    policy = fit(args.data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(policy, separators=(",", ":")), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
