"""Reproduce the Galway CIRCA-style domain-gap comparisons from cached features."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import io
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SEED = 20261206
NEIGHBOURS = 10
FOLDS = 5
SELECTION_FIELDS = (
    "synthetic_patch_ids",
    "synthetic_family_ids",
    "real_patch_ids",
    "real_capture_ids",
    "synthetic_visible_divot",
)


def _features(values):
    features = np.asarray(values, dtype=np.float64)
    if features.ndim != 2 or min(features.shape) == 0:
        raise ValueError("Expected a non-empty matrix of embeddings")
    if not np.isfinite(features).all() or np.any(np.linalg.norm(features, axis=1) == 0):
        raise ValueError("Embeddings must be finite and have nonzero row norms")
    return features


def _group_ids(values):
    if isinstance(values, str):
        raise ValueError("Group IDs must be a sequence")
    ids = list(values)
    if not ids or any(not isinstance(value, str) or not value for value in ids):
        raise ValueError("Group IDs must be nonempty strings")
    return ids


def _grouped_protocol(synthetic_families, real_captures):
    synthetic_families = _group_ids(synthetic_families)
    real_captures = _group_ids(real_captures)
    if len(synthetic_families) != len(real_captures):
        raise ValueError("CIRCA requires equal source and real sample counts")
    labels = np.repeat((0, 1), len(synthetic_families))
    groups = np.array([f"synthetic/{value}" for value in synthetic_families]
                      + [f"real/{value}" for value in real_captures])
    folds = list(StratifiedGroupKFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
                 .split(np.zeros(len(labels)), labels, groups))
    for train, test in folds:
        if (len(np.unique(labels[train])) != 2 or len(np.unique(labels[test])) != 2
                or set(groups[train]).intersection(groups[test])):
            raise ValueError("Every fold needs both domains and disjoint train and test groups")
    return labels, groups, folds


def _frechet_distance(source, real):
    mean_source = source.mean(axis=0)
    mean_real = real.mean(axis=0)
    factor_source = (source - mean_source) / np.sqrt(len(source) - 1)
    factor_real = (real - mean_real) / np.sqrt(len(real) - 1)
    # Covariance factors avoid forming a singular feature-dimension square matrix.
    cross = np.linalg.svd(factor_source @ factor_real.T, compute_uv=False).sum()
    value = np.square(mean_source - mean_real).sum()
    value += np.square(factor_source).sum() + np.square(factor_real).sum() - 2 * cross
    if not np.isfinite(value) or value < -1e-8:
        raise ValueError(f"Invalid DINOv2 Fréchet distance: {value}")
    return max(0.0, float(value))


def _compare(source, real, protocol):
    labels, groups, folds = protocol
    if source.shape != real.shape or len(source) * 2 != len(labels):
        raise ValueError("Each domain needs one embedding per group ID with a common feature width")
    x = np.concatenate((source, real))
    aucs, proxy = [], []
    for train, test in folds:
        classifier = make_pipeline(
            StandardScaler(),
            LogisticRegression(solver="liblinear", max_iter=500, class_weight="balanced",
                               random_state=SEED),
        )
        classifier.fit(x[train], labels[train])
        aucs.append(roc_auc_score(labels[test], classifier.predict_proba(x[test])[:, 1]))
        accuracy = balanced_accuracy_score(labels[test], classifier.predict(x[test]))
        proxy.append(max(0.0, 4 * accuracy - 2))

    squared_norm = np.square(x).sum(axis=1)
    distances = np.maximum(0.0, squared_norm[:, None] + squared_norm[None, :] - 2 * x @ x.T)
    off_diagonal = distances[np.triu_indices(len(x), k=1)]
    positive_distances = off_diagonal[off_diagonal > 0]
    if not positive_distances.size:
        raise ValueError("Median RBF bandwidth requires at least one positive squared distance")
    bandwidth = np.median(positive_distances)
    kernel = np.exp(-distances / bandwidth)
    n = len(source)
    mmd = kernel[:n, :n].mean() + kernel[n:, n:].mean() - 2 * kernel[:n, n:].mean()

    excluded = groups[:, None] == groups[None, :]
    if np.any(np.count_nonzero(~excluded, axis=1) < NEIGHBOURS):
        raise ValueError("Each query needs at least ten neighbours outside its group")
    euclidean_neighbours = np.argsort(np.where(excluded, np.inf, distances), axis=1)[:, :NEIGHBOURS]
    mixing = (labels[euclidean_neighbours] != labels[:, None]).mean()
    normalised = x / np.sqrt(squared_norm)[:, None]
    cosine_distances = 1 - normalised @ normalised.T
    cosine_neighbours = np.argsort(np.where(excluded, np.inf, cosine_distances), axis=1)[:, :NEIGHBOURS]
    positive = labels[cosine_neighbours].mean(axis=1)
    correct = np.where(positive == 0.5, 0.5, (positive > 0.5) == labels)
    return dict(auc=float(np.mean(aucs)), proxy_a_distance=float(np.mean(proxy)), knn_mix=float(mixing),
                knn_domain_accuracy=float(correct.mean()), dino_frechet=_frechet_distance(source, real),
                circa_mmd_squared=float(mmd))


def compare(source, real, synthetic_families, real_captures):
    """Score one balanced comparison of raw features using the frozen CIRCA settings."""
    protocol = _grouped_protocol(synthetic_families, real_captures)
    return _compare(_features(source), _features(real), protocol)


def _archive(path, expected_sha256):
    # Read once so the verified bytes are the bytes NumPy decodes.
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if not hmac.compare_digest(digest, expected_sha256.lower()):
        raise ValueError(f"Archive SHA-256 mismatch: {path}")
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        evidence = json.loads(str(archive["evidence"]))
        features = {key: _features(archive[key]) for key in archive.files if key != "evidence"}
    return features, evidence, digest


def _selection(evidence, n):
    selection = {key: evidence[key] for key in SELECTION_FIELDS}
    for name in SELECTION_FIELDS[:-1]:
        values = _group_ids(selection[name])
        if len(values) != n:
            raise ValueError(f"Expected {n} entries in {name}")
        if name != "real_capture_ids" and len(set(values)) != n:
            raise ValueError(f"Expected one crop per family and distinct patch IDs in {name}")
    positives = selection["synthetic_visible_divot"]
    if not isinstance(positives, int) or not 0 <= positives <= n:
        raise ValueError("Invalid visible-divot count")
    return selection


def score_archives(features_path, features_sha256, *, turbo_features_path=None,
                   turbo_features_sha256=None):
    """Verify external NPZ hashes and compare their banks against the saved real embeddings.

    The baseline archive has an evidence JSON scalar, real and source banks, and
    optional same-row-order model banks. An optional Turbo archive has model banks
    and evidence binding its exact row order and model protocol to the baseline.
    All return values are JSON serialisable and omit workstation paths.
    """
    banks, evidence, base_digest = _archive(features_path, features_sha256)
    real = banks.pop("real")
    if "source" not in banks or evidence["embedding_dimension"] != real.shape[1]:
        raise ValueError("Baseline is missing its source bank or has a different feature width")
    selection = _selection(evidence, len(real))
    source_hashes = {"baseline": base_digest}
    if (turbo_features_path is None) != (turbo_features_sha256 is None):
        raise ValueError("Supply both the Turbo archive and its expected SHA-256")
    if turbo_features_path is not None:
        turbo, turbo_evidence, turbo_digest = _archive(turbo_features_path, turbo_features_sha256)
        if (not turbo or set(banks).intersection(turbo)
                or any(not key.startswith("turbo_") for key in turbo)
                or turbo_evidence["selection"] != selection
                or turbo_evidence["original_circa"]["features"]["sha256"] != base_digest
                or any(turbo_evidence[field]["sha256"] != evidence[field]["sha256"]
                       for field in ("model_protocol", "validation"))
                or any(turbo_evidence["model_pins"][model]["sha256"] != entry["sha256"]
                       for model, entry in evidence["model_pins"].items())
                or [entry["sha256"] for entry in turbo_evidence["model_loader_pins"]]
                != [entry["sha256"] for entry in evidence["model_loader_pins"]]):
            raise ValueError("Turbo feature rows or embedding provenance differ from the baseline")
        banks.update(turbo)
        source_hashes["turbo"] = turbo_digest
    labels, groups, folds = _grouped_protocol(selection["synthetic_family_ids"], selection["real_capture_ids"])
    scores = {name: _compare(bank, real, (labels, groups, folds)) for name, bank in banks.items()}
    selection_bytes = json.dumps(selection, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return dict(seed=SEED, neighbours=NEIGHBOURS, n_per_domain=len(real), feature_dimension=real.shape[1],
                synthetic_visible_divot=selection["synthetic_visible_divot"], archive_sha256=source_hashes,
                selection_sha256=hashlib.sha256(selection_bytes).hexdigest(),
                classifier_test_folds=[test.tolist() for _, test in folds], scores=scores)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True, help="External baseline feature NPZ")
    parser.add_argument("--features-sha256", required=True, help="Expected SHA-256 of the baseline NPZ")
    parser.add_argument("--turbo-features", type=Path, help="Optional external Turbo feature NPZ")
    parser.add_argument("--turbo-features-sha256", help="Expected SHA-256 of the Turbo NPZ")
    args = parser.parse_args(argv)
    try:
        result = score_archives(args.features, args.features_sha256, turbo_features_path=args.turbo_features,
                                turbo_features_sha256=args.turbo_features_sha256)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
