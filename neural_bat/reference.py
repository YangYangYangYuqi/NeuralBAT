"""Verify the data, trials, checkpoints, and scores for a release replay."""

import hashlib
import math
from pathlib import Path

from omegaconf import OmegaConf

from .release import ROOT


def load_reference():
    return OmegaConf.to_container(
        OmegaConf.load(ROOT / "configs" / "reference.yaml"), resolve=True,
    )


def verify_sha256(path, expected):
    with path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path.name}: expected {expected}, got {actual}")


def verify_inputs(profile, cfg, case, data_root):
    if profile.checkpoint_seed != case["seed"] or cfg.seed != case["seed"]:
        raise ValueError(f"Expected seed {case['seed']} for {case['session']}")
    if case["session"] not in profile.sessions:
        raise ValueError(f"Missing reference session {case['session']} in the model profile")
    for name, expected in case["scoring_config"].items():
        if cfg.data.get(name) != expected:
            raise ValueError(f"Expected data.{name}={expected!r}, got {cfg.data.get(name)!r}")

    data_file = data_root / case["data_asset"]["path"]
    if data_file.stat().st_size != case["data_asset"]["bytes"]:
        raise ValueError(f"File size differs for {case['data_asset']['path']}")
    verify_sha256(data_file, case["data_asset"]["sha256"])
    for component in ("encoder", "decoder"):
        verify_sha256(ROOT / profile.weights[component], case["weights_sha256"][component])
    return data_file.resolve()


def verify_trials(source, case, expected_source):
    if case["trial_id_space"] == "nwb_trial_id":
        observed_sources = [path.resolve() for path in source.test_source_files]
    else:
        observed_sources = [Path(source.test_source_file).resolve()]
    if observed_sources != [expected_source]:
        raise ValueError("The data loader selected input files other than the reference asset")
    observed = source.test_source_trial_ids
    expected = case["test_trial_ids"]
    if observed != expected:
        raise ValueError(
            f"Trial IDs or their order differ for {case['session']}. "
            f"Expected {len(expected)} IDs, got {len(observed)}. See configs/reference.yaml."
        )


def compare_scores(metrics, case, tolerance):
    comparison = {}
    passed = True
    for key, expected in case["expected"].items():
        actual = metrics[key]
        measured_r2 = actual["r2_mean"]
        matches = measured_r2 is not None and math.isclose(
            measured_r2, expected["r2_mean"], rel_tol=0.0, abs_tol=tolerance,
        )
        bins_match = actual["scored_bins"] == expected["scored_bins"]
        comparison[key] = {
            "expected_r2_mean": expected["r2_mean"],
            "absolute_error": None if measured_r2 is None else abs(measured_r2 - expected["r2_mean"]),
            "expected_scored_bins": expected["scored_bins"],
            "match": matches and bins_match,
        }
        passed = passed and comparison[key]["match"]
    return {
        "status": "pass" if passed else "fail",
        "data_release": case["data_release"],
        "checkpoint_seed": case["seed"],
        "scoring_window": case["scoring_window"],
        "verified_test_trial_count": len(case["test_trial_ids"]),
        "absolute_r2_tolerance": tolerance,
        "comparison": comparison,
    }
