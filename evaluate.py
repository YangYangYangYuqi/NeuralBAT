"""Evaluate a released Neural BAT profile on its archived trial split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from neural_bat.release import (
    PROFILES, ROOT, data_loader, load_config, load_decoder, load_profile, seed_all, session_split,
)
from neural_bat.reference import compare_scores, load_reference, verify_inputs, verify_trials


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Data layout under --data-root: Dryad/Chewie_CO_2016, Dryad/Mihili_CO_2014, "
               "and MAZE/000128/sub-Jenkins. The scored sessions are listed in configs/.",
    )
    parser.add_argument("--profile", choices=PROFILES)
    parser.add_argument("--data-root", type=Path, help="Parent of Dryad/ and MAZE/")
    parser.add_argument("--session", action="append", help="Optional session ID. Repeat for multiple sessions.")
    parser.add_argument("--encoder", type=Path, help="Override the bundled BAT encoder")
    parser.add_argument("--decoder", type=Path, help="Override the bundled Neural BAT decoder")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--check-weights", action="store_true", help="Strictly load both weight files without data")
    parser.add_argument(
        "--verify-reference", action="store_true",
        help="Verify full-session release scores on CPU. Omit --profile to run all three reference sessions.",
    )
    parser.add_argument("--max-bins", type=int, help="Limit evaluation to a prefix for a smoke check")
    args = parser.parse_args()
    if args.profile is None and not args.verify_reference:
        parser.error("--profile is required outside reference mode")
    if args.verify_reference and (
        args.check_weights or args.encoder or args.decoder or args.session or args.max_bins is not None
        or args.device != "cpu"
    ):
        parser.error("--verify-reference uses the manifest sessions, bundled weights, and CPU")
    if not args.check_weights and args.data_root is None:
        parser.error("--data-root is required for evaluation")
    if args.max_bins is not None and args.max_bins < 2:
        parser.error("--max-bins must be at least 2")
    return args


def r2_axes(target, prediction):
    usable = np.isfinite(target) & np.isfinite(prediction)
    target = np.where(usable, target, np.nan).astype(np.float64)
    residual = np.where(usable, target - prediction, np.nan)
    centered = target - np.nanmean(target, axis=0)
    ss_total = np.nansum(centered ** 2, axis=0)
    ss_residual = np.nansum(residual ** 2, axis=0)
    return 1 - np.divide(
        ss_residual, ss_total, out=np.full_like(ss_total, np.nan), where=ss_total > 0,
    )


def forward_features(features, device):
    # 测试目标由加载器单独返回，用于评分。
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in features.items()
        if key not in {"ground_truth", "ground_truth_velocity", "ground_keyFrame"}
    }


def evaluation_chunks(test_data):
    chunks = test_data if isinstance(test_data, list) else [test_data]
    for chunk in chunks:
        mask = getattr(chunk, "eval_mask", None)
        if mask is not None:
            mask = np.asarray(mask, dtype=bool).reshape(-1)
        for features, targets in DataLoader(chunk, batch_size=1, shuffle=False):
            yield features, targets, mask


@torch.inference_mode()
def evaluate_session(model, cfg, test_data, max_bins=None):
    model.eval()
    remaining = max_bins
    targets_by_key = {key: [] for key in cfg.predict_value}
    predictions_by_key = {key: [] for key in cfg.predict_value}
    for features, targets, mask in evaluation_chunks(test_data):
        length = int(features["spikes"].shape[1])
        if cfg.data.eval_interval_mode == "poyo_nlb" and mask is None:
            raise ValueError("The MAZE scoring window requires an evaluation mask")
        if mask is not None and len(mask) != length:
            raise ValueError("The evaluation mask does not match the decoded sequence length")
        stop = length if remaining is None else min(length, remaining)
        if stop < length:
            features = {
                key: value[:, :stop] if torch.is_tensor(value) and value.ndim > 1
                and value.shape[1] == length else value
                for key, value in features.items()
            }
        model.reset()
        outputs = model(forward_features(features, cfg.device))
        selection = slice(None) if mask is None else mask[:stop]
        for key in cfg.predict_value:
            targets_by_key[key].append(targets[key][0, :stop].cpu().numpy()[selection])
            predictions_by_key[key].append(outputs[key][0, :stop].cpu().numpy()[selection])
        if remaining is not None:
            remaining -= stop
            if remaining == 0:
                break
    result = {}
    for key in cfg.predict_value:
        target = np.concatenate(targets_by_key[key])
        prediction = np.concatenate(predictions_by_key[key])
        if len(target) < 2:
            raise ValueError("Fewer than two scored time bins")
        axes = r2_axes(target, prediction)
        result[key] = {
            "r2_mean": float(np.nanmean(axes)) if np.isfinite(axes).any() else None,
            "r2_by_axis": [float(value) if np.isfinite(value) else None for value in axes],
            "scored_bins": len(target),
        }
    return result


def run_profile(profile_id, args, case=None, tolerance=None):
    profile = load_profile(profile_id)
    stage = "continuation" if "continuation" in profile else "decoder"
    cfg = load_config(profile, stage, args.device, args.data_root)
    encoder = args.encoder or ROOT / profile.weights.encoder
    decoder = args.decoder or ROOT / profile.weights.decoder
    if args.check_weights:
        model = load_decoder(profile, cfg, encoder, decoder_path=decoder)
        print(f"{profile_id}: both checkpoints loaded strictly ({len(model.state_dict())} decoder tensors)")
        return True

    cfg.data.update(profile.get("evaluation", {}))
    data_file = None if case is None else verify_inputs(profile, cfg, case, args.data_root)
    loader = data_loader(profile, cfg)
    sessions = [case["session"]] if case is not None else args.session or list(profile.sessions)
    passed = True
    for name in sessions:
        if name not in profile.sessions:
            raise SystemExit(f"Unknown session {name}. Choose from {', '.join(profile.sessions)}")
        seed_all(cfg.seed)
        train, _, test = session_split(profile, cfg, loader, name)
        if case is not None:
            verify_trials(loader.dataloader[profile.dataset], case, data_file)
        model = load_decoder(profile, cfg, encoder, decoder_path=decoder, task_data=train)
        metrics = evaluate_session(model, cfg, test, max_bins=args.max_bins)
        result = {"profile": profile_id, "session": name, "prefix_only": args.max_bins is not None, **metrics}
        if case is not None:
            result["reference"] = compare_scores(metrics, case, tolerance)
            passed = passed and result["reference"]["status"] == "pass"
        print(json.dumps(result), flush=True)
    return passed


def main():
    args = parse_args()
    if not args.verify_reference:
        run_profile(args.profile, args)
        return

    torch.set_num_threads(1)
    reference = load_reference()
    failed = False
    for profile_id in (args.profile,) if args.profile else PROFILES:
        case = reference["cases"][profile_id]
        try:
            passed = run_profile(profile_id, args, case, reference["absolute_r2_tolerance"])
        except (OSError, ValueError) as error:
            print(json.dumps({
                "profile": profile_id, "session": case["session"],
                "reference": {"status": "fail", "error": str(error)},
            }), flush=True)
            passed = False
        failed = failed or not passed
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
