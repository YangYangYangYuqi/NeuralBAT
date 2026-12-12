"""Train the BAT trial-map encoder or Neural BAT decoder on released profiles."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset

from neural_bat.custom.loss import CurriculumGaussianTarget_weighted_MSELoss
from neural_bat.model import get_Trial_map_AE_V5
from neural_bat.release import (
    PROFILES, data_loader, load_config, load_decoder, load_profile, seed_all, session_split,
)
from neural_bat.training import (
    fit_validate, get_data_loader, get_lr_scheduler, get_optimizer, get_train_loss, save_model_state,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=PROFILES, required=True)
    parser.add_argument("--stage", choices=("encoder", "decoder", "continuation"), required=True)
    parser.add_argument("--data-root", type=Path, required=True, help="Parent of Dryad/ and MAZE/")
    parser.add_argument("--output", type=Path, required=True, help="Destination of the trained state dict")
    parser.add_argument("--encoder", type=Path, help="Frozen BAT encoder checkpoint for decoder training")
    parser.add_argument("--resume-decoder", type=Path, help="Initial decoder checkpoint for the CO continuation")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--seed", type=int, help="Override the seed in the saved run configuration")
    parser.add_argument("--epochs", type=int, help="Override the configured epoch limit")
    args = parser.parse_args()
    if args.stage != "encoder" and not args.encoder:
        parser.error("--encoder is required for decoder training")
    if (args.stage == "continuation") != bool(args.resume_decoder):
        parser.error("--resume-decoder is required only for continuation")
    if args.epochs is not None and args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.workers is not None and args.workers < 0:
        parser.error("--workers must be nonnegative")
    if args.output.exists():
        parser.error("--output already exists")
    if args.stage not in load_profile(args.profile):
        parser.error(f"{args.profile} does not define stage {args.stage}")
    return args


def train_validation(profile, cfg, stage):
    loader = data_loader(profile, cfg)
    sessions = list(profile.training_sessions)
    if profile.dataset == "MAZE":
        train, validation, _ = session_split(profile, cfg, loader, sessions[0])
        return train, validation
    if stage == "encoder":
        parts = [session_split(profile, cfg, loader, session) for session in sessions]
        return ConcatDataset([part[0] for part in parts]), ConcatDataset([part[1] for part in parts])
    files = {profile.dataset: {name: profile.sessions[name] for name in sessions}}
    train, validation, _ = loader.get_multiple_set_data(
        files, nb_inputs=cfg.data.nb_inputs[profile.dataset], with_S1=False,
    )
    return train, validation


def encoder_loss(cfg):
    settings = cfg.model
    return CurriculumGaussianTarget_weighted_MSELoss(
        channels_to_blur=[1, 2],
        kernel_size=settings.feedback_AE_Renderer_Loss_kernel_size,
        sigma=settings.feedback_AE_Renderer_Loss_sigma,
        end_kernel_size=settings.feedback_AE_Renderer_Loss_Curriculum_kernel_end,
        end_sigma=settings.feedback_AE_Renderer_Loss_Curriculum_sigma_end,
        total_epochs=cfg.training.nb_epochs_train * 0.75,
        weights=settings.feedback_AE_Renderer_WeightedChannelMSELoss,
    )


def main():
    args = parse_args()
    profile = load_profile(args.profile)
    cfg = load_config(profile, args.stage, args.device, args.data_root, args.workers)
    if args.seed is not None:
        cfg.seed = args.seed
    seed_all(cfg.seed)

    grouped_decoder = args.stage != "encoder" and profile.dataset != "MAZE"
    epoch_key = "nb_epochs_pretrain" if grouped_decoder else "nb_epochs_train"
    train_flag = "pretrain" if grouped_decoder else "train"
    if args.epochs is not None:
        cfg.training[epoch_key] = args.epochs
    train, validation = train_validation(profile, cfg, args.stage)
    if args.stage == "encoder":
        channels = cfg.data.nb_inputs[profile.dataset]
        model = get_Trial_map_AE_V5(cfg, channels, train).to(cfg.device)
        loss = encoder_loss(cfg)
    else:
        model = load_decoder(
            profile, cfg, args.encoder, decoder_path=args.resume_decoder, train_data=train,
        )
        loss = get_train_loss(cfg)

    model.reset()
    optimizer = get_optimizer(model.parameters(), cfg, getattr(torch, cfg.dtype))
    scheduler = None
    if cfg.training.lr_scheduler is not None:
        scheduler = get_lr_scheduler(cfg, optimizer, train_flag)
    train_loader = get_data_loader(train, cfg, trainFlag=train_flag, shuffle=True)
    validation_loader = get_data_loader(validation, cfg, trainFlag=train_flag, shuffle=True)
    model, _ = fit_validate(
        model, train_loader, validation_loader, cfg, optimizer, scheduler, loss,
        nb_epochs=cfg.training[epoch_key], trainFlag=train_flag, verbose=cfg.training.verbose,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_model_state(model, args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
