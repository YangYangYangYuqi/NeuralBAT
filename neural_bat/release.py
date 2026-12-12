"""Dataset profiles and checkpoint loading shared by training and evaluation."""

from pathlib import Path
import random

import numpy as np
from omegaconf import OmegaConf
import torch

from .model import get_RAT_SNN_feedback


ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("monkey_c", "monkey_m", "maze")


def load_profile(name):
    return OmegaConf.load(ROOT / "configs" / f"{name}.yaml")


def load_config(profile, stage, device, data_root=None, workers=None):
    cfg = OmegaConf.merge(OmegaConf.load(ROOT / "configs" / "common.yaml"), profile[stage])
    cfg.device = device
    if data_root is not None:
        cfg.data.home_dir = str(Path(data_root).resolve(strict=True))
    if workers is not None:
        cfg.nb_workers = workers
    return cfg


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def data_loader(profile, cfg):
    from .getData.get_crossSet_data import get_dataloader_foundation_crossSet

    return get_dataloader_foundation_crossSet(
        cfg, Dataset=profile.dataset, dtype=getattr(torch, cfg.dtype), ras_data=False,
    )


def session_split(profile, cfg, loader, session):
    return loader.get_single_session_data(
        profile.sessions[session], profile.dataset, cfg.data.nb_inputs[profile.dataset],
    )


def load_decoder(profile, cfg, encoder_path, decoder_path=None, train_data=None, task_data=None):
    grouped = profile.dataset != "MAZE"
    model = get_RAT_SNN_feedback(
        cfg, cfg.data.nb_inputs[profile.dataset], train_data,
        stateFlag="pretrain" if grouped else "fine-tune",
        encoder_checkpoint=encoder_path, task_data=task_data,
    )
    if decoder_path is not None:
        state = torch.load(decoder_path, weights_only=True, map_location="cpu")
        model.load_state_dict(state, strict=True)
    return model.to(cfg.device)
