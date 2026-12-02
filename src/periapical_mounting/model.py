"""Backbone construction and checkpoint loading."""
import timm
import torch

from periapical_mounting.config import Config


def build_model(cfg: Config, arch: str, pretrained: bool = True):
    spec = cfg.models[arch]
    model = timm.create_model(spec.timm_id, pretrained=pretrained, num_classes=len(cfg.classes),
                              drop_path_rate=cfg.drop_path)
    if cfg.channels_last:
        model = model.to(memory_format=torch.channels_last)
    return model


def load_checkpoint(cfg: Config, arch: str, path) -> torch.nn.Module:
    """Model in eval mode with the weights of a finished held-out run."""
    model = build_model(cfg, arch, pretrained=False)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()
