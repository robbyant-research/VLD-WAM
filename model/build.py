"""Lazy factories for policies and frozen visual teachers."""

import logging
from importlib import import_module

from model.config import resolve_gr1_dimensions

logger = logging.getLogger(__name__)


def load_pretrained_model(model_class, checkpoint, **kwargs):
    """Reject incomplete Hugging Face weights before using pretrained features."""
    model, info = model_class.from_pretrained(
        checkpoint, output_loading_info=True, **kwargs
    )
    report = {
        key: info.get(key, [])
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    }
    logger.info("%s checkpoint %s: %s", model_class.__name__, checkpoint, report)
    if any(report.values()):
        raise RuntimeError(
            f"Incomplete pretrained {model_class.__name__} checkpoint {checkpoint}: {report}"
        )
    return model


def validate_checkpoint_keys(model, incompatible_keys, *, allow_unexpected=False):
    """Training snapshots omit frozen parameters, but retain trainable keys/buffers."""
    required = {
        name
        for name, parameter in model.named_parameters(remove_duplicate=False)
        if parameter.requires_grad
    } | {name for name, _ in model.named_buffers(remove_duplicate=False)}
    missing = sorted(required.intersection(incompatible_keys.missing_keys))
    unexpected = [] if allow_unexpected else sorted(incompatible_keys.unexpected_keys)
    if missing or unexpected:
        raise RuntimeError(
            f"Checkpoint schema mismatch: missing required keys={missing}; "
            f"unexpected keys={unexpected}"
        )


def build_vision_teacher(config):
    """Every teacher exposes feature_width, current images, and video targets."""
    builders = {
        "qwen": ("qwen3_vl.model", "QwenVisionTeacher"),
        "dino": ("dinov3", "Dinov3VisionTeacher"),
        "dinov3": ("dinov3", "Dinov3VisionTeacher"),
        "lingbot": ("lingbot_vision", "LingbotVisionTeacher"),
        "wan": ("wan", "WanVisionTeacher"),
        "flux": ("flux", "FluxVisionTeacher"),
        "vggt": ("vggt", "VGGTVisionTeacher"),
        "vjepa2": ("vjepa", "build_vjepa"),
        "vjepa2_1": ("vjepa", "build_vjepa"),
        "vjepa": ("vjepa", "build_vjepa"),  # Legacy V-JEPA 2 checkpoint metadata.
    }
    family = str(config.get("family", "")).lower()
    if family not in builders:
        raise ValueError(f"Unsupported vision teacher family: {family!r}")
    module, name = builders[family]
    return getattr(import_module(f"model.{module}"), name)(config)


def build_framework(cfg):
    """Build the paper's feedforward policy or a supported ablation."""
    resolve_gr1_dimensions(cfg)
    name = cfg.framework.name
    if name == "VLD_WAM_FF":
        from model.vld_wam_ff import VLD_WAM_FF

        return VLD_WAM_FF(cfg)
    if name == "VLD_WAM_DENOISE":
        from model.vld_wam_denoise import VLD_WAM_DENOISE

        return VLD_WAM_DENOISE(cfg)
    if name == "VLD_WAM_FLUX":
        from model.vld_wam_flux import VLD_WAM_FLUX

        return VLD_WAM_FLUX(cfg)
    raise ValueError(f"Unsupported framework {name!r}; choose VLD_WAM_FF, VLD_WAM_DENOISE or VLD_WAM_FLUX")
