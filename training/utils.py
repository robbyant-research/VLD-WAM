"""Optimization, checkpoint, and logging helpers."""

import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path

import torch
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import DistributedType
from omegaconf import OmegaConf
from transformers import get_scheduler

logger = get_logger(__name__)


def save_run_metadata(cfg, dataset):
    """Stage both sidecars before publishing them after successful startup.

    Model/data construction, distributed preparation, checkpoint restoration and
    logger initialization must finish before this primary-rank-only call.
    """
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".metadata-", dir=output_dir) as temporary:
        staging_dir = Path(temporary)
        OmegaConf.save(cfg, staging_dir / "config.yaml")
        dataset.save_dataset_statistics(staging_dir / "dataset_statistics.json")
        for name in ("dataset_statistics.json", "config.yaml"):
            os.replace(staging_dir / name, output_dir / name)


class WandbLogger:
    """W&B logger with a replayable, checkpoint-aligned local history."""

    HISTORY_FILENAME = "wandb_history.jsonl"
    LATEST_RUN_FILENAME = "wandb_latest_run.json"

    def __init__(self, cfg, resume_step):
        wandb_cfg = cfg.get("wandb", {})

        # Replay checkpoint-valid history into each new run in either mode.
        # The local journal also lets resume discard metrics beyond the checkpoint.
        import wandb

        self.output_dir = Path(str(cfg.output_dir))
        self.history_path = self.output_dir / self.HISTORY_FILENAME
        history = self._read_history()
        retained_history = [
            record for record in history if record["step"] <= int(resume_step)
        ]
        self._rewrite_history(retained_history)

        framework_name = str(cfg.framework.name).lower().replace("_", "-")
        init_kwargs = {
            "project": str(wandb_cfg.get("project", framework_name)),
            "name": str(cfg.run_id),
            "dir": str(self.output_dir),
            "mode": os.environ.get("WANDB_MODE") or "online",
            "config": OmegaConf.to_container(cfg, resolve=True),
        }
        entity = wandb_cfg.get("entity") or os.environ.get("WANDB_ENTITY")
        if entity:
            init_kwargs["entity"] = str(entity)
        self.run = wandb.init(**init_kwargs)

        for record in retained_history:
            self.run.log(record["metrics"], step=record["step"])
        if retained_history:
            logger.info(
                "Replayed %d W&B metric records through checkpoint step %d",
                len(retained_history),
                resume_step,
                main_process_only=True,
            )
        self.last_step = retained_history[-1]["step"] if retained_history else -1
        self._write_latest_run_metadata()

    def _read_history(self):
        if not self.history_path.is_file():
            return []
        records = []
        with self.history_path.open() as history_file:
            for line_number, line in enumerate(history_file, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    step = int(record["step"])
                    metrics = record["metrics"]
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid W&B history record at "
                        f"{self.history_path}:{line_number}"
                    ) from exc
                if not isinstance(metrics, dict):
                    raise ValueError(
                        f"W&B history metrics must be a mapping at "
                        f"{self.history_path}:{line_number}"
                    )
                if records and step <= records[-1]["step"]:
                    raise ValueError(
                        f"W&B history steps must be strictly increasing at "
                        f"{self.history_path}:{line_number}"
                    )
                records.append({"step": step, "metrics": metrics})
        return records

    def _rewrite_history(self, records):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        temporary_path = self.history_path.with_suffix(".jsonl.tmp")
        with temporary_path.open("w") as history_file:
            for record in records:
                history_file.write(json.dumps(record, sort_keys=True) + "\n")
            history_file.flush()
            os.fsync(history_file.fileno())
        os.replace(temporary_path, self.history_path)

    def _write_latest_run_metadata(self):
        metadata_path = self.output_dir / self.LATEST_RUN_FILENAME
        temporary_path = metadata_path.with_suffix(".json.tmp")
        metadata = {
            "run_id": self.run.id,
            "run_dir": str(Path(self.run.dir).parent),
            "history_path": str(self.history_path),
        }
        with temporary_path.open("w") as metadata_file:
            json.dump(metadata, metadata_file, indent=2, sort_keys=True)
            metadata_file.flush()
            os.fsync(metadata_file.fileno())
        os.replace(temporary_path, metadata_path)

    def log(self, metrics, step):
        step = int(step)
        if step <= self.last_step:
            raise ValueError(f"W&B metric steps must increase: last={self.last_step}, new={step}")
        record = {"step": step, "metrics": dict(metrics)}
        with self.history_path.open("a") as history_file:
            history_file.write(json.dumps(record, sort_keys=True) + "\n")
            history_file.flush()
            os.fsync(history_file.fileno())
        self.run.log(record["metrics"], step=step)
        self.last_step = step

    def finish(self):
        self.run.finish()


class TrainableParamsAccelerator(Accelerator):
    """Accelerator that excludes frozen parameters while retaining buffers."""

    def get_state_dict(self, model, unwrap=True):
        state_dict = super().get_state_dict(model, unwrap=unwrap)
        # Ordinary wrapped state dicts retain prefixes such as DDP's module.;
        # Accelerate's DeepSpeed/FSDP get_state_dict paths ignore unwrap and
        # return model keys without the backend's wrapper prefix.
        if unwrap or self.distributed_type in (DistributedType.DEEPSPEED, DistributedType.FSDP):
            parameter_model = self.unwrap_model(model)
        else:
            parameter_model = model
        for name, param in parameter_model.named_parameters(remove_duplicate=False):
            if not param.requires_grad:
                state_dict.pop(name, None)
        return state_dict


def build_param_lr_groups(model, cfg):
    """Assign each trainable parameter once; deeper module paths take precedence."""
    rates = cfg.trainer.learning_rate
    module_names = sorted(
        (name for name in rates if name != "base"),
        key=lambda name: name.count("."),
        reverse=True,
    )
    groups, assigned = [], set()
    for name in module_names:
        module = model
        try:
            for part in name.split("."):
                module = getattr(module, part)
        except AttributeError as exc:
            raise ReferenceError(f"module path `{name}` not found in model") from exc
        if module is None:
            continue
        params = [
            param
            for param in module.parameters()
            if param.requires_grad and id(param) not in assigned
        ]
        if params:
            groups.append({"params": params, "lr": float(rates[name]), "name": name})
            assigned.update(id(param) for param in params)
    remaining = [
        param
        for param in model.parameters()
        if param.requires_grad and id(param) not in assigned
    ]
    if remaining:
        groups.append({"params": remaining, "lr": float(rates.base), "name": "base"})
    return groups


def get_param_group_module_names(model, param_group):
    """List top-level modules whose trainable parameters belong to a group."""
    parameter_ids = {id(parameter) for parameter in param_group["params"]}
    return sorted(
        {
            name.split(".", 1)[0]
            for name, parameter in model.named_parameters()
            if id(parameter) in parameter_ids
        }
    )


def get_named_learning_rates(optimizer, lr_scheduler):
    """Return one logged LR per optimizer parameter group."""
    learning_rates = lr_scheduler.get_last_lr()
    if len(learning_rates) != len(optimizer.param_groups):
        raise RuntimeError(
            "Scheduler/optimizer parameter-group mismatch: "
            f"{len(learning_rates)} learning rates for "
            f"{len(optimizer.param_groups)} groups"
        )
    return {
        f"learning_rate/{group.get('name', f'group_{index}')}": float(lr)
        for index, (group, lr) in enumerate(zip(optimizer.param_groups, learning_rates))
    }


def setup_optimizer_and_scheduler(model, cfg, accelerator):
    """Optimize trainable policy parameters with separate base and VLM rates."""
    param_groups = build_param_lr_groups(model=model, cfg=cfg)
    if not param_groups:
        raise ValueError("The policy has no trainable parameters")

    optimizer = torch.optim.AdamW(
        param_groups,
        lr=float(cfg.trainer.learning_rate.base),
        betas=tuple(cfg.trainer.optimizer.betas),
        weight_decay=cfg.trainer.optimizer.weight_decay,
        eps=cfg.trainer.optimizer.eps,
    )

    if not dist.is_initialized() or dist.get_rank() == 0:
        for group in optimizer.param_groups:
            num_params = sum(param.numel() for param in group["params"])
            module_names = get_param_group_module_names(model, group)
            logger.info(
                f"LR Group {group['name']}: lr={group['lr']}, "
                f"num_params={num_params:,}, modules={module_names}"
            )

    scheduler_process_multiplier = (
        1 if accelerator.dataloader_config.split_batches else accelerator.num_processes
    )
    configured_multiplier = int(cfg.trainer.scheduler_process_multiplier)
    if configured_multiplier != scheduler_process_multiplier:
        raise ValueError(
            "scheduler_process_multiplier no longer matches the distributed "
            f"runtime: config={configured_multiplier}, runtime={scheduler_process_multiplier}"
        )
    max_train_steps = int(cfg.trainer.max_train_steps)
    num_warmup_steps = math.ceil(max_train_steps * float(cfg.trainer.warmup_ratio))
    lr_scheduler = get_scheduler(
        name=cfg.trainer.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=(num_warmup_steps * scheduler_process_multiplier),
        num_training_steps=(max_train_steps * scheduler_process_multiplier),
        scheduler_specific_kwargs=cfg.trainer.scheduler_specific_kwargs,
    )

    return optimizer, lr_scheduler


def reset_dataloader(dataloader, epoch_counter):
    """Advance sampler and dataset epoch state, then rebuild the iterator."""
    epoch_counter += 1

    # Accelerate's prepared dataloaders expose set_epoch() and propagate it
    # to their sharded batch sampler and dataset. Prefer that unified API so
    # neither component is advanced twice.
    set_dataloader_epoch = getattr(dataloader, "set_epoch", None)
    if callable(set_dataloader_epoch):
        set_dataloader_epoch(epoch_counter)
    else:
        # Plain torch DataLoader fallback: sampler and dataset own separate
        # epoch-dependent behavior and may both need advancing.
        sampler = getattr(dataloader, "sampler", None)
        set_sampler_epoch = getattr(sampler, "set_epoch", None)
        if callable(set_sampler_epoch):
            set_sampler_epoch(epoch_counter)

        dataset = getattr(dataloader, "dataset", None)
        set_dataset_epoch = getattr(dataset, "set_epoch", None)
        if callable(set_dataset_epoch):
            set_dataset_epoch(epoch_counter)

    return iter(dataloader), epoch_counter


def reduce_mean_metrics(accelerator, metrics):
    """Average scalar training metrics across all processes."""
    if not metrics:
        return {}
    names = list(metrics)
    values = torch.stack(
        [
            torch.as_tensor(metrics[name], device=accelerator.device, dtype=torch.float32).detach()
            for name in names
        ]
    )
    values = accelerator.reduce(values, reduction="mean").cpu().tolist()
    return dict(zip(names, values))


def resolve_resume_checkpoint(resume_from_checkpoint, checkpoint_dir):
    """Resolve an explicit checkpoint path or the latest complete checkpoint."""
    if not resume_from_checkpoint:
        return None
    if resume_from_checkpoint != "latest":
        return os.path.abspath(os.path.expanduser(resume_from_checkpoint))

    candidates = []
    if os.path.isdir(checkpoint_dir):
        for name in os.listdir(checkpoint_dir):
            match = re.fullmatch(r"steps_(\d+)", name)
            path = os.path.join(checkpoint_dir, name)
            if (
                match
                and os.path.isdir(path)
                and os.path.isfile(os.path.join(path, "trainer_state.json"))
            ):
                candidates.append((int(match.group(1)), path))
    if candidates:
        return max(candidates)[1]
    else:
        logger.info(f"No complete checkpoint found in {checkpoint_dir}, starting from scratch")
        return None


def save_training_checkpoint(accelerator, checkpoint_dir, completed_steps, *, data_batches_seen=0):
    """Save Accelerate state on every rank and publish trainer/data metadata."""
    checkpoint_path = os.path.join(checkpoint_dir, f"steps_{completed_steps}")
    accelerator.wait_for_everyone()
    save_kwargs = {}
    if accelerator.distributed_type == DistributedType.DEEPSPEED:
        save_kwargs["exclude_frozen_parameters"] = True
    accelerator.save_state(checkpoint_path, **save_kwargs)
    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        state_path = os.path.join(checkpoint_path, "trainer_state.json")
        tmp_state_path = state_path + ".tmp"
        with open(tmp_state_path, "w") as f:
            json.dump({"completed_steps": completed_steps, "data_batches_seen": data_batches_seen}, f)
        os.replace(tmp_state_path, state_path)
        logger.info(f"Checkpoint saved at {checkpoint_path}")

        for name in os.listdir(checkpoint_dir):
            old_checkpoint_path = os.path.join(checkpoint_dir, name)
            if (
                re.fullmatch(r"steps_\d+", name)
                and old_checkpoint_path != checkpoint_path
                and os.path.isdir(old_checkpoint_path)
                and not os.path.islink(old_checkpoint_path)
            ):
                shutil.rmtree(old_checkpoint_path)
                logger.info(f"Removed old checkpoint: {old_checkpoint_path}")

    accelerator.wait_for_everyone()
    return checkpoint_path


def load_training_checkpoint(accelerator, checkpoint_path):
    """Restore Accelerate state and return trainer metadata, including data position."""
    state_path = os.path.join(checkpoint_path, "trainer_state.json")
    if not os.path.isfile(state_path):
        raise FileNotFoundError(f"Incomplete checkpoint (missing trainer_state.json): {checkpoint_path}")
    with open(state_path) as f:
        trainer_state = json.load(f)
    completed_steps = int(trainer_state["completed_steps"])
    trainer_state["completed_steps"] = completed_steps

    load_kwargs = (
        {"load_module_strict": False}
        if accelerator.distributed_type == DistributedType.DEEPSPEED
        else {"strict": False}
    )
    accelerator.load_state(checkpoint_path, **load_kwargs)
    accelerator.wait_for_everyone()
    logger.info(f"Resumed from checkpoint: {checkpoint_path} (step {completed_steps})")
    return trainer_state
