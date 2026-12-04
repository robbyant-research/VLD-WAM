"""Robot-training entry point and training loop."""

import os
from pathlib import Path

import hydra
import numpy as np
import torch
from accelerate import DeepSpeedPlugin
from accelerate.logging import get_logger
from accelerate.utils import GradientAccumulationPlugin, set_seed
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from training.utils import (
    TrainableParamsAccelerator,
    WandbLogger,
    get_named_learning_rates,
    load_training_checkpoint,
    reduce_mean_metrics,
    reset_dataloader,
    resolve_resume_checkpoint,
    save_run_metadata,
    save_training_checkpoint,
    setup_optimizer_and_scheduler,
)

logger = get_logger(__name__)


class Trainer:
    def __init__(self, cfg, model, action_train_dataloader, optimizer, lr_scheduler, accelerator):
        self.config = cfg
        self.model = model
        self.action_train_dataloader = action_train_dataloader
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.accelerator = accelerator
        self.wandb_run = None

        self.completed_steps = 0
        self.action_epoch_count = 0
        self.data_batches_seen = 0
        self.max_train_steps = int(cfg.trainer.max_train_steps)
        self.eval_interval = int(cfg.trainer.eval_interval)
        self.logging_interval = int(cfg.trainer.logging_interval)
        self.save_interval = int(cfg.trainer.save_interval)
        self.export_steps = set(cfg.trainer.get("export_steps", []))
        if any(
            type(step) is not int or not 0 < step <= self.max_train_steps
            for step in self.export_steps
        ):
            raise ValueError("trainer.export_steps must contain integer steps in [1, max_train_steps]")
        self.gradient_clipping = float(cfg.trainer.gradient_clipping)

        self.global_batch_size = (
            cfg.datasets.action_data.per_device_batch_size
            * accelerator.num_processes
            * accelerator.gradient_accumulation_steps
        )

    def prepare_training(self):
        """Prepare distributed components, restore state, and start rank-zero logging."""
        self.model, self.optimizer, self.action_train_dataloader, self.lr_scheduler = (
            self.accelerator.prepare(
                self.model,
                self.optimizer,
                self.action_train_dataloader,
                self.lr_scheduler,
            )
        )
        self._init_checkpointing()
        if self.accelerator.is_main_process:
            self.wandb_run = WandbLogger(self.config, resume_step=self.completed_steps)

    def _init_checkpointing(self):
        """Initialize checkpoint state and resume when configured."""
        self.checkpoint_dir = os.path.join(self.config.output_dir, "checkpoints")
        os.makedirs(self.checkpoint_dir, exist_ok=True)

        resume_from_checkpoint = getattr(self.config.trainer, "resume_from_checkpoint", None)
        checkpoint_path = resolve_resume_checkpoint(resume_from_checkpoint, self.checkpoint_dir)
        if checkpoint_path:
            trainer_state = load_training_checkpoint(self.accelerator, checkpoint_path)
            self.completed_steps = trainer_state["completed_steps"]
            self.data_batches_seen = trainer_state.get("data_batches_seen", 0)

    def _log_training_config(self):
        logger.info("***** Training Configuration *****")
        logger.info(f"Total optimization steps = {self.max_train_steps}")
        logger.info(f"Action per-device batch size = {self.config.datasets.action_data.per_device_batch_size}")
        logger.info(f"Gradient accumulation steps = {self.config.trainer.gradient_accumulation_steps}")
        logger.info(f"Action samples per optimization step = {self.global_batch_size}")

    def _get_next_action_batch(self):
        try:
            action_batch = next(self.action_iter)
        except StopIteration:
            self.action_iter, self.action_epoch_count = reset_dataloader(
                self.action_train_dataloader,
                self.action_epoch_count,
            )
            action_batch = next(self.action_iter)
        self.data_batches_seen += 1  # Includes diagnostic and accumulation batches.
        return action_batch

    def _train_step(self, action_batch):
        """Run one gradient-accumulation microstep."""
        self.model.train()
        with self.accelerator.accumulate(self.model):
            with torch.autocast(self.accelerator.device.type, torch.bfloat16):
                action_output = self.model(action_batch, progress=self.completed_steps / self.max_train_steps)
                loss_output = {
                    key: value
                    for key, value in action_output.items()
                    if key.endswith("_loss")
                }
                if not loss_output:
                    raise ValueError("Model forward returned no *_loss entries")
                action_loss = sum(loss_output.values())
            self.accelerator.backward(action_loss)

            if self.accelerator.sync_gradients and self.gradient_clipping is not None:
                self.accelerator.clip_grad_norm_(self.model.parameters(), self.gradient_clipping)

            self.optimizer.step()
            self.lr_scheduler.step()
            self.optimizer.zero_grad()

        log_dict = {
            "train/total_loss": action_loss.detach().float(),
            "train/robot/total_loss": action_loss.detach().float(),
        }
        for key, value in action_output.items():
            metric_name = key[:-7] if key.endswith("_metric") else key
            log_dict[f"train/robot/{metric_name}"] = value.detach().float()
        return self.accumulate_step_metrics(log_dict, self.accelerator.sync_gradients)

    def accumulate_step_metrics(self, metrics, sync_gradients):
        """Average local metrics over one gradient-accumulation window."""
        history = getattr(self, "_accumulated_metrics", [])
        history.append(metrics)
        self._accumulated_metrics = history
        if not sync_gradients:
            return metrics
        self._accumulated_metrics = []
        return {
            name: sum(step[name] for step in history) / len(history) for name in metrics
        }

    def train(self):
        """Execute the training loop."""
        self._log_training_config()
        self.action_epoch_count, skip = divmod(self.data_batches_seen, len(self.action_train_dataloader))
        dataloader = self.accelerator.skip_first_batches(self.action_train_dataloader, skip)
        dataloader.set_epoch(self.action_epoch_count)
        self.action_iter = iter(dataloader)
        progress_bar = tqdm(
            total=self.max_train_steps,
            initial=self.completed_steps,
            disable=not self.accelerator.is_local_main_process,
        )

        while self.completed_steps < self.max_train_steps:
            action_batch = self._get_next_action_batch()
            step_metrics = self._train_step(action_batch)

            if self.accelerator.sync_gradients:
                progress_bar.update(1)
                self.completed_steps += 1

                if (
                    self.eval_interval > 0
                    and self.completed_steps % self.eval_interval == 0
                ):
                    step_metrics = self.eval_action_model(step_metrics)

                if (
                    self.logging_interval > 0
                    and self.completed_steps % self.logging_interval == 0
                ):
                    self._log_metrics(step_metrics)

                if (
                    self.completed_steps < self.max_train_steps
                    and self.save_interval > 0
                    and self.completed_steps % self.save_interval == 0
                ):
                    save_training_checkpoint(
                        self.accelerator,
                        self.checkpoint_dir,
                        self.completed_steps,
                        data_batches_seen=self.data_batches_seen,
                    )

                if self.completed_steps in self.export_steps:
                    self._export_model(
                        os.path.join(self.checkpoint_dir, f"steps_{self.completed_steps}_pytorch_model.pt")
                    )

        progress_bar.close()
        self._finalize_training()

    def eval_action_model(self, step_metrics=None):
        """Compute a distributed action metric on one training batch.

        This remains a training-batch diagnostic until a dedicated validation
        dataloader is added; it must not be reported as a validation metric.
        """
        step_metrics = {} if step_metrics is None else step_metrics
        examples = self._get_next_action_batch()
        batch_images = [example["image"] for example in examples]
        batch_videos = [example["video"] for example in examples]
        instructions = [example["lang"] for example in examples]
        target_actions = np.asarray([example["action"] for example in examples])
        state = (
            np.asarray([example["state"] for example in examples])
            if "state" in examples[0]
            else None
        )

        model = self.accelerator.unwrap_model(self.model)
        was_training = model.training
        model.eval()
        # The training collator has already applied deterministic image sizing.
        resize_kwargs = (
            {"observations_resized": True}
            if getattr(model, "image_resize", None) is not None
            else {}
        )
        with torch.autocast(self.accelerator.device.type, torch.bfloat16):
            output_dict = model.predict_action(
                batch_images=batch_images,
                instructions=instructions,
                state=state,
                batch_videos=batch_videos,
                **resize_kwargs,
            )
        model.train(was_training)

        predicted_actions = torch.as_tensor(output_dict["normalized_actions"], device=self.accelerator.device)
        target_actions = torch.as_tensor(target_actions, device=predicted_actions.device, dtype=predicted_actions.dtype)
        action_is_pad = torch.as_tensor(
            np.asarray([example["action_is_pad"] for example in examples]),
            device=predicted_actions.device,
            dtype=torch.bool,
        )
        if predicted_actions.shape != target_actions.shape:
            raise ValueError(
                "Action metric shape mismatch: "
                f"predicted={tuple(predicted_actions.shape)}, target={tuple(target_actions.shape)}"
            )

        valid = (~action_is_pad).to(predicted_actions)
        valid_count = valid.sum(dim=1).clamp_min(1)
        absolute_error = (predicted_actions - target_actions).abs().mean(dim=2)
        squared_error = (predicted_actions - target_actions).square().mean(dim=2)
        absolute_error_sum = self.accelerator.reduce(
            ((absolute_error * valid).sum(dim=1) / valid_count).sum(),
            reduction="sum",
        )
        squared_error_sum = self.accelerator.reduce(
            ((squared_error * valid).sum(dim=1) / valid_count).sum(),
            reduction="sum",
        )
        num_samples = self.accelerator.reduce(
            torch.tensor(predicted_actions.shape[0], device=predicted_actions.device),
            reduction="sum",
        )
        step_metrics["train/robot/action_mae"] = (absolute_error_sum / num_samples).item()
        step_metrics["train/robot/action_mse"] = (squared_error_sum / num_samples).item()
        return step_metrics

    def _log_metrics(self, metrics):
        metrics = reduce_mean_metrics(self.accelerator, metrics)
        if self.accelerator.is_main_process:
            metrics.update(get_named_learning_rates(self.optimizer, self.lr_scheduler))
            metrics["train/robot/epoch"] = round(
                self.data_batches_seen / len(self.action_train_dataloader),
                2,
            )
            logger.info(f"Step {self.completed_steps}, metrics: {metrics}")
            self.wandb_run.log(metrics, step=self.completed_steps)

    def _export_model(self, path):
        """Export inference weights on all ranks; keep run metadata one level above."""
        if self.accelerator.is_main_process:
            os.makedirs(os.path.dirname(path), exist_ok=True)
        self.accelerator.wait_for_everyone()
        state_dict = self.accelerator.get_state_dict(self.model)
        # Publish the final filename after every rank finishes writing.
        temporary_path = path + ".tmp"
        self.accelerator.save(state_dict, temporary_path)
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            os.replace(temporary_path, path)
        self.accelerator.wait_for_everyone()
        logger.info(f"Model weights saved at {path}")

    def _finalize_training(self):
        final_checkpoint = os.path.join(self.config.output_dir, "final_model")
        self._export_model(os.path.join(final_checkpoint, "pytorch_model.pt"))
        logger.info(f"Training complete. Final model saved at {final_checkpoint}")

        if self.wandb_run is not None:
            self.wandb_run.finish()

        self.accelerator.wait_for_everyone()


@hydra.main(version_base="1.3", config_path="../configs", config_name="train_robocasa100")
def main(cfg: DictConfig) -> None:
    from model.build import build_framework
    from training.dataloader.build import build_dataloader

    OmegaConf.set_struct(cfg, False)
    cfg.output_dir = HydraConfig.get().runtime.output_dir
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    gradient_accumulation_steps = int(cfg.trainer.gradient_accumulation_steps)
    deepspeed_plugin = DeepSpeedPlugin(
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_clipping=float(cfg.trainer.gradient_clipping),
    )
    accelerator = TrainableParamsAccelerator(
        deepspeed_plugin=deepspeed_plugin,
        # ZeRO-2 partitions gradients and cannot enter Accelerate's no_sync.
        gradient_accumulation_plugin=GradientAccumulationPlugin(
            num_steps=gradient_accumulation_steps,
            sync_each_batch=True,
        ),
    )
    cfg.trainer.scheduler_process_multiplier = (
        1 if accelerator.dataloader_config.split_batches else accelerator.num_processes
    )
    logger.info(accelerator.state)
    set_seed(int(cfg.get("seed", 42)), device_specific=True)

    model = build_framework(cfg)
    if cfg.trainer.get("pretrained_checkpoint"):
        model.load_checkpoint(Path(cfg.output_dir) / cfg.trainer.pretrained_checkpoint, allow_unexpected=True)
    logger.info(
        "Parameters: %.3fM total, %.3fM trainable",
        sum(param.numel() for param in model.parameters()) / 1e6,
        sum(param.numel() for param in model.parameters() if param.requires_grad) / 1e6,
    )

    OmegaConf.resolve(cfg)

    logger.info("Creating action dataset with mixture `%s`", cfg.datasets.action_data.data_mix)
    action_train_dataloader = build_dataloader(cfg, cfg.datasets.action_data)
    accelerator.dataloader_config.dispatch_batches = False
    accelerator.wait_for_everyone()
    optimizer, lr_scheduler = setup_optimizer_and_scheduler(model, cfg, accelerator)
    trainer = Trainer(cfg, model, action_train_dataloader, optimizer, lr_scheduler, accelerator)
    trainer.prepare_training()
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        save_run_metadata(cfg, action_train_dataloader.dataset)
    accelerator.wait_for_everyone()
    trainer.train()

    logger.info("Training finished")
    close = getattr(trainer.action_iter, "close", None)
    if callable(close):
        close()
    accelerator.end_training()


if __name__ == "__main__":
    main()
