"""LExUS: train, validate or test (write per-point anomaly scores).

    python main.py                                   # train (fine-tunes the STU Mask4Former3D checkpoint)
    python main.py general.mode=validate general.ckpt_path=checkpoints/lexus_stu.ckpt
    python main.py general.mode=test general.ckpt_path=checkpoints/lexus_stu.ckpt
    python main.py --config-name lexus_kitti_other_vehicle general.mode=test \
        general.ckpt_path=checkpoints/lexus_kitti_other_vehicle.ckpt
"""
import logging
import os
from datetime import timedelta
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning import Trainer, seed_everything
from pytorch_lightning.strategies import DDPStrategy

from trainer.trainer import LExUS
from utils.utils import RegularCheckpointing, flatten_dict


def get_parameters(cfg: DictConfig):
    logger = logging.getLogger(__name__)
    seed_everything(cfg.general.seed)
    os.makedirs(cfg.general.save_dir, exist_ok=True)
    loggers = [hydra.utils.instantiate(log) for log in cfg.logging]
    model = LExUS(cfg)
    logger.info(flatten_dict(OmegaConf.to_container(cfg, resolve=True)))
    return cfg, model, loggers


def train(cfg: DictConfig):
    resume_ckpt = Path(cfg.general.save_dir) / "last-epoch.ckpt"
    cfg, model, loggers = get_parameters(cfg)

    if resume_ckpt.exists():
        # resume an interrupted run (same experiment_name): full training state
        ckpt_path = str(resume_ckpt)
        print(f"Resuming from {ckpt_path}")
    else:
        # start from STU's Mask4Former3D (trained 30 epochs on SemanticKITTI + Panoptic-CUDAL + STU train):
        # weights and loop progress are restored (training continues at epoch 30 until epoch 41),
        # optimizer and OneCycleLR start from scratch.
        ckpt_path = cfg.general.ckpt_path
        model.reset_optimizer_on_load = True

    callbacks = [hydra.utils.instantiate(cb) for cb in cfg.callbacks]
    callbacks.append(RegularCheckpointing())

    runner = Trainer(
        logger=loggers,
        accelerator="gpu",
        devices="auto",
        strategy=DDPStrategy(find_unused_parameters=True, timeout=timedelta(minutes=30)),
        callbacks=callbacks,
        default_root_dir=str(cfg.general.save_dir),
        **cfg.trainer,
    )
    runner.fit(model, ckpt_path=ckpt_path)


def validate(cfg: DictConfig):
    cfg.data.num_workers = 1
    cfg, model, loggers = get_parameters(cfg)
    runner = Trainer(logger=loggers, accelerator="gpu", devices=1, default_root_dir=str(cfg.general.save_dir))
    runner.validate(model=model, ckpt_path=cfg.general.ckpt_path)


def test(cfg: DictConfig):
    cfg, model, loggers = get_parameters(cfg)
    runner = Trainer(logger=loggers, accelerator="gpu", devices=1, default_root_dir=str(cfg.general.save_dir))
    runner.test(model=model, ckpt_path=cfg.general.ckpt_path)


@hydra.main(config_path="conf", config_name="lexus_stu")
def main(cfg: DictConfig):
    # hydra changes the working directory, all paths in the configs are relative to the repository root
    os.chdir(hydra.utils.get_original_cwd())
    if cfg.general.mode == "train":
        train(cfg)
    elif cfg.general.mode == "validate":
        validate(cfg)
    elif cfg.general.mode == "test":
        test(cfg)
    else:
        raise ValueError(f"Unknown general.mode: {cfg.general.mode}")


if __name__ == "__main__":
    main()
