import os
from pathlib import Path
from typing import List, Dict
from dataclasses import dataclass, field
from omegaconf import OmegaConf, MISSING
from training.optimizers import optimizers
from utils.class_registry import ClassRegistry
from models.methods import methods_registry

args = ClassRegistry()


@args.add_to_registry("exp")
@dataclass
class ExperimentArgs:
    config_dir: str = str(Path(__file__).resolve().parent / "configs")
    config: str = MISSING
    exp_dir: str = "experiments"
    name: str = MISSING
    seed: int = 1


@args.add_to_registry("data")
@dataclass
class DataArgs:
    train: List[Dict] = field(default_factory=list)
    test: List[Dict] = field(default_factory=list)


@args.add_to_registry("train")
@dataclass
class TrainingArgs:
    train_runner: str = "base_training_runner"
    demorpher_optimizer: str = "ranger"
    disc_optimizer: str = "adam"
    steps: int = 300000
    log_step: int = 500
    checkpoint_step: int = 15000
    val_step: int = 15000
    train_dis: bool = False
    dis_train_start_step: int = 150000
    bs_used_before_adv_loss: int = 8
    num_plot_imgs: int = 10
    val_frs: str = "adaface"
    frs_fmr: float = 0.001
    live_scheduler_start_step: int = 0
    live_scheduler_end_step: int = 50000
    live_scheduler_final_prob: float = 0.8


@args.add_to_registry("model")
@dataclass
class ModelArgs:
    method: str = "sfdemorpher"
    device: str = "cuda:0"
    batch_size: int = 4
    workers: int = 4


@args.add_to_registry("method_losses")
@dataclass
class MethodLossesArgs:
    losses: List[Dict] = field(default_factory=list)


@args.add_to_registry("disc_losses")
@dataclass
class DiscLossesArgs:
    losses: List[Dict] = field(default_factory=list)


MethodsArgs = methods_registry.make_dataclass_from_args("MethodsArgs")
args.add_to_registry("methods_args")(MethodsArgs)

OptimizersArgs = optimizers.make_dataclass_from_args("OptimizersArgs")
args.add_to_registry("optimizers")(OptimizersArgs)

Args = args.make_dataclass_from_classes("Args")


def load_config():
    config = OmegaConf.structured(Args)

    conf_cli = OmegaConf.from_cli()
    config.exp.config = conf_cli.exp.config
    config.exp.config_dir = conf_cli.exp.config_dir

    config_path = os.path.join(config.exp.config_dir, config.exp.config)
    conf_file = OmegaConf.load(config_path)
    config = OmegaConf.merge(config, conf_file)

    for method in list(config.methods_args.keys()):
        if method != config.model.method:
            config.methods_args.__delattr__(method)

    config = OmegaConf.merge(config, conf_cli)

    return config
