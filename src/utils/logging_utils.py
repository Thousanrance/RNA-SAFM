from typing import Any, Dict

from lightning_utilities.core.rank_zero import rank_zero_only
from omegaconf import OmegaConf

from src.utils import pylogger

log = pylogger.RankedLogger(__name__, rank_zero_only=True)


@rank_zero_only
def log_hyperparameters(object_dict: Dict[str, Any]) -> None:
    """Controls which config parts are saved by Lightning loggers.

    Additionally saves:
        - Number of model parameters

    :param object_dict: A dictionary containing the following objects:
        - `"cfg"`: A DictConfig object containing the main config.
        - `"model"`: The Lightning model.
        - `"trainer"`: The Lightning trainer.
    """
    hparams = {}

    cfg = OmegaConf.to_container(object_dict["cfg"])
    model = object_dict["model"]
    trainer = object_dict["trainer"]

    if not trainer.logger:
        log.warning("Logger not found! Skipping hyperparameter logging...")
        return

    hparams["data"] = cfg["data"]
    hparams["trainer"] = cfg["trainer"]

    hparams["callbacks"] = cfg.get("callbacks")
    hparams["extras"] = cfg.get("extras")

    hparams["task_name"] = cfg.get("task_name")
    hparams["tags"] = cfg.get("tags")
    hparams["ckpt_path"] = cfg.get("ckpt_path")
    hparams["seed"] = cfg.get("seed")

    # save model hyperparameters
    if "gnn" in hparams["task_name"]:
        hparams["gnn_module"] = cfg["gnn_module"]
        hparams["gnn"] = cfg["gnn"]
    elif "rnalm" in hparams["task_name"]:
        hparams["protein_encoder"] = cfg["protein_encoder"]
        hparams["struct_token_predictor"] = cfg["struct_token_predictor"]
        hparams["binding_score_predictor"] = cfg["binding_score_predictor"]
        hparams["rnalm_module"] = cfg["rnalm_module"]
    elif "rbpfm" in hparams["task_name"]:
        hparams["denoiser"] = cfg["denoiser"]
        hparams["rbpfm_module"] = cfg["rbpfm_module"]
    elif "rbpbert" in hparams["task_name"]:
        hparams["denoiser"] = cfg["denoiser"]
        hparams["rbpbert_module"] = cfg["rbpbert_module"]
    else:
        raise ValueError(f"Task name {hparams['task_name']} not recognized!")

    # save number of model parameters
    hparams["model/params/total"] = sum(p.numel() for p in model.parameters())
    hparams["model/params/trainable"] = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    hparams["model/params/non_trainable"] = sum(
        p.numel() for p in model.parameters() if not p.requires_grad
    )

    # send hparams to all loggers
    for logger in trainer.loggers:
        logger.log_hyperparams(hparams)
