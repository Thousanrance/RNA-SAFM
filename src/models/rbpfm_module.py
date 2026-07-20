"""
实现给定蛋白质序列条件的RNA设计模型。

算法采用离散流匹配（Flow Matching），使用预训练的RNA语言模型（RNALM）预测向量场。
"""

from __future__ import annotations

from typing import Any, Dict

import torch
from lightning import LightningModule
from torch import nn
from torchmetrics import MeanMetric

from flow_matching.loss import MixturePathGeneralizedKL
from flow_matching.path import MixtureDiscreteProbPath
from flow_matching.path.scheduler import PolynomialConvexScheduler
from flow_matching.solver import MixtureDiscreteEulerSolver


class _ConditionalSampler(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, t: torch.Tensor, **extras: Any) -> torch.Tensor:
        logits = self.model(
            x=x,
            t=t,
            guidance_scale=float(extras.get("guidance_scale", 1.0)),
            pro_emb=extras.get("pro_emb"),
            pro_mask=extras.get("pro_mask"),
            binding_score=extras.get("binding_score"),
        )
        probs = torch.softmax(logits, dim=-1)

        forbidden_token_ids = extras.get("forbidden_token_ids")
        if forbidden_token_ids is not None:
            forbidden = torch.as_tensor(forbidden_token_ids, device=probs.device, dtype=torch.long).view(-1)
            if forbidden.numel() > 0:
                probs = probs.clone()
                probs[..., forbidden] = 0.0
                probs_sum = probs.sum(dim=-1, keepdim=True)
                safe = probs_sum > 0
                probs = torch.where(safe, probs / probs_sum.clamp_min(1e-12), probs)

        return probs


class RBPFMModule(LightningModule):
    def __init__(
        self,
        rnalm_name: str = "RNAFM",
        rna_tokenizer_path: str = "/data0/xiaozhenran/project/pretrain_modules/rnafm",
        denoiser: nn.Module | None = None,
        max_rna_len: int | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
        scheduler_frequency: int = 1,
        compile: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        if rnalm_name == "RNAFM":
            from multimolecule import RnaTokenizer

            self.rna_tokenizer = RnaTokenizer.from_pretrained(rna_tokenizer_path)
        else:
            raise ValueError(f"Unsupported RNA language model: {rnalm_name}")

        self.denoiser = denoiser
        self._set_module_mode(self.denoiser.rna_lm, True)

        self.path_scheduler = PolynomialConvexScheduler(n=2.0)
        self.path = MixtureDiscreteProbPath(scheduler=self.path_scheduler)
        self.loss_fn = MixturePathGeneralizedKL(path=self.path)
        self.max_rna_len = max_rna_len
        self.vocab_size = int(len(self.rna_tokenizer))
        self.epsilon = 1e-3

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()
    
    @staticmethod
    def _set_module_mode(module: nn.Module | None, mode: bool) -> None:
        if module is None:
            return
        for submodule in module.modules():
            submodule.training = mode

    @staticmethod
    def _ensure_batch(batch: Any) -> Dict[str, Any]:
        if isinstance(batch, dict):
            return batch
        raise TypeError(f"RBPFMModule expects a dict batch, got {type(batch)}")

    def _tokenize_rna(self, rna_seq: list[str]) -> Dict[str, torch.Tensor]:
        kwargs: Dict[str, Any] = {
            "padding": True,
            "return_tensors": "pt",
            "return_special_tokens_mask": True,
        }
        if self.max_rna_len is not None:
            special_tokens = int(self.rna_tokenizer.num_special_tokens_to_add(pair=False))
            kwargs["truncation"] = True
            kwargs["max_length"] = int(self.max_rna_len) + special_tokens

        encoded = self.rna_tokenizer(rna_seq, **kwargs)
        return {key: value for key, value in encoded.items() if isinstance(value, torch.Tensor)}

    @staticmethod
    def _build_padding_mask(encoded: Dict[str, torch.Tensor]) -> torch.Tensor | None:
        attention_mask = encoded.get("attention_mask")
        if attention_mask is None:
            return None
        return ~attention_mask.bool()

    def _get_token_id(self, token: str) -> int | None:
        tokenizer = self.rna_tokenizer

        convert = getattr(tokenizer, "convert_tokens_to_ids", None)
        if callable(convert):
            token_id = convert(token)
            if isinstance(token_id, int) and token_id >= 0:
                unk_id = getattr(tokenizer, "unk_token_id", None)
                if unk_id is None or token_id != int(unk_id):
                    return int(token_id)

        get_vocab = getattr(tokenizer, "get_vocab", None)
        if callable(get_vocab):
            vocab = get_vocab()
            if isinstance(vocab, dict) and token in vocab:
                token_id = vocab[token]
                if isinstance(token_id, int) and token_id >= 0:
                    return int(token_id)

        return None

    @staticmethod
    def _sample_without_forbidden_tokens(
        shape: tuple[int, ...],
        vocab_size: int,
        forbidden_token_ids: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        if forbidden_token_ids is None or forbidden_token_ids.numel() == 0:
            return torch.randint(size=shape, high=vocab_size, device=device)

        forbidden = torch.unique(forbidden_token_ids.to(device=device, dtype=torch.long).view(-1))
        all_ids = torch.arange(vocab_size, device=device, dtype=torch.long)
        allowed_mask = torch.ones(vocab_size, device=device, dtype=torch.bool)
        allowed_mask[forbidden] = False
        allowed_ids = all_ids[allowed_mask]

        if allowed_ids.numel() == 0:
            raise ValueError("No available tokens to sample after applying forbidden token ids")

        sampled_idx = torch.randint(low=0, high=int(allowed_ids.numel()), size=shape, device=device)
        return allowed_ids[sampled_idx]

    @staticmethod
    def _prepare_pro_emb(pro_emb: Any, batch_size: int, device: torch.device) -> torch.Tensor:
        if pro_emb is None:
            raise KeyError("Batch must contain 'pro_emb' for conditional RNA design")

        tensor = pro_emb if isinstance(pro_emb, torch.Tensor) else torch.as_tensor(pro_emb)
        tensor = tensor.to(device=device, dtype=torch.float32)

        if tensor.ndim == 1:
            tensor = tensor.view(1, 1, -1)
        elif tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)

        if tensor.ndim == 3:
            if tensor.shape[0] == 1 and batch_size > 1:
                tensor = tensor.repeat(batch_size, 1, 1)
        else:
            raise ValueError(
                f"Expected pro_emb to be 1D, 2D, or 3D, got shape {tuple(tensor.shape)}"
            )

        if tensor.shape[0] != batch_size:
            raise ValueError(
                f"Condition batch size mismatch: got {tensor.shape[0]} protein embeddings for {batch_size} RNA sequences"
            )

        return tensor

    def _model_step(self, batch: Dict[str, Any]) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        rna_seq = [str(item) for item in batch["rna_seq"]]
        encoded = self._tokenize_rna(rna_seq)
        encoded = {key: value.to(self.device) for key, value in encoded.items()}

        x_1 = encoded["input_ids"].long()
        x_0 = torch.randint(low=0, high=self.vocab_size, size=x_1.shape, device=x_1.device)
        t = torch.rand(x_1.shape[0], device=x_1.device) * (1.0 - self.epsilon)
        path_sample = self.path.sample(t=t, x_0=x_0, x_1=x_1)

        padding_mask = self._build_padding_mask(encoded)

        logits = self.forward(
            x=path_sample.x_t,
            t=path_sample.t,
            guidance_scale=1.0,
            pro_emb=batch.get("pro_emb"),
            pro_mask=batch.get("pro_mask"),
            binding_score=batch.get("binding_score"),
        )

        loss = self.loss_fn(logits=logits, x_1=x_1, x_t=path_sample.x_t, t=path_sample.t)
        return loss, {"loss": loss.detach()}

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        guidance_scale: float = 1.0,
        pro_emb: torch.Tensor | None = None,
        pro_mask: torch.Tensor | None = None,
        binding_score: torch.Tensor | None = None,
        padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.denoiser(
            x=x,
            t=t,
            guidance_scale=guidance_scale,
            pro_emb=pro_emb,
            pro_mask=pro_mask,
            binding_score=binding_score,
        )

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        batch = self._ensure_batch(batch)
        loss, metrics = self._model_step(batch)
        self.train_loss(metrics["loss"])
        self.log("train/loss", self.train_loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(batch["rna_seq"]))
        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        batch = self._ensure_batch(batch)
        _, metrics = self._model_step(batch)
        self.val_loss(metrics["loss"])
        self.log("val/loss", self.val_loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(batch["rna_seq"]))

    def test_step(self, batch: Any, batch_idx: int) -> None:
        batch = self._ensure_batch(batch)
        _, metrics = self._model_step(batch)
        self.test_loss(metrics["loss"])
        self.log("test/loss", self.test_loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=len(batch["rna_seq"]))

    def configure_optimizers(self) -> Dict[str, Any]:
        if callable(self.hparams.optimizer):
            optimizer = self.hparams.optimizer(params=self.parameters())
        else:
            optimizer = torch.optim.AdamW(self.parameters(), lr=1e-4, weight_decay=1e-4)

        if callable(self.hparams.scheduler):
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": int(self.hparams.scheduler_frequency),
                },
            }

        return {"optimizer": optimizer}

    def sample(
        self,
        pro_emb: torch.Tensor,
        pro_mask: torch.Tensor | None = None,
        num_samples: int = 1,
        seq_len: int | None = None,
        step_size: float = 0.1,
        guidance_scale: float = 1.0,
        time_grid: torch.Tensor | None = None,
        binding_score: torch.Tensor | None = None,
        forbidden_token_ids: list[int] | torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> Any:
        if seq_len is None:
            if self.max_rna_len is None:
                raise ValueError("seq_len must be provided when max_rna_len is None")
            seq_len = int(self.max_rna_len) + int(self.rna_tokenizer.num_special_tokens_to_add(pair=False))

        if device is None:
            device = next(self.parameters()).device

        pro_emb = self._prepare_pro_emb(pro_emb, batch_size=num_samples, device=device)
        if pro_mask is not None:
            pro_mask = pro_mask.to(device=device)
            if pro_mask.ndim == 1:
                pro_mask = pro_mask.unsqueeze(0)
            if pro_mask.shape[0] == 1 and num_samples > 1:
                pro_mask = pro_mask.repeat(num_samples, 1)
            if pro_mask.shape[0] != num_samples:
                raise ValueError(
                    f"pro_mask batch size mismatch: got {pro_mask.shape[0]} masks for {num_samples} samples"
                )

        if binding_score is not None:
            binding_score = torch.as_tensor(binding_score, device=device, dtype=torch.float32).view(-1)
            if binding_score.numel() == 1 and num_samples > 1:
                binding_score = binding_score.repeat(num_samples)
            if binding_score.shape[0] != num_samples:
                raise ValueError(
                    f"binding_score batch size mismatch: got {binding_score.shape[0]} values for {num_samples} samples"
                )

        if time_grid is None:
            time_grid = torch.linspace(0, 1 - self.epsilon, 10, device=device)

        if forbidden_token_ids is None:
            forbidden_token_ids_tensor = None
        else:
            forbidden_token_ids_tensor = torch.as_tensor(forbidden_token_ids, device=device, dtype=torch.long).view(-1)
            forbidden_token_ids_tensor = forbidden_token_ids_tensor[(forbidden_token_ids_tensor >= 0) & (forbidden_token_ids_tensor < self.vocab_size)]
            forbidden_token_ids_tensor = torch.unique(forbidden_token_ids_tensor)
            if forbidden_token_ids_tensor.numel() == 0:
                forbidden_token_ids_tensor = None

        wrapped_model = _ConditionalSampler(self.denoiser)
        solver = MixtureDiscreteEulerSolver(model=wrapped_model, path=self.path, vocabulary_size=self.vocab_size)
        x_init = self._sample_without_forbidden_tokens(
            shape=(num_samples, seq_len),
            vocab_size=self.vocab_size,
            forbidden_token_ids=forbidden_token_ids_tensor,
            device=device,
        )

        extras: Dict[str, Any] = {
            "pro_emb": pro_emb,
            "pro_mask": pro_mask,
            "guidance_scale": guidance_scale,
        }
        if forbidden_token_ids_tensor is not None:
            extras["forbidden_token_ids"] = forbidden_token_ids_tensor
        if binding_score is not None:
            extras["binding_score"] = binding_score

        with torch.no_grad():
            return solver.sample(
                x_init=x_init,
                step_size=step_size,
                verbose=True,
                time_grid=time_grid,
                **extras,
            )

    def decode_samples(self, samples: torch.Tensor) -> list[str]:
        if not hasattr(self.rna_tokenizer, "batch_decode"):
            raise ValueError("RNA tokenizer does not support batch_decode")

        token_ids = samples.detach().cpu().tolist()
        decoded = self.rna_tokenizer.batch_decode(token_ids, skip_special_tokens=True)
        return [str(item) for item in decoded]