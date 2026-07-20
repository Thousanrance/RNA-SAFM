"""RNAFM fine-tuning module for MLM plus structure-token prediction.

The module keeps the RNA language model trainable and adds a second head for
per-token structure classification conditioned on protein embeddings.
"""

from __future__ import annotations

from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from lightning import LightningModule
from torch import nn
from torchmetrics import MeanMetric
from torchmetrics.regression import PearsonCorrCoef

from src.models.heads.struct_token_predictor import StructTokenPredictor

class RNALMModule(LightningModule):
    def __init__(
        self,
        rnalm_name: str = "RNAFM",
        rnalm_path: str = "path/to/pretrained/rnalm",
        rnalm_hidden_dim: int = 640,
        protein_encoder: nn.Module | None = None,
        struct_token_predictor: nn.Module | None = None,
        binding_score_predictor: nn.Module | None = None,
        num_struct_tokens: int = 64,
        struct_token_pad: int = -1,
        mlm_loss_weight: float = 1.0,
        struct_loss_weight: float = 1.0,
        struct_token_class_weight: list[float] | None = None,
        mlm_probability: float = 0.15,
        binding_score_loss_weight: float = 1.0,
        max_rna_len: int | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: torch.optim.lr_scheduler._LRScheduler | None = None,
        scheduler_frequency: int = 1,
        compile: bool = False,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        if rnalm_name == "RNAFM":
            from multimolecule import RnaFmForMaskedLM, RnaTokenizer

            self.rna_tokenizer = RnaTokenizer.from_pretrained(rnalm_path)
            self.rna_lm = RnaFmForMaskedLM.from_pretrained(rnalm_path)
            self._set_module_mode(self.rna_lm, True)
        else:
            raise ValueError(f"Unsupported rnalm_name: {rnalm_name}")

        self.rna_lm_hidden_dim = rnalm_hidden_dim

        self.protein_encoder = protein_encoder
        protein_feature_dim = self._infer_protein_feature_dim(protein_encoder)

        self.struct_token_predictor = struct_token_predictor or StructTokenPredictor(
            input_dim=rnalm_hidden_dim,
            hidden_dim=rnalm_hidden_dim,
            num_struct_tokens=num_struct_tokens,
            use_film=True,
            protein_input_dim=protein_feature_dim,
        )

        self.binding_score_predictor = binding_score_predictor

        self.train_loss = MeanMetric()
        self.val_loss = MeanMetric()
        self.test_loss = MeanMetric()

        self.train_mlm_loss = MeanMetric()
        self.val_mlm_loss = MeanMetric()
        self.test_mlm_loss = MeanMetric()

        self.train_mlm_acc = MeanMetric()
        self.val_mlm_acc = MeanMetric()
        self.test_mlm_acc = MeanMetric()

        self.train_struct_loss = MeanMetric()
        self.val_struct_loss = MeanMetric()
        self.test_struct_loss = MeanMetric()

        self.train_struct_acc = MeanMetric()
        self.val_struct_acc = MeanMetric()
        self.test_struct_acc = MeanMetric()

        self.train_binding_score_loss = MeanMetric()
        self.val_binding_score_loss = MeanMetric()
        self.test_binding_score_loss = MeanMetric()

        self.train_binding_score_pearsonr = PearsonCorrCoef()
        self.val_binding_score_pearsonr = PearsonCorrCoef()
        self.test_binding_score_pearsonr = PearsonCorrCoef()

        if struct_token_class_weight is not None:
            struct_token_weight_tensor = torch.as_tensor(struct_token_class_weight, dtype=torch.float)
            if int(struct_token_weight_tensor.numel()) != int(num_struct_tokens):
                raise ValueError(
                    f"struct_token_class_weight must have length {num_struct_tokens}, got {struct_token_weight_tensor.numel()}"
                )
            self.register_buffer("struct_token_class_weight", struct_token_weight_tensor)
        else:
            self.struct_token_class_weight = None

    @staticmethod
    def _set_module_mode(module: nn.Module | None, mode: bool) -> None:
        if module is None:
            return
        for submodule in module.modules():
            submodule.training = mode
    
    def train(self, mode: bool = True) -> RNALMModule:
        super().train(mode)
        self._set_module_mode(self.rna_lm, mode)
        return self
    
    def eval(self) -> RNALMModule:
        super().eval()
        self._set_module_mode(self.rna_lm, False)
        return self

    def _update_and_log_metric(
        self,
        split: str,
        name: str,
        value: torch.Tensor,
        batch_size: int,
        prog_bar: bool = False,
    ) -> None:
        metric = getattr(self, f"{split}_{name}", None)
        if metric is None:
            return
        metric(value)
        self.log(
            f"{split}/{name}",
            metric,
            on_step=False,
            on_epoch=True,
            prog_bar=prog_bar,
            batch_size=batch_size,
        )

    @staticmethod
    def _infer_protein_feature_dim(protein_encoder: nn.Module | None) -> int:
        if protein_encoder is None:
            return 640
        out_proj = getattr(protein_encoder, "out_proj", None)
        if isinstance(out_proj, nn.Sequential) and len(out_proj) > 0:
            last_layer = out_proj[-1]
            if isinstance(last_layer, nn.Linear):
                return int(last_layer.out_features)
        return 640

    def _encode_protein(self, batch: Dict[str, Any]) -> torch.Tensor | None:
        if self.protein_encoder is None:
            return None

        protein_input = batch.get("pro_emb")
        if protein_input is None:
            return None

        if not isinstance(protein_input, torch.Tensor):
            protein_input = torch.as_tensor(protein_input)
        protein_input = protein_input.to(self.device)

        protein_mask = batch.get("pro_mask")
        if isinstance(protein_mask, torch.Tensor):
            protein_mask = protein_mask.to(self.device)

        return self.protein_encoder(protein_input, mask=protein_mask)

    @staticmethod
    def _ensure_batch(batch: Any) -> Dict[str, Any]:
        if isinstance(batch, dict):
            return batch
        raise TypeError(f"RNALMModule expects a dict batch, got {type(batch)}")

    def _tokenize_rna(self, rna_seq: list[str]) -> Dict[str, torch.Tensor]:
        kwargs: Dict[str, Any] = {
            "padding": True,
            "return_tensors": "pt",
            "return_special_tokens_mask": True,
        }
        if self.hparams.max_rna_len is not None:
            special_tokens = int(self.rna_tokenizer.num_special_tokens_to_add(pair=False))
            kwargs["truncation"] = True
            kwargs["max_length"] = int(self.hparams.max_rna_len) + special_tokens
        encoded = self.rna_tokenizer(rna_seq, **kwargs)
        return {key: value for key, value in encoded.items() if isinstance(value, torch.Tensor)}

    def _build_mlm_inputs(self, encoded: Dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        input_ids = encoded["input_ids"].clone()
        attention_mask = encoded.get("attention_mask")
        special_tokens_mask = encoded.get("special_tokens_mask")
        labels = input_ids.clone()

        probability_matrix = torch.full(labels.shape, float(self.hparams.mlm_probability), device=input_ids.device)
        if attention_mask is not None:
            probability_matrix = probability_matrix.masked_fill(~attention_mask.bool(), 0.0)
        if special_tokens_mask is not None:
            probability_matrix = probability_matrix.masked_fill(special_tokens_mask.bool(), 0.0)

        masked_indices = torch.bernoulli(probability_matrix).bool()
        if not masked_indices.any():
            valid_positions = attention_mask.bool() if attention_mask is not None else torch.ones_like(labels, dtype=torch.bool)
            if special_tokens_mask is not None:
                valid_positions = valid_positions & ~special_tokens_mask.bool()
            candidate_positions = valid_positions.nonzero(as_tuple=False)
            if candidate_positions.numel() > 0:
                row_index, col_index = candidate_positions[0].tolist()
                masked_indices[row_index, col_index] = True
        labels[~masked_indices] = self.hparams.struct_token_pad

        mask_token_id = getattr(self.rna_tokenizer, "mask_token_id", None)
        if mask_token_id is None:
            raise ValueError("RNA tokenizer does not expose a mask_token_id")

        indices_replaced = torch.bernoulli(torch.full(labels.shape, 0.8, device=input_ids.device)).bool() & masked_indices
        input_ids[indices_replaced] = int(mask_token_id)

        indices_random = (
            torch.bernoulli(torch.full(labels.shape, 0.5, device=input_ids.device)).bool()
            & masked_indices
            & ~indices_replaced
        )
        if indices_random.any():
            random_words = torch.randint(len(self.rna_tokenizer), labels.shape, dtype=torch.long, device=input_ids.device)
            input_ids[indices_random] = random_words[indices_random]

        return input_ids, labels

    def _align_struct_labels(self, rna_seq: list[str], raw_labels: torch.Tensor, special_tokens_mask: torch.Tensor) -> torch.Tensor:
        # rna_seq is tokenized with CLS/EOS/PAD, while raw struct labels are stored without special tokens.
        # Use special_tokens_mask to map the compact labels back onto the tokenized positions and keep
        # special-token slots ignored with self.hparams.struct_token_pad.
        aligned = torch.full(special_tokens_mask.shape, self.hparams.struct_token_pad, dtype=torch.long, device=special_tokens_mask.device)
        special_tokens_mask = special_tokens_mask.bool()
        for index, seq in enumerate(rna_seq):
            label_row = raw_labels[index]
            if label_row.ndim != 1:
                label_row = label_row.view(-1)
            valid_positions = (~special_tokens_mask[index]).nonzero(as_tuple=False).view(-1)
            # Keep per-position labels aligned to the original RNA sequence order.
            # Internal pad positions (-1, e.g. non-standard residues such as N) stay as ignore_index
            # and must not be removed, otherwise later labels would shift left.
            take = min(int(valid_positions.numel()), int(label_row.numel()))
            if take > 0:
                aligned[index, valid_positions[:take]] = label_row[:take].long()
        return aligned
    
    @torch.no_grad()
    def predict_binding_score(self, rna_seqs: List[str], pro_emb: torch.Tensor, pro_mask: torch.Tensor) -> torch.Tensor:
        """
        Input: 
            - rna_seqs：N条RNA序列
            - pro_emb：(N, L, Dp)
            - rna和pro是一对一的关系
        Output:
            - binding_scores_tensro：(N, )
        """
        if self.binding_score_predictor is None:
            raise ValueError("binding_score_predictor is not initialized")
        if not rna_seqs:
            return torch.empty(0, device=self.device)

        encoded = self._tokenize_rna([str(seq) for seq in rna_seqs])
        encoded = {key: value.to(self.device) for key, value in encoded.items()}

        outputs = self.rna_lm(
            input_ids=encoded["input_ids"],
            attention_mask=encoded.get("attention_mask"),
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is None or len(hidden_states) == 0:
            raise RuntimeError("RNAFM did not return hidden states; set output_hidden_states=True")

        protein_feats = self._encode_protein({"pro_emb": pro_emb, "pro_mask": pro_mask})
        binding_scores_tensor = self.binding_score_predictor(
            rna_emb=hidden_states[-1],
            protein_feats=protein_feats,
            rna_emb_mask=encoded.get("attention_mask"),
        ).view(-1)
        return binding_scores_tensor


    def _model_step(self, batch: Dict[str, Any]) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        rna_seq = [str(item) for item in batch["rna_seq"]]
        encoded = self._tokenize_rna(rna_seq)
        encoded = {key: value.to(self.device) for key, value in encoded.items()}

        input_ids, mlm_labels = self._build_mlm_inputs(encoded)
        attention_mask = encoded.get("attention_mask")

        outputs = self.rna_lm(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )

        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is None or len(hidden_states) == 0:
            raise RuntimeError("RNAFM did not return hidden states; set output_hidden_states=True")
        rna_hidden = hidden_states[-1]

        mlm_logits = outputs.logits
        mlm_loss = F.cross_entropy(mlm_logits.view(-1, mlm_logits.size(-1)), mlm_labels.view(-1), ignore_index=self.hparams.struct_token_pad)

        struct_loss = None
        struct_acc = None
        if "rna_struct_token_labels_padded" in batch:
            raw_labels = batch["rna_struct_token_labels_padded"]
            if not isinstance(raw_labels, torch.Tensor):
                raw_labels = torch.as_tensor(raw_labels, dtype=torch.long)
            raw_labels = raw_labels.to(device=self.device, dtype=torch.long)
            special_tokens_mask = encoded.get("special_tokens_mask")
            if special_tokens_mask is None:
                raise ValueError("Tokenizer must return special_tokens_mask for struct label alignment")
            struct_labels = self._align_struct_labels(rna_seq, raw_labels, special_tokens_mask)

            protein_feats = self._encode_protein(batch)

            struct_logits = self.struct_token_predictor(
                rna_hidden,
                protein_feats=protein_feats,
                binding_score=batch.get("binding_score"),
            )
            valid_mask = struct_labels != self.hparams.struct_token_pad
            if valid_mask.any():
                struct_loss = F.cross_entropy(
                    struct_logits.view(-1, struct_logits.size(-1)),
                    struct_labels.view(-1),
                    ignore_index=self.hparams.struct_token_pad,
                    weight=self.struct_token_class_weight,
                )
                pred = struct_logits.argmax(dim=-1)
                struct_acc = (pred[valid_mask] == struct_labels[valid_mask]).float().mean().detach()

        binding_score_loss = None
        binding_score_pred = None
        binding_score_target = None
        if self.binding_score_predictor is not None and "binding_score" in batch:
            binding_score = batch["binding_score"]
            if not isinstance(binding_score, torch.Tensor):
                binding_score = torch.as_tensor(binding_score, dtype=torch.float)
            binding_score = binding_score.to(device=self.device, dtype=torch.float)

            protein_feats = self._encode_protein(batch)

            pred_binding_score = self.binding_score_predictor(
                rna_emb=rna_hidden,
                protein_feats=protein_feats,
                rna_emb_mask=attention_mask,
            ).squeeze(-1)

            binding_score_loss = F.mse_loss(pred_binding_score, binding_score)
            binding_score_pred = pred_binding_score.detach()
            binding_score_target = binding_score.detach()

        total_loss = float(self.hparams.mlm_loss_weight) * mlm_loss
        log_values: Dict[str, torch.Tensor] = {"mlm_loss": mlm_loss.detach()}
        if struct_loss is not None:
            total_loss = total_loss + float(self.hparams.struct_loss_weight) * struct_loss
            log_values["struct_loss"] = struct_loss.detach()
            if struct_acc is not None:
                log_values["struct_acc"] = struct_acc
        if binding_score_loss is not None:
            total_loss = total_loss + float(self.hparams.binding_score_loss_weight) * binding_score_loss
            log_values["binding_score_loss"] = binding_score_loss.detach()
            if binding_score_pred is not None and binding_score_target is not None:
                log_values["binding_score_pred"] = binding_score_pred
                log_values["binding_score_target"] = binding_score_target

        mlm_pred = mlm_logits.argmax(dim=-1)
        mlm_valid_mask = mlm_labels != self.hparams.struct_token_pad
        if mlm_valid_mask.any():
            log_values["mlm_acc"] = (mlm_pred[mlm_valid_mask] == mlm_labels[mlm_valid_mask]).float().mean().detach()
        log_values["loss"] = total_loss.detach()
        return total_loss, log_values

    def forward(self, batch: Any) -> Dict[str, torch.Tensor]:
        batch = self._ensure_batch(batch)
        rna_seq = [str(item) for item in batch["rna_seq"]]
        encoded = self._tokenize_rna(rna_seq)
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        outputs = self.rna_lm(
            input_ids=encoded["input_ids"],
            attention_mask=encoded.get("attention_mask"),
            output_hidden_states=True,
            return_dict=True,
        )
        hidden_states = getattr(outputs, "hidden_states", None)
        if hidden_states is None or len(hidden_states) == 0:
            raise RuntimeError("RNAFM did not return hidden states; set output_hidden_states=True")
        rna_hidden = hidden_states[-1]
        struct_logits = self.struct_token_predictor(
            rna_hidden,
            protein_feats=self._encode_protein(batch),
            binding_score=batch.get("binding_score"),
        )
        return {
            "mlm_logits": outputs.logits,
            "rna_hidden": rna_hidden,
            "struct_logits": struct_logits,
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded.get("attention_mask"),
        }

    def model_step(self, batch: Any) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        return self._model_step(self._ensure_batch(batch))

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        loss, metrics = self.model_step(batch)
        batch_size = len(self._ensure_batch(batch)["rna_seq"])
        self._update_and_log_metric("train", "loss", metrics["loss"], batch_size, prog_bar=True)
        self._update_and_log_metric("train", "mlm_loss", metrics["mlm_loss"], batch_size)
        self._update_and_log_metric("train", "mlm_acc", metrics["mlm_acc"], batch_size)
        if "struct_loss" in metrics:
            self._update_and_log_metric("train", "struct_loss", metrics["struct_loss"], batch_size)
        if "struct_acc" in metrics:
            self._update_and_log_metric("train", "struct_acc", metrics["struct_acc"], batch_size)
        if "binding_score_loss" in metrics:
            self._update_and_log_metric("train", "binding_score_loss", metrics["binding_score_loss"], batch_size)
        if "binding_score_pred" in metrics and "binding_score_target" in metrics:
            self.train_binding_score_pearsonr(metrics["binding_score_pred"], metrics["binding_score_target"])
            self.log(
                "train/binding_score_pearsonr",
                self.train_binding_score_pearsonr,
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )
        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> None:
        _, metrics = self.model_step(batch)
        batch_size = len(self._ensure_batch(batch)["rna_seq"])
        self._update_and_log_metric("val", "loss", metrics["loss"], batch_size, prog_bar=True)
        self._update_and_log_metric("val", "mlm_loss", metrics["mlm_loss"], batch_size)
        self._update_and_log_metric("val", "mlm_acc", metrics["mlm_acc"], batch_size)
        if "struct_loss" in metrics:
            self._update_and_log_metric("val", "struct_loss", metrics["struct_loss"], batch_size)
        if "struct_acc" in metrics:
            self._update_and_log_metric("val", "struct_acc", metrics["struct_acc"], batch_size)
        if "binding_score_loss" in metrics:
            self._update_and_log_metric("val", "binding_score_loss", metrics["binding_score_loss"], batch_size)
        if "binding_score_pred" in metrics and "binding_score_target" in metrics:
            self.val_binding_score_pearsonr(metrics["binding_score_pred"], metrics["binding_score_target"])
            self.log(
                "val/binding_score_pearsonr",
                self.val_binding_score_pearsonr,
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )

    def test_step(self, batch: Any, batch_idx: int) -> None:
        _, metrics = self.model_step(batch)
        batch_size = len(self._ensure_batch(batch)["rna_seq"])
        self._update_and_log_metric("test", "loss", metrics["loss"], batch_size, prog_bar=True)
        self._update_and_log_metric("test", "mlm_loss", metrics["mlm_loss"], batch_size)
        self._update_and_log_metric("test", "mlm_acc", metrics["mlm_acc"], batch_size)
        if "struct_loss" in metrics:
            self._update_and_log_metric("test", "struct_loss", metrics["struct_loss"], batch_size)
        if "struct_acc" in metrics:
            self._update_and_log_metric("test", "struct_acc", metrics["struct_acc"], batch_size)
        if "binding_score_loss" in metrics:
            self._update_and_log_metric("test", "binding_score_loss", metrics["binding_score_loss"], batch_size)
        if "binding_score_pred" in metrics and "binding_score_target" in metrics:
            self.test_binding_score_pearsonr(metrics["binding_score_pred"], metrics["binding_score_target"])
            self.log(
                "test/binding_score_pearsonr",
                self.test_binding_score_pearsonr,
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )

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

