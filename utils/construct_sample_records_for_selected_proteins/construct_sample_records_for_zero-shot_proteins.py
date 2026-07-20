import torch
from pathlib import Path
import pandas as pd
import pickle
import os
import random
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt

def fix_random_seed(seed=42):
    # fix random seeds
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.enabled = False

class ProteinEmbedder:
    def __init__(self, name: str = "esm2_t33_650M_UR50D", path: str = None, device: str = "cuda:2") -> None:
        
        self.name = name

        if 'esm' or 'ism' in name.lower():
            try:
                import esm
            except ImportError as e:
                raise ImportError("ESM library is required for ProteinEmbedder. Please install it with `pip install fair-esm`.") from e

        if name == "esm2_t33_650M_UR50D":
            _, self.alphabet = esm.pretrained.esm2_t33_650M_UR50D()
            self.batch_converter = self.alphabet.get_batch_converter()
            self.model, _ = esm.pretrained.esm2_t33_650M_UR50D()
        elif name == "ism_t33_650M_uc30pdb":
            _, self.alphabet = esm.pretrained.esm2_t33_650M_UR50D()
            self.batch_converter = self.alphabet.get_batch_converter()
            self.model, _ = esm.pretrained.esm2_t33_650M_UR50D()

            ckpt = torch.load(path)
            self.model.load_state_dict(ckpt)
        else:
            raise ValueError(f"Unsupported model name: {name}")

        self.model.eval()  # 设置为评估模式
        self.device = torch.device(device)
        self.model.to(self.device)

    def embed(self, sequence: str) -> torch.Tensor:
        """Embed a protein sequences into feature tensors.

        Args:
            sequence: A string of amino acid letters, e.g. "MKTIIALSYIFCLVFADYKDDDDK".

        Returns:
            Tensor of shape (L+2, D) where L is max sequence length, and D is embedding dimension.
        """
        batch_labels = ["protein"]
        batch_strs = [sequence]
        batch_tokens = self.batch_converter(list(zip(batch_labels, batch_strs)))[2]  # (1, L+2)
        with torch.no_grad():
            batch_tokens = batch_tokens.to(self.device)
            results = self.model(batch_tokens, repr_layers=[33], return_contacts=False)
        token_embeddings = results["representations"][33][0].cpu()  # (L+2, D)
        cls_token_embedding = token_embeddings[0].cpu()  # (D,)
        average_token_embedding = token_embeddings[1:-1].mean(dim=0)  # (D,)
        return token_embeddings, cls_token_embedding, average_token_embedding


@torch.no_grad()
def compute_protein_embedding(protein_dict: dict, embedder: ProteinEmbedder) -> dict:
    protein_emb_dict = {}
    protein_emb_cls_dict = {}
    protein_emb_avg_dict = {}
    for protein_seq, _ in tqdm(protein_dict.items(), total=len(protein_dict), desc="Computing protein embeddings"):
        token_emb, cls_emb, avg_emb = embedder.embed(protein_seq)
        protein_emb_dict[protein_seq] = token_emb
        protein_emb_cls_dict[protein_seq] = cls_emb
        protein_emb_avg_dict[protein_seq] = avg_emb

    return protein_emb_dict, protein_emb_cls_dict, protein_emb_avg_dict

def main():
    fix_random_seed(42)

    protein_dict = {
        'MKTIIALSYIFCLVFADYKDDDDK': 'P12345'
        # Add more protein sequences and their corresponding IDs here
    }

    print(f"Initialized ProteinEmbedder...")
    protein_embedder = ProteinEmbedder(name="esm2_t33_650M_UR50D", device="cuda:2")
    print(f"ProteinEmbedder initialized with model: {protein_embedder.name} on device: {protein_embedder.device}")

    print(f"Computing embeddings for {len(protein_dict)} proteins...")
    protein_emb_dict, protein_emb_cls_dict, protein_emb_avg_dict = compute_protein_embedding(protein_dict, protein_embedder)
    
    protein_emb_save_dir = Path(proteins_csv).parent / f"precomputed_protein_embeddings" / f"{protein_embedder.name}"
    protein_emb_save_dir.mkdir(parents=True, exist_ok=True)

    protein_emb_dict_path = protein_emb_save_dir / "protein_emb_dict.pt"
    protein_emb_cls_dict_path = protein_emb_save_dir / "protein_emb_cls_dict.pt"
    protein_emb_avg_dict_path = protein_emb_save_dir / "protein_emb_avg_dict.pt"

    torch.save(protein_emb_dict, protein_emb_dict_path)
    torch.save(protein_emb_cls_dict, protein_emb_cls_dict_path)
    torch.save(protein_emb_avg_dict, protein_emb_avg_dict_path)
    print(f"Protein embeddings saved to: {protein_emb_save_dir}")

    # 构造sample用的protein_record
    sample_records = []
    for seq, id in tqdm(protein_dict.items(), total=len(protein_dict), desc="Constructing sample protein records"):
        protein_id = id
        protein_seq = seq
        pro_emb = protein_emb_dict[protein_seq]
        pro_cls_emb = protein_emb_cls_dict[protein_seq]
        pro_avg_emb = protein_emb_avg_dict[protein_seq]
        sample_records.append({
            "protein_id": protein_id,
            "protein_source": [],
            "protein_seq": protein_seq,
            "pro_emb": pro_emb,
            "pro_cls_emb": pro_cls_emb,
            "pro_avg_emb": pro_avg_emb,
            "rna_list": [],
        })
    sample_dataset = {'sample': sample_records}

    output_dir = Path("path/to/output/directory")  # Replace with your desired output directory
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_dataset_save_dir = output_dir / "for_sample"
    sample_dataset_save_dir.mkdir(parents=True, exist_ok=True)
    sample_dataset_path = sample_dataset_save_dir / f"sample_protein_records({protein_embedder.name}).pt"
    torch.save(sample_dataset, sample_dataset_path)
    print("Sample protein records dataset saved to:", sample_dataset_path)

if __name__ == "__main__":
    main()