'''
为蛋白质序列和RNA序列预计算嵌入特征，避免每次训练都重复计算。
emb_dict将序列映射到嵌入特征，保存在dataset中以供训练时直接使用。
'''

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


class RNAEmbedder:
    def __init__(self, name: str, path: str, device: str = "cuda:0") -> None:

        self.name = name

        if name == "rnafm":
            from multimolecule import RnaTokenizer, RnaFmModel
        
            self.rna_tokenizer = RnaTokenizer.from_pretrained(path)
            self.model = RnaFmModel.from_pretrained(path)
        
        self.device = torch.device(device)
        self.model.eval()  # 设置为评估模式
        self.model.to(self.device)

    def embed(self, sequence: str) -> torch.Tensor:
        """Embed a batch of RNA sequences into feature tensors.

        Args:
            sequence: A string of RNA letters, e.g. "AUGCUAGCUAGC".

        Returns:
            Tensor of shape (L, D) where L is sequence length, and D is embedding dimension.
        """
        rna_inputs = self.rna_tokenizer(sequence, return_tensors="pt")
        rna_inputs = {k: v.to(self.device) for k, v in rna_inputs.items()}
        with torch.no_grad():
            rna_outputs = self.model(**rna_inputs)
        rna_emb = rna_outputs.last_hidden_state[0, :, :].cpu()  # (L, D)
        return rna_emb

@torch.no_grad()
def compute_rna_embedding(rna_dict: dict, embedder: RNAEmbedder) -> dict:
    rna_emb_dict = {}
    for key, rna_seq in rna_dict.items():
        rna_emb = embedder.embed(rna_seq)
        rna_emb_dict[rna_seq] = rna_emb
    
    return rna_emb_dict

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

def extract_sequences_from_dataset(dataset: dict) -> tuple[dict, dict]:
    # 唯一蛋白序列
    protein_dict = {}
    protein_cnt = {}
    protein_source_dict = {}
    protein_split_dict = {}
    # 唯一RNA序列
    rna_set = set()  # 用于去重RNA序列
    rna_cnt = {}
    rna_source_dict = {}
    rna_split_dict = {}
    # 唯一蛋白ID
    protein_id_to_seqs = {}
    protein_id_to_sources = {}
    protein_id_to_split = {}
    protein_to_rna_list = {}
    protein_id_to_rna_list = {}
    protein_id_cnt = {}

    for split in ["train", "val"]:
        for item in dataset[split]:
            protein_ids_str = item["Uniprot ID"].strip()  # 去除前后空格
            protein_ids = [pid.strip() for pid in protein_ids_str.split(",")] if protein_ids_str else []
            pdb = item["PDB"]
            protein_chain_id = item["protein_chain_id"]
            rna_chain_id = item["rna_chain_id"]
            protein_seq = item["protein_seq"]
            rna_seq = item["rna_seq"]
            protein_source = f"{pdb}_{protein_chain_id}"
            rna_source = f"{pdb}_{rna_chain_id}"

            if split == "train":
                protein_split_dict[protein_seq] = "train"
                for protein_id in protein_ids:
                    protein_id_to_split[protein_id] = "train"
            else:
                if protein_seq not in protein_split_dict:
                    protein_split_dict[protein_seq] = "val"
                for protein_id in protein_ids:
                    if protein_id not in protein_id_to_split:
                        protein_id_to_split[protein_id] = "val"
            
            if protein_seq not in protein_dict:
                protein_dict[protein_seq] = []
                protein_cnt[protein_seq] = 0
                protein_source_dict[protein_seq] = []
                protein_to_rna_list[protein_seq] = []
            protein_cnt[protein_seq] += 1
            protein_to_rna_list[protein_seq].append(rna_seq)
            protein_dict[protein_seq].extend(protein_ids)
            if protein_source not in protein_source_dict[protein_seq]:
                protein_source_dict[protein_seq].append(protein_source)
            
            if protein_ids:
                for protein_id in protein_ids:
                    if protein_id not in protein_id_to_seqs:
                        protein_id_to_seqs[protein_id] = []
                        protein_id_to_sources[protein_id] = []
                        protein_id_to_rna_list[protein_id] = []
                        protein_id_cnt[protein_id] = 0
                    protein_id_to_seqs[protein_id].append(protein_seq)
                    if protein_source not in protein_id_to_sources[protein_id]:
                        protein_id_to_sources[protein_id].append(protein_source)
                    protein_id_to_rna_list[protein_id].append(rna_seq)
                    protein_id_cnt[protein_id] += 1
            rna_seq = item["rna_seq"]

            rna_source = f"{pdb}_{rna_chain_id}"
            rna_set.add(rna_seq)
            rna_cnt[rna_seq] = rna_cnt.get(rna_seq, 0) + 1
            rna_source_dict[rna_seq] = rna_source_dict.get(rna_seq, []) + [rna_source]
            if split == "train":
                rna_split_dict[rna_seq] = "train"
            else:
                if rna_seq not in rna_split_dict:
                    rna_split_dict[rna_seq] = "val"
            
    # rna 从短到长排序后编号
    rna_dict = {f"rna_{i}": seq for i, seq in enumerate(sorted(rna_set, key=len))}
    return protein_dict, protein_cnt, protein_source_dict, protein_split_dict, protein_id_to_seqs, protein_id_to_sources, protein_to_rna_list, protein_id_to_rna_list, protein_id_cnt, protein_id_to_split, rna_dict, rna_cnt, rna_source_dict, rna_split_dict

def main():
    fix_random_seed(42)

    dataset_path = Path("/data0/xiaozhenran/project/RBP_RNADesign_StructLM/logs/gnn_train/runs/2026-05-28_19-41-36/checkpoints/extract_struct_token_labels/seed42/K64/PRI30k_dataset_with_struct_token_labels_with_norm_binding_score.pt")
    dataset = torch.load(dataset_path, mmap=True, weights_only=False)

    protein_dict, protein_cnt, protein_source_dict, protein_split_dict, protein_id_to_seqs, protein_id_to_sources, protein_to_rna_list, protein_id_to_rna_list, protein_id_cnt, protein_id_to_split, rna_dict, rna_cnt, rna_source_dict, rna_split_dict = extract_sequences_from_dataset(dataset)

    save_dir = dataset_path.parent / "dataset_for_stage2"
    save_dir.mkdir(parents=True, exist_ok=True)

    # 将字典保存为csv文件
    protein_csv_path = save_dir / "unique_proteins.csv"
    rna_csv_path = save_dir / "unique_rnas.csv"
    uniprot_id_protein_csv_path = save_dir / "uniprot_id_to_one_protein.csv"
    
    protein_df = pd.DataFrame(list(protein_dict.items()), columns=["protein_seq", "Uniprot ID"])
    protein_df["count"] = protein_df["protein_seq"].map(protein_cnt)
    protein_df["sources"] = protein_df["protein_seq"].map(protein_source_dict)
    protein_df["split"] = protein_df["protein_seq"].map(protein_split_dict)
    # 按长度排序后保存，包含id、序列和频次列
    protein_df["seq_length"] = protein_df["protein_seq"].apply(len)
    
    # 绘制长度分布图
    plt.figure(figsize=(10, 6))
    plt.hist(protein_df["seq_length"], bins=50, color='skyblue', edgecolor='black')
    plt.title("Distribution of Protein Sequence Lengths")
    plt.xlabel("Sequence Length")
    plt.ylabel("Frequency")
    plt.grid(axis='y', alpha=0.75)
    plt.savefig(save_dir / "protein_seq_length_distribution.png")
    print("Protein sequence length distribution plot saved to:", save_dir / "protein_seq_length_distribution.png")
    plt.close()

    protein_df = protein_df.sort_values("seq_length").drop(columns=["seq_length"])
    protein_df.to_csv(protein_csv_path, index=False)
    print(f"{len(protein_df)} unique protein sequences saved to:", protein_csv_path)

    # 为每个protein_id只保留一个蛋白序列（如果有多个）
    # 1. 保留出现次数最多的 2. 如果次数相同，保留X较少的 3. 如果仍然相同，保留较长的
    uniprot_id_to_protein_seq = {}
    for protein_id, seqs in protein_id_to_seqs.items():
        if len(seqs) == 1:
            uniprot_id_to_protein_seq[protein_id] = seqs[0]
        else:
            seq_counts = [protein_cnt[seq] for seq in seqs]
            max_count = max(seq_counts)
            candidates = [seq for seq, count in zip(seqs, seq_counts) if count == max_count]
            if len(candidates) == 1:
                uniprot_id_to_protein_seq[protein_id] = candidates[0]
            else:
                x_counts = [seq.count("X") for seq in candidates]
                min_x_count = min(x_counts)
                candidates = [seq for seq, x_count in zip(candidates, x_counts) if x_count == min_x_count]
                if len(candidates) == 1:
                    uniprot_id_to_protein_seq[protein_id] = candidates[0]
                else:
                    candidates.sort(key=len, reverse=True)
                    uniprot_id_to_protein_seq[protein_id] = candidates[0]

    uniprot_id_protein_df = pd.DataFrame(list(uniprot_id_to_protein_seq.items()), columns=["Uniprot ID", "protein_seq"])
    
    uniprot_id_protein_df["count"] = uniprot_id_protein_df["Uniprot ID"].map(protein_id_cnt)
    uniprot_id_protein_df["sources"] = uniprot_id_protein_df["Uniprot ID"].map(protein_id_to_sources)
    uniprot_id_protein_df["split"] = uniprot_id_protein_df["Uniprot ID"].map(protein_id_to_split)
    uniprot_id_protein_df["seq_length"] = uniprot_id_protein_df["protein_seq"].apply(len)
    uniprot_id_protein_df = uniprot_id_protein_df.sort_values("seq_length").drop(columns=["seq_length"])
    uniprot_id_protein_df.to_csv(uniprot_id_protein_csv_path, index=False)
    print(f"{len(uniprot_id_protein_df)} unique Uniprot ID - protein sequence saved to:", uniprot_id_protein_csv_path)

    # rna
    rna_df = pd.DataFrame(list(rna_dict.items()), columns=["rna_id", "rna_seq"])
    rna_df["count"] = rna_df["rna_seq"].map(rna_cnt)
    rna_df["sources"] = rna_df["rna_seq"].map(rna_source_dict)
    rna_df["split"] = rna_df["rna_seq"].map(rna_split_dict)
    rna_df["seq_length"] = rna_df["rna_seq"].apply(len)
    # 绘制长度分布图
    plt.figure(figsize=(10, 6))
    plt.hist(rna_df["seq_length"], bins=50, color='lightcoral', edgecolor='black')
    plt.title("Distribution of RNA Sequence Lengths")
    plt.xlabel("Sequence Length")
    plt.ylabel("Frequency")
    plt.grid(axis='y', alpha=0.75)
    plt.savefig(save_dir / "rna_seq_length_distribution.png")
    print("RNA sequence length distribution plot saved to:", save_dir / "rna_seq_length_distribution.png")
    plt.close()

    rna_df = rna_df.sort_values("seq_length").drop(columns=["seq_length"])
    rna_df.to_csv(rna_csv_path, index=False)
    print(f"{len(rna_df)} unique RNA sequences saved to:", rna_csv_path)

    # 计算嵌入
    protein_embedder = ProteinEmbedder(name="esm2_t33_650M_UR50D", device="cuda:7")
    # rna_embedder = RNAEmbedder(name="rnafm", path="/data0/xiaozhenran/project/pretrain_modules/rnafm", device="cuda:1")

    protein_emb_dict, protein_emb_cls_dict, protein_emb_avg_dict = compute_protein_embedding(protein_dict, protein_embedder)
    # rna_emb_dict = compute_rna_embedding(rna_dict, rna_embedder)

    # 保存emb_dict为pt文件
    emb_save_dir = save_dir / "embeddings"
    emb_save_dir.mkdir(parents=True, exist_ok=True)
    torch.save(protein_emb_cls_dict, emb_save_dir / f"protein_emb_cls_{protein_embedder.name}.pt")
    torch.save(protein_emb_dict, emb_save_dir / f"protein_emb_{protein_embedder.name}.pt")
    torch.save(protein_emb_avg_dict, emb_save_dir / f"protein_emb_avg_{protein_embedder.name}.pt")
    # torch.save(rna_emb_dict, emb_save_dir / f"rna_emb_{rna_embedder.name}.pt")
    print("Protein embeddings saved to:", emb_save_dir)

    # 加入到dataset里
    protein_to_rna_list = {}
    protein_id_to_rna_list = {}
    for split in ["train", "val"]:
        for item in tqdm(dataset[split], desc=f"Processing {split} set"):
            protein_seq = item["protein_seq"]
            protein_id = item["Uniprot ID"]
            rna_seq = item["rna_seq"]
            if split == "train":
                if protein_seq not in protein_to_rna_list:
                    protein_to_rna_list[protein_seq] = []
                protein_to_rna_list[protein_seq].append(rna_seq)
                if protein_id not in protein_id_to_rna_list:
                    protein_id_to_rna_list[protein_id] = []
                protein_id_to_rna_list[protein_id].append(rna_seq)
            else:
                # 评估集中的蛋白记录在此字典中，但不添加RNA序列
                if protein_seq not in protein_to_rna_list:
                    protein_to_rna_list[protein_seq] = []
                if protein_id not in protein_id_to_rna_list:
                    protein_id_to_rna_list[protein_id] = []

            item["pro_emb"] = protein_emb_dict[protein_seq]
            item["pro_cls_emb"] = protein_emb_cls_dict[protein_seq]
            item["pro_avg_emb"] = protein_emb_avg_dict[protein_seq]
            # item["rna_emb"] = rna_emb_dict[rna_seq]
    
    # 保存新的dataset
    new_dataset_dir = save_dir / "with_precomputed_embeddings"
    new_dataset_dir.mkdir(parents=True, exist_ok=True)
    new_dataset_path = new_dataset_dir / f"{dataset_path.stem}({protein_embedder.name}).pt"
    torch.save(dataset, new_dataset_path)
    print("Dataset with precomputed embeddings saved to:", new_dataset_path)

    # 构造sample用的protein_record
    sample_records = []
    for idx, row in tqdm(protein_df.iterrows(), total=len(protein_df), desc="Constructing sample protein records"):
        protein_id = row["Uniprot ID"]
        protein_source = row["sources"]
        protein_seq = row["protein_seq"]
        pro_emb = protein_emb_dict[protein_seq]
        pro_cls_emb = protein_emb_cls_dict[protein_seq]
        pro_avg_emb = protein_emb_avg_dict[protein_seq]
        rna_list = protein_to_rna_list.get(protein_seq, [])
        sample_records.append({
            "protein_id": protein_id,
            "protein_source": protein_source,
            "protein_seq": protein_seq,
            "pro_emb": pro_emb,
            "pro_cls_emb": pro_cls_emb,
            "pro_avg_emb": pro_avg_emb,
            "rna_list": rna_list,
        })
    sample_dataset = {'sample': sample_records}
    sample_dataset_save_dir = dataset_path.parent / "for_sample"
    sample_dataset_save_dir.mkdir(parents=True, exist_ok=True)
    sample_dataset_path = sample_dataset_save_dir / f"sample_protein_records({protein_embedder.name}).pt"
    torch.save(sample_dataset, sample_dataset_path)
    print("Sample protein records dataset saved to:", sample_dataset_path)

    
    # 构造sample用的唯一Uniprot ID对应的蛋白记录
    sample_records_specific = []
    for protein_id, protein_seq in tqdm(uniprot_id_to_protein_seq.items(), total=len(uniprot_id_to_protein_seq), desc="Constructing sample protein records with specific Uniprot IDs"):
        pro_emb = protein_emb_dict[protein_seq]
        pro_cls_emb = protein_emb_cls_dict[protein_seq]
        pro_avg_emb = protein_emb_avg_dict[protein_seq]
        protein_source = protein_id_to_sources[protein_id]
        rna_list = protein_id_to_rna_list.get(protein_id, [])
        sample_records_specific.append({
            "protein_id": protein_id,
            "protein_source": protein_source,
            "protein_seq": protein_seq,
            "pro_emb": pro_emb,
            "pro_cls_emb": pro_cls_emb,
            "pro_avg_emb": pro_avg_emb,
            "rna_list": rna_list,
        })
    sample_dataset_specific = {'sample': sample_records_specific}
    sample_dataset_specific_save_path = sample_dataset_save_dir / f"sample_protein_records_each_for_uniprot_id({protein_embedder.name}).pt"
    torch.save(sample_dataset_specific, sample_dataset_specific_save_path)
    print("Sample protein records with specific Uniprot IDs dataset saved to:", sample_dataset_specific_save_path)


    # 构造sample用的指定Uniprot ID的蛋白记录
    uniprot_ids = uniprot_ids = [ "Q9UL18", "Q9UKV8", "Q6P6C2", "Q15717", "P09651", "P22626", "O75525", "Q4G0J3", "Q9H9Z2", "Q9NR56", "P11940", "Q15366", "Q14671", "Q8TB72", "Q96PU8", "Q9NWB1", "P52756", "Q9NW64", "Q9BTD8", "Q12874", "O75533", "P23246", "P08621", "P09012", "Q01130", "Q9H6E5", "P26368", "P67809", "Q9Y2T7" ]
    sample_records_specific_uniprot = []
    for record in tqdm(sample_records_specific, desc="Constructing sample protein records with specific Uniprot IDs"):
        protein_id = record["protein_id"]
        if protein_id in uniprot_ids:
            sample_records_specific_uniprot.append(record)
    sample_dataset_specific_uniprot = {'sample': sample_records_specific_uniprot}
    sample_dataset_specific_uniprot_save_path = sample_dataset_save_dir / f"sample_protein_records_deepclip({protein_embedder.name}).pt"
    torch.save(sample_dataset_specific_uniprot, sample_dataset_specific_uniprot_save_path)
    print("Sample protein records with", len(sample_records_specific_uniprot), "specific Uniprot IDs dataset saved to:", sample_dataset_specific_uniprot_save_path)

if __name__ == "__main__":
    main()