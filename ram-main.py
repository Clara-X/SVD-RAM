import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from checkpoint_reconstruction import (
    SAFE_TENSORS_METADATA,
    WEIGHT_INDEX_NAME,
    SafeTensorReader,
    copy_support_files,
    group_tensors_by_shard,
    read_weight_index,
    save_file,
    write_weight_index,
)


def resolve_model_path(model_path: str) -> str:
    path = Path(model_path).expanduser()
    if not path.is_dir():
        return model_path

    if (path / WEIGHT_INDEX_NAME).exists() or (path / "config.json").exists():
        return str(path)

    snapshots_dir = path / "snapshots"
    refs_main = path / "refs" / "main"
    if not snapshots_dir.is_dir():
        return str(path)

    snapshot_path = None
    if refs_main.exists():
        commit_hash = refs_main.read_text(encoding="utf-8").strip()
        candidate = snapshots_dir / commit_hash
        if candidate.is_dir():
            snapshot_path = candidate

    if snapshot_path is None:
        candidates = [item for item in snapshots_dir.iterdir() if item.is_dir()]
        if candidates:
            candidates.sort(key=lambda item: item.stat().st_mtime, reverse=True)
            snapshot_path = candidates[0]

    if snapshot_path is None:
        return str(path)

    print(f"[Path] Resolved HF cache root {path} -> {snapshot_path}")
    return str(snapshot_path)

def ensure_tokenizer_downloaded(model_path, cache_dir="./cache"):
    resolved_model_path = resolve_model_path(model_path)
    print(f"[Tokenizer] Downloading / loading tokenizer for: {model_path}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(
            resolved_model_path,
            local_files_only=os.path.isdir(resolved_model_path),
        )
    except Exception as exc:
        print(f"[Tokenizer] Fast tokenizer load failed ({exc}); retrying with use_fast=False ...")
        tokenizer = AutoTokenizer.from_pretrained(
            resolved_model_path,
            use_fast=False,
            local_files_only=os.path.isdir(resolved_model_path),
        )
 
    if os.path.isdir(resolved_model_path):
        tokenizer.save_pretrained(resolved_model_path)
        print(f"[Tokenizer] Saved tokenizer files into local dir: {resolved_model_path}")
    else:
        print(f"[Tokenizer] Tokenizer cached under: {cache_dir}")

    return tokenizer

def load_state_dict(model_path, device="cpu"):
    resolved_model_path = resolve_model_path(model_path)
    ensure_tokenizer_downloaded(resolved_model_path, cache_dir="./cache")
    model = AutoModelForCausalLM.from_pretrained(
        resolved_model_path,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        local_files_only=os.path.isdir(resolved_model_path),
    )
    sd = {k: v.detach().to(device) for k, v in model.state_dict().items()}
    del model
    return sd


def is_local_safetensors_checkpoint(model_path: str) -> bool:
    resolved_model_path = resolve_model_path(model_path)
    return os.path.isdir(resolved_model_path) and os.path.exists(os.path.join(resolved_model_path, WEIGHT_INDEX_NAME))

def compute_overlap_stats_elementwise_n(base_sd, task_sds, threshold=1e-5):
    n = len(task_sds)
    assert n >= 1, "task_sds at least one model"

    common_keys = set(base_sd.keys())
    for sd in task_sds:
        common_keys &= set(sd.keys())

    counters = []
    for _ in range(n):
        counters.append({
            "total": 0,                           
            "total_elems": 0,                   
            "overlap_counts": [0 for _ in range(n)],
        })

    for name in common_keys:
        base = base_sd[name]
        tensors = [sd[name] for sd in task_sds]

        m_list = [(t - base).abs() > threshold for t in tensors]
        sum_mask = torch.stack(m_list, dim=0).sum(dim=0)
        num_elems_param = base.numel()

        for i in range(n):
            m_i = m_list[i]
            counters[i]["total_elems"] += num_elems_param

            num_changed_i = m_i.sum().item()
            counters[i]["total"] += num_changed_i

            if num_changed_i == 0:
                continue

            for k in range(n):
                target_total_models = k + 1
                mask_k = m_i & (sum_mask == target_total_models)
                counters[i]["overlap_counts"][k] += mask_k.sum().item()

    results = []
    for i in range(n):
        total = counters[i]["total"]
        total_elems = counters[i]["total_elems"]
        overlap_counts = counters[i]["overlap_counts"]

        if total == 0:
            overlap_pcts = [0.0 for _ in range(n)]
        else:
            overlap_pcts = [c / total * 100.0 for c in overlap_counts]

        results.append({
            "total_changed_elems": total,
            "total_elems": total_elems,
            "overlap_counts": overlap_counts,
            "overlap_pcts": overlap_pcts,
        })

    return results

def compute_task_vectors(base_sd, task_sds):
    task_vecs = []
    common_keys = set(base_sd.keys())
    for sd in task_sds:
        common_keys &= set(sd.keys())

    for sd in task_sds:
        tv = {}
        for k in common_keys:
            tv[k] = sd[k] - base_sd[k]
        task_vecs.append(tv)

    return task_vecs


def merge_elementwise_ties_for_param(
    diffs: torch.Tensor,
    threshold: float = 1e-5,
    param_value_mask_rate: float = 0.9,
    scaling_coefficient: float = 1.0,
) -> torch.Tensor:
    n = diffs.shape[0]
    change_mask = (diffs.abs() > threshold)
    change_mask_f = change_mask.float()
    count = change_mask_f.sum(dim=0)
    overlap_mask = (count >= 2)

    sum_diff = (diffs * change_mask_f).sum(dim=0)
    denom = torch.clamp(count, min=1.0)
    avg_diff = sum_diff / denom
    diff_final = torch.where(count > 0, avg_diff, torch.zeros_like(avg_diff))

    if not overlap_mask.any():
        return diff_final

    diffs_flat = diffs.reshape(n, -1)
    change_mask_flat = change_mask.reshape(n, -1)
    overlap_flat = overlap_mask.reshape(-1)

    overlap_indices = overlap_flat.nonzero(as_tuple=False).squeeze(-1)
    if overlap_indices.numel() == 0:
        return diff_final

    overlap_diffs = diffs_flat[:, overlap_indices]
    overlap_change = change_mask_flat[:, overlap_indices].float()
    overlap_diffs = overlap_diffs * overlap_change

    if param_value_mask_rate > 0.0:
        num_models, width = overlap_diffs.shape
        num_mask = int(width * param_value_mask_rate)
        if num_mask > 0:
            abs_val = overlap_diffs.abs()
            kth_values, _ = abs_val.kthvalue(k=num_mask, dim=1, keepdim=True)
            overlap_diffs = overlap_diffs * (abs_val >= kth_values)

    if (overlap_diffs != 0).sum() == 0:
        return diff_final

    pos_mass = torch.clamp(overlap_diffs, min=0).sum(dim=0)
    neg_mass = torch.clamp(-overlap_diffs, min=0).sum(dim=0)
    sign_diff = pos_mass - neg_mass
    gamma_m = torch.sign(sign_diff).unsqueeze(0)

    preserve_mask = (
        ((gamma_m > 0) & (overlap_diffs > 0)) |
        ((gamma_m < 0) & (overlap_diffs < 0))
    )

    preserved = overlap_diffs * preserve_mask
    counts = (preserved != 0).sum(dim=0).float()
    sum_preserved = preserved.sum(dim=0)
    merged_overlap = sum_preserved / torch.clamp(counts, min=1.0)
    merged_overlap = scaling_coefficient * merged_overlap

    diff_final_flat = diff_final.reshape(-1)
    diff_final_flat[overlap_indices] = merged_overlap
    return diff_final_flat.view_as(diff_final)


def should_apply_svd_merge(param_name: str, param_tensor: torch.Tensor) -> bool:
    if param_tensor.ndim != 2 or not torch.is_floating_point(param_tensor):
        return False
    if min(param_tensor.shape) < 2:
        return False

    lowered = param_name.lower()
    if "embed" in lowered or "embedding" in lowered:
        return False
    if "lm_head" in lowered:
        return False
    return True


def select_rank_by_energy(
    singular_values: torch.Tensor,
    energy_threshold: float,
    max_rank: int,
) -> int:
    if singular_values.numel() == 0 or max_rank <= 0:
        return 0

    singular_values = singular_values[:max_rank]
    total_energy = singular_values.square().sum().item()
    if total_energy <= 0.0:
        return 0

    cumulative = torch.cumsum(singular_values.square(), dim=0) / total_energy
    rank = int((cumulative < energy_threshold).sum().item()) + 1
    rank = max(1, rank)
    rank = min(rank, singular_values.numel(), max_rank)
    return rank


def build_low_rank_atoms(
    delta: torch.Tensor,
    agent_idx: int,
    svd_energy: float,
    svd_max_rank: int,
    svd_oversample: int,
    svd_niter: int,
):
    delta_fp32 = delta.to(dtype=torch.float32)
    delta_norm = torch.linalg.norm(delta_fp32).item()
    stats = {
        "agent_idx": agent_idx,
        "delta_norm": delta_norm,
        "effective_rank": 0,
        "retained_energy_ratio": 0.0,
        "residual_ratio": 0.0,
        "svd_q": 0,
    }

    if delta_norm == 0.0:
        return [], stats

    min_dim = min(delta_fp32.shape)
    q = min(min_dim, max(1, svd_max_rank + svd_oversample))
    stats["svd_q"] = q

    with torch.inference_mode():
        left, singular_values, right = torch.svd_lowrank(delta_fp32, q=q, niter=svd_niter)

    keep_rank = select_rank_by_energy(singular_values, svd_energy, svd_max_rank)
    if keep_rank == 0:
        return [], stats

    left = left[:, :keep_rank].contiguous()
    singular_values = singular_values[:keep_rank].contiguous()
    right = right[:, :keep_rank].contiguous()
    approx = (left * singular_values) @ right.transpose(0, 1)

    total_energy = delta_fp32.square().sum().item()
    approx_energy = approx.square().sum().item()
    residual_energy = (delta_fp32 - approx).square().sum().item()

    stats["effective_rank"] = keep_rank
    stats["retained_energy_ratio"] = 0.0 if total_energy <= 0.0 else approx_energy / total_energy
    stats["residual_ratio"] = 0.0 if total_energy <= 0.0 else residual_energy / total_energy

    atoms = []
    for atom_idx in range(keep_rank):
        sigma = float(singular_values[atom_idx].item())
        atoms.append({
            "agent_idx": agent_idx,
            "atom_idx": atom_idx,
            "u": left[:, atom_idx].clone(),
            "v": right[:, atom_idx].clone(),
            "sigma": sigma,
            "energy": sigma * sigma,
        })

    return atoms, stats


def atom_to_matrix(atom: dict) -> torch.Tensor:
    return torch.outer(atom["u"], atom["v"]) * atom["sigma"]


def compute_atom_similarity(atom_a: dict, atom_b: dict):
    left_dot = float(torch.dot(atom_a["u"], atom_b["u"]).item())
    right_dot = float(torch.dot(atom_a["v"], atom_b["v"]).item())
    signed_similarity = left_dot * right_dot
    abs_similarity = abs(signed_similarity)
    left_angle = math.degrees(math.acos(max(-1.0, min(1.0, abs(left_dot)))))
    right_angle = math.degrees(math.acos(max(-1.0, min(1.0, abs(right_dot)))))
    return abs_similarity, signed_similarity, left_angle, right_angle


def summarize_raw_cross_agent_pairs(atoms, num_agents: int, subspace_sim_threshold: float):
    if num_agents < 2 or len(atoms) < 2:
        return {
            "raw_cross_agent_pair_count": 0,
            "raw_positive_pair_count": 0,
            "raw_threshold_pair_count": 0,
            "raw_abs_similarity_sum": 0.0,
            "raw_mean_abs_similarity": 0.0,
            "raw_max_abs_similarity": 0.0,
            "raw_angle_sum": 0.0,
            "raw_angle_count": 0,
            "raw_mean_angle_deg": 0.0,
        }

    raw_cross_agent_pair_count = 0
    raw_positive_pair_count = 0
    raw_threshold_pair_count = 0
    raw_abs_similarity_sum = 0.0
    raw_max_abs_similarity = 0.0
    raw_angle_sum = 0.0
    raw_angle_count = 0

    for atom_idx, atom in enumerate(atoms):
        for other_atom in atoms[atom_idx + 1:]:
            if atom["agent_idx"] == other_atom["agent_idx"]:
                continue

            abs_similarity, signed_similarity, left_angle, right_angle = compute_atom_similarity(
                atom,
                other_atom,
            )
            raw_cross_agent_pair_count += 1
            raw_abs_similarity_sum += abs_similarity
            raw_max_abs_similarity = max(raw_max_abs_similarity, abs_similarity)
            raw_angle_sum += left_angle + right_angle
            raw_angle_count += 2

            if signed_similarity > 0.0:
                raw_positive_pair_count += 1
                if abs_similarity >= subspace_sim_threshold:
                    raw_threshold_pair_count += 1

    return {
        "raw_cross_agent_pair_count": raw_cross_agent_pair_count,
        "raw_positive_pair_count": raw_positive_pair_count,
        "raw_threshold_pair_count": raw_threshold_pair_count,
        "raw_abs_similarity_sum": raw_abs_similarity_sum,
        "raw_mean_abs_similarity": (
            0.0 if raw_cross_agent_pair_count == 0 else raw_abs_similarity_sum / raw_cross_agent_pair_count
        ),
        "raw_max_abs_similarity": raw_max_abs_similarity,
        "raw_angle_sum": raw_angle_sum,
        "raw_angle_count": raw_angle_count,
        "raw_mean_angle_deg": 0.0 if raw_angle_count == 0 else raw_angle_sum / raw_angle_count,
    }


def collect_positive_cross_agent_similarities(atoms):
    similarities = []
    if len(atoms) < 2:
        return similarities

    for atom_idx, atom in enumerate(atoms):
        for other_atom in atoms[atom_idx + 1:]:
            if atom["agent_idx"] == other_atom["agent_idx"]:
                continue

            abs_similarity, signed_similarity, _, _ = compute_atom_similarity(atom, other_atom)
            if signed_similarity > 0.0:
                similarities.append(abs_similarity)

    return similarities


def compute_effective_subspace_threshold(
    atoms,
    num_agents: int,
    base_threshold: float,
    adaptive_quantile: float,
    adaptive_floor: float,
    adaptive_ceiling: float,
):
    effective_threshold = float(base_threshold)
    similarity_values = collect_positive_cross_agent_similarities(atoms)

    if adaptive_quantile <= 0.0 or num_agents < 2 or not similarity_values:
        return effective_threshold, similarity_values

    quantile = max(0.0, min(1.0, adaptive_quantile))
    floor = max(0.0, min(1.0, adaptive_floor))
    ceiling = max(floor, min(1.0, adaptive_ceiling))
    adaptive_value = float(torch.quantile(torch.tensor(similarity_values, dtype=torch.float32), quantile).item())
    adaptive_value = max(floor, min(ceiling, adaptive_value))
    # Keep explicit CLI threshold as an upper bound so existing threshold sweeps
    # remain meaningful; adaptive mode mainly relaxes overly strict defaults.
    effective_threshold = min(float(base_threshold), adaptive_value)
    return effective_threshold, similarity_values


def cluster_subspace_atoms(
    atoms,
    num_agents: int,
    subspace_sim_threshold: float,
    shared_min_agents: int,
):
    clusters = []
    private_atoms_by_agent = {idx: [] for idx in range(num_agents)}

    for atom in sorted(atoms, key=lambda item: item["energy"], reverse=True):
        best_cluster = None
        best_metrics = None
        best_similarity = subspace_sim_threshold

        for cluster in clusters:
            abs_similarity, signed_similarity, left_angle, right_angle = compute_atom_similarity(
                atom,
                cluster["anchor"],
            )
            if abs_similarity >= subspace_sim_threshold and signed_similarity > 0.0 and abs_similarity > best_similarity:
                best_similarity = abs_similarity
                best_cluster = cluster
                best_metrics = {
                    "abs_similarity": abs_similarity,
                    "signed_similarity": signed_similarity,
                    "left_angle_deg": left_angle,
                    "right_angle_deg": right_angle,
                }

        if best_cluster is None:
            clusters.append({
                "anchor": atom,
                "members": [atom],
                "match_metrics": [],
            })
            continue

        best_cluster["members"].append(atom)
        best_cluster["match_metrics"].append(best_metrics)

    shared_clusters = []
    for cluster in clusters:
        distinct_agents = sorted({member["agent_idx"] for member in cluster["members"]})
        cluster["distinct_agents"] = distinct_agents
        if len(distinct_agents) >= shared_min_agents:
            shared_clusters.append(cluster)
        else:
            for member in cluster["members"]:
                private_atoms_by_agent[member["agent_idx"]].append(member)

    return clusters, shared_clusters, private_atoms_by_agent


def orthonormalize_basis_columns(basis_list):
    columns = [basis for basis in basis_list if basis is not None and basis.numel() > 0]
    if not columns:
        return None
    stacked = torch.cat(columns, dim=1)
    q, _ = torch.linalg.qr(stacked, mode="reduced")
    return q


def project_out_shared_subspace(
    matrix: torch.Tensor,
    left_basis: torch.Tensor | None,
    right_basis: torch.Tensor | None,
) -> torch.Tensor:
    projected = matrix
    if left_basis is not None and left_basis.numel() > 0:
        projected = projected - left_basis @ (left_basis.transpose(0, 1) @ projected)
    if right_basis is not None and right_basis.numel() > 0:
        projected = projected - (projected @ right_basis) @ right_basis.transpose(0, 1)
    return projected


def merge_shared_cluster(
    cluster: dict,
    svd_energy: float,
    svd_max_rank: int,
    svd_oversample: int,
    svd_niter: int,
):
    cluster_matrix = None
    for member in cluster["members"]:
        member_matrix = atom_to_matrix(member)
        cluster_matrix = member_matrix if cluster_matrix is None else cluster_matrix + member_matrix

    if cluster_matrix is None:
        return None, None, None, {
            "distinct_agent_count": 0,
            "member_count": 0,
            "merged_rank": 0,
            "shared_norm": 0.0,
            "mean_abs_similarity": 0.0,
            "mean_angle_deg": 0.0,
        }

    min_dim = min(cluster_matrix.shape)
    rank_cap = max(1, min(svd_max_rank, len(cluster["distinct_agents"])))
    q = min(min_dim, max(1, rank_cap + svd_oversample))

    with torch.inference_mode():
        left, singular_values, right = torch.svd_lowrank(cluster_matrix, q=q, niter=svd_niter)

    keep_rank = select_rank_by_energy(singular_values, svd_energy, rank_cap)
    if keep_rank == 0:
        return None, None, None, {
            "distinct_agent_count": len(cluster["distinct_agents"]),
            "member_count": len(cluster["members"]),
            "merged_rank": 0,
            "shared_norm": 0.0,
            "mean_abs_similarity": 0.0,
            "mean_angle_deg": 0.0,
        }

    left = left[:, :keep_rank].contiguous()
    singular_values = singular_values[:keep_rank].contiguous()
    right = right[:, :keep_rank].contiguous()
    merged_matrix = (left * singular_values) @ right.transpose(0, 1)

    similarities = [metric["abs_similarity"] for metric in cluster["match_metrics"]]
    left_angles = [metric["left_angle_deg"] for metric in cluster["match_metrics"]]
    right_angles = [metric["right_angle_deg"] for metric in cluster["match_metrics"]]
    all_angles = left_angles + right_angles

    cluster_stats = {
        "distinct_agent_count": len(cluster["distinct_agents"]),
        "member_count": len(cluster["members"]),
        "merged_rank": keep_rank,
        "shared_norm": float(torch.linalg.norm(merged_matrix).item()),
        "mean_abs_similarity": 0.0 if not similarities else sum(similarities) / len(similarities),
        "mean_angle_deg": 0.0 if not all_angles else sum(all_angles) / len(all_angles),
    }
    return merged_matrix, left, right, cluster_stats


def compute_shared_cluster_gate(
    merged_matrix: torch.Tensor,
    diffs: torch.Tensor,
    distinct_agents: list[int],
    shared_min_support: float,
):
    denom = float((merged_matrix * merged_matrix).sum().item())
    if denom <= 0.0 or not distinct_agents:
        return 0.0, {
            "support_ratio": 0.0,
            "pos_mass": 0.0,
            "neg_mass": 0.0,
            "consensus_score": 0.0,
            "projection_coeff_mean": 0.0,
            "projection_coeff_std": 0.0,
        }

    coeffs = []
    for agent_idx in distinct_agents:
        coeff = float((diffs[agent_idx] * merged_matrix).sum().item() / denom)
        coeffs.append(coeff)

    if not coeffs:
        return 0.0, {
            "support_ratio": 0.0,
            "pos_mass": 0.0,
            "neg_mass": 0.0,
            "consensus_score": 0.0,
            "projection_coeff_mean": 0.0,
            "projection_coeff_std": 0.0,
        }

    pos_mass = sum(max(value, 0.0) for value in coeffs)
    neg_mass = sum(max(-value, 0.0) for value in coeffs)
    support_ratio = sum(1 for value in coeffs if value > 0.0) / len(coeffs)
    denom_mass = pos_mass + neg_mass + 1e-8
    consensus_score = max(0.0, (pos_mass - neg_mass) / denom_mass)
    if support_ratio < shared_min_support:
        consensus_score = 0.0

    coeff_tensor = torch.tensor(coeffs, dtype=torch.float32)
    gate_stats = {
        "support_ratio": support_ratio,
        "pos_mass": pos_mass,
        "neg_mass": neg_mass,
        "consensus_score": consensus_score,
        "projection_coeff_mean": float(coeff_tensor.mean().item()),
        "projection_coeff_std": float(coeff_tensor.std(unbiased=False).item()),
    }
    return consensus_score, gate_stats


def build_elementwise_fallback_layer_stats(
    diffs: torch.Tensor,
    num_agents: int,
    threshold: float = 1e-5,
    per_agent_stats=None,
):
    merged_diff = merge_elementwise_ties_for_param(diffs, threshold=threshold)
    return merged_diff, {
        "mode": "elementwise_ties_fallback",
        "shape": list(diffs[0].shape),
        "per_agent": [] if per_agent_stats is None else per_agent_stats,
        "cluster_count": 0,
        "shared_cluster_count": 0,
        "shared_atom_count": 0,
        "private_atom_count": 0,
        "shared_rank_total": 0,
        "shared_branch_norm": 0.0,
        "private_branch_norm": 0.0,
        "merged_norm": float(torch.linalg.norm(merged_diff).item()),
        "private_residual_norms": [0.0 for _ in range(num_agents)],
        "mean_abs_similarity": 0.0,
        "mean_angle_deg": 0.0,
        "raw_cross_agent_pair_count": 0,
        "raw_positive_pair_count": 0,
        "raw_threshold_pair_count": 0,
        "raw_abs_similarity_sum": 0.0,
        "raw_mean_abs_similarity": 0.0,
        "raw_max_abs_similarity": 0.0,
        "raw_angle_sum": 0.0,
        "raw_angle_count": 0,
        "raw_mean_angle_deg": 0.0,
        "effective_subspace_threshold": 0.0,
        "positive_similarity_count": 0,
        "shared_gate_mean": 0.0,
        "dropped_shared_cluster_count": 0,
        "private_merge_mode": "fallback",
        "clusters": [],
    }


def merge_matrix_parameter_low_rank(
    name: str,
    diffs: torch.Tensor,
    threshold: float,
    svd_energy: float,
    svd_max_rank: int,
    subspace_sim_threshold: float,
    private_scale: float,
    adaptive_subspace_quantile: float,
    adaptive_subspace_floor: float,
    adaptive_subspace_ceiling: float,
    shared_min_agents: int,
    shared_min_support: float,
    private_merge_mode: str,
    svd_oversample: int,
    svd_niter: int,
):
    num_agents = diffs.shape[0]
    zero = torch.zeros_like(diffs[0], dtype=torch.float32)

    atoms = []
    per_agent_stats = []
    for agent_idx in range(num_agents):
        agent_atoms, agent_stats = build_low_rank_atoms(
            delta=diffs[agent_idx],
            agent_idx=agent_idx,
            svd_energy=svd_energy,
            svd_max_rank=svd_max_rank,
            svd_oversample=svd_oversample,
            svd_niter=svd_niter,
        )
        atoms.extend(agent_atoms)
        per_agent_stats.append(agent_stats)

    if not atoms:
        return build_elementwise_fallback_layer_stats(
            diffs=diffs,
            num_agents=num_agents,
            threshold=threshold,
            per_agent_stats=per_agent_stats,
        )

    effective_subspace_threshold, positive_similarity_values = compute_effective_subspace_threshold(
        atoms=atoms,
        num_agents=num_agents,
        base_threshold=subspace_sim_threshold,
        adaptive_quantile=adaptive_subspace_quantile,
        adaptive_floor=adaptive_subspace_floor,
        adaptive_ceiling=adaptive_subspace_ceiling,
    )
    raw_pair_stats = summarize_raw_cross_agent_pairs(
        atoms=atoms,
        num_agents=num_agents,
        subspace_sim_threshold=effective_subspace_threshold,
    )

    clusters, shared_clusters, private_atoms_by_agent = cluster_subspace_atoms(
        atoms=atoms,
        num_agents=num_agents,
        subspace_sim_threshold=effective_subspace_threshold,
        shared_min_agents=max(2, shared_min_agents),
    )

    shared_sum = zero.clone()
    shared_left_bases = []
    shared_right_bases = []
    cluster_summaries = []
    dropped_shared_cluster_count = 0

    for cluster in shared_clusters:
        merged_matrix, left_basis, right_basis, cluster_stats = merge_shared_cluster(
            cluster=cluster,
            svd_energy=svd_energy,
            svd_max_rank=svd_max_rank,
            svd_oversample=svd_oversample,
            svd_niter=svd_niter,
        )
        if merged_matrix is None:
            for member in cluster["members"]:
                private_atoms_by_agent[member["agent_idx"]].append(member)
            continue

        gate_value, gate_stats = compute_shared_cluster_gate(
            merged_matrix=merged_matrix,
            diffs=diffs,
            distinct_agents=cluster["distinct_agents"],
            shared_min_support=max(0.0, min(1.0, shared_min_support)),
        )
        cluster_stats.update(gate_stats)
        cluster_stats["gate"] = gate_value

        if gate_value <= 0.0:
            dropped_shared_cluster_count += 1
            for member in cluster["members"]:
                private_atoms_by_agent[member["agent_idx"]].append(member)
            continue

        merged_matrix = merged_matrix * gate_value
        cluster_stats["shared_norm"] = float(torch.linalg.norm(merged_matrix).item())
        shared_sum = shared_sum + merged_matrix
        shared_left_bases.append(left_basis)
        shared_right_bases.append(right_basis)
        cluster_summaries.append(cluster_stats)

    shared_left = orthonormalize_basis_columns(shared_left_bases)
    shared_right = orthonormalize_basis_columns(shared_right_bases)

    private_sum = zero.clone()
    private_residual_norms = []
    if private_merge_mode == "ram":
        private_residuals = []
        for agent_idx in range(num_agents):
            private_projected = project_out_shared_subspace(diffs[agent_idx], shared_left, shared_right)
            private_residuals.append(private_projected)
            private_residual_norms.append(float(torch.linalg.norm(private_projected).item()))
        private_sum = merge_elementwise_ties_for_param(torch.stack(private_residuals, dim=0), threshold=threshold)
    else:
        for agent_idx in range(num_agents):
            raw_private = zero.clone()
            for atom in private_atoms_by_agent[agent_idx]:
                raw_private = raw_private + atom_to_matrix(atom)
            private_projected = project_out_shared_subspace(raw_private, shared_left, shared_right)
            private_sum = private_sum + private_projected
            private_residual_norms.append(float(torch.linalg.norm(private_projected).item()))

    merged_diff = shared_sum + private_scale * private_sum

    cluster_similarity_values = [
        summary["mean_abs_similarity"]
        for summary in cluster_summaries
        if summary["mean_abs_similarity"] > 0.0
    ]
    cluster_angle_values = [
        summary["mean_angle_deg"]
        for summary in cluster_summaries
        if summary["mean_angle_deg"] > 0.0
    ]

    layer_stats = {
        "mode": "svd",
        "shape": list(diffs[0].shape),
        "per_agent": per_agent_stats,
        "cluster_count": len(clusters),
        "shared_cluster_count": len(cluster_summaries),
        "shared_atom_count": sum(summary["member_count"] for summary in cluster_summaries),
        "private_atom_count": sum(len(private_atoms_by_agent[idx]) for idx in range(num_agents)),
        "shared_rank_total": sum(summary["merged_rank"] for summary in cluster_summaries),
        "shared_branch_norm": float(torch.linalg.norm(shared_sum).item()),
        "private_branch_norm": float(torch.linalg.norm(private_sum).item()),
        "merged_norm": float(torch.linalg.norm(merged_diff).item()),
        "private_residual_norms": private_residual_norms,
        "mean_abs_similarity": 0.0 if not cluster_similarity_values else sum(cluster_similarity_values) / len(cluster_similarity_values),
        "mean_angle_deg": 0.0 if not cluster_angle_values else sum(cluster_angle_values) / len(cluster_angle_values),
        "raw_cross_agent_pair_count": raw_pair_stats["raw_cross_agent_pair_count"],
        "raw_positive_pair_count": raw_pair_stats["raw_positive_pair_count"],
        "raw_threshold_pair_count": raw_pair_stats["raw_threshold_pair_count"],
        "raw_abs_similarity_sum": raw_pair_stats["raw_abs_similarity_sum"],
        "raw_mean_abs_similarity": raw_pair_stats["raw_mean_abs_similarity"],
        "raw_max_abs_similarity": raw_pair_stats["raw_max_abs_similarity"],
        "raw_angle_sum": raw_pair_stats["raw_angle_sum"],
        "raw_angle_count": raw_pair_stats["raw_angle_count"],
        "raw_mean_angle_deg": raw_pair_stats["raw_mean_angle_deg"],
        "effective_subspace_threshold": effective_subspace_threshold,
        "positive_similarity_count": len(positive_similarity_values),
        "shared_gate_mean": (
            0.0 if not cluster_summaries else sum(summary["gate"] for summary in cluster_summaries) / len(cluster_summaries)
        ),
        "dropped_shared_cluster_count": dropped_shared_cluster_count,
        "private_merge_mode": private_merge_mode,
        "clusters": cluster_summaries,
    }
    return merged_diff, layer_stats


def summarize_arm_svd_stats(arm_svd_stats: dict):
    layers = arm_svd_stats["layers"]
    global_stats = arm_svd_stats["global"]

    print("\n[ARM-SVD] Summary")
    print(f"[ARM-SVD] SVD layers: {global_stats['svd_layers']}")
    print(f"[ARM-SVD] Elementwise fallback layers: {global_stats['fallback_layers']}")
    print(f"[ARM-SVD] Shared clusters: {global_stats['shared_clusters']}")
    print(f"[ARM-SVD] Shared atoms: {global_stats['shared_atoms']}")
    print(f"[ARM-SVD] Private atoms: {global_stats['private_atoms']}")
    print(f"[ARM-SVD] Mean effective rank: {global_stats['mean_effective_rank']:.4f}")
    print(f"[ARM-SVD] Mean shared-cluster similarity: {global_stats['mean_abs_similarity']:.4f}")
    print(f"[ARM-SVD] Mean shared-cluster principal angle (deg): {global_stats['mean_angle_deg']:.4f}")
    print(f"[ARM-SVD] Mean raw cross-agent similarity: {global_stats['raw_mean_abs_similarity']:.4f}")
    print(f"[ARM-SVD] Max raw cross-agent similarity: {global_stats['raw_max_abs_similarity']:.4f}")
    print(f"[ARM-SVD] Mean raw cross-agent angle (deg): {global_stats['raw_mean_angle_deg']:.4f}")
    print(f"[ARM-SVD] Mean effective similarity threshold: {global_stats['mean_effective_subspace_threshold']:.4f}")
    print(f"[ARM-SVD] Mean shared gate weight: {global_stats['mean_shared_gate']:.4f}")
    print(
        f"[ARM-SVD] Positive-alignment pairs: "
        f"{global_stats['raw_positive_pairs']}/{global_stats['raw_cross_agent_pairs']}"
    )
    print(
        f"[ARM-SVD] Positive-alignment pairs above threshold: "
        f"{global_stats['raw_threshold_pairs']}/{global_stats['raw_cross_agent_pairs']}"
    )
    print(
        f"[ARM-SVD] Rejected shared clusters (gate<=0): "
        f"{global_stats['shared_rejected_clusters']}"
    )
    print(f"[ARM-SVD] Shared/private norm ratio: {global_stats['shared_private_norm_ratio']:.4f}")

    ranked_layers = [
        (name, stats)
        for name, stats in layers.items()
        if stats["mode"] == "svd"
    ]
    ranked_layers.sort(
        key=lambda item: (item[1]["shared_cluster_count"], item[1]["raw_max_abs_similarity"], item[1]["merged_norm"]),
        reverse=True,
    )

    for name, stats in ranked_layers[:5]:
        print(
            f"[ARM-SVD] Layer {name}: "
            f"clusters={stats['cluster_count']}, "
            f"shared_clusters={stats['shared_cluster_count']}, "
            f"shared_rank_total={stats['shared_rank_total']}, "
            f"raw_max_sim={stats['raw_max_abs_similarity']:.4f}, "
            f"shared_norm={stats['shared_branch_norm']:.4f}, "
            f"private_norm={stats['private_branch_norm']:.4f}"
        )


def stream_agentic_reinforcement_merge_svd(
    base_path,
    task_paths,
    output_dir,
    threshold=1e-5,
    svd_energy=0.95,
    svd_max_rank=8,
    subspace_sim_threshold=0.85,
    private_scale=0.5,
    adaptive_subspace_quantile=0.75,
    adaptive_subspace_floor=0.2,
    adaptive_subspace_ceiling=0.85,
    shared_min_agents=2,
    shared_min_support=0.67,
    private_merge_mode="ram",
    svd_oversample=4,
    svd_niter=2,
    save_model=True,
):
    base_path = resolve_model_path(base_path)
    task_paths = [resolve_model_path(path) for path in task_paths]
    base_dir = Path(base_path)
    task_dirs = [Path(path) for path in task_paths]
    output_dir = Path(output_dir)

    base_index = read_weight_index(base_dir)
    task_indices = [read_weight_index(path) for path in task_dirs]
    base_weight_map = base_index["weight_map"]
    task_weight_maps = [index["weight_map"] for index in task_indices]

    expected_keys = set(base_weight_map.keys())
    for path, weight_map in zip(task_dirs, task_weight_maps):
        if set(weight_map.keys()) != expected_keys:
            raise ValueError(f"Checkpoint tensor keys do not match for {path}")

    grouped_shards = group_tensors_by_shard(base_weight_map)
    output_dir.mkdir(parents=True, exist_ok=True)
    if save_model:
        copy_support_files(
            base_model_path=base_dir,
            trained_model_path=base_dir,
            output_path=output_dir,
        )

        tokenizer = AutoTokenizer.from_pretrained(base_path, cache_dir="./cache", local_files_only=True)
        tokenizer.save_pretrained(output_dir)

    arm_svd_stats = {
        "config": {
            "threshold": threshold,
            "svd_energy": svd_energy,
            "svd_max_rank": svd_max_rank,
            "subspace_sim_threshold": subspace_sim_threshold,
            "private_scale": private_scale,
            "adaptive_subspace_quantile": adaptive_subspace_quantile,
            "adaptive_subspace_floor": adaptive_subspace_floor,
            "adaptive_subspace_ceiling": adaptive_subspace_ceiling,
            "shared_min_agents": shared_min_agents,
            "shared_min_support": shared_min_support,
            "private_merge_mode": private_merge_mode,
            "svd_oversample": svd_oversample,
            "svd_niter": svd_niter,
            "streaming_local_merge": True,
        },
        "global": {
            "svd_layers": 0,
            "fallback_layers": 0,
            "shared_clusters": 0,
            "shared_atoms": 0,
            "private_atoms": 0,
            "mean_effective_rank": 0.0,
            "mean_abs_similarity": 0.0,
            "mean_angle_deg": 0.0,
            "raw_cross_agent_pairs": 0,
            "raw_positive_pairs": 0,
            "raw_threshold_pairs": 0,
            "raw_mean_abs_similarity": 0.0,
            "raw_max_abs_similarity": 0.0,
            "raw_mean_angle_deg": 0.0,
            "shared_private_norm_ratio": 0.0,
            "shared_rejected_clusters": 0,
            "mean_effective_subspace_threshold": 0.0,
            "mean_shared_gate": 0.0,
        },
        "layers": {},
    }

    all_effective_ranks = []
    all_similarities = []
    all_angles = []
    all_effective_subspace_thresholds = []
    all_shared_gate_values = []
    raw_abs_similarity_sum = 0.0
    raw_angle_sum = 0.0
    raw_angle_count = 0
    total_shared_norm = 0.0
    total_private_norm = 0.0
    num_agents = len(task_paths)
    total_tensors = len(base_weight_map)
    processed_tensors = 0

    with SafeTensorReader(base_dir, base_weight_map) as base_reader:
        task_readers = [SafeTensorReader(path, weight_map) for path, weight_map in zip(task_dirs, task_weight_maps)]
        try:
            for reader in task_readers:
                reader.__enter__()

            total_shards = len(grouped_shards)
            for shard_idx, (shard_name, tensor_names) in enumerate(grouped_shards.items(), start=1):
                print(
                    f"[Streaming ARM-SVD] Shard {shard_idx}/{total_shards}: "
                    f"{shard_name} ({len(tensor_names)} tensors)"
                )
                output_tensors = {} if save_model else None

                for tensor_idx, tensor_name in enumerate(tensor_names, start=1):
                    processed_tensors += 1
                    if (
                        tensor_idx == 1
                        or tensor_idx == len(tensor_names)
                        or processed_tensors % 50 == 0
                    ):
                        print(
                            f"[Streaming ARM-SVD] Tensor {processed_tensors}/{total_tensors}: "
                            f"{tensor_name}"
                        )

                    base_tensor = base_reader.get_tensor(tensor_name)
                    task_tensors = [reader.get_tensor(tensor_name) for reader in task_readers]
                    base_fp32 = base_tensor.to(dtype=torch.float32)
                    diffs = torch.stack(
                        [task_tensor.to(dtype=torch.float32) - base_fp32 for task_tensor in task_tensors],
                        dim=0,
                    )

                    if should_apply_svd_merge(tensor_name, base_tensor):
                        merged_diff, layer_stats = merge_matrix_parameter_low_rank(
                            name=tensor_name,
                            diffs=diffs,
                            threshold=threshold,
                            svd_energy=svd_energy,
                            svd_max_rank=svd_max_rank,
                            subspace_sim_threshold=subspace_sim_threshold,
                            private_scale=private_scale,
                            adaptive_subspace_quantile=adaptive_subspace_quantile,
                            adaptive_subspace_floor=adaptive_subspace_floor,
                            adaptive_subspace_ceiling=adaptive_subspace_ceiling,
                            shared_min_agents=shared_min_agents,
                            shared_min_support=shared_min_support,
                            private_merge_mode=private_merge_mode,
                            svd_oversample=svd_oversample,
                            svd_niter=svd_niter,
                        )
                        arm_svd_stats["global"]["svd_layers"] += 1
                    else:
                        merged_diff, layer_stats = build_elementwise_fallback_layer_stats(
                            diffs=diffs,
                            num_agents=num_agents,
                            threshold=threshold,
                        )
                        arm_svd_stats["global"]["fallback_layers"] += 1

                    if save_model:
                        merged_tensor = (base_fp32 + merged_diff).to(dtype=base_tensor.dtype).contiguous().cpu()
                        output_tensors[tensor_name] = merged_tensor
                    arm_svd_stats["layers"][tensor_name] = layer_stats

                    arm_svd_stats["global"]["shared_clusters"] += layer_stats["shared_cluster_count"]
                    arm_svd_stats["global"]["shared_atoms"] += layer_stats["shared_atom_count"]
                    arm_svd_stats["global"]["private_atoms"] += layer_stats["private_atom_count"]
                    arm_svd_stats["global"]["raw_cross_agent_pairs"] += layer_stats["raw_cross_agent_pair_count"]
                    arm_svd_stats["global"]["raw_positive_pairs"] += layer_stats["raw_positive_pair_count"]
                    arm_svd_stats["global"]["raw_threshold_pairs"] += layer_stats["raw_threshold_pair_count"]
                    arm_svd_stats["global"]["shared_rejected_clusters"] += layer_stats["dropped_shared_cluster_count"]
                    total_shared_norm += layer_stats["shared_branch_norm"]
                    total_private_norm += layer_stats["private_branch_norm"]
                    raw_abs_similarity_sum += layer_stats["raw_abs_similarity_sum"]
                    raw_angle_sum += layer_stats["raw_angle_sum"]
                    raw_angle_count += layer_stats["raw_angle_count"]
                    arm_svd_stats["global"]["raw_max_abs_similarity"] = max(
                        arm_svd_stats["global"]["raw_max_abs_similarity"],
                        layer_stats["raw_max_abs_similarity"],
                    )

                    for per_agent in layer_stats["per_agent"]:
                        if per_agent["effective_rank"] > 0:
                            all_effective_ranks.append(per_agent["effective_rank"])
                    if layer_stats["mean_abs_similarity"] > 0.0:
                        all_similarities.append(layer_stats["mean_abs_similarity"])
                    if layer_stats["mean_angle_deg"] > 0.0:
                        all_angles.append(layer_stats["mean_angle_deg"])
                    if layer_stats["effective_subspace_threshold"] > 0.0:
                        all_effective_subspace_thresholds.append(layer_stats["effective_subspace_threshold"])
                    if layer_stats["shared_gate_mean"] > 0.0:
                        all_shared_gate_values.append(layer_stats["shared_gate_mean"])

                if save_model:
                    save_file(
                        output_tensors,
                        str(output_dir / shard_name),
                        metadata=SAFE_TENSORS_METADATA,
                    )
        finally:
            for reader in reversed(task_readers):
                reader.close()

    if save_model:
        write_weight_index(output_dir, base_index)

    arm_svd_stats["global"]["mean_effective_rank"] = (
        0.0 if not all_effective_ranks else sum(all_effective_ranks) / len(all_effective_ranks)
    )
    arm_svd_stats["global"]["mean_abs_similarity"] = (
        0.0 if not all_similarities else sum(all_similarities) / len(all_similarities)
    )
    arm_svd_stats["global"]["mean_angle_deg"] = (
        0.0 if not all_angles else sum(all_angles) / len(all_angles)
    )
    arm_svd_stats["global"]["raw_mean_abs_similarity"] = (
        0.0 if arm_svd_stats["global"]["raw_cross_agent_pairs"] == 0
        else raw_abs_similarity_sum / arm_svd_stats["global"]["raw_cross_agent_pairs"]
    )
    arm_svd_stats["global"]["raw_mean_angle_deg"] = (
        0.0 if raw_angle_count == 0 else raw_angle_sum / raw_angle_count
    )
    arm_svd_stats["global"]["shared_private_norm_ratio"] = (
        0.0 if total_private_norm == 0.0 else total_shared_norm / total_private_norm
    )
    arm_svd_stats["global"]["mean_effective_subspace_threshold"] = (
        0.0 if not all_effective_subspace_thresholds else sum(all_effective_subspace_thresholds) / len(all_effective_subspace_thresholds)
    )
    arm_svd_stats["global"]["mean_shared_gate"] = (
        0.0 if not all_shared_gate_values else sum(all_shared_gate_values) / len(all_shared_gate_values)
    )

    summarize_arm_svd_stats(arm_svd_stats)
    return arm_svd_stats


def agentic_reinforcement_merge_svd(
    base_sd,
    task_vecs,
    threshold=1e-5,
    svd_energy=0.95,
    svd_max_rank=8,
    subspace_sim_threshold=0.85,
    private_scale=0.5,
    adaptive_subspace_quantile=0.75,
    adaptive_subspace_floor=0.2,
    adaptive_subspace_ceiling=0.85,
    shared_min_agents=2,
    shared_min_support=0.67,
    private_merge_mode="ram",
    svd_oversample=4,
    svd_niter=2,
):
    n = len(task_vecs)
    assert n >= 1, "task_sds at least one model"

    merged_sd = {}
    common_keys = set(base_sd.keys())
    for tv in task_vecs:
        common_keys &= set(tv.keys())
    common_keys = sorted(list(common_keys))

    if not common_keys:
        return {k: v.clone() for k, v in base_sd.items()}, {
            "config": {},
            "global": {
                "svd_layers": 0,
                "fallback_layers": 0,
                "shared_clusters": 0,
                "shared_atoms": 0,
                "private_atoms": 0,
                "mean_effective_rank": 0.0,
                "mean_abs_similarity": 0.0,
                "mean_angle_deg": 0.0,
                "raw_cross_agent_pairs": 0,
                "raw_positive_pairs": 0,
                "raw_threshold_pairs": 0,
                "raw_mean_abs_similarity": 0.0,
                "raw_max_abs_similarity": 0.0,
                "raw_mean_angle_deg": 0.0,
                "shared_private_norm_ratio": 0.0,
                "shared_rejected_clusters": 0,
                "mean_effective_subspace_threshold": 0.0,
                "mean_shared_gate": 0.0,
            },
            "layers": {},
        }

    arm_svd_stats = {
        "config": {
            "threshold": threshold,
            "svd_energy": svd_energy,
            "svd_max_rank": svd_max_rank,
            "subspace_sim_threshold": subspace_sim_threshold,
            "private_scale": private_scale,
            "adaptive_subspace_quantile": adaptive_subspace_quantile,
            "adaptive_subspace_floor": adaptive_subspace_floor,
            "adaptive_subspace_ceiling": adaptive_subspace_ceiling,
            "shared_min_agents": shared_min_agents,
            "shared_min_support": shared_min_support,
            "private_merge_mode": private_merge_mode,
            "svd_oversample": svd_oversample,
            "svd_niter": svd_niter,
        },
        "global": {
            "svd_layers": 0,
            "fallback_layers": 0,
            "shared_clusters": 0,
            "shared_atoms": 0,
            "private_atoms": 0,
            "mean_effective_rank": 0.0,
            "mean_abs_similarity": 0.0,
            "mean_angle_deg": 0.0,
            "raw_cross_agent_pairs": 0,
            "raw_positive_pairs": 0,
            "raw_threshold_pairs": 0,
            "raw_mean_abs_similarity": 0.0,
            "raw_max_abs_similarity": 0.0,
            "raw_mean_angle_deg": 0.0,
            "shared_private_norm_ratio": 0.0,
            "shared_rejected_clusters": 0,
            "mean_effective_subspace_threshold": 0.0,
            "mean_shared_gate": 0.0,
        },
        "layers": {},
    }

    all_effective_ranks = []
    all_similarities = []
    all_angles = []
    all_effective_subspace_thresholds = []
    all_shared_gate_values = []
    raw_abs_similarity_sum = 0.0
    raw_angle_sum = 0.0
    raw_angle_count = 0
    total_shared_norm = 0.0
    total_private_norm = 0.0
    total_layers = len(common_keys)

    for layer_idx, name in enumerate(common_keys, start=1):
        if layer_idx == 1 or layer_idx == total_layers or layer_idx % 50 == 0:
            print(f"[ARM-SVD] Processing layer {layer_idx}/{total_layers}: {name}")
        diffs = torch.stack([tv[name] for tv in task_vecs], dim=0)

        if should_apply_svd_merge(name, base_sd[name]):
            merged_diff, layer_stats = merge_matrix_parameter_low_rank(
                name=name,
                diffs=diffs,
                threshold=threshold,
                svd_energy=svd_energy,
                svd_max_rank=svd_max_rank,
                subspace_sim_threshold=subspace_sim_threshold,
                private_scale=private_scale,
                adaptive_subspace_quantile=adaptive_subspace_quantile,
                adaptive_subspace_floor=adaptive_subspace_floor,
                adaptive_subspace_ceiling=adaptive_subspace_ceiling,
                shared_min_agents=shared_min_agents,
                shared_min_support=shared_min_support,
                private_merge_mode=private_merge_mode,
                svd_oversample=svd_oversample,
                svd_niter=svd_niter,
            )
            arm_svd_stats["global"]["svd_layers"] += 1
        else:
            merged_diff, layer_stats = build_elementwise_fallback_layer_stats(
                diffs=diffs,
                num_agents=n,
                threshold=threshold,
            )
            arm_svd_stats["global"]["fallback_layers"] += 1

        merged_sd[name] = base_sd[name] + merged_diff.to(dtype=base_sd[name].dtype)
        arm_svd_stats["layers"][name] = layer_stats

        arm_svd_stats["global"]["shared_clusters"] += layer_stats["shared_cluster_count"]
        arm_svd_stats["global"]["shared_atoms"] += layer_stats["shared_atom_count"]
        arm_svd_stats["global"]["private_atoms"] += layer_stats["private_atom_count"]
        arm_svd_stats["global"]["raw_cross_agent_pairs"] += layer_stats["raw_cross_agent_pair_count"]
        arm_svd_stats["global"]["raw_positive_pairs"] += layer_stats["raw_positive_pair_count"]
        arm_svd_stats["global"]["raw_threshold_pairs"] += layer_stats["raw_threshold_pair_count"]
        arm_svd_stats["global"]["shared_rejected_clusters"] += layer_stats["dropped_shared_cluster_count"]
        total_shared_norm += layer_stats["shared_branch_norm"]
        total_private_norm += layer_stats["private_branch_norm"]
        raw_abs_similarity_sum += layer_stats["raw_abs_similarity_sum"]
        raw_angle_sum += layer_stats["raw_angle_sum"]
        raw_angle_count += layer_stats["raw_angle_count"]
        arm_svd_stats["global"]["raw_max_abs_similarity"] = max(
            arm_svd_stats["global"]["raw_max_abs_similarity"],
            layer_stats["raw_max_abs_similarity"],
        )

        for per_agent in layer_stats["per_agent"]:
            if per_agent["effective_rank"] > 0:
                all_effective_ranks.append(per_agent["effective_rank"])
        if layer_stats["mean_abs_similarity"] > 0.0:
            all_similarities.append(layer_stats["mean_abs_similarity"])
        if layer_stats["mean_angle_deg"] > 0.0:
            all_angles.append(layer_stats["mean_angle_deg"])
        if layer_stats["effective_subspace_threshold"] > 0.0:
            all_effective_subspace_thresholds.append(layer_stats["effective_subspace_threshold"])
        if layer_stats["shared_gate_mean"] > 0.0:
            all_shared_gate_values.append(layer_stats["shared_gate_mean"])

    for key in base_sd.keys():
        if key not in merged_sd:
            merged_sd[key] = base_sd[key].clone()

    arm_svd_stats["global"]["mean_effective_rank"] = (
        0.0 if not all_effective_ranks else sum(all_effective_ranks) / len(all_effective_ranks)
    )
    arm_svd_stats["global"]["mean_abs_similarity"] = (
        0.0 if not all_similarities else sum(all_similarities) / len(all_similarities)
    )
    arm_svd_stats["global"]["mean_angle_deg"] = (
        0.0 if not all_angles else sum(all_angles) / len(all_angles)
    )
    arm_svd_stats["global"]["raw_mean_abs_similarity"] = (
        0.0 if arm_svd_stats["global"]["raw_cross_agent_pairs"] == 0
        else raw_abs_similarity_sum / arm_svd_stats["global"]["raw_cross_agent_pairs"]
    )
    arm_svd_stats["global"]["raw_mean_angle_deg"] = (
        0.0 if raw_angle_count == 0 else raw_angle_sum / raw_angle_count
    )
    arm_svd_stats["global"]["shared_private_norm_ratio"] = (
        0.0 if total_private_norm == 0.0 else total_shared_norm / total_private_norm
    )
    arm_svd_stats["global"]["mean_effective_subspace_threshold"] = (
        0.0 if not all_effective_subspace_thresholds else sum(all_effective_subspace_thresholds) / len(all_effective_subspace_thresholds)
    )
    arm_svd_stats["global"]["mean_shared_gate"] = (
        0.0 if not all_shared_gate_values else sum(all_shared_gate_values) / len(all_shared_gate_values)
    )

    summarize_arm_svd_stats(arm_svd_stats)
    return merged_sd, arm_svd_stats

def agentic_reinforcement_merge_extract_unique(base_sd, task_vecs, target_index, threshold=1e-5):
    n = len(task_vecs)
    assert n >= 1, "task_sds at least one model"
    if target_index < 0 or target_index >= n:
        raise ValueError(f"target_index {target_index} out of maximum models")

    merged_sd = {}

    common_keys = set(base_sd.keys())
    for tv in task_vecs:
        common_keys &= set(tv.keys())
    
    print(f"[ExtractUnique] Extracting unique parameters from model index: {target_index} ...")

    for name in common_keys:
        diffs = torch.stack([tv[name] for tv in task_vecs], dim=0)
        change_mask = (diffs.abs() > threshold)
        change_mask_f = change_mask.float()
        count = change_mask_f.sum(dim=0)

        is_unique_spot = (count == 1)
        is_target_active = change_mask[target_index]
        final_mask = is_unique_spot & is_target_active
        
        target_diff = diffs[target_index]
        diff_final = torch.where(final_mask, target_diff, torch.zeros_like(target_diff))

        merged_sd[name] = base_sd[name] + diff_final/3

    for k in base_sd.keys():
        if k not in merged_sd:
            merged_sd[k] = base_sd[k].clone()

    return merged_sd

def agentic_reinforcement_merge_ties(base_sd, task_vecs, threshold=1e-5):
    n = len(task_vecs)
    assert n >= 1, "task_sds at least one model"

    merged_sd = {}

    common_keys = set(base_sd.keys())
    for tv in task_vecs:
        common_keys &= set(tv.keys())

    for name in common_keys:
        diffs = torch.stack([tv[name] for tv in task_vecs], dim=0)
        diff_final = merge_elementwise_ties_for_param(diffs, threshold=threshold)
        merged_sd[name] = base_sd[name] + diff_final

    for k in base_sd.keys():
        if k not in merged_sd:
            merged_sd[k] = base_sd[k].clone()

    return merged_sd

def agentic_reinforcement_merge(base_sd, task_vecs, threshold=1e-5):
    n = len(task_vecs)
    assert n >= 1, "task_sds at least one model"

    merged_sd = {}

    common_keys = set(base_sd.keys())
    for tv in task_vecs:
        common_keys &= set(tv.keys())

    for k in common_keys:
        diffs = torch.stack([tv[k] for tv in task_vecs], dim=0)
        change_mask = (diffs.abs() > threshold)
        change_mask_f = change_mask.float()

        sum_diff = (diffs * change_mask_f).sum(dim=0)
        count = change_mask_f.sum(dim=0)

        denom = torch.clamp(count, min=1.0)

        avg_diff = sum_diff / denom
        diff_final = torch.where(count > 0, avg_diff, torch.zeros_like(sum_diff))

        merged_sd[k] = base_sd[k] + diff_final

    for k in base_sd.keys():
        if k not in merged_sd:
            merged_sd[k] = base_sd[k].clone()

    return merged_sd

def agentic_reinforcement_merge_rescale(base_sd, task_vecs, threshold=1e-5, r=1.0):
    n = len(task_vecs)
    assert n >= 1, "需要至少一个任务向量"

    r = float(r)
    if r <= 1.0:
        r = 1.0

    common_keys = set(base_sd.keys())
    for tv in task_vecs:
        common_keys &= set(tv.keys())
    common_keys = sorted(list(common_keys))

    if not common_keys:
        return {k: v.clone() for k, v in base_sd.items()}

    changed_counts = [0 for _ in range(n)]
    overlap_counts = [0 for _ in range(n)]

    for name in common_keys:
        diffs = torch.stack([tv[name] for tv in task_vecs], dim=0)
        change_mask = (diffs.abs() > threshold)
        sum_change = change_mask.sum(dim=0)

        overlap_any = (sum_change >= 2)

        change_flat = change_mask.view(n, -1)
        overlap_flat = overlap_any.view(-1)

        for j in range(n):
            cj = change_flat[j]
            changed_counts[j] += cj.sum().item()
            overlap_counts[j] += (cj & overlap_flat).sum().item()

    overlap_ratios = []
    rescales = []
    for j in range(n):
        if changed_counts[j] == 0:
            ratio = 0.0
        else:
            ratio = overlap_counts[j] / changed_counts[j]
        overlap_ratios.append(ratio)

        rescale_j = 1.0 + (r - 1.0) * max(0.0, min(1.0, float(ratio)))
        rescales.append(rescale_j)

    print("[OverlapAware] overlap_ratios per task:", overlap_ratios)
    print("[OverlapAware] rescale per task:", rescales)

    merged_sd = {}

    for name in common_keys:
        diffs = torch.stack([tv[name] for tv in task_vecs], dim=0)

        change_mask = (diffs.abs() > threshold)
        change_mask_f = change_mask.float()

        sum_diff = (diffs * change_mask_f).sum(dim=0)
        count = change_mask_f.sum(dim=0)

        denom = torch.clamp(count, min=1.0)

        avg_diff = sum_diff / denom

        zero = torch.zeros_like(sum_diff)
        non_overlap_mask = (count == 1)
        overlap_mask = (count >= 2)

        rescales_tensor = torch.tensor(
            rescales,
            dtype=diffs.dtype,
            device=diffs.device,
        ).view((n,) + (1,) * (diffs.dim() - 1))

        weighted_sum = (diffs * change_mask_f * rescales_tensor).sum(dim=0)

        diff_final = zero
        diff_final = torch.where(overlap_mask, avg_diff, diff_final)
        diff_final = torch.where(non_overlap_mask, weighted_sum, diff_final)

        merged_sd[name] = base_sd[name] + diff_final

    for k in base_sd.keys():
        if k not in merged_sd:
            merged_sd[k] = base_sd[k].clone()

    return merged_sd

def agentic_reinforcement_merge_rescale_v2(base_sd, task_vecs, threshold=1e-5, r=1.1):
    n = len(task_vecs)
    assert n >= 1, "task_sds at least one model"

    r = float(r)
    if r <= 1.0:
        r = 1.0

    common_keys = set(base_sd.keys())
    for tv in task_vecs:
        common_keys &= set(tv.keys())
    common_keys = sorted(list(common_keys))

    if not common_keys:
        return {k: v.clone() for k, v in base_sd.items()}

    changed_counts = [0 for _ in range(n)]
    overlap_counts = [0 for _ in range(n)]

    for name in common_keys:
        diffs = torch.stack([tv[name] for tv in task_vecs], dim=0)
        change_mask = (diffs.abs() > threshold)
        sum_change = change_mask.sum(dim=0)

        overlap_any = (sum_change >= 2)

        change_flat = change_mask.view(n, -1)
        overlap_flat = overlap_any.view(-1)

        for j in range(n):
            cj = change_flat[j]
            changed_counts[j] += cj.sum().item()
            overlap_counts[j] += (cj & overlap_flat).sum().item()

    overlap_ratios = []
    rescales = []
    for j in range(n):
        if changed_counts[j] == 0:
            ratio = 0.0
        else:
            ratio = overlap_counts[j] / (changed_counts[j]-overlap_counts[j])
        overlap_ratios.append(ratio)

        rescale_j = 1.0 + (r - 1.0) * min(2, min(1.0, float(ratio)))
        rescales.append(rescale_j)

    print("[OverlapAware] overlap_ratios per task:", overlap_ratios)
    print("[OverlapAware] rescale per task:", rescales)

    merged_sd = {}

    for name in common_keys:
        diffs = torch.stack([tv[name] for tv in task_vecs], dim=0)

        change_mask = (diffs.abs() > threshold)
        change_mask_f = change_mask.float()

        sum_diff = (diffs * change_mask_f).sum(dim=0)
        count = change_mask_f.sum(dim=0)

        denom = torch.clamp(count, min=1.0)

        avg_diff = sum_diff / denom

        zero = torch.zeros_like(sum_diff)
        non_overlap_mask = (count == 1)
        overlap_mask = (count >= 2)

        rescales_tensor = torch.tensor(
            rescales,
            dtype=diffs.dtype,
            device=diffs.device,
        ).view((n,) + (1,) * (diffs.dim() - 1))

        weighted_sum = (diffs * change_mask_f * rescales_tensor).sum(dim=0)

        diff_final = zero
        diff_final = torch.where(overlap_mask, avg_diff, diff_final)
        diff_final = torch.where(non_overlap_mask, weighted_sum, diff_final)

        merged_sd[name] = base_sd[name] + diff_final

    for k in base_sd.keys():
        if k not in merged_sd:
            merged_sd[k] = base_sd[k].clone()

    return merged_sd

def save_merged_model_and_tokenizer(base_path, merged_sd, output_dir="./merged_model"):
    resolved_base_path = resolve_model_path(base_path)
    os.makedirs(output_dir, exist_ok=True)
    print(f"[Save] Loading base model structure from {resolved_base_path} ...")
    model = AutoModelForCausalLM.from_pretrained(
        resolved_base_path,
        torch_dtype=torch.float32,
        cache_dir="./cache",
        local_files_only=os.path.isdir(resolved_base_path),
    )
    print("[Save] Loading merged state_dict into model ...")
    model.load_state_dict(merged_sd)
    print(f"[Save] Saving merged model to {output_dir} ...")
    model.save_pretrained(output_dir)
    print(f"[Save] Loading tokenizer from base model: {resolved_base_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(
        resolved_base_path,
        cache_dir="./cache",
        local_files_only=os.path.isdir(resolved_base_path),
    )
    print(f"[Save] Saving tokenizer to {output_dir} ...")
    tokenizer.save_pretrained(output_dir)
    print(f"[Save] Done. Merged model + tokenizer saved in: {output_dir}")


def save_merge_diagnostics(output_dir, merge_mode, diagnostics):
    if diagnostics is None:
        return
    os.makedirs(output_dir, exist_ok=True)
    diagnostics_path = os.path.join(output_dir, f"{merge_mode}_diagnostics.json")
    with open(diagnostics_path, "w", encoding="utf-8") as handle:
        json.dump(diagnostics, handle, indent=2)
        handle.write("\n")
    print(f"[Save] Diagnostics written to {diagnostics_path}")

def parse_args():
    parser = argparse.ArgumentParser(description="Agentic Reinforcement Merge CLI")
    
    default_base_model = "Qwen/Qwen2.5-7B-Instruct"
    default_task_models = [
        "Gen-Verse/ReasonFlux-Coder-7B",
        "emrecanacikgoz/Qwen2.5-7B-Instruct-ToolRL-grpo-cold",
        "BytedTsinghua-SIA/RL-MemoryAgent-7B"
    ]

    parser.add_argument("--base_model", type=str, default=default_base_model, 
                        help=f"Path to the base model (default: {default_base_model})")
    
    parser.add_argument("--task_models", type=str, nargs='+', default=default_task_models, 
                        help=f"List of paths to task models")
    
    parser.add_argument("--output_dir", type=str, default="./MergedModel", help="Directory to save the merged model")
    parser.add_argument("--threshold", type=float, default=1e-5, help="Threshold for parameter change detection")
    
    parser.add_argument("--merge_mode", type=str, default="arm-r-v2", 
                        choices=["arm", "arm-r", "arm-r-v2", "arm-ties", "arm-unique", "arm-svd"],
                        help="Merge strategy to use")
    
    parser.add_argument("--rescale_factor", type=float, default=1.05, 
                        help="Rescale factor 'r' for arm-r and arm-r-v2 modes")
    
    parser.add_argument("--target_index", type=int, default=1, 
                        help="Index of target model for arm-unique mode")

    parser.add_argument("--svd_energy", type=float, default=0.95,
                        help="Energy threshold used to choose the retained rank per matrix in arm-svd")
    parser.add_argument("--svd_max_rank", type=int, default=8,
                        help="Maximum retained rank per matrix and per shared cluster in arm-svd")
    parser.add_argument("--subspace_sim_threshold", type=float, default=0.85,
                        help="Similarity threshold for clustering low-rank behavior atoms into shared subspaces")
    parser.add_argument("--private_scale", type=float, default=0.5,
                        help="Scale applied to private residual updates after orthogonal deflation in arm-svd")
    parser.add_argument("--adaptive_subspace_quantile", type=float, default=0.75,
                        help="If >0, choose per-layer shared threshold from this quantile of positive cross-agent similarities")
    parser.add_argument("--adaptive_subspace_floor", type=float, default=0.20,
                        help="Lower bound for adaptive per-layer shared-threshold selection")
    parser.add_argument("--adaptive_subspace_ceiling", type=float, default=0.85,
                        help="Upper bound for adaptive per-layer shared-threshold selection")
    parser.add_argument("--shared_min_agents", type=int, default=2,
                        help="Minimum number of distinct agents required for a cluster to be treated as shared")
    parser.add_argument("--shared_min_support", type=float, default=0.67,
                        help="Minimum fraction of positive projected coefficients required to keep a shared cluster")
    parser.add_argument("--private_merge_mode", type=str, default="ram",
                        choices=["ram", "atom"],
                        help="Private branch merge strategy: ram=elementwise residual merge, atom=low-rank atom sum")
    parser.add_argument("--svd_oversample", type=int, default=4,
                        help="Oversampling factor used by torch.svd_lowrank in arm-svd")
    parser.add_argument("--svd_niter", type=int, default=2,
                        help="Number of power iterations used by torch.svd_lowrank in arm-svd")
    parser.add_argument("--skip_overlap_stats", action="store_true",
                        help="Skip the global overlap statistics pass before merging to save CPU time and memory")
    parser.add_argument("--disable_streaming_local_merge", action="store_true",
                        help="Disable shard-wise streaming merge for local safetensors checkpoints")
    parser.add_argument("--save_diagnostics_only", action="store_true",
                        help="Only save diagnostics JSON and skip writing merged model weights/tokenizer")

    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    input_base_path = args.base_model
    input_task_paths = args.task_models
    base_path = resolve_model_path(input_base_path)
    task_paths = [resolve_model_path(path) for path in input_task_paths]
    threshold = args.threshold
    merge_mode = args.merge_mode
    final_output_dir = os.path.join(args.output_dir, merge_mode)

    use_streaming_local_merge = (
        merge_mode == "arm-svd"
        and not args.disable_streaming_local_merge
        and is_local_safetensors_checkpoint(base_path)
        and all(is_local_safetensors_checkpoint(path) for path in task_paths)
    )

    if use_streaming_local_merge:
        print("[Mode] Using streaming local ARM-SVD merge to avoid loading full checkpoints into RAM.")
        if args.save_diagnostics_only:
            print("[Mode] Diagnostics-only run: merged checkpoints will not be written.")
        print(f"Base: {base_path}")
        print(f"Tasks: {task_paths}")
        print(f"Output: {final_output_dir}")
        start_time = time.time()
        merge_diagnostics = stream_agentic_reinforcement_merge_svd(
            base_path=base_path,
            task_paths=task_paths,
            output_dir=final_output_dir,
            threshold=threshold,
            svd_energy=args.svd_energy,
            svd_max_rank=args.svd_max_rank,
            subspace_sim_threshold=args.subspace_sim_threshold,
            private_scale=args.private_scale,
            adaptive_subspace_quantile=args.adaptive_subspace_quantile,
            adaptive_subspace_floor=args.adaptive_subspace_floor,
            adaptive_subspace_ceiling=args.adaptive_subspace_ceiling,
            shared_min_agents=args.shared_min_agents,
            shared_min_support=args.shared_min_support,
            private_merge_mode=args.private_merge_mode,
            svd_oversample=args.svd_oversample,
            svd_niter=args.svd_niter,
            save_model=not args.save_diagnostics_only,
        )
        elapsed_seconds = time.time() - start_time
        print(f"\n[Timer] Streaming merge finished in {elapsed_seconds:.2f} seconds ({elapsed_seconds/60:.2f} minutes).")
        save_merge_diagnostics(final_output_dir, merge_mode, merge_diagnostics)
        raise SystemExit(0)

    print("Loading models...")
    print(f"Base: {base_path}")
    print(f"Tasks: {task_paths}")

    if merge_mode == "arm-svd":
        print("[Mode] Full in-memory merge path selected.")
        print("[Mode] On CPU, this can be very slow or memory-heavy for 7B checkpoints.")
        if args.save_diagnostics_only:
            print("[Mode] Diagnostics-only run: merged checkpoints will not be written.")

    base_sd = load_state_dict(base_path)
    task_sds = [load_state_dict(p) for p in task_paths]

    if args.skip_overlap_stats:
        print("[Stats] Skipping overlap statistics as requested.")
    else:
        stats = compute_overlap_stats_elementwise_n(base_sd, task_sds, threshold=threshold)
        n = len(task_paths)

        for i, (path, st) in enumerate(zip(task_paths, stats), start=1):
            total_changed = st["total_changed_elems"]
            total_elems = st["total_elems"]
            changed_ratio = 0.0 if total_elems == 0 else total_changed / total_elems * 100.0

            print(f"\n=== Task Model {i}: {path} ===")
            print(f"Total changed ELEMENTS: {total_changed}")
            print(f"Changed ratio vs base (by elements): {changed_ratio:.6f}%")

            for k in range(n):
                count_k = st["overlap_counts"][k]
                pct_k = st["overlap_pcts"][k]
                if k == 0:
                    desc = "overlap with 0 other models (unique)"
                elif k == n - 1:
                    desc = f"overlap with {k} other models (ALL {n} models)"
                else:
                    desc = f"overlap with {k} other models"
                print(f"  {desc}: {count_k} ({pct_k:.4f}%)")

    task_vecs = compute_task_vectors(base_sd, task_sds)

    print(f"\n[Timer] Start merging with mode: {merge_mode}...")
    start_time = time.time()

    merge_diagnostics = None

    if merge_mode == "arm":
        print("\n[Merging] Using arm...")
        merged_sd = agentic_reinforcement_merge(base_sd, task_vecs, threshold=threshold)
    elif merge_mode == "arm-r":
        print(f"\n[Merging] Using arm-r with r={args.rescale_factor}...")
        merged_sd = agentic_reinforcement_merge_rescale(base_sd, task_vecs, threshold=threshold, r=args.rescale_factor)
    elif merge_mode == "arm-r-v2":
        print(f"\n[Merging] Using arm-r-v2 with r={args.rescale_factor}...")
        merged_sd = agentic_reinforcement_merge_rescale_v2(base_sd, task_vecs, threshold=threshold, r=args.rescale_factor)    
    elif merge_mode == "arm-ties":
        print("\n[Merging] Using arm-ties...")
        merged_sd = agentic_reinforcement_merge_ties(base_sd, task_vecs, threshold=threshold)   
    elif merge_mode == "arm-unique":
        print(f"\n[Merging] Using arm-unique...")
        print(f"Target Model Index: {args.target_index} ({task_paths[args.target_index]})")
        merged_sd = agentic_reinforcement_merge_extract_unique(base_sd, task_vecs, args.target_index, threshold=threshold)
    elif merge_mode == "arm-svd":
        print(
            "\n[Merging] Using arm-svd with "
            f"svd_energy={args.svd_energy}, "
            f"svd_max_rank={args.svd_max_rank}, "
            f"subspace_sim_threshold={args.subspace_sim_threshold}, "
            f"private_scale={args.private_scale}, "
            f"adaptive_subspace_quantile={args.adaptive_subspace_quantile}, "
            f"shared_min_support={args.shared_min_support}, "
            f"private_merge_mode={args.private_merge_mode}..."
        )
        merged_sd, merge_diagnostics = agentic_reinforcement_merge_svd(
            base_sd,
            task_vecs,
            threshold=threshold,
            svd_energy=args.svd_energy,
            svd_max_rank=args.svd_max_rank,
            subspace_sim_threshold=args.subspace_sim_threshold,
            private_scale=args.private_scale,
            adaptive_subspace_quantile=args.adaptive_subspace_quantile,
            adaptive_subspace_floor=args.adaptive_subspace_floor,
            adaptive_subspace_ceiling=args.adaptive_subspace_ceiling,
            shared_min_agents=args.shared_min_agents,
            shared_min_support=args.shared_min_support,
            private_merge_mode=args.private_merge_mode,
            svd_oversample=args.svd_oversample,
            svd_niter=args.svd_niter,
        )
    else:
        raise ValueError(f"Unknown merge_mode: {merge_mode}")

    end_time = time.time()
    elapsed_seconds = end_time - start_time
    print(f"\n[Timer] Merge finished in {elapsed_seconds:.2f} seconds ({elapsed_seconds/60:.2f} minutes).")

    if args.save_diagnostics_only:
        print("[Save] Skipping merged model save because --save_diagnostics_only is enabled.")
    else:
        save_merged_model_and_tokenizer(base_path, merged_sd, output_dir=final_output_dir)
    save_merge_diagnostics(final_output_dir, merge_mode, merge_diagnostics)
