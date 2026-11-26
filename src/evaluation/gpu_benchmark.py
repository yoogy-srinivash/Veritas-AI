"""GPU environment validation, CLIP ViT-L/14 benchmark, and UniversalFakeDetect compatibility check."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from src.config import configure_local_caches, detect_runtime_environment, get_project_root, load_config
from src.models.clip_backbone import FrozenCLIPBackbone
from src.models.ufd_detector import UniversalFakeDetectHead


def run_nvidia_smi_summary() -> dict[str, Any]:
    """Capture actual nvidia-smi output and parsed GPU/driver info."""
    try:
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total,memory.free,memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=15,
        ).strip()
        full_text = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.STDOUT, timeout=15)
        parts = [p.strip() for p in raw.splitlines()[0].split(",")] if raw else []
        return {
            "available": True,
            "gpu_name": parts[0] if len(parts) > 0 else None,
            "driver_version": parts[1] if len(parts) > 1 else None,
            "memory_total_mib": int(parts[2]) if len(parts) > 2 else None,
            "memory_free_mib": int(parts[3]) if len(parts) > 3 else None,
            "memory_used_mib": int(parts[4]) if len(parts) > 4 else None,
            "raw_nvidia_smi": full_text,
        }
    except Exception as exc:
        return {"available": False, "error": str(exc)}


def validate_gpu_environment(reports_dir: Path) -> dict[str, Any]:
    """Verify CUDA PyTorch, run an actual GPU tensor matmul, and save report."""
    env = detect_runtime_environment()
    smi = run_nvidia_smi_summary()

    cuda_test: dict[str, Any] = {"executed": False}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        t0 = time.perf_counter()
        a = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
        b = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
        c = a @ b
        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cuda_test = {
            "executed": True,
            "tensor_device": str(c.device),
            "tensor_shape": list(c.shape),
            "checksum": round(float(c.float().mean().item()), 6),
            "matmul_ms": round(elapsed_ms, 3),
            "cuda_free_gb": round(free_bytes / 1e9, 3),
            "cuda_total_gb": round(total_bytes / 1e9, 3),
            "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 1e6, 2),
        }

    report = {
        "runtime_environment": asdict(env),
        "nvidia_smi": smi,
        "cuda_tensor_test": cuda_test,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "gpu_environment_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def _make_representative_images(n: int) -> list[Image.Image]:
    rng = np.random.default_rng(42)
    imgs: list[Image.Image] = []
    for i in range(n):
        arr = rng.integers(0, 256, size=(320, 400, 3), dtype=np.uint8)
        # Add structured block so images are non-uniform
        arr[40:180, 60:240, 0] = (i * 37) % 255
        imgs.append(Image.fromarray(arr, mode="RGB"))
    return imgs


def benchmark_clip_on_gpu(
    cfg: dict[str, Any],
    reports_dir: Path,
    batch_sizes: tuple[int, ...] = (1, 4, 8, 16, 32, 64),
) -> tuple[dict[str, Any], FrozenCLIPBackbone]:
    """Load CLIP ViT-L/14 on CUDA and benchmark image/text forward passes across batch sizes."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for CLIP GPU benchmark but torch.cuda.is_available() is False.")

    cache_dirs = configure_local_caches(cfg)
    clip_cfg = cfg["models"]["clip"]
    use_fp16 = bool(clip_cfg.get("use_fp16_on_cuda", True))

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t_load0 = time.perf_counter()
    backbone = FrozenCLIPBackbone(
        model_id=clip_cfg["backbone_id"],
        device="cuda",
        cache_dir=cache_dirs["hf_cache"],
        use_fp16=use_fp16,
    )
    torch.cuda.synchronize()
    load_sec = time.perf_counter() - t_load0

    param_device = next(backbone.model.parameters()).device
    if param_device.type != "cuda":
        raise RuntimeError(f"Unintended fallback: CLIP model on {param_device}")

    trainable_params = sum(p.numel() for p in backbone.model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in backbone.model.parameters())
    model_mem_mb = round(torch.cuda.memory_allocated() / 1e6, 2)

    # Warmup
    warm_imgs = _make_representative_images(2)
    warm_txts = ["A journalist interviews a spokesperson outside parliament.", "Breaking news photo from London."]
    _ = backbone.encode_pair(warm_imgs, warm_txts)
    torch.cuda.synchronize()

    results: list[dict[str, Any]] = []
    max_safe_batch = 1
    for bs in batch_sizes:
        imgs = _make_representative_images(bs)
        txts = [f"Representative news caption number {i} in London on November 25, 2026." for i in range(bs)]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            t0 = time.perf_counter()
            img_raw, img_norm = backbone.encode_images(imgs)
            torch.cuda.synchronize()
            img_sec = time.perf_counter() - t0

            t1 = time.perf_counter()
            txt_raw, txt_norm = backbone.encode_texts(txts)
            torch.cuda.synchronize()
            txt_sec = time.perf_counter() - t1

            peak_alloc_mb = round(torch.cuda.max_memory_allocated() / 1e6, 2)
            peak_res_mb = round(torch.cuda.max_memory_reserved() / 1e6, 2)

            assert img_raw.shape == (bs, 768)
            assert img_norm.shape == (bs, 768)
            assert txt_raw.shape == (bs, 768)
            assert txt_norm.shape == (bs, 768)
            assert torch.isfinite(img_raw).all() and torch.isfinite(txt_raw).all()

            results.append(
                {
                    "batch_size": bs,
                    "status": "PASS",
                    "image_sec": round(img_sec, 4),
                    "images_per_sec": round(bs / img_sec, 2),
                    "text_sec": round(txt_sec, 4),
                    "texts_per_sec": round(bs / txt_sec, 2),
                    "peak_allocated_mb": peak_alloc_mb,
                    "peak_reserved_mb": peak_res_mb,
                }
            )
            max_safe_batch = bs
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            results.append(
                {
                    "batch_size": bs,
                    "status": "OOM",
                    "error": str(exc),
                }
            )
            break

    report = {
        "model_id": clip_cfg["backbone_id"],
        "cache_dir": cache_dirs["hf_cache"],
        "device": str(param_device),
        "precision": "fp16" if backbone.use_fp16 else "fp32",
        "total_params": total_params,
        "trainable_params": trainable_params,
        "load_seconds": round(load_sec, 3),
        "model_loaded_allocated_mb": model_mem_mb,
        "max_tested_safe_batch_size": max_safe_batch,
        "recommended_batch_size": min(32, max_safe_batch),
        "batches": results,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "clip_gpu_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report, backbone


def validate_ufd_compatibility(
    cfg: dict[str, Any],
    backbone: FrozenCLIPBackbone,
    reports_dir: Path,
) -> dict[str, Any]:
    """Validate UniversalFakeDetect pipeline: unnormalized features, preprocessing, and OpenAI CLIP parity."""
    root = get_project_root()
    weights_path = root / cfg["models"]["ufd"]["local_weights_path"]
    ufd_head = UniversalFakeDetectHead.from_pretrained(weights_path, device=backbone.device)

    # Representative synthetic and natural-like RGB test images >= 256x256
    test_imgs = _make_representative_images(4)

    # 1. Official UniversalFakeDetect validate.py preprocessing: CenterCrop(224) + ToTensor + CLIP Normalize
    ufd_transform = transforms.Compose(
        [
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.48145466, 0.4578275, 0.40821073),
                std=(0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )
    ufd_tensors = torch.stack([ufd_transform(im) for im in test_imgs])
    raw_ufd, norm_ufd = backbone.encode_image_tensors(ufd_tensors)

    # 2. Standard CLIPProcessor preprocessing (Resize(224, BICUBIC) + CenterCrop(224))
    raw_clip_proc, norm_clip_proc = backbone.encode_images(test_imgs)

    with torch.no_grad():
        logits_raw_ufd = ufd_head(raw_ufd).squeeze(-1)
        probs_raw_ufd = torch.sigmoid(logits_raw_ufd)

        logits_raw_clip = ufd_head(raw_clip_proc).squeeze(-1)
        probs_raw_clip = torch.sigmoid(logits_raw_clip)

        # Misuse demonstration: passing L2-normalized features instead of raw features
        probs_norm_misuse = ufd_head.predict_proba(norm_ufd)

    # 3. Optional numerical parity check if official openai `clip` package is installed
    openai_clip_parity: dict[str, Any] = {"installed": False}
    try:
        import clip as openai_clip  # type: ignore

        openai_clip_parity["installed"] = True
        cache_root = Path(cfg["resolved_paths"]["cache"]) / "openai_clip"
        oa_model, _ = openai_clip.load("ViT-L/14", device=str(backbone.device), download_root=str(cache_root))
        oa_model.eval()
        with torch.no_grad():
            inp = ufd_tensors.to(backbone.device)
            if backbone.use_fp16:
                oa_feat = oa_model.encode_image(inp.half()).float()
            else:
                oa_feat = oa_model.encode_image(inp.float()).float()
            oa_logits = ufd_head(oa_feat).squeeze(-1)
            oa_probs = torch.sigmoid(oa_logits)

        max_feat_diff = float((raw_ufd - oa_feat).abs().max().item())
        cos_sim = float(F.cosine_similarity(raw_ufd, oa_feat, dim=-1).mean().item())
        max_prob_diff = float((probs_raw_ufd - oa_probs).abs().max().item())
        openai_clip_parity.update(
            {
                "max_feature_abs_diff": round(max_feat_diff, 6),
                "mean_feature_cosine_similarity": round(cos_sim, 6),
                "max_prob_abs_diff": round(max_prob_diff, 6),
                "parity_pass": max_prob_diff < 0.01,
            }
        )
    except ImportError:
        openai_clip_parity["note"] = "Official `clip` package not installed; tested via Hugging Face `openai/clip-vit-large-patch14` weights."

    report = {
        "weights_path": str(weights_path),
        "weight_shape": [1, 768],
        "bias_value": round(float(ufd_head.fc.bias.item()), 6),
        "label_ordering": {"0": "real", "1": "fake_synthetic"},
        "uses_unnormalized_clip_features": True,
        "preprocessing_comparison": {
            "ufd_official_centercrop224": {
                "raw_feature_l2_norms": [round(float(x), 4) for x in raw_ufd.norm(dim=-1).tolist()],
                "logits": [round(float(x), 6) for x in logits_raw_ufd.tolist()],
                "probs_synthetic": [round(float(x), 6) for x in probs_raw_ufd.tolist()],
            },
            "clip_processor_resize_and_centercrop224": {
                "raw_feature_l2_norms": [round(float(x), 4) for x in raw_clip_proc.norm(dim=-1).tolist()],
                "logits": [round(float(x), 6) for x in logits_raw_clip.tolist()],
                "probs_synthetic": [round(float(x), 6) for x in probs_raw_clip.tolist()],
            },
            "normalized_feature_misuse_probs": [round(float(x), 6) for x in probs_norm_misuse.tolist()],
            "max_prob_diff_centercrop_vs_resize": round(float((probs_raw_ufd - probs_raw_clip).abs().max().item()), 6),
        },
        "openai_clip_parity": openai_clip_parity,
        "findings": [
            "UniversalFakeDetect applies nn.Linear(768, 1) to unnormalized CLIP ViT-L/14 image embeddings (L2 norm ~15-25); L2-normalized features distort logit scale.",
            "UniversalFakeDetect validate.py uses CenterCrop(224) without Resize(224) for >=224px images to preserve high-frequency artifacts, whereas multimodal CLIPProcessor uses Resize(224, BICUBIC) + CenterCrop(224). Keep UFD preprocessing separate from multimodal CLIP preprocessing.",
        ],
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(reports_dir / "ufd_compatibility_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    cfg = load_config()
    reports_dir = Path(cfg["resolved_paths"]["reports"])
    gpu_rep = validate_gpu_environment(reports_dir)
    print("GPU_ENV_PASS:", gpu_rep["cuda_tensor_test"].get("executed", False))
    clip_rep, backbone = benchmark_clip_on_gpu(cfg, reports_dir)
    print("CLIP_MAX_SAFE_BS:", clip_rep["max_tested_safe_batch_size"], "LOAD_S:", clip_rep["load_seconds"])
    ufd_rep = validate_ufd_compatibility(cfg, backbone, reports_dir)
    print("UFD_COMPAT_DONE:", ufd_rep["openai_clip_parity"])


if __name__ == "__main__":
    main()
