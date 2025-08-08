#!/usr/bin/env python3
import os
import sys
import json
import argparse
import math
from typing import List, Tuple, Dict, Any, Optional

# Ensure we operate from the directory containing this script by default
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = SCRIPT_DIR

# Add UniIR/src to sys.path for imports
UNIIR_SRC_DIR = os.path.join(DEFAULT_ROOT, "UniIR", "src")
if os.path.isdir(UNIIR_SRC_DIR) and UNIIR_SRC_DIR not in sys.path:
    sys.path.insert(0, UNIIR_SRC_DIR)

# Try to import omegaconf to avoid torch.load errors with DictConfig / ContainerMetadata
try:
    from omegaconf import OmegaConf, DictConfig  # noqa: F401
except Exception:
    OmegaConf = None  # type: ignore
    DictConfig = None  # type: ignore

import torch
from torch import nn
import torch.nn.functional as F
from PIL import Image

# Use torchvision only for preprocessing
try:
    from torchvision import transforms
except Exception as e:
    raise RuntimeError("torchvision is required for preprocessing. Please install torchvision.") from e


def try_import_clip_score_fusion() -> Any:
    """Attempt to import CLIPScoreFusion from several likely module paths."""
    module_paths = [
        # Common patterns when adding UniIR/src to sys.path
        "models.clip_sf",
        "uniir.models.clip_sf",
        "model.clip_sf",
        "method.clip_sf",
        "clip_sf",
        # Some repos use nested directories
        "methods.clip_sf",
        "src.models.clip_sf",
    ]
    last_err = None
    for module_path in module_paths:
        try:
            mod = __import__(module_path, fromlist=["CLIPScoreFusion"])
            if hasattr(mod, "CLIPScoreFusion"):
                return getattr(mod, "CLIPScoreFusion")
        except Exception as e:
            last_err = e
            continue
    raise ImportError(
        "Unable to import CLIPScoreFusion. Ensure UniIR/src is present and contains models/clip_sf.py.\n"
        f"Tried modules: {module_paths}. Last error: {last_err}"
    )


def build_preprocess(image_size: int = 224) -> transforms.Compose:
    # Standard CLIP preprocessing
    return transforms.Compose([
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073),
                             std=(0.26862954, 0.26130258, 0.27577711)),
    ])


def safe_torch_load(path: str, map_location: str = "cpu") -> Any:
    """Robustly load a PyTorch checkpoint on CPU while avoiding OmegaConf pickle issues."""
    # Try PyTorch >= 2.0 weights_only path first
    try:
        return torch.load(path, map_location=map_location, weights_only=True)  # type: ignore[arg-type]
    except TypeError:
        # Older torch versions do not support weights_only
        pass
    except Exception:
        # If weights_only path failed for other reasons, fall back to standard load
        pass

    # Ensure omegaconf is imported to satisfy unpickler if present in checkpoint
    if OmegaConf is None:
        try:
            import omegaconf  # noqa: F401
        except Exception:
            # Continue even if not available; may still succeed if pickled objects are not required to load
            pass

    return torch.load(path, map_location=map_location)


def extract_clip_substate(full_state: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    """Extract the sub-state-dict for the 'clip_model' module, stripping the prefix."""
    # If this is already a flat state dict, just return it
    if all(isinstance(v, torch.Tensor) for v in full_state.values()):
        return full_state  # type: ignore[return-value]

    model_state = None
    if "model" in full_state and isinstance(full_state["model"], dict):
        model_state = full_state["model"]
    elif "state_dict" in full_state and isinstance(full_state["state_dict"], dict):
        model_state = full_state["state_dict"]
    else:
        # Fallback: maybe the checkpoint itself is already a state dict
        if all(isinstance(v, torch.Tensor) for v in full_state.values()):
            model_state = full_state  # type: ignore[assignment]

    if model_state is None:
        raise ValueError("Checkpoint does not contain a model state dict under 'model' or 'state_dict'.")

    # Choose keys for clip_model.*
    clip_keys = [k for k in model_state.keys() if k.startswith("clip_model.")]
    if len(clip_keys) == 0:
        # No prefix; maybe the whole dict is for clip
        if all(isinstance(v, torch.Tensor) for v in model_state.values()):
            return model_state  # type: ignore[return-value]
        raise ValueError("No 'clip_model.' keys found in checkpoint 'model' state.")

    substate: Dict[str, torch.Tensor] = {}
    for k in clip_keys:
        new_k = k[len("clip_model.") :]
        substate[new_k] = model_state[k]
    return substate


def instantiate_model(device: torch.device) -> nn.Module:
    CLIPScoreFusion = try_import_clip_score_fusion()

    # Try different init signatures
    init_attempts = [
        {"clip_model_name": "ViT-L/14"},
        {"backbone_name": "ViT-L/14"},
        {"visual_model": "ViT-L/14"},
        {"clip_backbone": "ViT-L/14"},
        {},
    ]
    last_err: Optional[Exception] = None
    for kwargs in init_attempts:
        try:
            model = CLIPScoreFusion(**kwargs)
            model.to(device)
            model.eval()
            return model
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Failed to instantiate CLIPScoreFusion with ViT-L/14. Last error: {last_err}")


@torch.no_grad()
def load_weights_into_model(model: nn.Module, ckpt_path: str) -> Tuple[List[str], List[str]]:
    ckpt = safe_torch_load(ckpt_path, map_location="cpu")
    substate = extract_clip_substate(ckpt)

    # Determine whether the model has an attribute for clip submodule
    clip_attr_candidates = [
        "clip_model",
        "clip",
        "backbone",
        "visual_text_backbone",
    ]
    target_module = None
    for attr in clip_attr_candidates:
        if hasattr(model, attr):
            target_module = getattr(model, attr)
            break

    missing_keys: List[str] = []
    unexpected_keys: List[str] = []

    if target_module is not None:
        model_state_keys = set(target_module.state_dict().keys())
        load_state = target_module.load_state_dict(substate, strict=False)
        missing_keys = list(load_state.missing_keys)
        unexpected_keys = list(load_state.unexpected_keys)

        # If nothing loaded, try loading into the full model
        if len(model_state_keys.intersection(set(substate.keys()))) == 0:
            load_state = model.load_state_dict(substate, strict=False)
            missing_keys = list(load_state.missing_keys)
            unexpected_keys = list(load_state.unexpected_keys)
    else:
        load_state = model.load_state_dict(substate, strict=False)
        missing_keys = list(load_state.missing_keys)
        unexpected_keys = list(load_state.unexpected_keys)

    return missing_keys, unexpected_keys


def read_texts(jsonl_path: str) -> List[str]:
    texts: List[str] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict) and "text" in obj:
                    texts.append(str(obj["text"]))
            except json.JSONDecodeError:
                continue
    return texts


def list_images(images_dir: str) -> List[str]:
    # Expect images named 0.jpg, 1.jpg, ... but we will sort by numeric prefix if possible
    paths = []
    for name in os.listdir(images_dir):
        lower = name.lower()
        if lower.endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
            paths.append(os.path.join(images_dir, name))
    def numeric_key(p: str) -> Tuple[int, str]:
        base = os.path.basename(p)
        stem = os.path.splitext(base)[0]
        try:
            return (int(stem), base)
        except ValueError:
            return (math.inf, base)
    paths.sort(key=numeric_key)
    return paths


@torch.no_grad()
def encode_images(model: nn.Module, image_paths: List[str], preprocess: transforms.Compose, device: torch.device, batch_size: int = 32) -> torch.Tensor:
    embeddings: List[torch.Tensor] = []

    # resolve encode_image function
    def get_image_encoder(m: nn.Module):
        if hasattr(m, "encode_image"):
            return m.encode_image
        if hasattr(m, "get_image_features"):
            return m.get_image_features
        if hasattr(m, "forward_image"):
            return m.forward_image
        # try submodule
        for attr in ["clip_model", "clip", "backbone", "visual_text_backbone"]:
            if hasattr(m, attr):
                sub = getattr(m, attr)
                if hasattr(sub, "encode_image"):
                    return sub.encode_image
                if hasattr(sub, "get_image_features"):
                    return sub.get_image_features
                if hasattr(sub, "forward_image"):
                    return sub.forward_image
        raise AttributeError("Model does not expose image encoding API")

    image_encoder = get_image_encoder(model)

    for start in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[start:start+batch_size]
        batch_tensors: List[torch.Tensor] = []
        for p in batch_paths:
            with Image.open(p) as img:
                img = img.convert("RGB")
                batch_tensors.append(preprocess(img))
        if len(batch_tensors) == 0:
            continue
        pixel_batch = torch.stack(batch_tensors, dim=0).to(device)
        feats = image_encoder(pixel_batch)
        if isinstance(feats, (list, tuple)):
            feats = feats[0]
        feats = feats.float()
        embeddings.append(feats.cpu())

    if len(embeddings) == 0:
        return torch.empty(0, 0)
    all_feats = torch.cat(embeddings, dim=0)
    all_feats = F.normalize(all_feats, dim=-1)
    return all_feats


@torch.no_grad()
def encode_texts(model: nn.Module, texts: List[str], device: torch.device, batch_size: int = 64) -> torch.Tensor:
    # resolve encode_text function
    def get_text_encoder(m: nn.Module):
        if hasattr(m, "encode_text"):
            return m.encode_text
        if hasattr(m, "get_text_features"):
            return m.get_text_features
        if hasattr(m, "forward_text"):
            return m.forward_text
        for attr in ["clip_model", "clip", "backbone", "visual_text_backbone"]:
            if hasattr(m, attr):
                sub = getattr(m, attr)
                if hasattr(sub, "encode_text"):
                    return sub.encode_text
                if hasattr(sub, "get_text_features"):
                    return sub.get_text_features
                if hasattr(sub, "forward_text"):
                    return sub.forward_text
        raise AttributeError("Model does not expose text encoding API")

    text_encoder = get_text_encoder(model)

    # If the encoder expects tokenized inputs internally, passing raw strings often works in wrapped models.
    # Otherwise, if it expects tokens, this function may need adjustment according to UniIR implementation.
    embeddings: List[torch.Tensor] = []
    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start:start+batch_size]
        feats = text_encoder(batch_texts)
        if isinstance(feats, (list, tuple)):
            feats = feats[0]
        feats = feats.float()
        embeddings.append(feats.cpu())
    if len(embeddings) == 0:
        return torch.empty(0, 0)
    all_feats = torch.cat(embeddings, dim=0)
    all_feats = F.normalize(all_feats, dim=-1)
    return all_feats


def compute_topk(sim_matrix: torch.Tensor, k: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
    # sim_matrix: [num_texts, num_images]
    scores, indices = torch.topk(sim_matrix, k=min(k, sim_matrix.size(1)), dim=1)
    return indices, scores


def main():
    parser = argparse.ArgumentParser(description="CPU-only retrieval demo using UniIR CLIPScoreFusion")
    parser.add_argument("--images_dir", type=str, default=os.path.join(DEFAULT_ROOT, "demo", "images"), help="Directory of images")
    parser.add_argument("--text_file", type=str, default=os.path.join(DEFAULT_ROOT, "demo", "text.jsonl"), help="JSONL file with {\"text\": \"...\"}")
    parser.add_argument("--checkpoint", type=str, default=os.path.join(DEFAULT_ROOT, "UniIR", "checkpoint", "clip_sf_large.pth"), help="Path to clip_sf_large.pth")
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--no_emoji", action="store_true", help="Disable emoji in output")
    args = parser.parse_args()

    device = torch.device("cpu")

    # Prepare data
    if not os.path.isdir(args.images_dir):
        raise FileNotFoundError(f"Images directory not found: {args.images_dir}")
    if not os.path.isfile(args.text_file):
        raise FileNotFoundError(f"Text file not found: {args.text_file}")
    if not os.path.isfile(args.checkpoint):
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    texts = read_texts(args.text_file)
    image_paths = list_images(args.images_dir)
    if len(texts) == 0:
        raise RuntimeError("No texts loaded from JSONL.")
    if len(image_paths) == 0:
        raise RuntimeError("No images found in images_dir.")

    preprocess = build_preprocess(args.image_size)

    # Build and load model
    model = instantiate_model(device)
    missing, unexpected = load_weights_into_model(model, args.checkpoint)

    if len(missing) > 0:
        print(f"[Warning] Missing keys when loading weights ({len(missing)}): {missing[:20]}{' ...' if len(missing) > 20 else ''}")
    if len(unexpected) > 0:
        print(f"[Warning] Unexpected keys when loading weights ({len(unexpected)}): {unexpected[:20]}{' ...' if len(unexpected) > 20 else ''}")

    # Encode
    image_feats = encode_images(model, image_paths, preprocess, device, batch_size=args.batch_size)
    text_feats = encode_texts(model, texts, device, batch_size=max(1, args.batch_size * 2))

    # Similarity: cosine via dot product because both normalized
    sim = text_feats @ image_feats.t()  # [num_texts, num_images]
    topk_idx, topk_scores = compute_topk(sim, k=args.topk)

    # Output
    emoji_text = "📝" if not args.no_emoji else ""
    emoji_image = "🖼️" if not args.no_emoji else ""

    for i, text in enumerate(texts):
        print(f"{emoji_text} Text {i}: {text}")
        print(f"{emoji_image} Top-{args.topk} images:")
        for rank in range(topk_idx.size(1)):
            img_index = topk_idx[i, rank].item()
            score = topk_scores[i, rank].item()
            img_name = os.path.basename(image_paths[img_index])
            print(f"  #{rank+1}: index={img_index} name={img_name} score={score:.4f}")
        print()


if __name__ == "__main__":
    main()