"""CLIP ViT-L/14 image / text encoder (L2-normalised embeddings)."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image


class CLIPEncoder:
    def __init__(self, model_id: str = "openai/clip-vit-large-patch14", device="cuda"):
        from transformers import CLIPModel, CLIPProcessor

        self.model = CLIPModel.from_pretrained(model_id, dtype=torch.float16).to(device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.device = device
        self.logit_scale = float(self.model.logit_scale.exp().item())

    @torch.no_grad()
    def images(self, imgs: list, batch: int = 64) -> np.ndarray:
        out = []
        for i in range(0, len(imgs), batch):
            chunk = [im if isinstance(im, Image.Image) else Image.fromarray(im) for im in imgs[i:i + batch]]
            px = self.processor(images=chunk, return_tensors="pt")["pixel_values"].to(self.device, torch.float16)
            f = self.model.get_image_features(pixel_values=px).float()
            out.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, self.model.config.projection_dim), np.float32)

    @torch.no_grad()
    def texts(self, phrases: list[str]) -> np.ndarray:
        tok = self.processor(text=phrases, return_tensors="pt", padding=True).to(self.device)
        f = self.model.get_text_features(**tok).float()
        return torch.nn.functional.normalize(f, dim=-1).cpu().numpy()
