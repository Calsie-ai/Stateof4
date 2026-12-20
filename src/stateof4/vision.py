import argparse
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForImageClassification


class GPU4StateRGBGate:
    def __init__(self, res: int = 518, patch: int = 14, device: str = "cuda"):
        self.res = res
        self.patch = patch
        self.grid = res // patch
        self.device = device

        h1d = torch.hann_window(res, device=device, dtype=torch.float32)
        self.hann = torch.outer(h1d, h1d)
        ys = torch.linspace(-1.0, 1.0, res, device=device)
        xs = torch.linspace(-1.0, 1.0, res, device=device)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.base_grid = torch.stack([gx, gy], dim=-1).unsqueeze(0)

        self.reset()

    def reset(self):
        self.prev_gray_fft = None
        self.ref_rgb = None
        self.state = None
        self.hold_ms = None

    @torch.no_grad()
    def step(self, rgb_gpu_u8: torch.Tensor, dt_ms: float) -> torch.Tensor:
        rgb_f = rgb_gpu_u8.to(torch.float32)
        gray_f = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
        gray_fft = torch.fft.rfft2((gray_f - gray_f.mean()) * self.hann)

        if self.ref_rgb is None:
            self.ref_rgb = rgb_f.clone()
            self.prev_gray_fft = gray_fft
            self.state = torch.zeros((self.res, self.res), dtype=torch.uint8, device=self.device)
            self.hold_ms = torch.full((self.res, self.res), 100.0, dtype=torch.float32, device=self.device)
            return torch.ones(self.grid * self.grid, dtype=torch.bool, device=self.device)

        cross_power = gray_fft * torch.conj(self.prev_gray_fft)
        cross_power = cross_power / (torch.abs(cross_power) + 1e-8)
        corr = torch.fft.irfft2(cross_power, s=(self.res, self.res))
        max_idx = torch.argmax(corr)
        py = int((max_idx // self.res).item())
        px = int((max_idx % self.res).item())
        dy = py if py < self.res // 2 else py - self.res
        dx = px if px < self.res // 2 else px - self.res
        self.prev_gray_fft = gray_fft

        if dx != 0 or dy != 0:
            shift_grid = self.base_grid.clone()
            shift_grid[..., 0] -= (2.0 * dx / (self.res - 1))
            shift_grid[..., 1] -= (2.0 * dy / (self.res - 1))

            self.ref_rgb = F.grid_sample(
                self.ref_rgb.permute(2, 0, 1).unsqueeze(0),
                shift_grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).squeeze(0).permute(1, 2, 0)

            self.state = F.grid_sample(
                self.state.float().unsqueeze(0).unsqueeze(0),
                shift_grid,
                mode="nearest",
                padding_mode="border",
                align_corners=True,
            ).squeeze(0).squeeze(0).to(torch.uint8)

            self.hold_ms = F.grid_sample(
                self.hold_ms.unsqueeze(0).unsqueeze(0),
                shift_grid,
                mode="nearest",
                padding_mode="zeros",
                align_corners=True,
            ).squeeze(0).squeeze(0)

        border = int(max(abs(dx), abs(dy))) + 2
        valid_mask = torch.zeros((self.res, self.res), dtype=torch.bool, device=self.device)
        if border < self.res // 2:
            valid_mask[border : self.res - border, border : self.res - border] = True

        diff_rgb = torch.max(torch.abs(rgb_f - self.ref_rgb), dim=-1).values
        flip_to_1 = valid_mask & (self.state == 0) & (diff_rgb > 18.0)
        flip_to_0 = valid_mask & (self.state == 1) & (diff_rgb < 9.0)
        changed = flip_to_1 | flip_to_0

        self.state = torch.where(flip_to_1, 1, torch.where(flip_to_0, 0, self.state))
        settled = valid_mask & (self.hold_ms >= 150.0)
        self.ref_rgb = torch.where(settled.unsqueeze(-1), 0.85 * self.ref_rgb + 0.15 * rgb_f, self.ref_rgb)
        self.hold_ms = torch.where(changed, dt_ms, self.hold_ms + dt_ms)

        active_px = (valid_mask & ((self.hold_ms < 100.0) | ((self.state == 1) & (self.hold_ms < 250.0)))).float()
        patch_density = active_px.view(self.grid, self.patch, self.grid, self.patch).mean(dim=(1, 3))
        return (patch_density >= 0.06).flatten()


class TrueKVCachedDINOv2(torch.nn.Module):
    def __init__(self, base_model: torch.nn.Module, dense_fallback_thresh: int = 950):
        super().__init__()
        self.base_model = base_model
        self.dinov2 = base_model.dinov2
        self.classifier = base_model.classifier
        self.dense_fallback_thresh = dense_fallback_thresh
        self.blocks = (
            self.dinov2.encoder.layer
            if hasattr(self.dinov2, "encoder")
            else getattr(self.dinov2, "layer", getattr(self.dinov2, "layers", None))
        )
        self.kv_cache = None

    def reset(self):
        self.kv_cache = None

    def _get_qkv_proj(self, blk):
        attn_mod = getattr(blk.attention, "attention", blk.attention)
        q_proj = getattr(attn_mod, "query", getattr(attn_mod, "q_proj", None))
        k_proj = getattr(attn_mod, "key", getattr(attn_mod, "k_proj", None))
        v_proj = getattr(attn_mod, "value", getattr(attn_mod, "v_proj", None))
        out_proj = getattr(blk.attention, "output", getattr(attn_mod, "o_proj", getattr(attn_mod, "out_proj", None)))
        num_heads = getattr(attn_mod, "num_attention_heads", getattr(attn_mod, "num_heads", 12))
        return q_proj, k_proj, v_proj, out_proj, num_heads

    def _apply_out_proj(self, out_proj, ctx, residual_norm1):
        if isinstance(out_proj, torch.nn.Linear):
            return out_proj(ctx)
        return out_proj(ctx, residual_norm1)

    @torch.no_grad()
    def forward(self, pixel_values: torch.Tensor, active_mask: torch.Tensor = None):
        n_active = int(active_mask.sum().item()) if active_mask is not None else 1369

        if active_mask is not None and n_active > self.dense_fallback_thresh:
            self.kv_cache = None
            return self.base_model(pixel_values=pixel_values).logits, "dense_fallback"

        emb = self.dinov2.embeddings(pixel_values)

        if active_mask is None or self.kv_cache is None or active_mask.all():
            self.kv_cache = []
            h = emb
            for blk in self.blocks:
                norm1 = blk.norm1(h)
                q_proj, k_proj, v_proj, out_proj, H = self._get_qkv_proj(blk)
                B, N, C = norm1.shape
                D = C // H
                q = q_proj(norm1).view(B, N, H, D).transpose(1, 2)
                k = k_proj(norm1).view(B, N, H, D).transpose(1, 2)
                v = v_proj(norm1).view(B, N, H, D).transpose(1, 2)
                ctx = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C)
                attn_out = self._apply_out_proj(out_proj, ctx, norm1)
                h = h + (blk.layer_scale1(attn_out) if hasattr(blk, "layer_scale1") else attn_out)
                norm2 = blk.norm2(h)
                mlp_out = blk.mlp(norm2)
                h = h + (blk.layer_scale2(mlp_out) if hasattr(blk, "layer_scale2") else mlp_out)
                self.kv_cache.append([k[:, :, 1:, :].detach(), v[:, :, 1:, :].detach(), h[:, 1:, :].detach()])
            seq_out = self.dinov2.layernorm(h)
            logits = self.classifier(torch.cat([seq_out[:, 0, :], seq_out[:, 1:, :].mean(dim=1)], dim=-1))
            return logits, "cache_init"

        active_idx = torch.nonzero(active_mask, as_tuple=True)[0]
        h_sparse = torch.cat([emb[:, :1, :], emb[:, 1:, :][:, active_idx, :]], dim=1)

        for l_idx, blk in enumerate(self.blocks):
            k_full, v_full, h_full_prev = self.kv_cache[l_idx]
            norm1 = blk.norm1(h_sparse)
            q_proj, k_proj, v_proj, out_proj, H = self._get_qkv_proj(blk)
            B, M1, C = norm1.shape
            D = C // H

            q_sp = q_proj(norm1).view(B, M1, H, D).transpose(1, 2)
            k_sp = k_proj(norm1).view(B, M1, H, D).transpose(1, 2)
            v_sp = v_proj(norm1).view(B, M1, H, D).transpose(1, 2)

            k_all = torch.cat([k_sp[:, :, :1, :], k_full], dim=2)
            v_all = torch.cat([v_sp[:, :, :1, :], v_full], dim=2)
            k_all[:, :, 1 + active_idx, :] = k_sp[:, :, 1:, :]
            v_all[:, :, 1 + active_idx, :] = v_sp[:, :, 1:, :]

            ctx = F.scaled_dot_product_attention(q_sp, k_all, v_all).transpose(1, 2).reshape(B, M1, C)
            attn_out = self._apply_out_proj(out_proj, ctx, norm1)
            h_sparse = h_sparse + (blk.layer_scale1(attn_out) if hasattr(blk, "layer_scale1") else attn_out)

            norm2 = blk.norm2(h_sparse)
            mlp_out = blk.mlp(norm2)
            h_sparse = h_sparse + (blk.layer_scale2(mlp_out) if hasattr(blk, "layer_scale2") else mlp_out)

            h_new_full = h_full_prev.clone()
            h_new_full[:, active_idx, :] = h_sparse[:, 1:, :].detach()
            self.kv_cache[l_idx] = [k_all[:, :, 1:, :].detach(), v_all[:, :, 1:, :].detach(), h_new_full]

        full_h = torch.cat([h_sparse[:, :1, :], self.kv_cache[-1][2]], dim=1)
        seq_out = self.dinov2.layernorm(full_h)
        logits = self.classifier(torch.cat([seq_out[:, 0, :], seq_out[:, 1:, :].mean(dim=1)], dim=-1))
        return logits, "sparse_kv"


def sync(device: str):
    if device == "cuda":
        torch.cuda.synchronize()


def preprocess_frame_gpu(bgr_frame: np.ndarray, res: int, device: str):
    resized = cv2.resize(bgr_frame, (res, res))
    rgb_np = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    rgb_u8 = torch.from_numpy(rgb_np).to(device=device, non_blocking=True)

    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    px = (rgb_u8.permute(2, 0, 1).unsqueeze(0).float() / 255.0 - mean) / std
    return resized, rgb_u8, px


def run_live_or_video(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Loading {args.model} on {device.upper()}...")
    model = AutoModelForImageClassification.from_pretrained(args.model).to(device).eval()
    cached_model = TrueKVCachedDINOv2(model, dense_fallback_thresh=args.fallback_thresh).to(device).eval()

    res = 518
    patch = 14
    gate = GPU4StateRGBGate(res=res, patch=patch, device=device)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {args.source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or fps > 240:
        fps = 30.0
    dt_ms = 1000.0 / fps

    dummy = torch.zeros((1, 3, res, res), device=device)
    with torch.no_grad():
        for _ in range(3):
            _ = model(pixel_values=dummy)
    sync(device)

    print(f"[INFO] Running inference on source='{args.source}' (Press 'q' in window to quit)...")
    frame_idx = 0
    last_label = "initializing"
    last_conf = 0.0
    total_ms = 0.0
    token_history = []
    mode_counts = {"idle_skip": 0, "sparse_kv": 0, "cache_init": 0, "dense_fallback": 0}

    while True:
        if args.max_frames > 0 and frame_idx >= args.max_frames:
            break
        ret, frame = cap.read()
        if not ret:
            break

        sync(device)
        t0 = time.perf_counter()

        vis_frame, rgb_u8, px = preprocess_frame_gpu(frame, res, device)
        patch_mask = gate.step(rgb_u8, dt_ms)
        n_active = int(patch_mask.sum().item())
        token_history.append(n_active)

        if n_active < 10:
            mode = "idle_skip"
        else:
            logits, mode = cached_model(px, active_mask=patch_mask)
            probs = torch.softmax(logits, dim=-1)
            conf, pred_id = torch.max(probs, dim=-1)
            last_label = model.config.id2label[pred_id.item()]
            last_conf = conf.item() * 100.0

        sync(device)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        total_ms += elapsed_ms
        mode_counts[mode] = mode_counts.get(mode, 0) + 1
        frame_idx += 1

        if args.display:
            grid_dim = res // patch
            mask_2d = patch_mask.view(grid_dim, grid_dim).cpu().numpy().astype(np.uint8)
            mask_up = cv2.resize(mask_2d, (res, res), interpolation=cv2.INTER_NEAREST)
            overlay = vis_frame.copy()
            overlay[mask_up == 1] = (0, 255, 0)
            blended = cv2.addWeighted(vis_frame, 0.80, overlay, 0.20, 0)

            inst_fps = 1000.0 / max(0.1, elapsed_ms)
            cv2.putText(blended, f"Class: {last_label} ({last_conf:.1f}%)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.putText(blended, f"Mode: {mode} | Tokens: {n_active}/1369 | {inst_fps:.1f} FPS", (12, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 180), 2)
            cv2.imshow("4-State RGB KV-Cache Vision Engine", blended)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if args.display:
        cv2.destroyAllWindows()

    if frame_idx > 0:
        avg_fps = (frame_idx * 1000.0) / max(0.1, total_ms)
        avg_tok = float(np.mean(token_history))
        print("=== LOCAL 4-STATE RGB KV-CACHE SUMMARY ===")
        print(f"Frames Processed : {frame_idx}")
        print(f"Total Time       : {total_ms:.1f} ms ({avg_fps:.1f} FPS)")
        print(f"Avg Active Tokens: {avg_tok:.1f} / 1369 ({100.0 * (1.0 - avg_tok / 1369.0):.1f}% mask-inactive)")
        print(f"Execution Modes  : {mode_counts}")
        print(f"Final Prediction : '{last_label}' ({last_conf:.1f}%)")


def run_ab_benchmark(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if isinstance(args.source, str) and args.source.isdigit():
        raise ValueError("--benchmark requires a video file path, not a live webcam index.")

    print(f"[BENCHMARK] Loading {args.model} on {device.upper()}...")
    model = AutoModelForImageClassification.from_pretrained(args.model).to(device).eval()
    cached_model = TrueKVCachedDINOv2(model, dense_fallback_thresh=args.fallback_thresh).to(device).eval()

    res, patch = 518, 14
    cap = cv2.VideoCapture(args.source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dt_ms = 1000.0 / fps

    frames_rgb_u8, frames_px = [], []
    limit = args.max_frames if args.max_frames > 0 else 60
    while len(frames_px) < limit:
        ret, frame = cap.read()
        if not ret:
            break
        _, rgb_u8, px = preprocess_frame_gpu(frame, res, device)
        frames_rgb_u8.append(rgb_u8)
        frames_px.append(px)
    cap.release()

    with torch.no_grad():
        for _ in range(5):
            _ = model(pixel_values=frames_px[0])
    sync(device)

    sync(device)
    t0 = time.perf_counter()
    std_preds = []
    with torch.no_grad():
        for px in frames_px:
            logits = model(pixel_values=px).logits
            std_preds.append(model.config.id2label[logits.argmax(-1).item()])
    sync(device)
    std_ms = (time.perf_counter() - t0) * 1000.0

    gate = GPU4StateRGBGate(res=res, patch=patch, device=device)
    cached_model.reset()
    sync(device)
    t1 = time.perf_counter()
    gated_preds, token_counts = [], []
    last_label = std_preds[0]

    with torch.no_grad():
        for i in range(len(frames_px)):
            patch_mask = gate.step(frames_rgb_u8[i], dt_ms)
            n_active = int(patch_mask.sum().item())
            token_counts.append(n_active)
            if n_active >= 10:
                logits, _ = cached_model(frames_px[i], active_mask=patch_mask)
                last_label = model.config.id2label[logits.argmax(-1).item()]
            gated_preds.append(last_label)
    sync(device)
    gated_ms = (time.perf_counter() - t1) * 1000.0

    parity = 100.0 * sum(a == b for a, b in zip(std_preds, gated_preds)) / len(std_preds)
    avg_tok = float(np.mean(token_counts))
    print(f"=== BENCHMARK RESULTS ({len(frames_px)} FRAMES) ===")
    print(f"1. Standard Dense DINOv2 : {std_ms:7.1f} ms | 1369.0 avg tokens | 100.0% parity")
    print(f"2. 4-State RGB KV-Cache  : {gated_ms:7.1f} ms | {avg_tok:6.1f} avg tokens | {parity:5.1f}% parity")
    print(f"Wall-Clock Speedup       : {std_ms / max(0.1, gated_ms):.2f}x faster")


def main():
    parser = argparse.ArgumentParser(description="4-State RGB KV-Cache Vision Transformer Engine")
    parser.add_argument("--source", type=str, default="0", help="Video file path (.mp4/.avi) or webcam index (e.g., '0')")
    parser.add_argument("--model", type=str, default="facebook/dinov2-base-imagenet1k-1-layer", help="Hugging Face DINOv2 model ID")
    parser.add_argument("--fallback-thresh", type=int, default=950, help="Active patch count above which native dense inference runs")
    parser.add_argument("--max-frames", type=int, default=0, help="Max frames to process (0 = unlimited)")
    parser.add_argument("--display", action="store_true", help="Show live OpenCV window with active 4-state patch overlay")
    parser.add_argument("--benchmark", action="store_true", help="Run A/B Dense vs. 4-State benchmark on a video file")
    args = parser.parse_args()

    if args.benchmark:
        run_ab_benchmark(args)
    else:
        run_live_or_video(args)


if __name__ == "__main__":
    main()
