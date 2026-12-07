import base64
import gc
import gzip
import io
import math
import os
import random
import shutil
import sys
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

VOLUME_ROOT = "/runpod-volume"
MANAGED_HF_CACHE = os.path.join(VOLUME_ROOT, "huggingface-cache", "hub")


def _resolve_writable_cache_root() -> str:
    if os.path.isdir(VOLUME_ROOT):
        candidate = os.path.join(VOLUME_ROOT, "huggingface")
        try:
            os.makedirs(candidate, exist_ok=True)
            probe = os.path.join(candidate, ".write_test")
            with open(probe, "w", encoding="utf-8") as f:
                f.write("ok")
            os.remove(probe)
            return candidate
        except OSError:
            pass
    fallback = os.environ.get("HF_HOME", "/tmp/huggingface")
    os.makedirs(fallback, exist_ok=True)
    return fallback


CACHE_ROOT = _resolve_writable_cache_root()
os.environ["HF_HOME"] = CACHE_ROOT
os.environ["HUGGINGFACE_HUB_CACHE"] = os.path.join(CACHE_ROOT, "hub")
os.environ["TRANSFORMERS_CACHE"] = os.path.join(CACHE_ROOT, "hub")
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"

for p in ("/opt/Direct3D-V3", "/opt/VecShape"):
    if p not in sys.path and os.path.isdir(p):
        sys.path.insert(0, p)

import cv2
import numpy as np
import requests
import runpod
import torch
import trimesh
import trimesh.visual
from huggingface_hub import snapshot_download
from PIL import Image

MODEL_ID = os.environ.get("DIRECT3D_MODEL_ID", "wushuang98/Direct3D-V3")
VECSHAPE_MODEL_ID = os.environ.get("VECSHAPE_MODEL_ID", "wushuang98/VecShape")
DINOV3_LOCAL_DIR = os.environ.get("DINOV3_LOCAL_DIR", "/opt/models/dinov3-vith16plus")
DINOV3_FALLBACK_ID = os.environ.get("DINOV3_MODEL_ID", "bschooled/dinov3-vith16plus-pretrain-lvd1689m")
DINOV2_LOCAL_DIR = os.environ.get("DINOV2_LOCAL_DIR", "/opt/models/dinov2-large")
VALID_RESOLUTIONS = (512, 1024, 1536)
MAX_INLINE_GZIP_BYTES = int(os.environ.get("MAX_INLINE_GZIP_BYTES", str(6_500_000)))
WARM_READ_WORKERS = max(1, min(24, int(os.environ.get("WARM_READ_WORKERS", "12"))))

# Output GLB orientation alignment transform (4x4 homogeneous matrix, tuned if needed after Step 3 visual verification)
DIRECT3D_GLB_ROT = np.eye(4, dtype=np.float64)

_D3D_PIPE: Any = None
_VECSHAPE_PIPE: Any = None
_BOOT_METRICS: Dict[str, Any] = {}
_JOBS_SERVED = 0
_LOW_VRAM_PATCHED = False
HANDLER_VERSION = "v2_fast"


def _find_runpod_cached_snapshot(repo_id: str) -> Optional[str]:
    if "/" not in repo_id:
        return None
    org, name = repo_id.split("/", 1)
    snaps_dir = os.path.join(MANAGED_HF_CACHE, f"models--{org}--{name}", "snapshots")
    if os.path.isdir(snaps_dir):
        entries = [
            os.path.join(snaps_dir, d)
            for d in sorted(os.listdir(snaps_dir))
            if os.path.isdir(os.path.join(snaps_dir, d))
        ]
        if entries:
            return entries[-1]
    return None


def _warm_dir_to_ram(dirs: List[str], tag: str = "direct3d") -> Dict[str, Any]:
    t0 = time.time()
    seen = set()
    files: List[Tuple[str, int]] = []
    for root_dir in dirs:
        if not root_dir or not os.path.isdir(root_dir):
            continue
        for dirpath, _, filenames in os.walk(root_dir, followlinks=True):
            for fname in filenames:
                if not fname.endswith((".safetensors", ".bin", ".pt", ".pth", ".json")):
                    continue
                fpath = os.path.realpath(os.path.join(dirpath, fname))
                if fpath in seen or not os.path.isfile(fpath):
                    continue
                seen.add(fpath)
                try:
                    sz = os.path.getsize(fpath)
                except OSError:
                    continue
                if sz > 0:
                    files.append((fpath, sz))

    if not files:
        return {"files": 0, "gb": 0.0, "sec": 0.0, "mb_per_s": 0.0}

    files.sort(key=lambda x: x[1], reverse=True)
    chunk_size = 16 * 1024 * 1024

    def _read_file(path: str) -> int:
        total = 0
        with open(path, "rb") as fh:
            while True:
                buf = fh.read(chunk_size)
                if not buf:
                    break
                total += len(buf)
        return total

    total_bytes = 0
    with ThreadPoolExecutor(max_workers=WARM_READ_WORKERS) as pool:
        for nbytes in pool.map(_read_file, [p for p, _ in files]):
            total_bytes += nbytes

    elapsed = max(0.01, time.time() - t0)
    gb = round(total_bytes / (1024**3), 2)
    mb_s = round((total_bytes / (1024**2)) / elapsed, 1)
    print(
        f"[{tag}] Parallel RAM warm-read: {len(files)} files, {gb} GB in {elapsed:.2f}s ({mb_s} MB/s)",
        flush=True,
    )
    return {"files": len(files), "gb": gb, "sec": round(elapsed, 2), "mb_per_s": mb_s}


def _install_low_vram_direct3d_patch() -> None:
    """
    Keep Direct3D-V3's three ~5 GB denoisers (512, 1024, 1536) in CPU RAM by default and
    stage ONLY the active resolution denoiser to CUDA inside sample_x0, freeing it before
    sparse_mc_infer. Also installs CFG-interval skip, window partition + cu_seqlens GPU caches,
    and large-mesh CPU fill_holes bypass before GPU CuMesh cleanup.
    """
    global _LOW_VRAM_PATCHED
    if _LOW_VRAM_PATCHED:
        return

    import flash_attn
    import direct3d.models.sparse_atten as sparse_atten_mod
    import direct3d.models.sparse_dit as sparse_dit_mod
    import direct3d.pipeline as d3d_pipe_mod
    import direct3d.utils.sparse_mc as sparse_mc_mod
    from direct3d.pipeline import Direct3DV3Pipeline

    orig_calc_window_partition = sparse_atten_mod.calc_window_partition
    orig_fill_holes_torch = sparse_mc_mod.fill_holes_torch

    window_part_cache: Dict[Tuple[int, int, Any, Any], Tuple[Any, Any, List[int]]] = {}
    win_seqlen_cache: Dict[Tuple[int, str], Tuple[bool, Optional[torch.Tensor], int]] = {}
    cross_seqlen_cache: Dict[Any, Tuple[torch.Tensor, int, torch.Tensor, int]] = {}

    def _clear_runtime_caches() -> None:
        window_part_cache.clear()
        win_seqlen_cache.clear()
        cross_seqlen_cache.clear()

    def _cached_calc_window_partition(coords, window_size, shift_window=0):
        key = (int(coords.data_ptr()), int(coords.shape[0]), window_size, shift_window)
        cached = window_part_cache.get(key)
        if cached is not None:
            return cached
        res = orig_calc_window_partition(coords, window_size, shift_window)
        window_part_cache[key] = res
        return res

    def _fast_windowed_attn(qkv, window_size, partition):
        fwd_indices, bwd_indices, seq_lens = partition
        H = qkv.shape[2]
        C = qkv.shape[3]
        qkv_feats = qkv[fwd_indices]

        dev_key = (id(fwd_indices), str(qkv.device))
        meta = win_seqlen_cache.get(dev_key)
        if meta is None:
            all_eq = all(sl == window_size for sl in seq_lens)
            if all_eq:
                meta = (True, None, window_size)
            else:
                cu_seqlens = (
                    torch.cat([torch.tensor([0]), torch.cumsum(torch.tensor(seq_lens), dim=0)], dim=0)
                    .to(qkv.device)
                    .int()
                )
                meta = (False, cu_seqlens, max(seq_lens))
            win_seqlen_cache[dev_key] = meta

        all_eq, cu_seqlens, max_sl = meta
        if all_eq:
            B = len(seq_lens)
            out = flash_attn.flash_attn_qkvpacked_func(qkv_feats.reshape(B, window_size, 3, H, C))
            out = out.reshape(B * window_size, H, C)
        else:
            out = flash_attn.flash_attn_varlen_qkvpacked_func(qkv_feats, cu_seqlens, max_sl)

        return out[bwd_indices]

    def _fast_cross_attn(q, kv, layout, layout_kv=None):
        device = q.device
        l_key = tuple((p.start, p.stop) for p in layout)
        lkv_key = None if layout_kv is None else tuple((p.start, p.stop) for p in layout_kv)
        c_key = (l_key, int(kv.shape[0]), int(kv.shape[1]), lkv_key, str(device))
        cached = cross_seqlen_cache.get(c_key)
        if cached is None:
            q_seqlen = [p.stop - p.start for p in layout]
            cu_seqlens_q = (
                torch.cat([torch.tensor([0]), torch.cumsum(torch.tensor(q_seqlen), dim=0)]).int().to(device)
            )
            if layout_kv is None:
                kv_seqlen = [kv.shape[1]] * kv.shape[0]
            else:
                kv_seqlen = [p.stop - p.start for p in layout_kv]
            cu_seqlens_kv = (
                torch.cat([torch.tensor([0]), torch.cumsum(torch.tensor(kv_seqlen), dim=0)]).int().to(device)
            )
            cached = (cu_seqlens_q, max(q_seqlen), cu_seqlens_kv, max(kv_seqlen))
            cross_seqlen_cache[c_key] = cached

        cu_q, max_q, cu_kv, max_kv = cached
        kv_flat = kv.flatten(0, 1) if layout_kv is None else kv
        out = flash_attn.flash_attn_varlen_kvpacked_func(q, kv_flat, cu_q, cu_kv, max_q, max_kv)
        return out.reshape(q.shape[0], -1)

    def _fast_fill_holes_torch(vertices, faces):
        if len(faces) > 1_500_000:
            return faces
        return orig_fill_holes_torch(vertices, faces)

    def _staged_to(self, device):
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError("Direct3D-V3 generation requires CUDA.")
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        for _, denoiser in self._denoisers.values():
            denoiser.cpu()
        self.device = dev
        return self

    @torch.inference_mode()
    def _staged_sample_x0(
        model,
        latents_index,
        cond: torch.Tensor,
        generator,
        *,
        patch_size,
        steps,
        guidance_scale,
        cfg_interval,
        resolution: Optional[int] = None,
        clamp_range: Tuple[float, float] = (-1.0, 1.0),
        on_sampling_step=None,
    ):
        clamp_min, clamp_max = clamp_range
        if not clamp_min <= clamp_max:
            raise ValueError("clamp_range requires a lower bound less than or equal to its upper bound.")
        dev = latents_index.device
        _clear_runtime_caches()
        model.to(dev)
        try:
            latents = torch.randn(
                (len(latents_index), patch_size**3 * model.out_channels),
                dtype=torch.float32,
                device=dev,
                generator=generator,
            )
            layout = [slice(0, len(latents_index))]
            uncond = torch.zeros_like(cond) if guidance_scale > 1 else None
            timesteps = torch.linspace(0.0, 1.0, steps + 1, device=dev)
            low, high = cfg_interval
            for i in range(steps):
                t = timesteps[i]
                t_next = timesteps[i + 1]
                timestep = t.reshape(1).to(latents.dtype)
                x_cond = model(latents, latents_index, layout, timestep, cond)
                if uncond is not None:
                    t_val = float(t.item())
                    if (t_val < high) and ((low == 0) or (t_val > low)):
                        x_uncond = model(latents, latents_index, layout, timestep, uncond)
                        output = x_uncond + guidance_scale * (x_cond - x_uncond)
                    else:
                        output = x_cond
                else:
                    output = x_cond
                output = output.clamp(clamp_min, clamp_max)
                noise = torch.randn(output.shape, device=dev, dtype=output.dtype, generator=generator)
                latents = output * t_next + (1 - t_next) * noise
                if on_sampling_step is not None:
                    on_sampling_step(resolution, i + 1, steps)
            return latents
        finally:
            _clear_runtime_caches()
            model.cpu()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    Direct3DV3Pipeline.to = _staged_to
    d3d_pipe_mod.sample_x0 = _staged_sample_x0
    sparse_atten_mod.calc_window_partition = _cached_calc_window_partition
    sparse_dit_mod.calc_window_partition = _cached_calc_window_partition
    sparse_atten_mod.sparse_windowed_scaled_dot_product_self_attention = _fast_windowed_attn
    sparse_atten_mod.sparse_scaled_dot_product_attention = _fast_cross_attn
    sparse_mc_mod.fill_holes_torch = _fast_fill_holes_torch
    _LOW_VRAM_PATCHED = True
    print("[direct3d-v3] Installed v2_fast VRAM + CFG + window-cache + fill_holes patches", flush=True)


def _resolve_dinov3_src() -> str:
    if DINOV3_LOCAL_DIR and os.path.isfile(os.path.join(DINOV3_LOCAL_DIR, "config.json")):
        return DINOV3_LOCAL_DIR
    return DINOV3_FALLBACK_ID


def get_direct3d_pipeline():
    global _D3D_PIPE, _BOOT_METRICS
    if _D3D_PIPE is None:
        t0 = time.time()
        _install_low_vram_direct3d_patch()
        from direct3d import Direct3DV3Pipeline

        cached = _find_runpod_cached_snapshot(MODEL_ID)
        src = cached if cached else snapshot_download(repo_id=MODEL_ID)
        dino3_src = _resolve_dinov3_src()
        warm_dirs = [src] + ([dino3_src] if os.path.isdir(dino3_src) else [])
        warm_stats = _warm_dir_to_ram(warm_dirs, tag="direct3d-v3")

        t_load = time.time()
        pipe = Direct3DV3Pipeline.from_pretrained(
            src,
            image_encoder=dino3_src,
            torch_dtype=torch.float16,
            local_files_only=(dino3_src == DINOV3_LOCAL_DIR),
        )
        pipe.to("cuda")
        _D3D_PIPE = pipe
        _BOOT_METRICS["direct3d"] = {
            "warm_read": warm_stats,
            "load_sec": round(time.time() - t_load, 2),
            "total_sec": round(time.time() - t0, 2),
            "cached_model_used": bool(cached),
            "dinov3_baked": dino3_src == DINOV3_LOCAL_DIR,
        }
        print(
            f"[direct3d-v3] Direct3D-V3 pipeline ready in {_BOOT_METRICS['direct3d']['total_sec']}s "
            f"(cached={bool(cached)}, dinov3_baked={dino3_src == DINOV3_LOCAL_DIR})",
            flush=True,
        )
    return _D3D_PIPE


def get_vecshape_pipeline():
    global _VECSHAPE_PIPE, _BOOT_METRICS
    if _VECSHAPE_PIPE is None:
        t0 = time.time()
        from vecshape import VecShapePipeline
        from vecshape.models.image_encoder import DINOv2FeatureExtractor

        cached = _find_runpod_cached_snapshot(VECSHAPE_MODEL_ID)
        if cached:
            src = cached
        else:
            src = snapshot_download(repo_id=VECSHAPE_MODEL_ID)

        has_local_dino2 = bool(DINOV2_LOCAL_DIR and os.path.isfile(os.path.join(DINOV2_LOCAL_DIR, "config.json")))
        warm_dirs = [src] + ([DINOV2_LOCAL_DIR] if has_local_dino2 else [])
        warm_stats = _warm_dir_to_ram(warm_dirs, tag="vecshape")

        t_load = time.time()
        pipe = VecShapePipeline.from_pretrained(src, local_files_only=True)
        if getattr(pipe, "grid", None) is not None:
            pipe.grid.query_budget = 65536
        if has_local_dino2:
            pipe.vision["model"] = DINOV2_LOCAL_DIR
            pipe.vision["revision"] = None
        pipe.to("cuda")
        if pipe.image_encoder is None:
            pipe.image_encoder = DINOv2FeatureExtractor(
                pipe.vision["model"],
                pipe.vision.get("revision"),
                pipe.vision["image_size"],
                local_files_only=has_local_dino2,
            )
        _VECSHAPE_PIPE = pipe
        _BOOT_METRICS["vecshape"] = {
            "warm_read": warm_stats,
            "load_sec": round(time.time() - t_load, 2),
            "total_sec": round(time.time() - t0, 2),
            "cached_model_used": bool(cached),
            "dinov2_baked": has_local_dino2,
        }
        print(
            f"[direct3d-v3] VecShape pipeline ready in {_BOOT_METRICS['vecshape']['total_sec']}s "
            f"(cached={bool(cached)}, dinov2_baked={has_local_dino2})",
            flush=True,
        )
    return _VECSHAPE_PIPE


def _is_cuda_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return (
        isinstance(exc, torch.cuda.OutOfMemoryError)
        or "out of memory" in msg
        or "cuda error" in msg
        or "cumesh" in msg
    )


def _download_or_decode_bytes(src: str) -> bytes:
    if not src or not isinstance(src, str):
        raise ValueError("Missing required URL or base64 payload")
    if src.startswith(("http://", "https://")):
        resp = requests.get(src, timeout=60)
        resp.raise_for_status()
        return resp.content
    if src.startswith("data:"):
        _, b64_part = src.split(",", 1)
        return base64.b64decode(b64_part)
    return base64.b64decode(src)


def load_input_image(image_input: str) -> Image.Image:
    raw_bytes = _download_or_decode_bytes(image_input)
    img = Image.open(io.BytesIO(raw_bytes))
    img.load()
    return img.convert("RGBA")


def _has_transparent_background(rgba_img: Image.Image) -> bool:
    arr = np.asarray(rgba_img.convert("RGBA"))
    return int((arr[..., 3] < 240).sum()) > 1000


def _load_coarse_mesh_from_input(inp: Dict[str, Any], workdir: str) -> Optional[trimesh.Trimesh]:
    raw_bytes: Optional[bytes] = None
    ext = str(inp.get("coarse_mesh_format") or "glb").lower().lstrip(".")
    if ext not in ("glb", "obj", "ply", "stl"):
        ext = "glb"
    if inp.get("coarse_mesh_gz_base64"):
        raw_bytes = gzip.decompress(base64.b64decode(inp["coarse_mesh_gz_base64"]))
    elif inp.get("coarse_mesh_url") or inp.get("coarse_mesh"):
        src = str(inp.get("coarse_mesh_url") or inp.get("coarse_mesh"))
        raw_bytes = _download_or_decode_bytes(src)
        lower_src = src.split("?", 1)[0].lower()
        for cand in (".glb", ".obj", ".ply", ".stl"):
            if lower_src.endswith(cand):
                ext = cand.lstrip(".")
                break
    if not raw_bytes:
        return None
    tmp_path = os.path.join(workdir, f"coarse.{ext}")
    with open(tmp_path, "wb") as fh:
        fh.write(raw_bytes)
    loaded = trimesh.load(tmp_path, force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.dump(concatenate=True)
    return loaded


def _smoothstep(edge0: float, edge1: float, x: torch.Tensor) -> torch.Tensor:
    t = ((x - edge0) / max(1e-6, edge1 - edge0)).clamp(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@torch.no_grad()
def _bake_orthographic_albedo(
    verts_np: np.ndarray,
    faces_np: np.ndarray,
    uvs_np_bottom_up: np.ndarray,
    norms_np: np.ndarray,
    hi_rgba: Optional[Image.Image],
    tex_size: int = 1024,
) -> Image.Image:
    """
    Fast GPU orthographic front projection + foreground mean-color fill for 1024x1024 base albedo.
    Gives clean colored glTF preview and ensures PBRMaterial + TEXCOORD_0 are preserved.
    """
    mean_rgb = np.array([196, 196, 196], dtype=np.uint8)
    cropped_rgb_t: Optional[torch.Tensor] = None
    cropped_alpha_t: Optional[torch.Tensor] = None

    if hi_rgba is not None:
        rgba = np.asarray(hi_rgba.convert("RGBA"), dtype=np.uint8)
        fg_mask = rgba[..., 3] > 128
        ys, xs = np.where(fg_mask)
        if ys.size >= 64:
            fg_pixels = rgba[ys, xs, :3]
            mean_rgb = np.clip(np.median(fg_pixels, axis=0), 20, 235).astype(np.uint8)
            y0, y1 = int(ys.min()), int(ys.max()) + 1
            x0, x1 = int(xs.min()), int(xs.max()) + 1
            crop = Image.fromarray(rgba[y0:y1, x0:x1], mode="RGBA").resize(
                (1024, 1024), Image.Resampling.LANCZOS
            )
            crop_np = np.asarray(crop, dtype=np.float32) / 255.0
            cropped_rgb_t = torch.from_numpy(crop_np[..., :3]).permute(2, 0, 1).unsqueeze(0).cuda()
            cropped_alpha_t = torch.from_numpy(crop_np[..., 3]).unsqueeze(0).unsqueeze(0).cuda()

    base_color = np.tile(mean_rgb.reshape(1, 1, 3), (tex_size, tex_size, 1))
    if cropped_rgb_t is None or len(faces_np) == 0 or len(uvs_np_bottom_up) == 0:
        return Image.fromarray(base_color, mode="RGB")

    try:
        import nvdiffrast.torch as dr
        import torch.nn.functional as F

        verts_t = torch.from_numpy(verts_np.astype(np.float32)).cuda()
        nrms_t = torch.from_numpy(norms_np.astype(np.float32)).cuda()
        faces_t = torch.from_numpy(faces_np.astype(np.int32)).cuda()
        uvs_t = torch.from_numpy(uvs_np_bottom_up.astype(np.float32)).cuda()

        uv_clip = (
            torch.cat(
                [uvs_t * 2.0 - 1.0, torch.zeros_like(uvs_t[:, :1]), torch.ones_like(uvs_t[:, :1])],
                dim=-1,
            )
            .unsqueeze(0)
            .contiguous()
        )
        ctx = dr.RasterizeCudaContext()
        rast = torch.zeros((1, tex_size, tex_size, 4), device="cuda", dtype=torch.float32)
        for i in range(0, faces_t.shape[0], 100000):
            rc, _ = dr.rasterize(ctx, uv_clip, faces_t[i : i + 100000], [tex_size, tex_size])
            mc = rc[..., 3:4] > 0
            rc[..., 3:4] += i
            rast = torch.where(mc, rc, rast)

        uv_mask = rast[0, ..., 3] > 0
        if int(uv_mask.sum().item()) < 64:
            return Image.fromarray(base_color, mode="RGB")

        v_attrs = torch.cat([verts_t, nrms_t], dim=-1).unsqueeze(0).contiguous()
        interp = dr.interpolate(v_attrs, rast, faces_t)[0][0]
        valid = interp[uv_mask]
        pos = valid[:, :3]
        nrm = F.normalize(valid[:, 3:6], dim=-1)

        vmin = verts_t.amin(dim=0)
        vmax = verts_t.amax(dim=0)
        span_xy = torch.clamp(vmax[:2] - vmin[:2], min=1e-5)
        # Map mesh XY bounding box to cropped photo [0, 1] and flip Y for image coordinates
        u_img = (pos[:, 0] - vmin[0]) / span_xy[0]
        v_img = 1.0 - (pos[:, 1] - vmin[1]) / span_xy[1]
        grid = torch.stack([u_img * 2.0 - 1.0, v_img * 2.0 - 1.0], dim=-1).view(1, -1, 1, 2)

        sampled_rgb = F.grid_sample(
            cropped_rgb_t, grid, mode="bilinear", padding_mode="border", align_corners=False
        )[0, :, :, 0].permute(1, 0)
        sampled_a = F.grid_sample(
            cropped_alpha_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )[0, 0, :, 0]

        front_w = _smoothstep(0.10, 0.55, nrm[:, 2]) * _smoothstep(0.35, 0.85, sampled_a)
        mean_t = torch.from_numpy(mean_rgb.astype(np.float32) / 255.0).cuda().view(1, 3)
        blended = mean_t * (1.0 - front_w.unsqueeze(-1)) + sampled_rgb * front_w.unsqueeze(-1)

        tex_t = torch.empty((tex_size, tex_size, 3), device="cuda", dtype=torch.float32)
        tex_t[:, :] = mean_t
        tex_t[uv_mask] = blended

        tex_np = np.clip(tex_t.cpu().numpy() * 255.0, 0, 255).astype(np.uint8)
        mask_inv = (~uv_mask.cpu().numpy()).astype(np.uint8)
        tex_np = cv2.inpaint(tex_np, mask_inv, 2, cv2.INPAINT_TELEA)
        return Image.fromarray(tex_np, mode="RGB")
    except Exception as exc:
        print(f"[direct3d-v3] Orthographic albedo bake skipped: {exc}", flush=True)
        return Image.fromarray(base_color, mode="RGB")


def _export_high_and_paint_glbs(
    raw_mesh: trimesh.Trimesh,
    hi_rgba: Optional[Image.Image],
    high_glb_path: str,
    paint_glb_path: str,
    high_poly_target: int = 450_000,
    paint_poly_target: int = 200_000,
    tex_size: int = 1024,
) -> Tuple[int, int, int, int, Dict[str, float]]:
    """
    Cleans raw 1536^3 mesh on GPU with CuMesh into:
    1) high_glb_path: watertight ~450k-face STL-ready GLB
    2) paint_glb_path: watertight ~160k-200k-face GPU-UV-unwrapped GLB ready for 1:1 PBR painting
    """
    import cumesh

    if not np.allclose(DIRECT3D_GLB_ROT, np.eye(4)):
        raw_mesh = raw_mesh.copy()
        raw_mesh.apply_transform(DIRECT3D_GLB_ROT)

    t0 = time.time()
    v_np = np.asarray(raw_mesh.vertices, dtype=np.float32)
    f_np = np.asarray(raw_mesh.faces, dtype=np.int32)
    vertices = torch.from_numpy(v_np).cuda().contiguous()
    faces = torch.from_numpy(f_np).cuda().contiguous()

    cm = cumesh.CuMesh()
    cm.init(vertices, faces)
    cm.remove_duplicate_faces()
    cm.remove_small_connected_components(1e-4)

    if cm.num_faces > high_poly_target:
        cm.simplify(high_poly_target, verbose=False)
    cm.remove_duplicate_faces()
    cm.repair_non_manifold_edges()
    cm.remove_small_connected_components(1e-4)
    cm.fill_holes(max_hole_perimeter=5e-2)
    cm.unify_face_orientations()
    cm.compute_vertex_normals()

    hv, hf = cm.read()
    hn = cm.read_vertex_normals()
    high_faces_count = int(hf.shape[0])
    high_trimesh = trimesh.Trimesh(
        vertices=hv.cpu().numpy(),
        faces=hf.cpu().numpy(),
        vertex_normals=hn.cpu().numpy(),
        process=False,
    )
    high_trimesh.export(high_glb_path, file_type="glb")
    high_bytes = os.path.getsize(high_glb_path)
    t_high = round(time.time() - t0, 2)

    t_s = time.time()
    if cm.num_faces > paint_poly_target:
        cm.simplify(paint_poly_target, verbose=False)
        cm.remove_duplicate_faces()
        cm.repair_non_manifold_edges()
        cm.remove_small_connected_components(1e-4)
        cm.fill_holes(max_hole_perimeter=5e-2)
        cm.unify_face_orientations()
    t_simplify = round(time.time() - t_s, 2)

    t_u = time.time()
    uv_ok = False
    try:
        out_v, out_f, out_uvs, out_vmaps = cm.uv_unwrap(
            compute_charts_kwargs={
                "threshold_cone_half_angle_rad": np.radians(90.0),
                "refine_iterations": 0,
                "global_iterations": 1,
                "smooth_strength": 1,
            },
            return_vmaps=True,
            verbose=False,
        )
        cm.compute_vertex_normals()
        vnorms_cpu = cm.read_vertex_normals().cpu()
        out_n = vnorms_cpu[out_vmaps.long()]
        pv_np = out_v.cpu().numpy()
        pf_np = out_f.cpu().numpy()
        pn_np = out_n.numpy()
        puv_bottom = out_uvs.cpu().numpy()
        uv_ok = len(puv_bottom) == len(pv_np) and float(np.ptp(puv_bottom)) > 1e-4
    except Exception as uv_exc:
        print(f"[direct3d-v3] CuMesh uv_unwrap notice, falling back to capped xatlas CPU: {uv_exc}", flush=True)

    if not uv_ok:
        import xatlas

        if cm.num_faces > 45_000:
            cm.simplify(45_000, verbose=False)
            cm.unify_face_orientations()
        pv_raw, pf_raw = cm.read()
        pv_r = pv_raw.cpu().numpy()
        pf_r = pf_raw.cpu().numpy()
        vmapping, indices, puv_bottom = xatlas.parametrize(pv_r, pf_r)
        pv_np = pv_r[vmapping]
        pf_np = indices
        tmp_m = trimesh.Trimesh(vertices=pv_np, faces=pf_np, process=False)
        pn_np = np.asarray(tmp_m.vertex_normals, dtype=np.float32)
    t_uv = round(time.time() - t_u, 2)

    t_b = time.time()
    paint_faces_count = int(len(pf_np))
    base_tex = _bake_orthographic_albedo(
        pv_np, pf_np, puv_bottom, pn_np, hi_rgba=hi_rgba, tex_size=tex_size
    )
    puv_gltf = puv_bottom.copy()
    puv_gltf[:, 1] = 1.0 - puv_gltf[:, 1]

    mat = trimesh.visual.material.PBRMaterial(
        baseColorTexture=base_tex,
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        metallicFactor=0.05,
        roughnessFactor=0.65,
        alphaMode="OPAQUE",
        doubleSided=True,
    )
    paint_trimesh = trimesh.Trimesh(
        vertices=pv_np,
        faces=pf_np,
        vertex_normals=pn_np,
        process=False,
        visual=trimesh.visual.TextureVisuals(uv=puv_gltf, material=mat),
    )
    paint_trimesh.export(paint_glb_path, file_type="glb")
    paint_bytes = os.path.getsize(paint_glb_path)
    t_bake = round(time.time() - t_b, 2)

    print(
        f"[direct3d-v3] Export timings: high={t_high}s ({high_faces_count}f), "
        f"simplify={t_simplify}s, uv={t_uv}s (gpu={uv_ok}, {paint_faces_count}f), bake={t_bake}s",
        flush=True,
    )

    del cm, vertices, faces, hv, hf, hn
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return high_bytes, paint_bytes, high_faces_count, paint_faces_count, {
        "high_sec": t_high,
        "simplify_sec": t_simplify,
        "uv_sec": t_uv,
        "uv_gpu": 1.0 if uv_ok else 0.0,
        "bake_sec": t_bake,
    }


def upload_glb_direct(glb_path: str, upload_url: str, public_glb_url: Optional[str] = None) -> str:
    with open(glb_path, "rb") as fh:
        payload = fh.read()

    last_err: Optional[Exception] = None
    for attempt in range(1, 4):
        try:
            resp = requests.put(
                upload_url,
                data=payload,
                headers={"Content-Type": "model/gltf-binary"},
                timeout=90,
            )
            resp.raise_for_status()
            try:
                j = resp.json()
                if isinstance(j, dict) and isinstance(j.get("downloadUrl"), str) and j["downloadUrl"]:
                    return j["downloadUrl"]
            except Exception:
                pass
            if public_glb_url:
                return public_glb_url
            return upload_url.split("?", 1)[0]
        except Exception as exc:
            last_err = exc
            print(f"[direct3d-v3] Direct GLB upload attempt {attempt}/3 failed: {exc}", flush=True)
            time.sleep(1.5 * attempt)

    raise RuntimeError(f"Direct GLB upload failed after 3 attempts: {last_err}")


def _encode_inline_glb(glb_path: str, workdir: str, fallback_mesh: trimesh.Trimesh) -> Tuple[str, int, int]:
    with open(glb_path, "rb") as fh:
        raw_bytes = fh.read()
    gz_bytes = gzip.compress(raw_bytes, compresslevel=6)
    if len(gz_bytes) <= MAX_INLINE_GZIP_BYTES:
        return base64.b64encode(gz_bytes).decode("ascii"), len(raw_bytes), len(gz_bytes)

    # Fallback decimation if inline payload exceeds RunPod 10 MB response limit
    for target in (120_000, 80_000):
        import cumesh

        v = torch.from_numpy(np.asarray(fallback_mesh.vertices, dtype=np.float32)).cuda().contiguous()
        f = torch.from_numpy(np.asarray(fallback_mesh.faces, dtype=np.int32)).cuda().contiguous()
        cm = cumesh.CuMesh()
        cm.init(v, f)
        cm.simplify(target, verbose=False)
        cm.unify_face_orientations()
        cm.compute_vertex_normals()
        sv, sf = cm.read()
        sn = cm.read_vertex_normals()
        out_p = os.path.join(workdir, f"inline_{target}.glb")
        trimesh.Trimesh(
            vertices=sv.cpu().numpy(),
            faces=sf.cpu().numpy(),
            vertex_normals=sn.cpu().numpy(),
            process=False,
        ).export(out_p, file_type="glb")
        with open(out_p, "rb") as fh:
            raw_bytes = fh.read()
        gz_bytes = gzip.compress(raw_bytes, compresslevel=6)
        if len(gz_bytes) <= MAX_INLINE_GZIP_BYTES:
            return base64.b64encode(gz_bytes).decode("ascii"), len(raw_bytes), len(gz_bytes)

    return base64.b64encode(gz_bytes).decode("ascii"), len(raw_bytes), len(gz_bytes)


def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    global _JOBS_SERVED
    t_start = time.time()
    inp = job.get("input") or {}
    job_id = job.get("id") or uuid.uuid4().hex
    _JOBS_SERVED += 1
    is_first_job = _JOBS_SERVED == 1

    if inp.get("warmup_only"):
        get_direct3d_pipeline()
        if bool(inp.get("warmup_vecshape", True)):
            get_vecshape_pipeline()
        return {
            "ok": True,
            "engine": "direct3d_v3",
            "handler_version": HANDLER_VERSION,
            "warmed": True,
            "is_first_job": is_first_job,
            "boot_metrics": _BOOT_METRICS,
            "elapsed_sec": round(time.time() - t_start, 2),
        }

    resolution = int(inp.get("resolution") or 1536)
    if resolution not in VALID_RESOLUTIONS:
        resolution = 1536

    randomize_seed = bool(inp.get("randomize_seed", True))
    seed = random.randint(0, 2**31 - 1) if randomize_seed or inp.get("seed") is None else int(inp["seed"])
    max_tokens = max(40_000, min(200_000, int(inp.get("max_tokens") or 120_000)))
    high_poly_target = max(50_000, min(1_500_000, int(inp.get("high_poly_target") or 450_000)))
    paint_poly_target = max(30_000, min(300_000, int(inp.get("paint_poly_target") or 160_000)))
    tex_size = max(512, min(2048, int(inp.get("texture_size") or 1024)))
    vecshape_steps = max(10, min(60, int(inp.get("vecshape_steps") or 28)))
    vecshape_latents = max(1024, min(8192, int(inp.get("vecshape_latents") or 4096)))
    vecshape_cfg = float(inp.get("vecshape_cfg") or 5.0)

    steps_override = inp.get("steps")
    if isinstance(steps_override, dict):
        steps_arg: Any = {int(k): int(v) for k, v in steps_override.items()}
    elif steps_override is not None:
        steps_arg = max(5, min(30, int(steps_override)))
    else:
        steps_arg = {512: 12, 1024: 12, 1536: 12}

    cfg_override = inp.get("guidance_scale")
    if isinstance(cfg_override, dict):
        cfg_arg: Any = {int(k): float(v) for k, v in cfg_override.items()}
    elif cfg_override is not None:
        cfg_arg = float(cfg_override)
    else:
        cfg_arg = 4.0

    upload_url = str(inp.get("upload_url") or "").strip()
    public_glb_url = str(inp.get("public_glb_url") or "").strip() or None
    paint_upload_url = str(inp.get("paint_upload_url") or "").strip()
    paint_public_glb_url = str(inp.get("paint_public_glb_url") or "").strip() or None

    workdir = tempfile.mkdtemp(prefix=f"d3dv3_{job_id}_")
    try:
        raw_img = load_input_image(str(inp.get("image") or inp.get("image_url") or ""))
        clay_src = inp.get("clay_image")
        clay_img = load_input_image(str(clay_src)) if clay_src else raw_img

        d3d_pipe = get_direct3d_pipeline()

        t_vec = time.time()
        coarse_mesh = _load_coarse_mesh_from_input(inp, workdir)
        if coarse_mesh is None:
            if not _has_transparent_background(raw_img):
                raw_img = d3d_pipe.remove_background(raw_img)
                if not clay_src:
                    clay_img = raw_img
            vs_pipe = get_vecshape_pipeline()
            vs_res = vs_pipe(
                raw_img,
                num_latents=vecshape_latents,
                num_inference_steps=vecshape_steps,
                guidance_scale=vecshape_cfg,
                seed=seed,
            )
            coarse_mesh = trimesh.Trimesh(vertices=vs_res.vertices, faces=vs_res.faces, process=False)
        vecshape_sec = round(time.time() - t_vec, 2)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        t_d3d = time.time()
        fg_ready = bool(inp.get("background_removed", False)) or _has_transparent_background(clay_img)
        if not fg_ready:
            clay_img = d3d_pipe.remove_background(clay_img)
            fg_ready = True

        try:
            refined_mesh = d3d_pipe(
                clay_img,
                coarse_mesh,
                resolution=resolution,
                num_inference_steps=steps_arg,
                guidance_scale=cfg_arg,
                seed=seed,
                max_tokens=max_tokens,
                target_faces=None,
                background_removed=fg_ready,
            )
        except Exception as exc:
            if not _is_cuda_oom(exc):
                raise
            safe_tokens = min(max_tokens, 100_000)
            print(
                f"[direct3d-v3] CUDA OOM at max_tokens={max_tokens}; retrying with max_tokens={safe_tokens}...",
                flush=True,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            refined_mesh = d3d_pipe(
                clay_img,
                coarse_mesh,
                resolution=resolution,
                num_inference_steps=steps_arg,
                guidance_scale=cfg_arg,
                seed=seed,
                max_tokens=safe_tokens,
                target_faces=None,
                background_removed=fg_ready,
            )
        direct3d_sec = round(time.time() - t_d3d, 2)
        gen_sec = round(vecshape_sec + direct3d_sec, 2)

        t_exp = time.time()
        high_glb_path = os.path.join(workdir, "model_high.glb")
        paint_glb_path = os.path.join(workdir, "model_paint.glb")
        high_bytes, paint_bytes, high_faces, paint_faces, export_timings = _export_high_and_paint_glbs(
            refined_mesh,
            hi_rgba=raw_img,
            high_glb_path=high_glb_path,
            paint_glb_path=paint_glb_path,
            high_poly_target=high_poly_target,
            paint_poly_target=paint_poly_target,
            tex_size=tex_size,
        )
        export_sec = round(time.time() - t_exp, 2)

        t_up = time.time()
        glb_url: Optional[str] = None
        paint_glb_url: Optional[str] = None
        if upload_url:
            try:
                glb_url = upload_glb_direct(high_glb_path, upload_url, public_glb_url)
            except Exception as up_err:
                print(f"[direct3d-v3] Warning: high GLB upload failed: {up_err}", flush=True)
        if paint_upload_url:
            try:
                paint_glb_url = upload_glb_direct(paint_glb_path, paint_upload_url, paint_public_glb_url)
            except Exception as up_err:
                print(f"[direct3d-v3] Warning: paint GLB upload failed: {up_err}", flush=True)
        upload_sec = round(time.time() - t_up, 2)

        result: Dict[str, Any] = {
            "engine": "direct3d_v3",
            "handler_version": HANDLER_VERSION,
            "seed": seed,
            "resolution": resolution,
            "raw_faces": int(len(refined_mesh.faces)),
            "high_faces": high_faces,
            "paint_faces": paint_faces,
            "glb_bytes": high_bytes,
            "paint_glb_bytes": paint_bytes,
            "vecshape_sec": vecshape_sec,
            "direct3d_sec": direct3d_sec,
            "gen_sec": gen_sec,
            "export_sec": export_sec,
            "export_timings": export_timings,
            "upload_sec": upload_sec,
            "total_sec": round(time.time() - t_start, 2),
            "is_first_job": is_first_job,
            "boot_metrics": _BOOT_METRICS,
        }
        if glb_url:
            result["glb_url"] = glb_url
        if paint_glb_url:
            result["paint_glb_url"] = paint_glb_url
        if not glb_url:
            b64, raw_sz, gz_sz = _encode_inline_glb(paint_glb_path, workdir, refined_mesh)
            result["glb_gz_base64"] = b64
            result["glb_bytes"] = raw_sz
            result["gz_bytes"] = gz_sz

        return result
    finally:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    if os.environ.get("PRELOAD_MODEL_ON_BOOT", "1") == "1":
        get_direct3d_pipeline()
    if os.environ.get("PRELOAD_VECSHAPE_ON_BOOT", "1") == "1":
        get_vecshape_pipeline()
    runpod.serverless.start({"handler": handler})
