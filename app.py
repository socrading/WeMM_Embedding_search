"""
WeMM-Embedding Local Image Semantic Search

A Streamlit app that builds a CPU-side image embedding index using Tencent's
WeMM-Embedding multimodal model, and supports text-to-image and image-to-image
semantic search over a local photo library.
"""

import gc
import io
import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from sentence_transformers import SentenceTransformer

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_OK = True
except Exception:
    HEIF_OK = False


APP_DIR = Path(__file__).resolve().parent
MODELS_DIR = APP_DIR / "models"
DATA_DIR = APP_DIR / "data"
TMP_UPLOADS_DIR = DATA_DIR / "_tmp_uploads"

EMB_FILE = DATA_DIR / "image_embeddings.pt"
PATHS_FILE = DATA_DIR / "image_paths.json"
MANIFEST_FILE = DATA_DIR / "manifest.json"
STATS_FILE = DATA_DIR / "stats.json"
DIM_CACHE_FILE = DATA_DIR / "dimensions_cache.json"

MODEL_OPTIONS = {
    "tencent/WeMM-Embedding-2B": [64, 128, 256, 512, 1024, 2048],
    "tencent/WeMM-Embedding-4B": [64, 128, 256, 512, 1024, 2048, 2560],
    "tencent/WeMM-Embedding-9B": [64, 128, 256, 512, 1024, 2048, 4096],
}
DEFAULT_MODEL = "tencent/WeMM-Embedding-9B"
DEFAULT_DIM_BY_MODEL = {
    "tencent/WeMM-Embedding-2B": 2048,
    "tencent/WeMM-Embedding-4B": 2560,
    "tencent/WeMM-Embedding-9B": 4096,
}
DEFAULT_BATCH_BY_MODEL = {
    "tencent/WeMM-Embedding-2B": 8,
    "tencent/WeMM-Embedding-4B": 4,
    "tencent/WeMM-Embedding-9B": 2,
}

SUPPORTED_EXTS = {
    ".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic", ".heif", ".tif", ".tiff",
}


def safe_load_json(path: Path, default):
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def safe_save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def load_dim_cache():
    if not DIM_CACHE_FILE.exists():
        return {}
    try:
        with open(DIM_CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def init_dirs() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TMP_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)


def cleanup_tmp_uploads() -> None:
    if not TMP_UPLOADS_DIR.exists():
        return
    for f in TMP_UPLOADS_DIR.iterdir():
        try:
            if f.is_file():
                f.unlink()
        except OSError:
            pass


def _local_model_dir(model_id: str) -> Path:
    return MODELS_DIR / model_id.split("/")[-1]


def _download_model(model_id: str) -> Path:
    from huggingface_hub import snapshot_download

    local_dir = _local_model_dir(model_id)
    local_dir.mkdir(parents=True, exist_ok=True)
    endpoint = os.environ.get("HF_ENDPOINT") or None
    snapshot_download(
        repo_id=model_id,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
        max_workers=4,
        etag_timeout=30,
        endpoint=endpoint,
    )
    return local_dir


@st.cache_resource(show_spinner=False)
def _cached_load_model(model_id: str):
    if not _local_model_dir(model_id).exists() or not any(
        _local_model_dir(model_id).iterdir()
    ):
        _download_model(model_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(
        str(_local_model_dir(model_id)), trust_remote_code=True, device=device
    )
    if device == "cuda":
        model[0].auto_model.to(torch.bfloat16)
    model.eval()
    try:
        with torch.inference_mode():
            _ = model.encode(
                ["warmup"],
                batch_size=1,
                normalize_embeddings=True,
                convert_to_tensor=True,
                show_progress_bar=False,
            )
    except Exception:
        pass
    return model


def load_model(model_id: str):
    return _cached_load_model(model_id)


def release_model() -> None:
    st.session_state.pop("model_loaded_id", None)
    st.session_state.pop("model_loaded_dim", None)
    _cached_load_model.clear()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _read_index_from_disk():
    paths = safe_load_json(PATHS_FILE, [])
    manifest = safe_load_json(MANIFEST_FILE, {})
    stats = safe_load_json(STATS_FILE, {})
    if EMB_FILE.exists() and paths:
        try:
            t = torch.load(EMB_FILE, map_location="cpu", weights_only=True)
            emb_np = t.numpy().astype(np.float32)
        except Exception:
            emb_np = np.zeros((0, 0), dtype=np.float32)
        if emb_np.shape[0] != len(paths):
            m = min(emb_np.shape[0], len(paths))
            emb_np = emb_np[:m]
            paths = paths[:m]
    else:
        emb_np = np.zeros((0, 0), dtype=np.float32)
    return emb_np, paths, manifest, stats


def get_index():
    if not st.session_state.get("index_loaded", False):
        emb_np, paths, manifest, stats = _read_index_from_disk()
        st.session_state["emb_np"] = emb_np
        st.session_state["paths"] = paths
        st.session_state["manifest"] = manifest
        st.session_state["stats"] = stats
        st.session_state["index_loaded"] = True
    return (
        st.session_state["emb_np"],
        st.session_state["paths"],
        st.session_state["manifest"],
        st.session_state["stats"],
    )


def save_index(emb_np, paths, manifest, stats) -> None:
    init_dirs()
    safe_save_json(PATHS_FILE, paths)
    safe_save_json(MANIFEST_FILE, manifest)
    safe_save_json(STATS_FILE, stats)
    torch.save(torch.from_numpy(emb_np.astype(np.float32)), EMB_FILE)
    st.session_state["emb_np"] = emb_np
    st.session_state["paths"] = paths
    st.session_state["manifest"] = manifest
    st.session_state["stats"] = stats
    st.session_state["index_loaded"] = True


def walk_folder(folder: str, recursive: bool, ext_set, max_size_mb=30, max_pixels=8192):
    folder_path = Path(folder).resolve()
    if not folder_path.is_dir():
        return []
    cache = load_dim_cache()
    out = []
    cache_updated = False
    iterator = folder_path.rglob("*") if recursive else folder_path.iterdir()
    for p in iterator:
        try:
            if not (p.is_file() and p.suffix.lower() in ext_set):
                continue
            stat = p.stat()
            if stat.st_size > max_size_mb * 1024 * 1024:
                continue
            p_str = str(p)
            cached = cache.get(p_str)
            if cached and cached.get("mtime") == stat.st_mtime and cached.get("size") == stat.st_size:
                w, h = cached["w"], cached["h"]
            else:
                try:
                    with Image.open(p) as im:
                        im = ImageOps.exif_transpose(im)
                        w, h = im.width, im.height
                    cache[p_str] = {"w": w, "h": h, "mtime": stat.st_mtime, "size": stat.st_size}
                    cache_updated = True
                except Exception:
                    continue
            if w > max_pixels or h > max_pixels:
                continue
            out.append(p_str)
        except OSError:
            continue
    if cache_updated:
        safe_save_json(DIM_CACHE_FILE, cache)
    out.sort()
    return out


def _preprocess_image_item(item, max_side=1024):
    if not (isinstance(item, dict) and "image" in item):
        return item
    img = item["image"]
    if not isinstance(img, str):
        return item
    try:
        pil = Image.open(img)
        pil = ImageOps.exif_transpose(pil)
        if pil.mode in ("RGBA", "P", "LA"):
            pil = pil.convert("RGB")
        if max_side > 0 and max(pil.size) > max_side:
            pil.thumbnail((max_side, max_side))
        return {"image": pil}
    except Exception:
        return item


def _encode_with_timeout(model, item, dim, timeout=60):
    result = [None]

    def worker():
        try:
            result[0] = model.encode(
                [item],
                batch_size=1,
                truncate_dim=dim,
                normalize_embeddings=True,
                convert_to_tensor=True,
                show_progress_bar=False,
            )
        except Exception as e:
            result[0] = e

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(timeout=timeout)
    if not t.is_alive():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if t.is_alive():
        return "timeout"
    return result[0]


def encode_inputs(model, items, dim: int, batch_size: int, progress_bar=None, current_file_label=None, timeout=60, max_side=1024):
    if not items:
        return np.zeros((0, dim), dtype=np.float32), []
    n = len(items)
    embs = []
    failed_indices = []
    with torch.inference_mode():
        for i, item in enumerate(items):
            if current_file_label is not None:
                try:
                    if isinstance(item, dict) and isinstance(item.get("image"), str):
                        name = Path(item["image"]).name
                    else:
                        name = "(text query)"
                    current_file_label.markdown(f"**正在处理:** `{name}` ({i+1}/{n})")
                except Exception:
                    pass
            item = _preprocess_image_item(item, max_side=max_side)
            result = _encode_with_timeout(model, item, dim, timeout=timeout)
            if isinstance(result, str) and result == "timeout":
                failed_indices.append(i)
                embs.append(np.zeros((1, dim), dtype=np.float32))
            elif isinstance(result, Exception):
                embs.append(np.zeros((1, dim), dtype=np.float32))
            else:
                np_arr = result.cpu().float().numpy().reshape(1, -1)
                embs.append(np_arr.copy())
                del result, np_arr, item
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            done = i + 1
            if progress_bar is not None:
                try:
                    progress_bar.progress(done / n, text=f"已编码 {done}/{n}")
                except Exception:
                    pass
    if not embs:
        return np.zeros((0, dim), dtype=np.float32), failed_indices
    return np.vstack(embs).astype(np.float32), failed_indices


def run_incremental_index(
    model,
    folder: str,
    max_n: int,
    dim: int,
    recursive: bool,
    batch_size: int,
    ext_set,
    progress_bar,
    current_file_label=None,
):
    max_side = st.session_state.get("max_encode_side", 1024)
    init_dirs()
    candidates = walk_folder(folder, recursive, ext_set)

    emb_np, paths, manifest, stats = get_index()

    if emb_np.size > 0 and emb_np.shape[1] != dim:
        st.warning(
            f"⚠ 索引维度 ({emb_np.shape[1]}) 与当前模型维度 ({dim}) 不一致，将清空索引并重建。"
        )
        emb_np = np.zeros((0, dim), dtype=np.float32)
        paths = []
        manifest = {}
    if emb_np.size == 0 and len(paths) == 0:
        emb_np = np.zeros((0, dim), dtype=np.float32)

    existing_valid = {p for p in paths if p}

    to_tombstone = []
    to_modify = []
    for idx, p in enumerate(paths):
        if not p:
            continue
        try:
            disk_exists = Path(p).exists()
        except OSError:
            disk_exists = False
        if not disk_exists:
            to_tombstone.append(idx)
            continue
        try:
            st_now = os.stat(p)
        except OSError:
            to_tombstone.append(idx)
            continue
        m = manifest.get(p)
        if (
            m is None
            or st_now.st_mtime != m.get("mtime")
            or st_now.st_size != m.get("size")
        ):
            to_modify.append((idx, p))

    to_modify.sort(key=lambda x: x[0])

    to_add = [p for p in candidates if p not in existing_valid]
    if len(to_add) > max_n:
        to_add = to_add[:max_n]

    if to_modify:
        if progress_bar is not None:
            try:
                progress_bar.progress(0.0, text=f"更新 {len(to_modify)} 张…")
            except Exception:
                pass
        mod_paths = [p for _, p in to_modify]
        new_embs, failed_mod = encode_inputs(
            model,
            [{"image": p} for p in mod_paths],
            dim,
            batch_size,
            progress_bar,
            current_file_label,
            max_side=max_side,
        )
        if failed_mod:
            failed_names = [mod_paths[i] for i in failed_mod]
            st.warning(f"⚠ 修改阶段跳过 {len(failed_mod)} 张超时图片: " + ", ".join(Path(n).name for n in failed_names[:3]))
        if new_embs.shape[0] != len(to_modify):
            if new_embs.shape[0] < len(to_modify):
                pad = np.zeros(
                    (len(to_modify) - new_embs.shape[0], dim), dtype=np.float32
                )
                new_embs = np.vstack([new_embs, pad])
            else:
                new_embs = new_embs[: len(to_modify)]
        for (row_idx, p), emb in zip(to_modify, new_embs):
            emb_np[row_idx] = emb
            try:
                st_now = os.stat(p)
                manifest[p] = {"mtime": st_now.st_mtime, "size": st_now.st_size}
            except OSError:
                manifest[p] = {"mtime": 0, "size": 0}

    if to_add:
        if progress_bar is not None:
            try:
                progress_bar.progress(0.0, text=f"新增 {len(to_add)} 张…")
            except Exception:
                pass
        new_embs, failed_add = encode_inputs(
            model,
            [{"image": p} for p in to_add],
            dim,
            batch_size,
            progress_bar,
            current_file_label,
            max_side=max_side,
        )
        if failed_add:
            failed_names = [to_add[i] for i in failed_add]
            st.warning(f"⚠ 新增阶段跳过 {len(failed_add)} 张超时图片: " + ", ".join(Path(n).name for n in failed_names[:3]))
            to_add = [p for i, p in enumerate(to_add) if i not in failed_add]
        if new_embs.shape[0] != len(to_add):
            if new_embs.shape[0] < len(to_add):
                pad = np.zeros(
                    (len(to_add) - new_embs.shape[0], dim), dtype=np.float32
                )
                new_embs = np.vstack([new_embs, pad])
            else:
                new_embs = new_embs[: len(to_add)]
        if new_embs.shape[1] != dim:
            new_embs = new_embs[:, :dim] if new_embs.shape[1] > dim else np.pad(
                new_embs, ((0, 0), (0, dim - new_embs.shape[1]))
            )
        emb_np = np.vstack([emb_np, new_embs])
        paths.extend(to_add)
        for p in to_add:
            try:
                st_now = os.stat(p)
                manifest[p] = {"mtime": st_now.st_mtime, "size": st_now.st_size}
            except OSError:
                manifest[p] = {"mtime": 0, "size": 0}

    for idx in to_tombstone:
        old_p = paths[idx]
        emb_np[idx] = 0
        paths[idx] = ""
        manifest.pop(old_p, None)

    valid_count = sum(1 for p in paths if p)
    tombstone_count = len(paths) - valid_count
    stats = {
        "valid_count": valid_count,
        "tombstone_count": tombstone_count,
        "total_rows": len(paths),
        "last_indexed_at": datetime.now().isoformat(timespec="seconds"),
        "model_id": st.session_state.get("model_id_choice", DEFAULT_MODEL),
        "dim": dim,
        "folder": str(Path(folder).resolve()),
    }
    save_index(emb_np, paths, manifest, stats)

    queue_remaining = max(0, len(candidates) - sum(1 for p in candidates if p in existing_valid))

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    return {
        "modified": len(to_modify),
        "added": len(to_add),
        "removed": len(to_tombstone),
        "queue_remaining": queue_remaining,
        "valid_count": valid_count,
        "tombstone_count": tombstone_count,
        "candidates_total": len(candidates),
    }


def search_topk(model, emb_np, paths, query_item, dim: int, top_n: int, batch_size: int, progress_bar=None, timeout=30):
    q_emb, failed = encode_inputs(model, [query_item], dim, batch_size, progress_bar, current_file_label=None, timeout=timeout)
    if failed:
        return None, None
    if q_emb.shape[0] == 0:
        return [], []
    q = q_emb[0]
    if emb_np.shape[0] == 0:
        return [], []
    sims = emb_np @ q
    valid_mask = np.fromiter((bool(p) for p in paths), dtype=bool, count=len(paths))
    sims = np.where(valid_mask, sims, -np.inf)
    valid_count = int(valid_mask.sum())
    if valid_count == 0:
        return [], []
    k = min(top_n, valid_count)
    if k <= 0:
        return [], []
    top_idx = np.argpartition(-sims, k - 1)[:k]
    top_idx = top_idx[np.argsort(-sims[top_idx])]
    return [float(sims[i]) for i in top_idx], [paths[i] for i in top_idx]


def open_image_safe(path: str, max_side: int = 512):
    try:
        im = Image.open(path)
        im = ImageOps.exif_transpose(im)
        im.thumbnail((max_side, max_side))
        if im.mode in ("RGBA", "P", "LA"):
            im = im.convert("RGB")
        return im
    except (UnidentifiedImageError, OSError):
        return None
    except Exception:
        return None


def open_path_native(path: str) -> None:
    try:
        if sys.platform == "win32":
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        pass


def reveal_in_folder(path: str) -> None:
    try:
        if sys.platform == "win32":
            subprocess.Popen(f'explorer /select,"{path}"')
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", path])
        else:
            open_path_native(str(Path(path).parent))
    except Exception:
        try:
            open_path_native(str(Path(path).parent))
        except Exception:
            pass


def render_results(scores, result_paths, grid_cols: int, render_token: str, csv_scope: str = "page"):
    if not scores:
        st.info("没有匹配结果")
        return

    total = len(result_paths)
    per_page_options = [12, 24, 48, 96]

    page_key = f"page_{render_token}"
    per_page_key = f"per_page_{render_token}"

    if page_key not in st.session_state:
        st.session_state[page_key] = 1
    if per_page_key not in st.session_state:
        st.session_state[per_page_key] = 24

    per_page = st.session_state[per_page_key]
    total_pages = max(1, (total + per_page - 1) // per_page)
    current_page = min(max(1, st.session_state[page_key]), total_pages)
    st.session_state[page_key] = current_page

    cp_col, prev_col, next_col, pp_col, info_col = st.columns([2, 1, 1, 2, 2])
    cp_col.markdown(f"**第 {current_page} / {total_pages} 页**")

    if prev_col.button("◀ 上一", key=f"prev_{render_token}_{current_page}", use_container_width=True):
        st.session_state[page_key] = max(1, current_page - 1)
        st.rerun()
    if next_col.button("下一 ▶", key=f"next_{render_token}_{current_page}", use_container_width=True):
        st.session_state[page_key] = min(total_pages, current_page + 1)
        st.rerun()

    per_page_new = pp_col.selectbox(
        "每页",
        options=per_page_options,
        index=per_page_options.index(per_page),
        key=f"per_page_select_{render_token}",
    )
    if per_page_new != per_page:
        st.session_state[per_page_key] = per_page_new
        st.session_state[page_key] = 1
        st.rerun()

    info_col.caption(f"共 {total} 张")

    start = (current_page - 1) * per_page
    end = min(start + per_page, total)
    page_scores = scores[start:end]
    page_paths = result_paths[start:end]

    cols = st.columns(grid_cols)
    for i, (score, path) in enumerate(zip(page_scores, page_paths)):
        col = cols[i % grid_cols]
        with col:
            im = open_image_safe(path)
            if im is not None:
                st.image(im, use_container_width=True)
            else:
                st.error(f"无法打开:\n{path}")
            st.markdown(f"**{score:.4f}**")
            st.caption(Path(path).name)
            c1, c2 = st.columns(2)
            if c1.button("🖼 打开", key=f"open_{render_token}_{current_page}_{i}", use_container_width=True):
                open_path_native(path)
            if c2.button("📂 文件夹", key=f"folder_{render_token}_{current_page}_{i}", use_container_width=True):
                reveal_in_folder(path)

    st.divider()
    csv_scope_choice = st.radio(
        "CSV 导出范围",
        options=["page", "all"],
        format_func=lambda x: f"当前页 ({end - start} 张)" if x == "page" else f"全部匹配 ({total} 张)",
        index=0 if csv_scope == "page" else 1,
        key=f"csv_scope_{render_token}",
        horizontal=True,
    )

    if csv_scope_choice == "page":
        df = pd.DataFrame({
            "rank": range(start + 1, end + 1),
            "score": page_scores,
            "path": page_paths,
        })
        scope_label = "page"
    else:
        df = pd.DataFrame({
            "rank": range(1, total + 1),
            "score": scores,
            "path": result_paths,
        })
        scope_label = "all"

    csv_buf = io.StringIO()
    df.to_csv(csv_buf, index=False)
    st.download_button(
        f"⬇ 导出 CSV（{scope_label}）",
        data=csv_buf.getvalue(),
        file_name=f"search_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{scope_label}.csv",
        mime="text/csv",
        key=f"csv_{render_token}_{current_page}",
    )


def render_sidebar():
    with st.sidebar:
        st.header("🤖 模型")
        model_id = st.selectbox(
            "Model ID",
            options=list(MODEL_OPTIONS.keys()),
            index=list(MODEL_OPTIONS.keys()).index(DEFAULT_MODEL),
            key="model_id_choice",
        )
        custom_model = st.text_input(
            "或自定义路径 / HF ID（可选）", value="", key="custom_model_id"
        )
        effective_model_id = custom_model.strip() or model_id

        supported_dims = MODEL_OPTIONS.get(model_id, [4096])
        default_dim = DEFAULT_DIM_BY_MODEL.get(model_id, supported_dims[-1])
        if default_dim not in supported_dims:
            default_dim = supported_dims[-1]
        dim = st.selectbox(
            "Embedding 维度 (MRL)",
            options=supported_dims,
            index=supported_dims.index(default_dim),
            key="dim_choice",
        )

        col_load, col_release = st.columns(2)
        if col_load.button("🔄 加载模型", use_container_width=True):
            try:
                with st.spinner("加载中…"):
                    load_model(effective_model_id)
                st.session_state["model_loaded_id"] = effective_model_id
                st.session_state["model_loaded_dim"] = dim
                st.success(f"✅ 已加载 {effective_model_id}")
                st.rerun()
            except Exception as e:
                st.error(f"❌ 加载失败: {e}")
                st.info(
                    "💡 提示: 国内用户可设置环境变量 `HF_ENDPOINT=https://hf-mirror.com` 后重试。"
                )

        if col_release.button("🗑 释放显存", use_container_width=True):
            release_model()
            st.toast("GPU 显存已释放", icon="✅")
            st.rerun()

        st.divider()
        st.header("📁 索引")
        folder = st.text_input(
            "图片文件夹路径",
            value=st.session_state.get("folder_input", ""),
            key="folder_input",
            placeholder="例如: D:/Photos",
        )
        recursive = st.checkbox("递归子目录", value=True, key="recursive_choice")

        ext_options = ["jpg", "jpeg", "png", "webp", "bmp", "heic", "heif", "tif", "tiff"]
        default_exts = ["jpg", "jpeg", "png", "webp", "bmp", "heic"]
        ext_selected = st.multiselect(
            "文件类型", ext_options, default=default_exts, key="ext_selected"
        )
        ext_set = {"." + e for e in ext_selected}

        max_n = st.slider(
            "本次最多处理 N 张", min_value=50, max_value=2000, value=500, step=50,
            key="max_n_choice",
        )

        if st.button(
            "🔄 构建 / 更新索引", use_container_width=True, type="primary",
            key="build_index_btn",
        ):
            if not folder.strip():
                st.error("请输入图片文件夹路径")
            elif not Path(folder).is_dir():
                st.error(f"路径无效或不是文件夹: {folder}")
            elif not st.session_state.get("model_loaded_id"):
                st.error("请先点击 [🔄 加载模型]")
            else:
                try:
                    default_batch = DEFAULT_BATCH_BY_MODEL.get(
                        st.session_state.get("model_id_choice", DEFAULT_MODEL), 2
                    )
                    progress = st.progress(0.0, text="准备中…")
                    current_file_placeholder = st.sidebar.empty()
                    with st.spinner("索引中…"):
                        result = run_incremental_index(
                            load_model(st.session_state["model_loaded_id"]),
                            folder.strip(),
                            max_n,
                            dim,
                            recursive,
                            default_batch,
                            ext_set,
                            progress,
                            current_file_placeholder,
                        )
                    progress.empty()
                    st.success(
                        f"✅ 本轮: 新增 {result['added']}, "
                        f"更新 {result['modified']}, "
                        f"删除 {result['removed']} | "
                        f"队列剩余 {result['queue_remaining']}"
                    )
                    st.session_state["index_loaded"] = False
                except Exception as e:
                    st.error(f"❌ 索引失败: {e}")

        st.divider()
        st.header("📊 统计")
        emb_np, paths, manifest, stats = get_index()
        valid_count = sum(1 for p in paths if p)
        tomb_count = len(paths) - valid_count
        queue = 0
        if folder.strip() and Path(folder).is_dir():
            try:
                cands = walk_folder(folder, recursive, ext_set)
                queue = max(0, len(cands) - valid_count)
            except Exception:
                pass
        st.metric("已索引图片", f"{valid_count}")
        st.metric("墓碑行", f"{tomb_count}")
        st.metric("当前文件夹队列", f"{queue}")
        if stats.get("last_indexed_at"):
            st.caption(f"🕐 上次索引: {stats['last_indexed_at']}")
        if stats.get("dim"):
            st.caption(
                f"🔢 dim={stats['dim']}, model={stats.get('model_id', '?')}"
            )

        try:
            import psutil
            proc = psutil.Process(os.getpid())
            mem = proc.memory_info()
            ram_gb = mem.rss / (1024 ** 3)
            st.caption(f"💾 进程内存: {ram_gb:.1f} GB")
            if torch.cuda.is_available():
                vram_alloc = torch.cuda.memory_allocated() / (1024 ** 3)
                vram_reserved = torch.cuda.memory_reserved() / (1024 ** 3)
                st.caption(f"🎮 GPU 显存: 已分配 {vram_alloc:.1f} / 保留 {vram_reserved:.1f} GB")
        except Exception:
            pass

        hf_endpoint = os.environ.get("HF_ENDPOINT")
        st.caption(f"🌐 HF endpoint: `{hf_endpoint or '默认 (huggingface.co)'}`")
        if not torch.cuda.is_available():
            st.warning("⚠ 未检测到 CUDA，将使用 CPU（性能较慢）")
        elif HEIF_OK and "heic" in ext_selected:
            st.caption("📷 HEIC/HEIF 已启用")

        st.divider()
        st.subheader("🎛 编码参数")
        max_side_options = [512, 768, 1024, 1536, 2048]
        max_side_input = st.selectbox(
            "编码最大边长 (px)",
            options=max_side_options,
            index=max_side_options.index(1024),
            accept_new_options=True,
            help="可输入任意正整数；输入 0 表示不缩放（保留原图）",
            key="max_encode_side_select",
        )
        try:
            val = int(max_side_input)
        except (TypeError, ValueError):
            val = 1024
        st.session_state["max_encode_side"] = val
        if val == 0:
            st.caption("📐 当前：不缩放（保留原图）")
        else:
            st.caption(f"📐 当前：≤ {val}px（原图更小则自动跳过）")


def main():
    st.set_page_config(
        page_title="WeMM 图像检索",
        page_icon="🖼",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_dirs()
    cleanup_tmp_uploads()

    st.title("🖼 WeMM-Embedding 本地图片语义检索")
    st.caption("基于腾讯 WeMM-Embedding 多模态向量的本地图片库语义搜索")

    render_sidebar()

    model_loaded = st.session_state.get("model_loaded_id") is not None
    emb_np, paths, manifest, stats = get_index()
    valid_count = sum(1 for p in paths if p)

    if not model_loaded:
        st.warning("⚠ 模型未加载，请在左侧栏点击 [🔄 加载模型]")
        st.stop()

    if valid_count == 0:
        st.warning("⚠ 索引为空，请先在左侧栏设置文件夹并点击 [🔄 构建 / 更新索引]")
        st.stop()

    current_dim = emb_np.shape[1] if emb_np.size > 0 else 0
    chosen_model_id = st.session_state.get("model_id_choice", DEFAULT_MODEL)
    chosen_dim = st.session_state.get("dim_choice", DEFAULT_DIM_BY_MODEL.get(chosen_model_id, 4096))

    if current_dim != chosen_dim:
        st.error(
            f"⚠ 索引维度 ({current_dim}) 与当前选定维度 ({chosen_dim}) 不一致。请在左侧栏选择相同维度，或重建索引。"
        )
        st.stop()

    try:
        model = load_model(st.session_state["model_loaded_id"])
    except Exception as e:
        st.error(f"模型加载失败: {e}")
        st.stop()

    st.divider()
    st.subheader("🎨 显示设置")
    grid_cols = st.slider("网格列数", 2, 6, 4, key="grid_cols_choice")
    use_prefix = st.checkbox(
        "查询前加 'Find an image of ...' 前缀（实验性）",
        value=False,
        key="use_prefix_choice",
    )

    default_batch = DEFAULT_BATCH_BY_MODEL.get(chosen_model_id, 2)

    tab_text, tab_image = st.tabs(["🔍 文本搜索", "🖼 图片搜索"])

    with tab_text:
        if st.button("🔄 重置搜索状态", key="reset_text_search"):
            st.session_state["text_query_pending"] = None
            st.session_state["text_cached_query"] = None
            st.session_state["text_search_results"] = None
            st.session_state["page_text"] = 1
            st.session_state["per_page_text"] = 24
            st.rerun()

        col_input, col_btn = st.columns([5, 1])
        query = col_input.text_input(
            "输入文本查询",
            value=st.session_state.get("text_query_value", ""),
            placeholder="例如: 海边 sunset / a dog running on the beach",
            key="text_query_input",
        )
        if col_btn.button("🔍 搜索", use_container_width=True, type="primary", key="text_search_btn"):
            if query.strip():
                st.session_state["text_query_value"] = query.strip()
                st.session_state["text_query_pending"] = query.strip()
                st.session_state["text_cached_query"] = None
            else:
                st.warning("请输入查询文本")

        if st.session_state.get("text_query_pending"):
            q = st.session_state["text_query_pending"]
            cached_q = st.session_state.get("text_cached_query")
            if cached_q != q:
                effective_q = f"Find an image of {q}" if use_prefix else q
                search_status = st.empty()
                progress = st.progress(0.0, text="编码文本查询…")
                start_t = time.time()
                with st.spinner(f"检索中… '{q}'"):
                    scores, result_paths = search_topk(
                        model, emb_np, paths,
                        effective_q, current_dim, len(paths), default_batch, progress,
                        timeout=30,
                    )
                elapsed = int(time.time() - start_t)
                progress.empty()
                if scores is None:
                    search_status.error(
                        f"❌ 搜索超时 (30s)。模型文本编码路径较慢，请稍后重试，"
                        f"或点击 [🔄 重置搜索状态]。耗时 {elapsed}s"
                    )
                    st.session_state["text_cached_query"] = q
                elif not scores:
                    search_status.info(f"没有匹配结果。耗时 {elapsed}s")
                    st.session_state["text_cached_query"] = q
                else:
                    search_status.success(f"✓ 检索完成，耗时 {elapsed}s")
                    st.session_state["text_search_results"] = (scores, result_paths)
                    st.session_state["text_cached_query"] = q
                    st.session_state["page_text"] = 1

            cached = st.session_state.get("text_search_results")
            if cached and st.session_state.get("text_cached_query") == st.session_state.get("text_query_pending"):
                scores, result_paths = cached
                render_results(scores, result_paths, grid_cols, render_token="text")

    with tab_image:
        if st.button("🔄 重置搜索状态", key="reset_image_search"):
            st.session_state["image_query_pending"] = None
            st.session_state["image_cached_path"] = None
            st.session_state["image_search_results"] = None
            st.session_state["page_image"] = 1
            st.session_state["per_page_image"] = 24
            st.rerun()

        uploaded = st.file_uploader(
            "上传图片",
            type=["jpg", "jpeg", "png", "webp", "bmp", "heic"],
            key="image_uploader",
        )
        if uploaded is not None:
            TMP_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            safe_name = uploaded.name.replace("/", "_").replace("\\", "_")
            tmp_path = TMP_UPLOADS_DIR / safe_name
            with open(tmp_path, "wb") as f:
                f.write(uploaded.getbuffer())
            st.session_state["uploaded_path"] = str(tmp_path)
            st.image(str(tmp_path), width=240, caption="已上传")

        upath = st.session_state.get("uploaded_path")
        if upath and Path(upath).exists():
            if st.button(
                "🔍 反向搜索",
                use_container_width=True,
                type="primary",
                key="image_search_btn",
            ):
                st.session_state["image_query_pending"] = upath
                st.session_state["image_cached_path"] = None

        if st.session_state.get("image_query_pending"):
            ipath = st.session_state["image_query_pending"]
            if not Path(ipath).exists():
                st.error("上传的图片已丢失，请重新上传")
            else:
                cached_p = st.session_state.get("image_cached_path")
                if cached_p != ipath:
                    search_status = st.empty()
                    progress = st.progress(0.0, text="编码图片…")
                    start_t = time.time()
                    with st.spinner("检索中…"):
                        scores, result_paths = search_topk(
                            model, emb_np, paths,
                            {"image": ipath}, current_dim, len(paths), default_batch, progress,
                            timeout=60,
                        )
                    elapsed = int(time.time() - start_t)
                    progress.empty()
                    if scores is None:
                        search_status.error(
                            f"❌ 搜索超时 (60s)。请重试或点击 [🔄 重置搜索状态]。耗时 {elapsed}s"
                        )
                        st.session_state["image_cached_path"] = ipath
                    elif not scores:
                        search_status.info(f"没有匹配结果。耗时 {elapsed}s")
                        st.session_state["image_cached_path"] = ipath
                    else:
                        search_status.success(f"✓ 检索完成，耗时 {elapsed}s")
                        st.session_state["image_search_results"] = (scores, result_paths)
                        st.session_state["image_cached_path"] = ipath
                        st.session_state["page_image"] = 1

                cached = st.session_state.get("image_search_results")
                if cached and st.session_state.get("image_cached_path") == st.session_state.get("image_query_pending"):
                    scores, result_paths = cached
                    render_results(scores, result_paths, grid_cols, render_token="image")

    st.divider()
    with st.expander("ℹ️ 关于"):
        st.markdown(
            """
**WeMM-Embedding** 是腾讯微信视觉团队开源的多模态 Embedding 模型，
支持 text / image / video / visual document。

本工具专注于本地图片库的语义检索：
- **CPU 侧相似度计算**：向量库常驻 CPU/NumPy，避免挤占 GPU 显存
- **严格末尾追加**：索引矩阵与路径列表行号严格对齐，墓碑行保留对齐
- **增量索引**：基于 `(path, mtime, size)` 增量更新，可分批处理万级图库
- **断点续传**：模型下载支持 `resume_download=True`

模型与权重归 Tencent 所有，遵循 Apache 2.0 协议。
            """
        )


main()
