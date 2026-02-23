#!/usr/bin/env python3
"""
optimize_images_chunked_full.py

Chunked + threaded image optimizer that preserves folders after 'npiprod/'.

Save as: optimize_images_chunked_full.py

Dependencies:
    pip install pillow requests pandas openpyxl tqdm

Example run:
    source venv/bin/activate
    python optimize_images_chunked_full.py \
      --input "./data/Untitledspreadsheet.xlsx" \
      --outdir "./optimized_images_chunked" \
      --chunk-size 200 \
      --threads 8 \
      --sleep-between 1 \
      --min-size 1048576 \
      --quality 85 \
      --target-size 1048576 \
      --allow-resize \
      --convert-webp \
      --write-partial \
      --overwrite


      python optimize_images_chunked_full.py \
      --input "./data/Untitledspreadsheet.xlsx" \
      --outdir "./optimized_images_chunked" \
      --chunk-size 200 \
      --threads 8 \
      --sleep-between 1 \
      --min-size 1048576 \
      --quality 85 \
      --target-size 1048576 \
      --allow-resize \
      --write-partial \
      --overwrite
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from typing import Set, Tuple, Optional
from urllib.parse import urlparse, unquote

import pandas as pd
import requests
from PIL import Image, UnidentifiedImageError
from tqdm import tqdm

# ---------------------------
# Helpers
# ---------------------------
def sanitize_filename(name: str) -> str:
    return "".join(c if c.isalnum() or c in "._-()" else "_" for c in name)[:240]

def try_encode(img: Image.Image, fmt: str, q: int) -> bytes:
    buf = BytesIO()
    fmt_up = (fmt or "WEBP").upper()
    kwargs = {}
    if fmt_up in ("JPEG", "JPG"):
        kwargs = {"format": "JPEG", "quality": q, "optimize": True, "progressive": True}
        img_to_save = img.convert("RGB")
    elif fmt_up == "WEBP":
        kwargs = {"format": "WEBP", "quality": q, "method": 6}
        img_to_save = img
    elif fmt_up == "PNG":
        kwargs = {"format": "PNG", "optimize": True, "compress_level": 9}
        img_to_save = img
    else:
        kwargs = {"format": "WEBP", "quality": q, "method": 6}
        img_to_save = img
    img_to_save.save(buf, **kwargs)
    return buf.getvalue()

def optimize_bytes_for_target(img: Image.Image, orig_format: str, quality_start: int,
                              target_bytes: int, allow_webp: bool, allow_resize: bool) -> Tuple[bytes, str, bool]:
    """
    Try produce bytes <= target_bytes. Returns (bytes, fmt_used, reached_bool).
    Strategy: quality steps, then webp steps, then conservative resize steps if allowed.
    """
    quality_steps = [quality_start, max(60, quality_start - 10), 60, 55, 50]
    webp_steps = [min(quality_start, 85), 75, 65, 60, 55]
    resize_factors = [1.0] + ([0.95, 0.90, 0.85] if allow_resize else [])

    best = None  # (bytes, fmt, len)
    for scale in resize_factors:
        working = img if scale == 1.0 else img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS)

        # try original format
        for q in quality_steps:
            try:
                bts = try_encode(working, orig_format, q)
            except Exception:
                continue
            ln = len(bts)
            if best is None or ln < best[2]:
                best = (bts, orig_format, ln)
            if ln <= target_bytes:
                return bts, orig_format, True

        # try webp if allowed
        if allow_webp:
            for q in webp_steps:
                try:
                    bts = try_encode(working, "WEBP", q)
                except Exception:
                    continue
                ln = len(bts)
                if best is None or ln < best[2]:
                    best = (bts, "WEBP", ln)
                if ln <= target_bytes:
                    return bts, "WEBP", True

    if best:
        return best[0], best[1], (best[2] <= target_bytes)
    return b"", orig_format, False

# ---------------------------
# target directory helper
# ---------------------------
def get_target_dir_for_url(url: str, outdir: Path) -> Path:
    """
    Case-insensitive search for 'npiprod/' in URL path.
    If found, returns outdir/<path after npiprod parent dirs>.
    Otherwise returns outdir.
    Preserves original-case folder names (except normalizing path separators).
    """
    try:
        parsed = urlparse(url)
        path = unquote(parsed.path.lstrip("/"))
    except Exception:
        path = url.split("?")[0].lstrip("/")
    marker = "npiprod/"
    lower_path = path.lower()
    if marker in lower_path:
        idx = lower_path.find(marker)
        after = path[idx + len(marker):]  # preserve original-case substring after marker
        subdir = Path(after).parent
        if str(subdir) and str(subdir) != ".":
            normalized = Path("/".join([p for p in str(subdir).split("/") if p])).as_posix()
            return outdir / Path(normalized)
    return outdir

# ---------------------------
# single URL worker
# ---------------------------
def process_url(url: str, outdir: Path, quality: int, convert_webp: bool,
                convert_png_to_webp: bool, skip_exts: Set[str],
                timeout: int, target_size: int, allow_resize: bool,
                overwrite: bool, session: Optional[requests.Session] = None) -> dict:
    t0 = time.time()
    row = {"url": url, "status": "error", "orig_bytes": None, "new_bytes": None,
           "out_path": None, "time_s": None, "format_used": None, "reached_target": False}
    try:
        if session is None:
            session = requests.Session()
        resp = session.get(url, timeout=timeout, stream=True)
        if resp.status_code != 200:
            row["status"] = f"http_{resp.status_code}"
            return row

        content = resp.content
        row["orig_bytes"] = len(content)
        raw_fname = sanitize_filename(url.split("?")[0].rstrip("/").split("/")[-1] or f"image_{abs(hash(url))}")
        url_ext = Path(raw_fname).suffix.lower().lstrip(".")
        content_type = (resp.headers.get("Content-Type") or "").lower()

        # skip logic (explicit skip list or svg-like types)
        should_skip = False
        if url_ext and url_ext in skip_exts:
            should_skip = True
        for se in skip_exts:
            if se in content_type:
                should_skip = True
                break
        is_svg = ("svg" in content_type) or (url_ext == "svg")
        if should_skip or is_svg:
            target_dir = get_target_dir_for_url(url, outdir)
            if not target_dir.exists():
                target_dir.mkdir(parents=True, exist_ok=True)
            out_path = target_dir / raw_fname
            if out_path.exists() and not overwrite:
                row.update({"status": "skipped_exists", "new_bytes": out_path.stat().st_size, "out_path": str(out_path), "time_s": round(time.time() - t0, 3)})
                return row
            with open(out_path, "wb") as f:
                f.write(content)
            row.update({"status": "copied_original" if should_skip else "copied_svg_or_unsupported",
                        "new_bytes": out_path.stat().st_size, "out_path": str(out_path), "time_s": round(time.time() - t0, 3)})
            return row

        # open with Pillow
        try:
            img = Image.open(BytesIO(content))
        except UnidentifiedImageError:
            target_dir = get_target_dir_for_url(url, outdir)
            if not target_dir.exists():
                target_dir.mkdir(parents=True, exist_ok=True)
            out_path = target_dir / raw_fname
            with open(out_path, "wb") as f:
                f.write(content)
            row.update({"status": "copied_unidentified", "new_bytes": out_path.stat().st_size, "out_path": str(out_path), "time_s": round(time.time() - t0, 3)})
            return row

        orig_fmt = (img.format or "JPEG").upper()
        allow_webp_conv = convert_webp or (convert_png_to_webp and orig_fmt in ("PNG", "JPEG", "JPG", "BMP", "TIFF"))
        best_bytes, used_fmt, reached = optimize_bytes_for_target(img, orig_fmt, quality, target_size, allow_webp_conv, allow_resize)

        if not best_bytes:
            target_dir = get_target_dir_for_url(url, outdir)
            if not target_dir.exists():
                target_dir.mkdir(parents=True, exist_ok=True)
            out_path = target_dir / raw_fname
            if not (out_path.exists() and not overwrite):
                with open(out_path, "wb") as f:
                    f.write(content)
            row.update({"status": "no_opt_copied", "new_bytes": out_path.stat().st_size, "out_path": str(out_path), "time_s": round(time.time() - t0, 3)})
            return row

        # extension for used format
        ext_map = {"JPEG": ".jpg", "JPG": ".jpg", "PNG": ".png", "WEBP": ".webp", "GIF": ".gif", "BMP": ".bmp", "TIFF": ".tiff"}
        out_ext = ext_map.get(used_fmt.upper(), Path(raw_fname).suffix or ".jpg")
        out_name = Path(raw_fname).stem + out_ext

        target_dir = get_target_dir_for_url(url, outdir)
        if not target_dir.exists():
            target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / out_name

        if out_path.exists() and not overwrite:
            row.update({"status": "skipped_exists", "new_bytes": out_path.stat().st_size, "out_path": str(out_path), "time_s": round(time.time() - t0, 3)})
            return row

        with open(out_path, "wb") as f:
            f.write(best_bytes)

        row.update({
            "status": "ok_under_target" if reached else "ok_best",
            "new_bytes": len(best_bytes),
            "out_path": str(out_path),
            "format_used": used_fmt,
            "reached_target": bool(reached),
            "time_s": round(time.time() - t0, 3),
        })
        return row

    except Exception as e:
        row["status"] = "error"
        row["error"] = str(e)
        return row

# ---------------------------
# chunked runner
# ---------------------------
def run_chunked(input_path: Path, outdir: Path, chunk_size: int, threads: int, sleep_between: float,
                min_size: int, quality: int, convert_webp: bool, convert_png_to_webp: bool,
                skip_exts: Set[str], timeout: int, target_size: int, allow_resize: bool,
                write_partial: bool, overwrite: bool):
    if input_path.suffix.lower() in (".xls", ".xlsx"):
        df = pd.read_excel(input_path)
    else:
        df = pd.read_csv(input_path)

    # detect URL column
    url_col = None
    if "url" in [str(c).lower() for c in df.columns]:
        url_col = next((c for c in df.columns if "url" in str(c).lower()), None)
    else:
        url_col = next((c for c in df.columns if "path" in str(c).lower() or "link" in str(c).lower() or "image" in str(c).lower()), None)
    if url_col is None:
        for c in df.columns:
            if df[c].astype(str).str.contains("http", na=False).any():
                url_col = c
                break
    if url_col is None:
        raise SystemExit("Couldn't detect URL column. Use --url-col to specify.")

    # filter by min_size if possible
    size_col = next((c for c in df.columns if "size" in str(c).lower() or "bytes" in str(c).lower()), None)
    if size_col and min_size > 0:
        df["__size_num"] = pd.to_numeric(df[size_col], errors="coerce").fillna(0).astype(int)
        df = df[df["__size_num"] >= min_size]

    urls = df[url_col].dropna().astype(str).tolist()
    total = len(urls)
    print(f"Total URLs: {total} (chunk_size={chunk_size}, threads={threads})")
    outdir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": "ImageOptimizer/1.0"})

    results = []
    for start in range(0, total, chunk_size):
        chunk = urls[start:start+chunk_size]
        print(f"\nChunk {start//chunk_size + 1}: URLs {start+1}..{start+len(chunk)}")
        with ThreadPoolExecutor(max_workers=threads) as ex:
            futures = {ex.submit(process_url, u, outdir, quality, convert_webp, convert_png_to_webp, skip_exts, timeout, target_size, allow_resize, overwrite, session): u for u in chunk}
            for f in tqdm(as_completed(futures), total=len(futures), desc="Chunk tasks"):
                try:
                    r = f.result()
                except Exception as e:
                    r = {"url": futures.get(f), "status": "error", "error": str(e)}
                results.append(r)

        # write partial summary after this chunk if requested
        if write_partial:
            try:
                summary_df = pd.DataFrame(results)
                try:
                    summary_df = summary_df.merge(df.reset_index(), left_on="url", right_on=url_col, how="left")
                except Exception:
                    pass
                if "orig_bytes" in summary_df.columns and "new_bytes" in summary_df.columns:
                    summary_df["orig_mb"] = summary_df["orig_bytes"].apply(lambda x: round(x/1024/1024,3) if pd.notna(x) else None)
                    summary_df["new_mb"] = summary_df["new_bytes"].apply(lambda x: round(x/1024/1024,3) if pd.notna(x) else None)
                    def pct(row):
                        if pd.isna(row["orig_bytes"]) or pd.isna(row["new_bytes"]) or row["orig_bytes"] == 0:
                            return None
                        return round((1 - (row["new_bytes"]/row["orig_bytes"])) * 100, 2)
                    summary_df["pct_saved"] = summary_df.apply(pct, axis=1)
                excel_path = outdir / "optimization_summary_chunks.xlsx"
                csv_path = outdir / "optimization_summary_chunks.csv"
                summary_df.to_excel(excel_path, index=False, engine="openpyxl")
                summary_df.to_csv(csv_path, index=False)
                print("WROTE partial summary to:", excel_path, csv_path)
            except Exception as e:
                print("Failed to write partial summary:", e)

        if sleep_between > 0 and (start + chunk_size) < total:
            time.sleep(sleep_between)

    # final write
    summary_df = pd.DataFrame(results)
    try:
        summary_df = summary_df.merge(df.reset_index(), left_on="url", right_on=url_col, how="left")
    except Exception:
        pass
    if "orig_bytes" in summary_df.columns and "new_bytes" in summary_df.columns:
        summary_df["orig_mb"] = summary_df["orig_bytes"].apply(lambda x: round(x/1024/1024,3) if pd.notna(x) else None)
        summary_df["new_mb"] = summary_df["new_bytes"].apply(lambda x: round(x/1024/1024,3) if pd.notna(x) else None)
        def pct(row):
            if pd.isna(row["orig_bytes"]) or pd.isna(row["new_bytes"]) or row["orig_bytes"] == 0:
                return None
            return round((1 - (row["new_bytes"]/row["orig_bytes"])) * 100, 2)
        summary_df["pct_saved"] = summary_df.apply(pct, axis=1)

    excel_path = outdir / "optimization_summary_chunks.xlsx"
    csv_path = outdir / "optimization_summary_chunks.csv"
    try:
        summary_df.to_excel(excel_path, index=False, engine="openpyxl")
        print("WROTE EXCEL:", excel_path)
    except Exception as e:
        print("Failed writing XLSX:", e)
    try:
        summary_df.to_csv(csv_path, index=False)
        print("WROTE CSV:", csv_path)
    except Exception as e:
        print("Failed writing CSV:", e)

    print("\nDONE. Summary saved to:", excel_path, csv_path)
    return summary_df

# ---------------------------
# CLI
# ---------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", "-i", required=True, help="Excel (.xlsx) or CSV input")
    p.add_argument("--url-col", default=None, help="URL column name (auto-detect if omitted)")
    p.add_argument("--outdir", "-o", default="./optimized_images_chunked", help="Output folder")
    p.add_argument("--chunk-size", type=int, default=200, help="URLs per chunk")
    p.add_argument("--threads", type=int, default=6, help="Threads per chunk")
    p.add_argument("--sleep-between", type=float, default=1.0, help="Seconds sleep between chunks")
    p.add_argument("--min-size", type=int, default=0, help="Minimum reported size (bytes) to process")
    p.add_argument("--quality", type=int, default=85, help="Starting quality")
    p.add_argument("--convert-webp", action="store_true", help="Force convert everything to webp when useful")
    p.add_argument("--convert-png-to-webp", action="store_true", help="Convert PNG/JPG to webp when useful")
    p.add_argument("--skip", action="append", default=[], help="Skip extensions, e.g. --skip svg,gif")
    p.add_argument("--timeout", type=int, default=20, help="Request timeout")
    p.add_argument("--target-size", type=int, default=1048576, help="Target size bytes (default 1MB)")
    p.add_argument("--allow-resize", action="store_true", help="Allow conservative downscale as last resort")
    p.add_argument("--write-partial", action="store_true", help="Write partial summary after every chunk")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing optimized files")
    args = p.parse_args()

    skip_exts = set()
    for v in args.skip:
        for part in str(v).split(","):
            part = part.strip().lower().lstrip(".")
            if part:
                skip_exts.add(part)

    run_chunked(Path(args.input), Path(args.outdir), args.chunk_size, args.threads, args.sleep_between,
                args.min_size, args.quality, args.convert_webp, args.convert_png_to_webp,
                skip_exts, args.timeout, args.target_size, args.allow_resize, args.write_partial, args.overwrite)

if __name__ == "__main__":
    main()
