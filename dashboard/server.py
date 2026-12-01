"""FastAPI backend for the dashboard: models stay loaded on the GPU, the browser
asks for analyses over a small JSON API, and the live mode streams MJPEG.

Run it with `python app.py`; this module only builds the app.
"""

import base64
import copy
import hashlib
import json
import platform
import shutil
import subprocess
import threading
import time
import traceback
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from actionrec import analysis, imageproc
from actionrec.benchmark import benchmark
from actionrec.config import (ASSETS_DIR, CACHE_DIR, DEFAULT_ORDER, LIVE_ORDER, MODELS,
                              OUTPUTS_DIR, PROJECT_ROOT, SAMPLE_VIDEOS)
from actionrec.live import DEMO_CLASSES, FrameBuffer, FrameSource, LiveRecognizer, class_subset
from actionrec.models import load_kinetics_labels, load_models
from actionrec.preprocess import frames_to_clip
from actionrec.video import clip_indices, ensure_decodable, fetch_video
from actionrec.visualize import MODEL_COLORS

STATIC = Path(__file__).parent / "static"
UPLOADS = OUTPUTS_DIR / "uploads"
DOWNLOADS = ASSETS_DIR / "downloads"
PREVIEWS = CACHE_DIR / "ui" / "previews"
EVAL_ROOT = PROJECT_ROOT / "data" / "eval"
VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".webm", ".m4v"}
MAX_SECONDS = 30          # longer uploads are cut: the whole clip is held in memory
MAX_SHORT_SIDE = 360      # models crop 224-256 px, so more resolution only costs RAM

FAMILIES = {
    "slowfast": "Two-pathway 3D CNN",
    "videomae": "ViT, masked-autoencoder pretraining",
    "timesformer": "ViT, divided space-time attention",
    "i3d": "Inflated 2D→3D CNN",
    "timesformer-k600": "ViT, divided space-time attention (Kinetics-600)",
}

GPU = threading.RLock()   # one model call at a time; the live thread shares the GPU


def _norm(label: str) -> str:
    return label.lower().replace("_", " ").strip()


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------


class ModelStore:
    """Loads every model once, in the background, so the page opens at once."""

    def __init__(self, keys, device):
        self.keys = keys
        self.device = device
        self.models = {}
        self.loading = None
        self.error = None
        self.ready = threading.Event()
        self.started = time.time()
        self.kinetics = [_norm(x) for x in load_kinetics_labels()]
        self._index = {c: i for i, c in enumerate(self.kinetics)}
        self._reorder = {}

    def start(self):
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            for key in self.keys:
                self.loading = key
                with GPU:
                    self.models.update(load_models([key], device=self.device, log=lambda *_: None))
                    rec = self.models[key]
                    dummy = np.zeros((rec.spec.num_frames, 240, 320, 3), np.uint8)
                    rec.predict(dummy)   # warm-up: cuDNN autotune, lazy CUDA init
            self.loading = None
        except BaseException as exc:      # shown on the page instead of a dead server
            self.error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        finally:
            self.ready.set()

    def get(self, keys):
        if not self.ready.wait(timeout=600):
            raise HTTPException(503, "Models are still loading")
        missing = [k for k in keys if k not in self.models]
        if missing:
            raise HTTPException(503, f"Model not loaded: {', '.join(missing)}. {self.error or ''}")
        return {k: self.models[k] for k in keys}

    def to_kinetics(self, key, probs: torch.Tensor) -> torch.Tensor:
        """A Kinetics-400 model's probabilities in the shared class order."""
        if key not in self._reorder:
            idx = [self._index[_norm(x)] for x in self.models[key].labels]
            self._reorder[key] = torch.tensor(idx, device=probs.device)
        return torch.empty_like(probs).scatter_(-1, self._reorder[key].expand_as(probs), probs)


class LockedRecognizer:
    """Proxy that serialises GPU use between the live thread and API requests."""

    def __init__(self, rec):
        self._rec = rec

    def __getattr__(self, name):
        return getattr(self._rec, name)

    def preprocess(self, frames):
        with GPU:
            return self._rec.preprocess(frames)

    def forward(self, inputs):
        with GPU:
            return self._rec.forward(inputs)


# ----------------------------------------------------------------------------
# Videos
# ----------------------------------------------------------------------------


class VideoLibrary:
    """Known videos by short id, decoded frames cached for the last few."""

    def __init__(self):
        self._paths: dict[str, Path] = {}
        self._frames: OrderedDict[str, tuple] = OrderedDict()
        self._lock = threading.Lock()

    @staticmethod
    def make_id(path: Path) -> str:
        return hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:12]

    def add(self, path: Path, kind: str) -> dict:
        vid = self.make_id(path)
        self._paths[vid] = path
        return self.describe(vid, kind)

    def describe(self, vid: str, kind: str | None = None) -> dict:
        path = self.path(vid)
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        if kind is None:
            kind = ("upload" if UPLOADS in path.parents else
                    "download" if DOWNLOADS in path.parents else
                    "kinetics" if EVAL_ROOT in path.parents else "sample")
        return {"id": vid, "name": path.name, "kind": kind, "fps": fps, "frames": n,
                "width": w, "height": h, "duration": n / fps if fps else 0,
                "size_mb": path.stat().st_size / 2**20}

    def scan(self) -> list[dict]:
        found = []
        for folder, kind in ((ASSETS_DIR, "sample"), (DOWNLOADS, "download"),
                             (UPLOADS, "upload")):
            if folder.exists():
                for p in sorted(folder.iterdir()):
                    if p.suffix.lower() in VIDEO_EXTS and p.is_file():
                        found.append(self.add(p, kind))
        return found

    def path(self, vid: str) -> Path:
        if vid not in self._paths:
            self.scan()
        if vid not in self._paths:
            raise HTTPException(404, "Unknown video")
        return self._paths[vid]

    def frames(self, vid: str) -> tuple[np.ndarray, float, dict]:
        """(T, H, W, 3) RGB frames, fps, and notes on any trimming or resizing."""
        with self._lock:
            if vid in self._frames:
                self._frames.move_to_end(vid)
                return self._frames[vid]
        cap = cv2.VideoCapture(str(self.path(vid)))
        if not cap.isOpened():
            raise HTTPException(400, "Cannot open this video")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        limit = int(MAX_SECONDS * fps)
        frames, resized, total = [], None, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        while len(frames) < limit:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if min(h, w) > MAX_SHORT_SIDE:
                k = MAX_SHORT_SIDE / min(h, w)
                frame = cv2.resize(frame, (round(w * k), round(h * k)),
                                   interpolation=cv2.INTER_AREA)
                resized = (w, h)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        if not frames:
            raise HTTPException(400, "No frames could be decoded from this video")
        notes = {"trimmed": total > len(frames) + 1, "resized_from": resized}
        item = (np.stack(frames), fps, notes)
        with self._lock:
            self._frames[vid] = item
            while len(self._frames) > 2:   # ~0.6 GB each at 30 s, 360p
                self._frames.popitem(last=False)
        return item

    def preview(self, path: Path) -> Path:
        """A browser-playable H.264 copy (OpenCV writes mp4v, which browsers refuse)."""
        try:
            import imageio_ffmpeg
            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            return path
        PREVIEWS.mkdir(parents=True, exist_ok=True)
        out = PREVIEWS / f"{self.make_id(path)}.mp4"
        if not out.exists():
            tmp = out.with_suffix(".tmp.mp4")
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", str(path), "-an",
                            "-t", str(MAX_SECONDS), "-vf", "scale=-2:'min(480,ih)'",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)],
                           check=True)
            tmp.rename(out)
        return out


def jpeg_data_uri(rgb: np.ndarray, height: int | None = None, quality: int = 82) -> str:
    if height and rgb.shape[0] != height:
        k = height / rgb.shape[0]
        rgb = cv2.resize(rgb, (max(1, round(rgb.shape[1] * k)), height),
                         interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def input_shape(spec) -> str:
    t, c = spec.num_frames, spec.crop_size
    if spec.source == "huggingface":
        return f"pixel_values (1, {t}, 3, {c}, {c})"
    if spec.slowfast_alpha:
        return f"slow (1, 3, {t // spec.slowfast_alpha}, {c}, {c}) + fast (1, 3, {t}, {c}, {c})"
    return f"(1, 3, {t}, {c}, {c})"


# ----------------------------------------------------------------------------
# Live mode
# ----------------------------------------------------------------------------


class LiveSession:
    def __init__(self, source: str, models: dict, max_window: float, smoothing: float,
                 target_classes: list[str] | None = None):
        self.source_name = source
        self.buffer = FrameBuffer(seconds=max_window + 1)
        # ValueError if no model knows any target class: checked before opening the camera.
        self.recognizer = LiveRecognizer({k: LockedRecognizer(m) for k, m in models.items()},
                                         self.buffer, max_window=max_window,
                                         smoothing=smoothing, top_k=5,
                                         target_classes=target_classes)
        self.source = FrameSource(source)          # RuntimeError if it cannot open
        self.keys = list(self.recognizer.models)
        self.skipped = [k for k in models if k not in self.recognizer.models]
        self.target_classes = target_classes or []
        self.mirror = self.source.is_camera
        self.jpeg = None
        self.fps = 0.0
        self.started = time.time()
        self.error = None
        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._capture, daemon=True)
        self.recognizer.start()
        self._thread.start()

    def _capture(self):
        dt, last = 1 / 30, time.perf_counter()
        try:
            while not self._stop.is_set():
                frame = self.source.read()
                if frame is None:
                    self.error = "The camera stopped delivering frames."
                    break
                if self.mirror:
                    frame = cv2.flip(frame, 1)
                now = time.perf_counter()
                self.buffer.push(now, frame)
                dt = 0.9 * dt + 0.1 * (now - last)
                last = now
                self.fps = 1 / dt if dt else 0
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                with self._cond:
                    self.jpeg = buf.tobytes()
                    self._cond.notify_all()
        except BaseException as exc:
            self.error = str(exc)

    def frames(self):
        last = None
        while not self._stop.is_set():
            with self._cond:
                self._cond.wait(timeout=1.0)
                jpeg = self.jpeg
            if jpeg is not None and jpeg is not last:
                last = jpeg
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")

    def state(self) -> dict:
        err = self.error or (str(self.recognizer.error) if self.recognizer.error else None)
        return {"running": not self._stop.is_set(), "source": self.source_name,
                "target_classes": self.target_classes, "skipped": self.skipped,
                "subset_sizes": {k: len(v) for k, v in (self.recognizer.subsets or {}).items()},
                "is_camera": self.source.is_camera, "fps": self.fps, "error": err,
                "uptime": time.time() - self.started,
                "results": [{"key": k, **asdict(r)}
                            for k, r in zip(self.keys, self.recognizer.results())]}

    def stop(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self.recognizer.stop()
        self._thread.join(timeout=3)
        self.source.release()


# ----------------------------------------------------------------------------
# API
# ----------------------------------------------------------------------------


class AnalyzeRequest(BaseModel):
    video_id: str
    models: list[str] = DEFAULT_ORDER


class OcclusionRequest(BaseModel):
    video_id: str
    model: str = "videomae"
    grid: int = 7


class BenchmarkRequest(BaseModel):
    video_id: str
    models: list[str] = DEFAULT_ORDER
    runs: int = 10
    mode: str = "gpu-fp32"     # gpu-fp32 | gpu-fp16 | cpu-fp32


class ImageProcRequest(BaseModel):
    video_id: str
    model: str = "i3d"           # whose resize/crop/normalisation to show
    time: float | None = None    # seconds; default: the frame with the most motion


class UrlRequest(BaseModel):
    url: str


class LiveRequest(BaseModel):
    source: str = "0"
    models: list[str] = LIVE_ORDER
    max_window: float = 3.0
    smoothing: float = 0.5
    target_classes: list[str] | None = None   # None: all 400/600 classes


def create_app(model_keys=LIVE_ORDER, device=None) -> FastAPI:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    store = ModelStore(model_keys, device)
    videos = VideoLibrary()
    live: dict[str, LiveSession | None] = {"session": None}
    eval_cache: dict = {}
    @asynccontextmanager
    async def lifespan(_app):
        for name, url in SAMPLE_VIDEOS.items():   # first run: fetch the two sample clips
            if not (ASSETS_DIR / name).exists():
                try:
                    fetch_video(url, ASSETS_DIR)
                except Exception as exc:
                    print(f"could not download sample {name}: {exc}")
        store.start()
        yield
        if live["session"]:
            live["session"].stop()

    app = FastAPI(title="Video Action Recognition Dashboard", lifespan=lifespan)

    @app.middleware("http")
    async def _revalidate_static(request, call_next):
        # The page's scripts change with the code; make the browser check for a
        # newer copy every time instead of running a stale cached one.
        response = await call_next(request)
        if not request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    # --- status and metadata ------------------------------------------------

    @app.get("/api/status")
    def status():
        gpu = None
        if device == "cuda":
            free, total = torch.cuda.mem_get_info()
            gpu = {"used_mb": (total - free) / 2**20, "total_mb": total / 2**20,
                   "allocated_mb": torch.cuda.memory_allocated() / 2**20}
        return {"ready": store.ready.is_set() and not store.loading,
                "loaded": list(store.models), "loading": store.loading,
                "expected": store.keys, "error": store.error, "device": device, "gpu": gpu,
                "live": live["session"] is not None}

    @app.get("/api/system")
    def system():
        def version(mod):
            try:
                return __import__(mod).__version__
            except Exception:
                return None
        cpu = platform.processor()
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
        driver = None
        if shutil.which("nvidia-smi"):
            try:
                driver = subprocess.run(
                    ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                    capture_output=True, text=True, timeout=5).stdout.strip() or None
            except Exception:
                pass
        commit = None
        try:
            commit = subprocess.run(["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short",
                                     "HEAD"], capture_output=True, text=True,
                                    timeout=5).stdout.strip() or None
        except Exception:
            pass
        props = torch.cuda.get_device_properties(0) if device == "cuda" else None
        return {
            "device": device,
            "gpu": props.name if props else None,
            "gpu_memory_gb": props.total_memory / 2**30 if props else None,
            "gpu_capability": f"{props.major}.{props.minor}" if props else None,
            "driver": driver,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "cpu": cpu, "cpu_cores": psutil.cpu_count(logical=False),
            "cpu_threads": psutil.cpu_count(), "ram_gb": psutil.virtual_memory().total / 2**30,
            "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(),
            "packages": {m: version(m) for m in
                         ("torch", "torchvision", "transformers", "pytorchvideo", "cv2",
                          "numpy", "fastapi")},
            "commit": commit,
        }

    @app.get("/api/models")
    def models_info():
        out = []
        for key in model_keys:
            s = MODELS[key]
            rec = store.models.get(key)
            out.append({
                "key": key, "name": s.display_name, "family": FAMILIES.get(key, ""),
                "source": s.source, "checkpoint": s.checkpoint,
                "num_frames": s.num_frames, "sampling_rate": s.sampling_rate,
                "span_frames": s.num_frames * s.sampling_rate,
                "span_s": s.num_frames * s.sampling_rate / 30.0,
                "short_side": s.short_side, "crop": s.crop_size,
                "mean": s.mean, "std": s.std, "alpha": s.slowfast_alpha,
                "input_shape": input_shape(s),
                "k400_top1": None if np.isnan(s.k400_top1) else s.k400_top1,
                "k400_top5": None if np.isnan(s.k400_top5) else s.k400_top5,
                "accuracy_source": s.accuracy_source,
                "num_classes": len(rec.labels) if rec else (600 if "k600" in key else 400),
                "params_m": rec.num_params / 1e6 if rec else None,
                "color": MODEL_COLORS.get(s.display_name, "#888"),
                "comparable": key in DEFAULT_ORDER,
            })
        return out

    @app.get("/api/classes")
    def classes():
        per_class = {}
        stats = _evaluation()
        if stats:
            per_class = {r["class"]: r for r in stats["per_class"]}
        return {"classes": [{"name": c, "eval": per_class.get(c)} for c in store.kinetics]}

    # --- videos ---------------------------------------------------------------

    @app.get("/api/videos")
    def list_videos():
        return videos.scan()

    @app.post("/api/videos/upload")
    def upload(file: UploadFile = File(...)):
        name = Path(file.filename or "video.mp4").name
        if Path(name).suffix.lower() not in VIDEO_EXTS:
            raise HTTPException(400, f"Unsupported file type: {Path(name).suffix}")
        UPLOADS.mkdir(parents=True, exist_ok=True)
        dest = UPLOADS / name
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        if not cv2.VideoCapture(str(dest)).isOpened():
            dest.unlink(missing_ok=True)
            raise HTTPException(400, "This file could not be opened as a video")
        try:
            dest = ensure_decodable(dest)   # e.g. AV1/HEVC phone videos -> H.264
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(400, f"This video could not be decoded: {exc}")
        return videos.add(dest, "upload")

    @app.post("/api/videos/url")
    def from_url(req: UrlRequest):
        if not req.url.startswith(("http://", "https://")):
            raise HTTPException(400, "Enter an http(s) link")
        try:
            path = fetch_video(req.url, DOWNLOADS)
        except Exception as exc:
            raise HTTPException(400, f"Download failed: {exc}")
        return videos.add(path, "download")

    @app.get("/api/videos/{vid}/file")
    def video_file(vid: str):
        return FileResponse(videos.preview(videos.path(vid)), media_type="video/mp4")

    def _eval_video(path: str) -> Path:
        """data/eval/<class>/<file> only: no absolute paths, no '..'."""
        parts = Path(path).parts
        if len(parts) != 2 or ".." in parts or Path(path).is_absolute():
            raise HTTPException(403, "Outside the evaluation folder")
        target = EVAL_ROOT / path
        if not target.exists():
            raise HTTPException(404, "Video not found (data/ is not in the repo)")
        return target

    @app.get("/api/kinetics/video")
    def kinetics_video(path: str):
        """A validation video from data/eval (for the failure-case browser)."""
        return FileResponse(videos.preview(_eval_video(path)), media_type="video/mp4")

    @app.post("/api/kinetics/register")
    def kinetics_register(path: str):
        return videos.add(_eval_video(path), "kinetics")

    # --- analyses -------------------------------------------------------------

    @app.post("/api/analyze")
    def analyze(req: AnalyzeRequest):
        models = store.get(req.models)
        frames, fps, notes = videos.frames(req.video_id)
        meta = videos.describe(req.video_id)
        h, w = frames.shape[1:3]
        predictions, sampling, thumbs_needed, ensemble = [], {}, set(), []
        t_start = time.perf_counter()
        for key, rec in models.items():
            with GPU:
                pred, probs = rec.predict_with_probs(frames, top_k=5)
            idx = clip_indices(len(frames), rec.spec.num_frames, rec.spec.sampling_rate)
            thumbs_needed.update(idx.tolist())
            mid = frames[idx[len(idx) // 2]]
            sampling[key] = {
                "indices": idx.tolist(),
                "times": (idx / fps).tolist(),
                "crop_box": analysis.crop_box(h, w, rec.spec.short_side, rec.spec.crop_size),
                "model_view": jpeg_data_uri(analysis.model_view(mid, rec.spec), 160),
            }
            if key in DEFAULT_ORDER:
                ensemble.append(store.to_kinetics(key, probs))
            entropy = float(-(probs * probs.clamp_min(1e-12).log()).sum())
            predictions.append({"key": key, **asdict(pred), "entropy": entropy,
                                "max_entropy": float(np.log(len(rec.labels)))})
        result = {"video": {**meta, "decoded_frames": len(frames), "decoded_size": [w, h],
                            **notes},
                  "predictions": predictions, "sampling": sampling,
                  "elapsed_ms": (time.perf_counter() - t_start) * 1000}
        if ensemble:
            mean = torch.stack(ensemble).mean(0)
            values, idx = mean.topk(5)
            labels = [store.kinetics[i] for i in idx.tolist()]
            votes = sum(_norm(p["top_labels"][0]) == labels[0] for p in predictions
                        if p["key"] in DEFAULT_ORDER)
            result["ensemble"] = {"top_labels": labels, "top_probs": values.tolist(),
                                  "votes": votes, "voters": len(ensemble)}
        result["middle_frame"] = jpeg_data_uri(frames[len(frames) // 2], min(h, 360))
        step = max(1, len(frames) // 48)
        strip = sorted(set(range(0, len(frames), step)) | thumbs_needed)
        result["thumbs"] = {int(i): jpeg_data_uri(frames[i], 72, 70) for i in strip}
        return result

    @app.post("/api/timeline")
    def timeline(req: AnalyzeRequest):
        models = store.get(req.models)
        frames, fps, _ = videos.frames(req.video_id)
        out = {"duration": len(frames) / fps, "models": []}
        for key, rec in models.items():
            with GPU:
                t = analysis.timeline(rec, frames, fps)
            t.pop("full")
            out["models"].append({"key": key, **t})
        return out

    @app.post("/api/temporal")
    def temporal(req: AnalyzeRequest):
        models = store.get(req.models)
        frames, _, _ = videos.frames(req.video_id)
        out = []
        for key, rec in models.items():
            with GPU:
                out.append({"key": key, **analysis.temporal_test(rec, frames)})
        return out

    @app.post("/api/occlusion")
    def occlusion(req: OcclusionRequest):
        rec = store.get([req.model])[req.model]
        frames, _, _ = videos.frames(req.video_id)
        grid = int(np.clip(req.grid, 3, 14))
        t0 = time.perf_counter()
        with GPU:
            res = analysis.occlusion_map(rec, frames, grid)
        res["crop"] = jpeg_data_uri(res["crop"], quality=90)
        res["grid"] = grid
        res["forward_passes"] = grid * grid + 1
        res["elapsed_ms"] = (time.perf_counter() - t0) * 1000
        return res

    @app.post("/api/benchmark")
    def run_benchmark(req: BenchmarkRequest):
        models = store.get(req.models)
        frames, _, _ = videos.frames(req.video_id)
        runs = int(np.clip(req.runs, 1, 50))
        results = []
        with GPU:
            for key, rec in models.items():
                ref = rec.predict(frames, top_k=1).label
                if req.mode == "gpu-fp32":
                    target = rec
                else:
                    if req.mode == "gpu-fp16" and device != "cuda":
                        raise HTTPException(400, "fp16 needs a GPU")
                    target = copy.copy(rec)
                    if req.mode == "gpu-fp16":
                        target.model = copy.deepcopy(rec.model).half()
                        target.dtype = torch.float16
                    else:
                        target.model = copy.deepcopy(rec.model).cpu().float()
                        target.device, target.dtype = "cpu", torch.float32
                b = benchmark(target, frames, warmup=1 if req.mode == "cpu-fp32" else 3,
                              runs=runs if req.mode != "cpu-fp32" else min(runs, 3))
                label = target.predict(frames, top_k=1).label if target is not rec else ref
                results.append({"key": key, **asdict(b), "label": label,
                                "same_as_fp32": label == ref,
                                "frames_in": rec.spec.num_frames})
                if target is not rec:
                    del target
                    torch.cuda.empty_cache() if device == "cuda" else None
        report = {"mode": req.mode, "runs": runs, "video": videos.describe(req.video_id)["name"],
                  "device": torch.cuda.get_device_name() if req.mode.startswith("gpu")
                  and device == "cuda" else platform.processor() or "cpu",
                  "time": time.strftime("%Y-%m-%d %H:%M"), "results": results}
        _nan_to_none(report)
        (OUTPUTS_DIR / f"benchmark_{req.mode}.json").write_text(json.dumps(report, indent=2))
        return report

    filter_cache: dict = {}

    def _filters():
        """First-layer kernels of three models, rendered once."""
        if filter_cache:
            return filter_cache
        uri = lambda img: jpeg_data_uri(img, quality=95)
        out = {}
        if "i3d" in store.models:
            w = store.models["i3d"].model.blocks[0].conv.weight            # 64, 3, 5, 7, 7
            prof = imageproc.temporal_profile(w)
            kinds = {
                # pattern changes from frame to frame
                "motion": np.argsort(-prof["motion"])[:4],
                # nearly all weight on the middle frame
                "single": np.argsort(prof["spread"])[:2],
                # spread over time but the same pattern in every frame
                "constant": np.argsort(-(prof["spread"] * prof["consistency"]))[:2],
            }
            out["i3d"] = {
                "shape": list(w.shape),
                "grid": uri(imageproc.grid(imageproc.filter_tiles(w, 64, t_index=w.shape[2] // 2), 8)),
                "temporal": [{"index": int(i), "kind": kind, "spread": float(prof["spread"][i]),
                              "consistency": float(prof["consistency"][i]),
                              "image": uri(imageproc.filter_tiles(w[i:i + 1], 1, tile=36)[0])}
                             for kind, idx in kinds.items() for i in idx],
                "share_single": float((prof["spread"] < 0.5).mean()),
                "share_motion": float((prof["motion"] > 0.3).mean()),
            }
        if "slowfast" in store.models:
            slow, fast = (b.conv.weight for b in
                          store.models["slowfast"].model.blocks[0].multipathway_blocks)
            out["slowfast"] = {
                "slow_shape": list(slow.shape), "fast_shape": list(fast.shape),
                "slow": uri(imageproc.grid(imageproc.filter_tiles(slow, 32, t_index=0), 8)),
                "fast": uri(imageproc.grid(imageproc.filter_tiles(fast, 8, tile=36), 2)),
            }
        if "videomae" in store.models:
            w = store.models["videomae"].model.videomae.embeddings.patch_embeddings.projection.weight
            out["videomae"] = {
                "shape": list(w.shape),
                "grid": uri(imageproc.grid(imageproc.filter_tiles(w, 32, tile=40), 8)),
            }
        filter_cache.update(out)
        return filter_cache

    @app.post("/api/imageproc")
    def image_processing(req: ImageProcRequest):
        if req.model not in MODELS:
            raise HTTPException(400, "Unknown model")
        frames, fps, _ = videos.frames(req.video_id)
        n = len(frames)
        t = (imageproc.busiest_frame(frames) if req.time is None
             else int(np.clip(round(req.time * fps), 0, n - 1)))
        spec = MODELS[req.model]
        uri = lambda img, q=88: jpeg_data_uri(img, quality=q)

        pre = imageproc.preprocessing_steps(frames[t], spec)
        pre["images"] = {k: uri(v) for k, v in pre["images"].items()}
        crop = analysis.model_view(frames[t], spec)
        edges = imageproc.edge_maps(crop)
        edges["images"] = {k: uri(v) for k, v in edges["images"].items()}
        motion = imageproc.motion_maps(frames, t)
        motion["images"] = {k: uri(v) for k, v in motion["images"].items()}
        motion["times"] = [i / fps for i in motion["frames"]]

        result = {"frame": t, "time": t / fps, "duration": n / fps, "fps": fps,
                  "model": req.model, "preprocessing": pre, "edges": edges, "motion": motion,
                  "filters": {}, "feature_maps": []}
        if store.ready.is_set():
            result["filters"] = _filters()
            if "i3d" in store.models:
                rec = store.models["i3d"]
                span = rec.spec.num_frames * rec.spec.sampling_rate
                start = int(np.clip(t - span // 2, 0, max(0, n - span)))
                idx = np.clip(start + np.arange(rec.spec.num_frames) * rec.spec.sampling_rate, 0, n - 1)
                with GPU:
                    clip = frames_to_clip(frames[idx], rec.spec, rec.device).to(rec.dtype)
                    maps = imageproc.feature_maps(rec.model.blocks[0], clip)
                result["feature_maps"] = [{**m, "image": uri(m["image"])} for m in maps]
        return result

    @app.get("/api/benchmark/saved")
    def saved_benchmarks():
        out = {}
        for p in OUTPUTS_DIR.glob("benchmark_*.json"):
            out[p.stem.removeprefix("benchmark_")] = json.loads(p.read_text())
        return out

    def _evaluation():
        path = OUTPUTS_DIR / "evaluation_samples.npz"
        if not path.exists():
            return None
        mtime = path.stat().st_mtime
        if eval_cache.get("mtime") != mtime:
            d = np.load(path)
            keys = [k for k in DEFAULT_ORDER if f"probs_{k}" in d]
            eval_cache["stats"] = analysis.evaluation_stats(
                d["classes"], d["labels"], {k: d[f"probs_{k}"] for k in keys},
                {k: MODELS[k].display_name for k in keys}, d["paths"])
            eval_cache["mtime"] = mtime
        return eval_cache["stats"]

    @app.get("/api/evaluation")
    def evaluation():
        stats = _evaluation()
        if stats is None:
            summary = OUTPUTS_DIR / "evaluation.json"
            return {"available": False,
                    "summary": json.loads(summary.read_text()) if summary.exists() else None}
        return {"available": True, "has_videos": EVAL_ROOT.exists(), **stats}

    # --- live -----------------------------------------------------------------

    @app.get("/api/live/cameras")
    def cameras():
        devs = sorted(Path("/dev").glob("video*"))
        return {"cameras": [d.name.removeprefix("video") for d in devs],
                "files": [v for v in videos.scan()]}

    @app.get("/api/live/classes")
    def live_classes():
        """Suggested demo actions, and every class name with the models that know it."""
        store.get(store.keys)
        known: dict[str, list[str]] = {}
        for key, rec in store.models.items():
            for lbl in rec.labels:
                known.setdefault(_norm(lbl), []).append(key)
        return {"demo": DEMO_CLASSES, "all": {c: known[c] for c in sorted(known)}}

    @app.post("/api/live/start")
    def live_start(req: LiveRequest):
        if live["session"]:
            live["session"].stop()
            live["session"] = None
        models = store.get(req.models)
        source = req.source
        if not source.isdigit():
            source = str(videos.path(source))
        try:
            live["session"] = LiveSession(source, models, float(np.clip(req.max_window, 1, 8)),
                                          float(np.clip(req.smoothing, 0.05, 1)),
                                          req.target_classes or None)
        except (RuntimeError, ValueError) as exc:
            raise HTTPException(400, str(exc))
        return live["session"].state()

    @app.post("/api/live/stop")
    def live_stop():
        if live["session"]:
            live["session"].stop()
            live["session"] = None
        return {"running": False}

    @app.get("/api/live/state")
    def live_state():
        if not live["session"]:
            return {"running": False}
        return live["session"].state()

    @app.get("/api/live/stream")
    def live_stream():
        if not live["session"]:
            raise HTTPException(404, "Live mode is not running")
        return StreamingResponse(live["session"].frames(),
                                 media_type="multipart/x-mixed-replace; boundary=frame")

    @app.exception_handler(Exception)
    def _errors(_, exc):
        traceback.print_exc()
        return JSONResponse({"detail": f"{type(exc).__name__}: {exc}"}, status_code=500)

    app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
    return app


def _nan_to_none(obj):
    """JSON has no NaN; the K600 model has no Kinetics-400 score."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, float) and np.isnan(v):
                obj[k] = None
            else:
                _nan_to_none(v)
    elif isinstance(obj, list):
        for v in obj:
            _nan_to_none(v)
