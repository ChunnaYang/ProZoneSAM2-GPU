import asyncio
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Dict, Literal, Optional

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from scripts.inference_interactive import ensure_models_exist, load_image, load_model, segment_image  # noqa: E402

try:
    import torch
except ImportError:  # pragma: no cover - deployment validation reports this in /health
    torch = None


BoxType = Literal["WG", "CG"]


class Box(BaseModel):
    id: Optional[str] = None
    x: float
    y: float
    width: float = Field(gt=0)
    height: float = Field(gt=0)
    type: BoxType


class SegmentRequest(BaseModel):
    image: str
    boxes: list[Box]
    useMedical: bool = True


class SegmentResponse(BaseModel):
    success: bool
    masks: Optional[Dict[str, str]] = None
    error: Optional[str] = None
    mode: Literal["basic", "medical"] = "medical"
    device: str


class Box3D(Box):
    slice_idx: int = Field(ge=0)


class Segment3DRequest(BaseModel):
    volume: str
    boxes: list[Box3D]
    useMedical: bool = True


class Segment3DResponse(BaseModel):
    success: bool
    results: Optional[Dict[str, Dict[str, str]]] = None
    error: Optional[str] = None
    device: str


app = FastAPI(title="ProZoneSAM2 GPU Inference", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ALLOW_ORIGINS", "*").split(","),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

_model_cache = {}
_model_lock = threading.Lock()
_inference_lock = threading.Lock()


def _device_name() -> str:
    if torch is None:
        return "torch-unavailable"
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "cpu"


def _require_api_key(x_api_key: Optional[str]) -> None:
    expected_key = os.environ.get("GPU_INFERENCE_API_KEY")
    if expected_key and x_api_key != expected_key:
        raise HTTPException(status_code=401, detail="Invalid GPU inference API key")


def _require_cuda_if_configured() -> None:
    if os.environ.get("REQUIRE_CUDA", "true").lower() == "true":
        if torch is None or not torch.cuda.is_available():
            raise RuntimeError("CUDA is required but no CUDA device is available")


def _allow_mock() -> bool:
    return os.environ.get("ALLOW_MOCK_SEGMENTATION", "false").lower() == "true"


def _get_model(use_medical: bool):
    _require_cuda_if_configured()

    with _model_lock:
        if use_medical not in _model_cache:
            original_argv = sys.argv
            try:
                sys.argv = ["gpu_server"]
                _model_cache[use_medical] = load_model(use_medical=use_medical)
            finally:
                sys.argv = original_argv

        model = _model_cache[use_medical]

    if model is None and not _allow_mock():
        raise RuntimeError("Model failed to load and ALLOW_MOCK_SEGMENTATION is false")

    return model


def _segment_sync(request: SegmentRequest) -> SegmentResponse:
    model = _get_model(request.useMedical)
    image = load_image(request.image)
    boxes = [box.model_dump(exclude_none=True) for box in request.boxes]

    with _inference_lock:
        masks, success = segment_image(image, boxes, model)

    if not success:
        raise RuntimeError("Segmentation failed")

    return SegmentResponse(
        success=True,
        masks=masks,
        mode="medical" if request.useMedical else "basic",
        device=_device_name(),
    )


@app.get("/health")
def health():
    medical_model = ROOT_DIR / "Seg-code-try2region-noise/work_dir/sam2_hiera_s_20251024_191552/best_mean3d_model.pth"
    sam_model = ROOT_DIR / "Seg-code-try2region-noise/checkpoints/sam2_hiera_small.pt"

    return {
        "ok": True,
        "torch_available": torch is not None,
        "cuda_available": bool(torch and torch.cuda.is_available()),
        "device": _device_name(),
        "medical_model_exists": medical_model.exists(),
        "sam_model_exists": sam_model.exists(),
    }


@app.post("/segment", response_model=SegmentResponse)
async def segment(request: SegmentRequest, x_api_key: Optional[str] = Header(default=None)):
    _require_api_key(x_api_key)

    try:
        return await asyncio.to_thread(_segment_sync, request)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error),
        ) from error


@app.post("/segment-3d", response_model=Segment3DResponse)
async def segment_3d(request: Segment3DRequest, x_api_key: Optional[str] = Header(default=None)):
    _require_api_key(x_api_key)
    _require_cuda_if_configured()
    ensure_models_exist()

    input_data = request.model_dump_json()
    env = {
        **os.environ,
        "USE_MEDICAL_SAM2": "true" if request.useMedical else "false",
        "PYTHONPATH": f"{ROOT_DIR / 'Seg-code-try2region-noise'}:{os.environ.get('PYTHONPATH', '')}",
    }
    python_bin = os.environ.get("PYTHON_BIN", sys.executable)
    timeout = int(os.environ.get("GPU_INFERENCE_TIMEOUT_MS", "600000")) / 1000

    def run_script():
        return subprocess.run(
            [python_bin, "scripts/inference_3d.py"],
            input=input_data,
            text=True,
            capture_output=True,
            cwd=ROOT_DIR,
            env=env,
            timeout=timeout,
            check=False,
        )

    completed = await asyncio.to_thread(run_script)

    if completed.returncode != 0:
        raise HTTPException(
            status_code=500,
            detail=f"3D inference failed: {completed.stderr[-2000:]}",
        )

    try:
        parsed = json.loads(completed.stdout)
    except json.JSONDecodeError as error:
        raise HTTPException(
            status_code=500,
            detail=f"3D inference returned invalid JSON: {completed.stdout[:500]}",
        ) from error

    if not parsed.get("success"):
        raise HTTPException(status_code=500, detail=parsed.get("error", "3D inference failed"))

    return Segment3DResponse(
        success=True,
        results=parsed.get("results", {}),
        device=_device_name(),
    )
