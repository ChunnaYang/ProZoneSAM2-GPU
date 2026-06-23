# GPU Inference Deployment

This repo now supports a split deployment:

- Railway runs the Next.js web UI.
- A separate GPU host runs `gpu_server/app.py`.
- Railway forwards segmentation requests to the GPU host through `GPU_INFERENCE_URL`.

## Railway variables

Set these in Railway:

```bash
GPU_INFERENCE_URL=https://your-gpu-service.example.com
GPU_INFERENCE_REQUIRED=true
GPU_INFERENCE_API_KEY=choose-a-secret-value
GPU_INFERENCE_TIMEOUT_MS=600000
```

Keep the existing model URLs if you still want local fallback, but GPU inference does not require Railway to load SAM2.

## GPU service variables

Set these on the GPU host:

```bash
MEDICAL_MODEL_URL=https://huggingface.co/Selena1919/ProZoneSAM2/resolve/main/best_mean3d_model.pth
SAM_MODEL_URL=https://huggingface.co/Selena1919/ProZoneSAM2/resolve/main/sam2_hiera_small.pt
GPU_INFERENCE_API_KEY=the-same-secret-value
REQUIRE_CUDA=true
ALLOW_MOCK_SEGMENTATION=false
```

## Run with Docker on a GPU machine

```bash
docker build -f Dockerfile.gpu -t prozonesam2-gpu .
docker run --gpus all -p 8000:8000 \
  -e MEDICAL_MODEL_URL="$MEDICAL_MODEL_URL" \
  -e SAM_MODEL_URL="$SAM_MODEL_URL" \
  -e GPU_INFERENCE_API_KEY="$GPU_INFERENCE_API_KEY" \
  prozonesam2-gpu
```

Check the service:

```bash
curl http://localhost:8000/health
```

The response should show:

```json
{
  "cuda_available": true
}
```

## API endpoints

- `POST /segment` handles the existing 2D interactive image flow.
- `POST /segment-3d` handles the existing 3D NIfTI flow.
- `GET /health` reports CUDA and model-file status.

The 2D endpoint keeps the model cached in the GPU service, so repeated box prompts avoid repeatedly starting Python and reloading model weights.
