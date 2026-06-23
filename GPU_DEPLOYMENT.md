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

Set these on the GPU host. Start by copying the example file:

```bash
cp gpu_server.env.example .gpu-server.env
```

Then edit `.gpu-server.env`:

```bash
MEDICAL_MODEL_URL=https://huggingface.co/Selena1919/ProZoneSAM2/resolve/main/best_mean3d_model.pth
SAM_MODEL_URL=https://huggingface.co/Selena1919/ProZoneSAM2/resolve/main/sam2_hiera_small.pt
GPU_INFERENCE_API_KEY=the-same-secret-value
REQUIRE_CUDA=true
ALLOW_MOCK_SEGMENTATION=false
```

`.gpu-server.env` is intentionally ignored by Git because it contains the secret key.

## Run directly on a GPU machine

Use this when Docker is not installed:

```bash
python3 -m pip install -r requirements-gpu.txt
python3 -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
./scripts/start_gpu_server.sh
```

In another terminal, check the service:

```bash
./scripts/check_gpu_backend.sh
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
./scripts/check_gpu_backend.sh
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

## Moving to another computer

The new computer needs:

- NVIDIA GPU and working driver.
- CUDA-capable PyTorch, either installed directly or through the Docker image.
- This repo cloned from GitHub.
- A local `.gpu-server.env` copied from `gpu_server.env.example`.
- A public HTTPS URL pointing to port 8000 on the GPU host.

After the GPU service has a new public URL, update Railway:

```bash
GPU_INFERENCE_URL=https://new-gpu-service-url.example.com
GPU_INFERENCE_API_KEY=the-same-secret-value
```

Then redeploy Railway.

For production, prefer a stable domain or named Cloudflare Tunnel. A quick `trycloudflare.com` tunnel is useful for testing, but its URL can change when the tunnel process restarts.
