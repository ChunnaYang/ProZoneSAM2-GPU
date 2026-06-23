type GpuInferenceResult<T> = {
  data?: T;
  error?: string;
  status?: number;
};

const DEFAULT_TIMEOUT_MS = 600_000;

export function isGpuInferenceConfigured(): boolean {
  return Boolean(process.env.GPU_INFERENCE_URL);
}

export function isGpuInferenceRequired(): boolean {
  return process.env.GPU_INFERENCE_REQUIRED === 'true';
}

export async function postToGpuInference<T>(
  path: string,
  payload: unknown
): Promise<GpuInferenceResult<T>> {
  const baseUrl = process.env.GPU_INFERENCE_URL;

  if (!baseUrl) {
    return { error: 'GPU_INFERENCE_URL is not configured' };
  }

  const timeoutMs = Number(process.env.GPU_INFERENCE_TIMEOUT_MS || DEFAULT_TIMEOUT_MS);
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), timeoutMs);
  const normalizedBaseUrl = baseUrl.replace(/\/+$/, '');
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;

  try {
    const headers: HeadersInit = {
      'Content-Type': 'application/json',
    };

    if (process.env.GPU_INFERENCE_API_KEY) {
      headers['x-api-key'] = process.env.GPU_INFERENCE_API_KEY;
    }

    const response = await fetch(`${normalizedBaseUrl}${normalizedPath}`, {
      method: 'POST',
      headers,
      body: JSON.stringify(payload),
      signal: controller.signal,
    });

    const text = await response.text();
    let parsed: T | { detail?: string; error?: string };

    try {
      parsed = text ? JSON.parse(text) : {};
    } catch {
      return {
        error: `GPU inference returned non-JSON response: ${text.slice(0, 500)}`,
        status: response.status,
      };
    }

    if (!response.ok) {
      return {
        error:
          'error' in parsed && parsed.error
            ? parsed.error
            : 'detail' in parsed && parsed.detail
              ? parsed.detail
            : `GPU inference failed with status ${response.status}`,
        status: response.status,
      };
    }

    return { data: parsed as T, status: response.status };
  } catch (error) {
    const message =
      error instanceof Error && error.name === 'AbortError'
        ? `GPU inference timeout after ${timeoutMs}ms`
        : error instanceof Error
          ? error.message
          : String(error);

    return { error: message };
  } finally {
    clearTimeout(timeout);
  }
}
