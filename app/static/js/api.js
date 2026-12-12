// D:\PHD_NIT\XAI_HEALTHCARE_DATASET\app\static\js\api.js
// Thin fetch wrapper. Every API error has the shape {error: {code, message, details}}.

export class ApiError extends Error {
  constructor(status, body) {
    const err = (body && body.error) || {};
    super(err.message || `Request failed (${status})`);
    this.status = status;
    this.code = err.code || "http_error";
    this.details = err.details || [];
  }
}

async function request(method, path, body) {
  const options = { method, headers: { Accept: "application/json" } };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(`/api${path}`, options);
  } catch {
    throw new ApiError(0, { error: { code: "offline", message: "The server is not reachable. Is uvicorn running?" } });
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(response.status, data);
  return data;
}

const cache = new Map();

export const api = {
  get: (path) => request("GET", path),
  post: (path, body) => request("POST", path, body),
  /** GET once per page load (dataset summary, model list, global explanations). */
  cached(path) {
    if (!cache.has(path)) cache.set(path, request("GET", path).catch((e) => { cache.delete(path); throw e; }));
    return cache.get(path);
  },
  clearCache: () => cache.clear(),
};
