// All backend calls live here. Same origin as the page, so no base URL is needed.

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status; // 0 means the backend could not be reached
  }
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new ApiError(0, "Backend not reachable.");
  }

  if (!response.ok) {
    let detail = `Request failed (${response.status}).`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
    } catch {
      // response was not JSON; keep the default message
    }
    throw new ApiError(response.status, detail);
  }

  return response.json();
}

const jsonPost = (path, body) =>
  request(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

export const getHealth = () => request("/health");
export const getIngestStatus = () => request("/ingest/status");
export const getDocuments = () => request("/documents");

export const deleteDocument = (name) =>
  request(`/documents/${encodeURIComponent(name)}`, { method: "DELETE" });

export function uploadDocuments(files) {
  const form = new FormData();
  for (const file of files) form.append("files", file);
  // No Content-Type header: the browser sets the multipart boundary itself.
  return request("/documents", { method: "POST", body: form });
}

export const startIngest = (rebuild) => jsonPost("/ingest", { rebuild });
export const postQuery = (payload) => jsonPost("/query", payload);