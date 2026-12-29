// All backend calls live here. Same origin as the page, so no base URL is needed.

const SESSION_STORAGE_KEY = "rag_session_id";

function generateSessionId() {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `sess_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 12)}`;
}

export function getSessionId() {
  let id = localStorage.getItem(SESSION_STORAGE_KEY);
  if (!id || !/^[A-Za-z0-9_-]{8,64}$/.test(id)) {
    id = generateSessionId();
    localStorage.setItem(SESSION_STORAGE_KEY, id);
  }
  return id;
}

export function resetSessionId() {
  const id = generateSessionId();
  localStorage.setItem(SESSION_STORAGE_KEY, id);
  return id;
}

export class ApiError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status; // 0 means the backend could not be reached
  }
}

async function request(path, options = {}) {
  const headers = {
    "X-Session-Id": getSessionId(),
    ...(options.headers || {}),
  };

  let response;
  try {
    response = await fetch(path, { ...options, headers });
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

export async function postQueryStream(payload, handlers = {}) {
  let response;
  try {
    response = await fetch("/query/stream", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-Session-Id": getSessionId(),
      },
      body: JSON.stringify(payload),
    });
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

  if (!response.body) {
    throw new ApiError(500, "Streaming is not supported by this browser.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  const processBlock = (block) => {
    const lines = block.split("\n");
    let eventType = "message";
    const dataLines = [];

    for (const line of lines) {
      if (line.startsWith("event:")) {
        eventType = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }

    if (!dataLines.length) return;
    const data = JSON.parse(dataLines.join("\n"));

    if (eventType === "sources") {
      handlers.onSources?.(data.sources || [], data.num_chunks || 0, data.route || null);
    } else if (eventType === "token") {
      handlers.onToken?.(data.content || "");
    } else if (eventType === "done") {
      handlers.onDone?.(data);
    } else if (eventType === "error") {
      throw new ApiError(500, data.detail || "Something went wrong. Please try again.");
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");

    let sepIndex;
    while ((sepIndex = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, sepIndex).trim();
      buffer = buffer.slice(sepIndex + 2);
      if (block) processBlock(block);
    }
  }

  buffer += decoder.decode().replace(/\r\n/g, "\n");
  if (buffer.trim()) processBlock(buffer.trim());
}