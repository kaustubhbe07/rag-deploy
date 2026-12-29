import {
  ApiError,
  getHealth,
  getIngestStatus,
  getDocuments,
  deleteDocument,
  uploadDocuments,
  startIngest,
  postQueryStream,
  resetSessionId,
} from "./api.js?v=3";

const MAX_HISTORY = 6;      // last 3 question/answer pairs
const MAX_CONTENT = 4000;   // API limit per history message
const POLL_MS = 2000;

// Everything the UI is drawn from.
const state = {
  loaded: false,
  offline: false,
  health: null,
  ingest: null,
  documents: [],
  needsRebuild: false,   // documents changed since the last build
  notice: null,          // { text, kind: "info" | "warn" | "error" }
  uploading: false,
  messages: [],          // { role, content, sources?, error?, retryQuestion? }
  chatBusy: false,
};

let pollTimer = null;

const $ = (id) => document.getElementById(id);

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text; // never innerHTML
  return node;
}

// ---------- derive the current view ----------

function deriveAppState(s) {
  if (!s.loaded) return "loading";
  if (s.offline) return "offline";
  if (s.ingest && s.ingest.state === "running") return "building";
  return "ready";
}

// ---------- render ----------

const views = document.querySelectorAll(".view");

function formatSize(bytes) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function renderDocuments(locked) {
  const list = $("doc-list");
  list.replaceChildren();

  state.documents.forEach((doc) => {
    const li = el("li");
    const name = el("span", "doc-name", doc.filename);
    name.title = doc.filename;
    const size = el("span", "doc-size", formatSize(doc.size_bytes));
    const del = el("button", "doc-delete", "×");
    del.type = "button";
    del.title = "Delete";
    del.disabled = locked;
    del.addEventListener("click", () => handleDelete(doc.filename));
    li.append(name, size, del);
    list.append(li);
  });

  $("doc-empty").hidden = state.documents.length > 0;
}

function renderBanner(appState) {
  const needsInitialBuild =
    appState === "ready" &&
    state.health &&
    !state.health.index_exists &&
    state.health.document_count > 0;
  const showBuildAction =
    appState === "ready" &&
    ((state.needsRebuild && state.health && state.health.index_exists) || needsInitialBuild);

  let text = "";
  let kind = "info";

  if (state.notice) {
    text = state.notice.text;
    kind = state.notice.kind;
    if (showBuildAction) text += " Build to apply document changes.";
  } else if (state.ingest && state.ingest.state === "failed" && appState !== "building") {
    text = `Build failed: ${state.ingest.error || state.ingest.message}`;
    kind = "error";
  } else if (needsInitialBuild) {
    text = "Documents uploaded. Build the knowledge base to ask document questions.";
  } else if (showBuildAction) {
    text = "Documents changed. Rebuild to apply the changes.";
  } else if (appState === "ready" && state.health && !state.health.index_exists) {
    text = "No documents indexed yet. Upload PDF/DOCX files to query docs, or ask general questions now.";
  }

  const banner = $("banner");
  banner.hidden = !text;
  banner.className = `banner ${kind === "info" ? "" : kind}`;
  $("banner-text").textContent = text;
  const bannerBtn = $("banner-btn");
  bannerBtn.hidden = !showBuildAction;
  bannerBtn.textContent =
    state.health && state.health.index_exists ? "Rebuild now" : "Build now";
}

function render() {
  const appState = deriveAppState(state);
  const building = appState === "building";

  views.forEach((view) => {
    view.hidden = view.dataset.view !== appState;
  });

  if (state.health) {
    const h = state.health;
    $("kb-status").textContent = h.index_exists ? "Index: built" : "Index: not built";
    $("doc-count").textContent = `Documents: ${h.document_count}`;
    $("llm-name").textContent = h.llm_model;
    $("embedding-name").textContent = h.embedding_model;

    const buildBtn = $("sidebar-build-btn");
    buildBtn.textContent = h.index_exists ? "Rebuild knowledge base" : "Build knowledge base";
    buildBtn.disabled = building || h.document_count === 0;
  }

  if (state.ingest && state.ingest.message) {
    $("building-message").textContent = state.ingest.message;
  }

  const locked = building || state.uploading;
  renderDocuments(locked);
  $("upload-input").disabled = locked;
  $("upload-label").classList.toggle("disabled", locked);
  $("upload-label").firstChild.textContent = state.uploading ? "Uploading..." : "Upload PDF / DOCX";

  renderBanner(appState);

  $("chat-input").disabled = state.chatBusy;
  $("send-btn").disabled = state.chatBusy;
}

// ---------- chat rendering ----------

function buildSources(sources) {
  const details = el("details", "sources");
  details.append(el("summary", "", `Sources (${sources.length})`));

  sources.forEach((s) => {
    const page = s.page !== null && s.page !== undefined ? `page ${s.page}` : "page n/a";
    let title = `${s.filename} (${page})`;
    if (s.section && s.section.length) title += ` | ${s.section.join(" > ")}`;

    const item = el("div", "source");
    item.append(el("div", "source-title", title));
    if (s.preview) item.append(el("div", "source-preview", s.preview));
    details.append(item);
  });

  return details;
}

function renderMessages() {
  const box = $("messages");
  box.replaceChildren();

  if (state.messages.length === 0 && !state.chatBusy) {
    box.append(el("p", "muted empty-chat", "Ask a question about your documents."));
    return;
  }

  const lastIndex = state.messages.length - 1;

  state.messages.forEach((msg, i) => {
    const isThinking = Boolean(msg.streaming && !msg.content);
    const bubble = el(
      "div",
      `bubble ${msg.role}${msg.error ? " error" : ""}${isThinking ? " thinking" : ""}`
    );
    const textEl = el("div", "bubble-text", isThinking ? "Thinking..." : msg.content);
    if (msg.streaming) bubble.dataset.streaming = "true";
    bubble.append(textEl);

    if (msg.role === "assistant" && !msg.streaming && !msg.error && msg.route) {
      const label = msg.route === "rag_query" ? "Docs" : msg.route === "general_query" ? "General" : msg.route;
      bubble.append(el("div", "route-badge", `Route: ${label}`));
    }

    if (!msg.streaming && msg.sources && msg.sources.length) {
      bubble.append(buildSources(msg.sources));
    }

    if (msg.error && msg.retryQuestion && i === lastIndex && !state.chatBusy) {
      const retry = el("button", "", "Retry");
      retry.type = "button";
      retry.addEventListener("click", () => retryLast(msg.retryQuestion));
      bubble.append(retry);
    }

    box.append(bubble);
  });

  box.scrollTop = box.scrollHeight;
}

// ---------- loading data ----------

async function refresh() {
  try {
    const [health, ingest, docs] = await Promise.all([
      getHealth(),
      getIngestStatus(),
      getDocuments(),
    ]);
    state.health = health;
    state.ingest = ingest;
    state.documents = docs.documents;
    state.offline = false;
    if (ingest.state === "running") startPolling();
  } catch {
    state.offline = true;
    stopPolling();
  }
  state.loaded = true;
  render();
}

// ---------- build + polling ----------

function stopPolling() {
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
}

function startPolling() {
  if (pollTimer) return;
  pollTimer = setInterval(async () => {
    try {
      const status = await getIngestStatus();
      state.ingest = status;
      if (status.state !== "running") {
        stopPolling();
        await refresh(); // pick up the new index and document counts
        return;
      }
      render();
    } catch {
      // keep trying; a brief network hiccup shouldn't stop the polling
    }
  }, POLL_MS);
}

async function startBuild(rebuild) {
  state.notice = null;
  state.needsRebuild = false;
  try {
    state.ingest = await startIngest(rebuild);
  } catch (err) {
    if (err instanceof ApiError && err.status === 409) {
      // A build is already running; just follow it.
      state.ingest = { state: "running", message: "A build is already running." };
    } else {
      state.notice = { text: err.message, kind: "error" };
      render();
      return;
    }
  }
  render();
  startPolling();
}

// ---------- documents ----------

async function handleUpload(files) {
  if (!files.length) return;
  state.notice = null;
  state.uploading = true;
  render();

  try {
    const res = await uploadDocuments(files);
    let text = `Uploaded: ${res.saved.join(", ")}.`;
    if (res.rejected.length) text += ` Rejected: ${res.rejected.join(", ")}.`;
    state.notice = { text, kind: res.rejected.length ? "warn" : "info" };
    if (state.health && state.health.index_exists) state.needsRebuild = true;
  } catch (err) {
    state.notice = { text: err.message, kind: "error" };
  }

  state.uploading = false;
  await refresh();
}

async function handleDelete(name) {
  if (!confirm(`Delete "${name}"?`)) return;
  state.notice = null;

  try {
    await deleteDocument(name);
    state.notice = { text: `Deleted ${name}.`, kind: "info" };
    if (state.health && state.health.index_exists) state.needsRebuild = true;
  } catch (err) {
    state.notice = { text: err.message, kind: "error" };
  }

  await refresh();
}

// ---------- chat ----------

async function sendQuestion(question) {
  if (state.chatBusy) return;

  // History is built BEFORE adding the current question (the backend adds it itself).
  const history = state.messages
    .filter((m) => !m.error)
    .slice(-MAX_HISTORY)
    .map((m) => ({ role: m.role, content: m.content.slice(0, MAX_CONTENT) }));

  const assistantMsg = {
    role: "assistant",
    content: "",
    sources: [],
    route: null,
    streaming: true,
  };
  state.messages.push({ role: "user", content: question });
  state.messages.push(assistantMsg);
  state.chatBusy = true;
  renderMessages();
  render();

  const box = $("messages");
  const liveBubble = box.querySelector('[data-streaming="true"]');
  const liveText = liveBubble ? liveBubble.querySelector(".bubble-text") : null;

  try {
    await postQueryStream(
      { question, chat_history: history },
      {
        onSources(sources, _numChunks, route) {
          assistantMsg.sources = sources;
          if (route) assistantMsg.route = route;
        },
        onToken(token) {
          assistantMsg.content += token;
          if (liveBubble && liveText) {
            liveBubble.classList.remove("thinking");
            liveText.textContent = assistantMsg.content;
            box.scrollTop = box.scrollHeight;
          }
        },
        onDone(data) {
          if (data.answer) assistantMsg.content = data.answer;
          if (data.route) assistantMsg.route = data.route;
        },
      }
    );
    if (!assistantMsg.content.trim()) {
      throw new ApiError(500, "The LLM returned an empty response. Please try again.");
    }
    assistantMsg.streaming = false;
  } catch (err) {
    state.messages.pop(); // remove the incomplete streaming message
    let text = "Something went wrong. Please try again.";
    if (err instanceof ApiError) {
      if (err.status === 0) text = "Backend not reachable.";
      else if (err.status === 409) {
        text = err.message;
        refresh(); // the index is missing; switch to the build view
      } else if (err.status === 400 || err.status === 500) text = err.message;
    }
    state.messages.push({ role: "assistant", content: text, error: true, retryQuestion: question });
  } finally {
    state.chatBusy = false;
    renderMessages();
    render();
    $("chat-input").focus();
  }
}

function retryLast(question) {
  state.messages.pop(); // the error bubble
  state.messages.pop(); // the user message; sendQuestion adds it again
  sendQuestion(question);
}

function submitChat() {
  const input = $("chat-input");
  const question = input.value.trim();
  if (!question || state.chatBusy) return;
  input.value = "";
  sendQuestion(question);
}

// ---------- events ----------

$("refresh-btn").addEventListener("click", refresh);
$("retry-btn").addEventListener("click", refresh);
$("build-btn").addEventListener("click", () => startBuild(false));
$("sidebar-build-btn").addEventListener("click", () =>
  startBuild(Boolean(state.health && state.health.index_exists))
);
$("banner-btn").addEventListener("click", () =>
  startBuild(Boolean(state.health && state.health.index_exists))
);
$("new-session-btn").addEventListener("click", () => {
  if (state.chatBusy) return;
  if (state.documents.length && !confirm("Start a new isolated workspace session?")) return;
  stopPolling();
  resetSessionId();
  state.messages = [];
  state.notice = { text: "Started a fresh session.", kind: "info" };
  state.needsRebuild = false;
  renderMessages();
  refresh();
});

$("upload-input").addEventListener("change", (e) => {
  const files = Array.from(e.target.files);
  e.target.value = ""; // allow selecting the same file again later
  handleUpload(files);
});

$("send-btn").addEventListener("click", submitChat);
$("chat-input").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    submitChat();
  }
});
$("clear-btn").addEventListener("click", () => {
  if (state.chatBusy) return;
  state.messages = [];
  renderMessages();
});

// ---------- start ----------

render();
renderMessages();
refresh();