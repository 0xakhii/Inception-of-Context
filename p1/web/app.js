(() => {
  const state = {
    stage: "p1",
    files: [],
    activeFile: null,
    highlightLine: null,
    explorerOffset: 0,
    explorerLimit: 25,
    explorerTotal: 0,
    sessionId: Math.random().toString(16).slice(2, 10),
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function switchTab(tabName) {
    document.querySelectorAll(".tab").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.tab === tabName);
    });
    document.querySelectorAll(".panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `tab-${tabName}`);
    });
    if (tabName === "explorer") loadExplorer();
    if (tabName === "files" && !state.activeFile && state.files.length > 0) {
      openFile(state.files[0].path);
    }
  }

  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  async function apiJson(url, options) {
    const res = await fetch(url, options);
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    return data;
  }

  function renderActivity(events) {
    const feed = $("activity-feed");
    if (!events || events.length === 0) {
      feed.innerHTML =
        '<div class="empty-msg">No file activity yet. Edit or add a file in the target workspace to see live incremental updates.</div>';
      return;
    }
    feed.innerHTML = events
      .map((ev) => {
        const cls = `act-${ev.action || "synced"}`;
        return `<div class="activity-item">
          <span><strong class="${cls}">${escapeHtml(ev.action)}</strong> ${escapeHtml(ev.message)}</span>
          <span class="muted">${escapeHtml(ev.timestamp)}</span>
        </div>`;
      })
      .join("");
  }

  async function refreshStatusAndFiles() {
    const [status, filesPayload] = await Promise.all([
      apiJson("/status"),
      apiJson("/files"),
    ]);

    state.stage = status.stage || "p1";
    state.files = filesPayload.files || [];

    $("pill-chunks").textContent = `chunks ${status.chunks_indexed}`;
    $("pill-models").textContent = `model ${status.ask_model} / ${status.code_model}`;
    $("pill-stage").textContent = `stage ${state.stage}`;

    $("stat-chunks").textContent = status.chunks_indexed;
    $("stat-target").textContent = status.target_project;
    $("stat-chroma").textContent = status.chroma_path;
    $("stat-ask-model").textContent = status.ask_model;
    $("stat-code-model").textContent = status.code_model;
    $("stat-ollama").textContent = status.ollama_backend;
    $("watcher-mode").textContent = `watcher: ${status.watcher_running ? status.watcher_mode : "off"}`;

    $("files-summary").textContent = `${filesPayload.total_files} files · ${filesPayload.total_chunks} chunks`;

    const askEnabled = state.stage === "p2" || state.stage === "p3";
    const patchEnabled = state.stage === "p3";
    $("ask-stage-banner").classList.toggle("hidden", askEnabled);
    $("btn-retrieve").disabled = !askEnabled;
    $("btn-ask").disabled = !askEnabled;
    $("patch-stage-banner").classList.toggle("hidden", patchEnabled);
    $("btn-run-patch").disabled = !patchEnabled;

    const maxChunks = Math.max(1, ...state.files.map((f) => f.chunk_count));
    $("overview-files").innerHTML = state.files
      .map((f) => {
        const pct = Math.round((f.chunk_count / maxChunks) * 100);
        return `<div class="file-row" data-path="${escapeHtml(f.path)}">
          <span class="mono">${escapeHtml(f.path)}</span>
          <span class="muted mono">${f.chunk_count} chunk${f.chunk_count === 1 ? "" : "s"}</span>
          <div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div>
        </div>`;
      })
      .join("");

    document.querySelectorAll("#overview-files .file-row").forEach((row) => {
      row.addEventListener("click", () => {
        switchTab("files");
        openFile(row.dataset.path);
      });
    });

    $("files-sidebar").innerHTML = state.files
      .map((f) => {
        const active = f.path === state.activeFile ? "active" : "";
        return `<button class="sidebar-item ${active}" data-path="${escapeHtml(f.path)}">
          <span>${escapeHtml(f.path)}</span>
          <span class="muted">${f.chunk_count}</span>
        </button>`;
      })
      .join("");

    document.querySelectorAll("#files-sidebar .sidebar-item").forEach((btn) => {
      btn.addEventListener("click", () => openFile(btn.dataset.path));
    });

    const filterSel = $("explorer-file-filter");
    const prevVal = filterSel.value;
    filterSel.innerHTML =
      '<option value="">All files</option>' +
      state.files
        .map((f) => `<option value="${escapeHtml(f.path)}">${escapeHtml(f.path)}</option>`)
        .join("");
    filterSel.value = prevVal;

    renderActivity(status.recent_events || []);
  }

  async function openFile(relPath, targetLine = null) {
    state.activeFile = relPath;
    state.highlightLine = targetLine;
    document.querySelectorAll("#files-sidebar .sidebar-item").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.path === relPath);
    });

    try {
      const data = await apiJson(`/file?path=${encodeURIComponent(relPath)}`);
      $("viewer-filename").textContent = data.path;
      $("viewer-meta").textContent = `${data.line_count} lines · ${data.size_bytes} bytes · ${data.chunks.length} chunks`;

      const chunkByStart = new Map();
      data.chunks.forEach((chunk, idx) => {
        if (!chunkByStart.has(chunk.start_line)) chunkByStart.set(chunk.start_line, []);
        chunkByStart.get(chunk.start_line).push({ index: idx + 1, chunk });
      });

      const lines = data.content.split(/\r?\n/);
      const html = [];
      lines.forEach((lineText, idx) => {
        const lineNo = idx + 1;
        const starts = chunkByStart.get(lineNo) || [];
        starts.forEach(({ index, chunk }) => {
          html.push(
            `<div class="chunk-banner">chunk #${index} — starts at line ${lineNo} · ${escapeHtml(chunk.symbol_type)} ${escapeHtml(chunk.qualname)}</div>`
          );
        });
        const hl = targetLine === lineNo ? "highlight" : "";
        const marker = starts.length > 0 ? "▶" : "";
        html.push(
          `<div class="code-line ${hl}" id="code-line-${lineNo}">
            <span class="gutter-marker" title="${starts.length ? "Chunk start" : ""}">${marker}</span>
            <span class="gutter-num">${lineNo}</span>
            <span class="code-text">${escapeHtml(lineText || " ")}</span>
          </div>`
        );
      });
      $("code-viewer").innerHTML = html.join("");
      if (targetLine) {
        const el = $(`code-line-${targetLine}`);
        if (el) el.scrollIntoView({ block: "center" });
      }
    } catch (err) {
      $("code-viewer").innerHTML = `<div class="empty-msg">${escapeHtml(err.message)}</div>`;
    }
  }

  async function loadExplorer() {
    const file = $("explorer-file-filter").value;
    const q = $("explorer-search").value.trim();
    const params = new URLSearchParams({
      offset: String(state.explorerOffset),
      limit: String(state.explorerLimit),
    });
    if (file) params.set("file", file);
    if (q) params.set("q", q);

    const data = await apiJson(`/chunks?${params.toString()}`);
    state.explorerTotal = data.total;
    const currentPage = Math.floor(data.offset / data.limit) + 1;
    const totalPages = Math.max(1, Math.ceil(data.total / data.limit));
    $("explorer-count").textContent = `${data.total} chunk(s) matched`;
    $("explorer-page").textContent = `Page ${currentPage} / ${totalPages}`;
    $("explorer-prev").disabled = data.offset <= 0;
    $("explorer-next").disabled = data.offset + data.limit >= data.total;

    if (!data.items.length) {
      $("explorer-list").innerHTML = '<div class="empty-msg">No chunks matched this filter.</div>';
      return;
    }

    $("explorer-list").innerHTML = data.items
      .map(
        (c) => `<div class="chunk-card">
        <div class="chunk-card-head">
          <span class="mono"><strong>${escapeHtml(c.qualname)}</strong> <span class="muted">(${escapeHtml(c.symbol_type)})</span></span>
          <span class="muted mono">${escapeHtml(c.file_path)}:L${c.start_line}-${c.end_line} · ${escapeHtml(c.content_hash.slice(0, 10))}</span>
        </div>
        <pre class="chunk-code">${escapeHtml(c.content)}</pre>
      </div>`
      )
      .join("");
  }

  $("explorer-file-filter").addEventListener("change", () => {
    state.explorerOffset = 0;
    loadExplorer();
  });
  $("explorer-search").addEventListener("input", () => {
    state.explorerOffset = 0;
    loadExplorer();
  });
  $("explorer-refresh").addEventListener("click", loadExplorer);
  $("explorer-prev").addEventListener("click", () => {
    state.explorerOffset = Math.max(0, state.explorerOffset - state.explorerLimit);
    loadExplorer();
  });
  $("explorer-next").addEventListener("click", () => {
    if (state.explorerOffset + state.explorerLimit < state.explorerTotal) {
      state.explorerOffset += state.explorerLimit;
      loadExplorer();
    }
  });

  // Part 2 & Part 3 UI bindings (activated automatically when stage is p2/p3).
  $("ask-session-label").textContent = `session ${state.sessionId}`;

  function renderSources(sources) {
    $("ask-sources-card").classList.remove("hidden");
    $("ask-sources-count").textContent = `${sources.length} source(s) used`;
    $("ask-sources-list").innerHTML = sources
      .map(
        (s) => `<details class="chunk-card">
        <summary class="chunk-card-head" style="cursor:pointer;">
          <span class="mono">▶ <strong>${escapeHtml(s.file_path)}:${s.start_line}</strong> <span class="muted">(${escapeHtml(s.qualname)})</span></span>
          <span class="muted mono">score ${typeof s.score === "number" ? s.score.toFixed(2) : s.similarity}</span>
        </summary>
        <div style="margin:6px 0;">
          <button class="btn btn-sm mono source-jump" data-path="${escapeHtml(s.file_path)}" data-line="${s.start_line}">Open in Files</button>
        </div>
        <pre class="chunk-code">${escapeHtml(s.content)}</pre>
      </details>`
      )
      .join("");
    document.querySelectorAll(".source-jump").forEach((btn) => {
      btn.addEventListener("click", () => {
        switchTab("files");
        openFile(btn.dataset.path, Number(btn.dataset.line));
      });
    });
  }

  $("btn-retrieve").addEventListener("click", async () => {
    const query = $("ask-input").value.trim();
    const k = Number($("ask-k").value) || 5;
    if (!query) return;
    $("ask-answer-card").classList.add("hidden");
    const data = await apiJson("/context", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, k }),
    });
    renderSources(data.chunks || []);
  });

  $("btn-ask").addEventListener("click", async () => {
    const query = $("ask-input").value.trim();
    const k = Number($("ask-k").value) || 5;
    if (!query) return;
    $("btn-ask").disabled = true;
    $("ask-answer-card").classList.remove("hidden");
    $("ask-answer-meta").textContent = "running locally...";
    $("ask-answer-body").textContent = "Thinking locally via Ollama...";
    try {
      const data = await apiJson("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, k, session_id: state.sessionId }),
      });
      if (data.session_id) {
        state.sessionId = data.session_id;
        $("ask-session-label").textContent = `session ${state.sessionId}`;
      }
      const sec = typeof data.latency_ms === "number" ? `${(data.latency_ms / 1000).toFixed(2)}s` : "";
      $("ask-answer-meta").textContent = [data.model, sec].filter(Boolean).join(" · ");
      $("ask-answer-body").textContent = data.answer || "";
      renderSources(data.sources || []);
    } catch (err) {
      $("ask-answer-meta").textContent = "error";
      $("ask-answer-body").textContent = `Error: ${err.message}`;
    } finally {
      $("btn-ask").disabled = false;
    }
  });

  $("btn-new-session").addEventListener("click", () => {
    state.sessionId = Math.random().toString(16).slice(2, 10);
    $("ask-session-label").textContent = `session ${state.sessionId}`;
    $("ask-input").value = "";
    $("ask-answer-card").classList.add("hidden");
    $("ask-sources-card").classList.add("hidden");
  });

  $("btn-run-patch").addEventListener("click", async () => {
    const intent = $("patch-input").value.trim();
    const k = Number($("patch-k").value) || 5;
    const max_attempts = Number($("patch-attempts").value) || 3;
    if (!intent) return;
    $("btn-run-patch").disabled = true;
    $("patch-result-card").classList.remove("hidden");
    $("patch-status-badge").className = "badge";
    $("patch-status-badge").textContent = "RUNNING...";
    $("patch-json-view").textContent = "Generating and validating patch locally...";
    $("patch-attempts-log").innerHTML = "";
    try {
      const data = await apiJson("/patch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ intent, k, max_attempts }),
      });
      const ok = data.status === "COMMITTED";
      $("patch-status-badge").className = `badge ${ok ? "ok" : "fail"}`;
      $("patch-status-badge").textContent = ok
        ? `SUCCESS in ${data.attempts.length} attempt(s)`
        : `ROLLED BACK after ${data.attempts.length} attempt(s)`;
      const sec = typeof data.latency_ms === "number" ? `${(data.latency_ms / 1000).toFixed(2)}s` : "";
      const metaParts = [data.model, sec, data.rollback_verified ? "rollback SHA-256 verified" : ""].filter(Boolean);
      $("patch-meta").textContent = metaParts.join(" · ");
      $("patch-json-view").textContent = JSON.stringify(data.final_patch || data, null, 2);
      $("patch-attempts-log").innerHTML = (data.attempts || [])
        .map(
          (a) => `<details class="chunk-card" ${a.error ? "open" : ""}>
          <summary class="chunk-card-head" style="cursor:pointer;">
            <span class="mono"><strong>attempt ${a.attempt}</strong> · ${escapeHtml(a.outcome)}</span>
            <span class="muted mono">${escapeHtml(a.summary || "")}</span>
          </summary>
          ${a.validation_command ? `<div class="muted mono" style="margin:6px 0;">cmd: ${escapeHtml(a.validation_command)}</div>` : ""}
          ${a.error ? `<pre class="chunk-code">${escapeHtml(a.error)}</pre>` : ""}
        </details>`
        )
        .join("");
      await refreshStatusAndFiles();
    } catch (err) {
      $("patch-status-badge").className = "badge fail";
      $("patch-status-badge").textContent = "ERROR";
      $("patch-json-view").textContent = err.message;
    } finally {
      $("btn-run-patch").disabled = false;
    }
  });

  function connectEvents() {
    const es = new EventSource("/events");
    es.addEventListener("connected", () => {
      $("live-dot").className = "dot live";
      $("live-text").textContent = "Live";
    });
    es.addEventListener("index_event", async () => {
      await refreshStatusAndFiles();
      if (state.activeFile) await openFile(state.activeFile, state.highlightLine);
      if ($("tab-explorer").classList.contains("active")) await loadExplorer();
    });
    es.onerror = () => {
      $("live-dot").className = "dot err";
      $("live-text").textContent = "Reconnecting";
    };
  }

  refreshStatusAndFiles().then(connectEvents);
})();
