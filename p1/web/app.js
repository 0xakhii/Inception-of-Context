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
    patchEventSource: null,
    patchTimeline: [],
    dockerPollTimer: null,
    dockerBusy: false,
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
    $("pill-stage").classList.toggle("bonus", state.stage === "bonus");

    $("stat-chunks").textContent = status.chunks_indexed;
    $("stat-target").textContent = status.target_project;
    $("stat-chroma").textContent = status.chroma_path;
    $("stat-embed-model").textContent = status.embed_model || "—";
    $("stat-ask-model").textContent = status.ask_model;
    $("stat-code-model").textContent = status.code_model;
    $("stat-ollama").textContent = status.ollama_backend;
    $("watcher-mode").textContent = `watcher: ${status.watcher_running ? status.watcher_mode : "off"}`;

    $("files-summary").textContent = `${filesPayload.total_files} files · ${filesPayload.total_chunks} chunks`;

    const isBonus = state.stage === "bonus";
    const askEnabled = state.stage === "p2" || state.stage === "p3" || isBonus;
    const patchEnabled = state.stage === "p3" || isBonus;
    $("ask-stage-banner").classList.toggle("hidden", askEnabled);
    $("btn-retrieve").disabled = !askEnabled;
    $("btn-ask").disabled = !askEnabled;
    $("patch-stage-banner").classList.toggle("hidden", patchEnabled);
    $("btn-run-patch").disabled = !patchEnabled;

    $("btn-reindex").classList.toggle("hidden", !isBonus);
    $("docker-watcher-card").classList.toggle("hidden", !isBonus);
    $("patch-auto-commit-wrap").classList.toggle("hidden", !isBonus);
    $("btn-dry-run").classList.toggle("hidden", !isBonus);
    $("btn-dry-run").disabled = !patchEnabled;
    $("patch-live-status").classList.toggle("hidden", !isBonus);

    if (isBonus) {
      refreshDockerStatus();
      if (!state.dockerPollTimer) {
        state.dockerPollTimer = setInterval(refreshDockerStatus, 10000);
      }
      connectPatchEvents();
    }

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

  function renderDiff(unifiedDiff, fileDiffs, additions, deletions) {
    const container = $("patch-diff-view");
    const items = Array.isArray(fileDiffs) ? fileDiffs : [];
    let combined = typeof unifiedDiff === "string" ? unifiedDiff.trim() : "";
    if (!combined && items.length > 0) {
      combined = items
        .map((f) => (f && typeof f.diff === "string" ? f.diff : ""))
        .filter(Boolean)
        .join("\n");
    }
    if (!combined) {
      container.classList.add("hidden");
      container.innerHTML = "";
      return;
    }

    const lines = combined.split(/\r?\n/);
    let computedAdd = 0;
    let computedDel = 0;
    const renderedLines = lines
      .map((line) => {
        let cls = "diff-ctx";
        if (line.startsWith("diff --git")) {
          cls = "diff-file";
        } else if (line.startsWith("--- ") || line.startsWith("+++ ")) {
          cls = "diff-meta";
        } else if (line.startsWith("@@")) {
          cls = "diff-hunk";
        } else if (line.startsWith("+")) {
          cls = "diff-add";
          computedAdd += 1;
        } else if (line.startsWith("-")) {
          cls = "diff-del";
          computedDel += 1;
        }
        return `<div class="diff-line ${cls}">${escapeHtml(line || " ")}</div>`;
      })
      .join("");

    const adds = typeof additions === "number" ? additions : computedAdd;
    const dels = typeof deletions === "number" ? deletions : computedDel;
    const fileCount =
      items.length ||
      lines.filter((l) => l.startsWith("diff --git") || l.startsWith("+++ ")).length;
    const summaryLabel = fileCount > 0 ? `${fileCount} file${fileCount === 1 ? "" : "s"}` : "Unified diff";

    container.innerHTML = `<div class="diff-summary">
        <span class="mono">${escapeHtml(summaryLabel)}</span>
        <span class="mono"><span class="diff-stat-add">+${adds}</span> <span class="diff-stat-del">-${dels}</span></span>
      </div>
      <div class="diff-body">${renderedLines}</div>`;
    container.classList.remove("hidden");
  }

  function renderGitCommit(commit) {
    const badge = $("patch-git-commit");
    if (!commit || typeof commit !== "object") {
      badge.className = "git-commit-badge hidden";
      badge.textContent = "";
      return;
    }
    if (commit.committed) {
      const hash = commit.short_hash || (commit.commit_hash ? String(commit.commit_hash).slice(0, 7) : "");
      const subj = String(commit.message || "").split(/\r?\n/)[0].trim();
      badge.className = "git-commit-badge ok";
      badge.textContent = ["git", hash, subj].filter(Boolean).join(" · ");
      return;
    }
    if (commit.error) {
      badge.className = "git-commit-badge fail";
      badge.textContent = `git commit failed: ${commit.error}`;
      return;
    }
    if (commit.skipped) {
      badge.className = "git-commit-badge";
      badge.textContent = "git commit skipped";
      return;
    }
    badge.className = "git-commit-badge hidden";
    badge.textContent = "";
  }

  function renderDockerStatus(data) {
    const running = Boolean(data && data.running);
    const errText = (data && (data.last_error || data.error)) || "";
    const statusText = String(
      (data && data.status) || (running ? "active" : errText ? "degraded" : "disabled")
    );
    const lowerStatus = statusText.toLowerCase();

    const badge = $("docker-status-badge");
    badge.textContent = statusText.toUpperCase();
    if (running) {
      badge.className = "badge ok";
    } else if (errText || ["degraded", "unavailable", "error"].includes(lowerStatus)) {
      badge.className = "badge fail";
    } else {
      badge.className = "badge warn";
    }

    $("docker-container").textContent = (data && data.container) || "—";
    $("docker-state").textContent = (data && data.state) || (running ? "watching" : "stopped");
    $("docker-triggers").textContent = String((data && data.triggers) ?? 0);

    $("btn-docker-start").disabled = state.dockerBusy || running;
    $("btn-docker-stop").disabled = state.dockerBusy || !running;

    const metaParts = [];
    if (data && data.image) metaParts.push(`image: ${data.image}`);
    if (data && data.container_id) metaParts.push(`id: ${String(data.container_id).slice(0, 12)}`);
    if (data && typeof data.cooldown_seconds === "number") metaParts.push(`cooldown: ${data.cooldown_seconds}s`);
    if (data && data.started_at) metaParts.push(`started: ${data.started_at}`);
    if (data && data.last_trigger_at) metaParts.push(`last trigger: ${data.last_trigger_at}`);

    const html = [];
    if (metaParts.length > 0) {
      html.push(
        `<div class="docker-meta-row">${metaParts.map((p) => `<span>${escapeHtml(p)}</span>`).join("")}</div>`
      );
    }
    if (errText) {
      html.push(`<div class="docker-error">${escapeHtml(errText)}</div>`);
    }
    if (data && data.recent_log_excerpt) {
      html.push(`<pre class="docker-log">${escapeHtml(data.recent_log_excerpt)}</pre>`);
    }
    $("docker-meta").innerHTML = html.join("");
  }

  async function refreshDockerStatus() {
    if (state.stage !== "bonus") return;
    try {
      const data = await apiJson("/docker/status");
      renderDockerStatus(data);
    } catch (err) {
      renderDockerStatus({
        available: false,
        running: false,
        status: "error",
        last_error: err.message,
      });
    }
  }

  function renderPatchTimeline() {
    const el = $("patch-timeline");
    if (!state.patchTimeline.length) {
      el.innerHTML =
        '<div class="empty-msg">Waiting for patch or dry-run execution. Live validation steps stream here via SSE.</div>';
      return;
    }
    el.innerHTML = state.patchTimeline
      .map((ev) => {
        const ok = ev.ok !== false;
        const stage = ev.stage || "patch";
        const attempt = ev.attempt > 0 ? ` #${ev.attempt}` : "";
        const msg = ev.message || ev.intent || "";
        const ts = ev.timestamp || "";
        return `<div class="timeline-item">
          <div class="timeline-main">
            <span class="timeline-stage ${ok ? "ok" : "fail"}">${escapeHtml(stage)}${escapeHtml(attempt)}</span>
            <span class="timeline-msg">${escapeHtml(msg)}</span>
          </div>
          <span class="muted">${escapeHtml(ts)}</span>
        </div>`;
      })
      .join("");
  }

  function connectPatchEvents() {
    if (state.patchEventSource) return;
    const es = new EventSource("/patch/events");
    state.patchEventSource = es;
    es.addEventListener("connected", () => {
      $("patch-sse-dot").className = "dot live";
      $("patch-sse-text").textContent = "Live";
    });
    es.addEventListener("patch_event", (ev) => {
      let payload;
      try {
        payload = JSON.parse(ev.data);
      } catch (_err) {
        return;
      }
      if (!payload || typeof payload !== "object") return;
      state.patchTimeline.unshift(payload);
      if (state.patchTimeline.length > 40) state.patchTimeline.length = 40;
      renderPatchTimeline();

      const stage = String(payload.stage || "");
      if (stage === "committed" || stage === "synced") {
        refreshStatusAndFiles();
      }
      if (stage === "started" || stage === "committed" || stage === "rolled_back") {
        refreshDockerStatus();
      }
    });
    es.onerror = () => {
      $("patch-sse-dot").className = "dot err";
      $("patch-sse-text").textContent = "Reconnecting";
    };
  }

  $("btn-reindex").addEventListener("click", async () => {
    const btn = $("btn-reindex");
    const feedback = $("reindex-feedback");
    btn.disabled = true;
    btn.textContent = "Reindexing...";
    feedback.classList.remove("hidden");
    feedback.textContent = "Reindexing workspace...";
    try {
      const data = await apiJson("/reindex", { method: "POST" });
      const files = data.files_scanned ?? data.files_indexed ?? 0;
      const chunks = data.total_chunks ?? 0;
      const added = data.chunks_added ?? data.added ?? 0;
      const updated = data.chunks_updated ?? data.updated ?? 0;
      const deleted = data.chunks_deleted ?? data.deleted ?? 0;
      const ms = typeof data.latency_ms === "number" ? ` · ${data.latency_ms.toFixed(0)}ms` : "";
      feedback.textContent = `${files} files · ${chunks} chunks (+${added}/~${updated}/-${deleted})${ms}`;
      await refreshStatusAndFiles();
      if (state.activeFile) await openFile(state.activeFile, state.highlightLine);
      if ($("tab-explorer").classList.contains("active")) await loadExplorer();
    } catch (err) {
      feedback.textContent = `Error: ${err.message}`;
    } finally {
      btn.textContent = "Full Reindex";
      btn.disabled = false;
    }
  });

  $("btn-docker-start").addEventListener("click", async () => {
    state.dockerBusy = true;
    $("btn-docker-start").disabled = true;
    $("btn-docker-stop").disabled = true;
    try {
      await apiJson("/docker/start", { method: "POST" });
    } catch (err) {
      renderDockerStatus({ running: false, status: "error", last_error: err.message });
    } finally {
      state.dockerBusy = false;
      await refreshDockerStatus();
    }
  });

  $("btn-docker-stop").addEventListener("click", async () => {
    state.dockerBusy = true;
    $("btn-docker-start").disabled = true;
    $("btn-docker-stop").disabled = true;
    try {
      await apiJson("/docker/stop", { method: "POST" });
    } catch (err) {
      renderDockerStatus({ running: false, status: "error", last_error: err.message });
    } finally {
      state.dockerBusy = false;
      await refreshDockerStatus();
    }
  });

  $("btn-dry-run").addEventListener("click", async () => {
    const intent = $("patch-input").value.trim();
    const k = Number($("patch-k").value) || 5;
    const max_attempts = Number($("patch-attempts").value) || 3;
    if (!intent) return;
    $("btn-dry-run").disabled = true;
    $("btn-run-patch").disabled = true;
    $("patch-result-card").classList.remove("hidden");
    renderGitCommit(null);
    renderDiff("", []);
    $("patch-status-badge").className = "badge";
    $("patch-status-badge").textContent = "DRY RUN...";
    $("patch-meta").textContent = "";
    $("patch-json-view").textContent = "Generating patch and computing unified diff locally (no disk writes)...";
    $("patch-attempts-log").innerHTML = "";
    try {
      const data = await apiJson("/patch/dry-run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ intent, k, max_attempts }),
      });
      const ok = Boolean(data.sanity_ok) || data.status === "ok" || data.status === "DRY_RUN_OK";
      const adds = typeof data.additions === "number" ? data.additions : 0;
      const dels = typeof data.deletions === "number" ? data.deletions : 0;
      $("patch-status-badge").className = `badge ${ok ? "ok" : "fail"}`;
      $("patch-status-badge").textContent = ok
        ? `DRY RUN OK (+${adds} / -${dels})`
        : data.status === "error"
          ? "DRY RUN ERROR"
          : "DRY RUN REFUSED";
      const sec = typeof data.latency_ms === "number" ? `${(data.latency_ms / 1000).toFixed(2)}s` : "";
      $("patch-meta").textContent = [data.model, sec, "dry-run (no disk writes)"].filter(Boolean).join(" · ");
      renderDiff(data.unified_diff || data.diff || "", data.diffs || data.file_diffs || [], data.additions, data.deletions);
      $("patch-json-view").textContent = JSON.stringify(data.final_patch || data, null, 2);

      const reasons = Array.isArray(data.sanity_reasons) ? data.sanity_reasons : [];
      if (reasons.length > 0) {
        $("patch-attempts-log").innerHTML = `<details class="chunk-card" open>
          <summary class="chunk-card-head" style="cursor:pointer;">
            <span class="mono"><strong>sanity_refused</strong></span>
            <span class="muted mono">${reasons.length} issue(s)</span>
          </summary>
          <pre class="chunk-code">${escapeHtml(reasons.join("\n"))}</pre>
        </details>`;
      } else if (data.error) {
        $("patch-attempts-log").innerHTML = `<details class="chunk-card" open>
          <summary class="chunk-card-head" style="cursor:pointer;">
            <span class="mono"><strong>dry_run_error</strong></span>
          </summary>
          <pre class="chunk-code">${escapeHtml(data.error)}</pre>
        </details>`;
      }
    } catch (err) {
      $("patch-status-badge").className = "badge fail";
      $("patch-status-badge").textContent = "ERROR";
      $("patch-json-view").textContent = err.message;
    } finally {
      $("btn-dry-run").disabled = false;
      $("btn-run-patch").disabled = false;
    }
  });

  $("btn-run-patch").addEventListener("click", async () => {
    const intent = $("patch-input").value.trim();
    const k = Number($("patch-k").value) || 5;
    const max_attempts = Number($("patch-attempts").value) || 3;
    const isBonus = state.stage === "bonus";
    if (!intent) return;
    $("btn-run-patch").disabled = true;
    if (isBonus) $("btn-dry-run").disabled = true;
    $("patch-result-card").classList.remove("hidden");
    renderGitCommit(null);
    renderDiff("", []);
    $("patch-status-badge").className = "badge";
    $("patch-status-badge").textContent = "RUNNING...";
    $("patch-meta").textContent = "";
    $("patch-json-view").textContent = "Generating and validating patch locally...";
    $("patch-attempts-log").innerHTML = "";
    try {
      const endpoint = isBonus ? "/patch/bonus" : "/patch";
      const payload = isBonus
        ? {
            intent,
            k,
            max_attempts,
            dry_run: false,
            auto_commit: Boolean($("patch-auto-commit").checked),
          }
        : { intent, k, max_attempts };
      const data = await apiJson(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const attempts = Array.isArray(data.attempts) ? data.attempts : [];
      const ok = data.status === "COMMITTED";
      $("patch-status-badge").className = `badge ${ok ? "ok" : "fail"}`;
      $("patch-status-badge").textContent = ok
        ? `SUCCESS in ${attempts.length} attempt(s)`
        : `ROLLED BACK after ${attempts.length} attempt(s)`;
      renderGitCommit(data.git_commit || data.commit || null);
      renderDiff(data.unified_diff || data.diff || "", data.diffs || data.file_diffs || [], data.additions, data.deletions);
      const sec = typeof data.latency_ms === "number" ? `${(data.latency_ms / 1000).toFixed(2)}s` : "";
      const diffCount =
        (data.additions || data.deletions) ? `+${data.additions || 0}/-${data.deletions || 0}` : "";
      const metaParts = [
        data.model,
        sec,
        diffCount,
        data.rollback_verified ? "rollback SHA-256 verified" : "",
      ].filter(Boolean);
      $("patch-meta").textContent = metaParts.join(" · ");
      $("patch-json-view").textContent = JSON.stringify(data.final_patch || data, null, 2);
      $("patch-attempts-log").innerHTML = attempts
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
      if (isBonus) $("btn-dry-run").disabled = false;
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
