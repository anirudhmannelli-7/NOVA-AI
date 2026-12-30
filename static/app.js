/* =====================================================================
   NOVA AI — Complete Frontend Application Logic
   100% Local-First • No External CDN Dependencies
   ===================================================================== */

(() => {
  "use strict";

  const PAGE_META = {
    chat: { title: "AI Chat", subtitle: "Private • Local Ollama • Multilingual" },
    voice: { title: "Voice Assistant", subtitle: "Whisper STT • Qwen 2.5 • Piper TTS" },
    history: { title: "Chat History", subtitle: "Search & manage saved SQLite conversations" },
    settings: { title: "Settings", subtitle: "Model, voice, language, speed & theme" },
    about: { title: "About NOVA AI", subtitle: "Local-first architecture & quick commands" },
  };

  const state = {
    currentPage: "chat",
    currentChatId: null,
    conversations: [],
    messages: [],
    isSending: false,
    settings: {
      model: "qwen2.5:3b",
      voice: "en_US-lessac-medium",
      speech_speed: 1.0,
      language: "auto",
      theme: "glossy",
      auto_speak: false,
      temperature: 0.7,
      browser_tts_fallback: true,
    },
    health: null,
    lastAssistantReply: "",
    // Recording state
    mediaRecorder: null,
    audioStream: null,
    audioChunks: [],
    recordingMode: null, // 'chat' | 'voice' | null
    // Audio playback state
    currentAudio: null,
    currentAudioUrl: null,
    isSpeaking: false,
    // Waveform animation state
    audioContext: null,
    analyser: null,
    waveformRaf: null,
    orbState: "idle",
    // Modals
    renameTargetId: null,
    confirmCallback: null,
  };

  // ---------- DOM Helpers ----------
  const $ = (id) => document.getElementById(id);

  function showToast(message, type = "info", duration = 3400) {
    const container = $("toastContainer");
    const toast = document.createElement("div");
    toast.className = `toast ${type}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => {
      toast.style.opacity = "0";
      toast.style.transform = "translateX(16px)";
      setTimeout(() => toast.remove(), 220);
    }, duration);
  }

  function escapeHtml(text) {
    return String(text ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function formatRelativeTime(iso) {
    if (!iso) return "";
    const date = new Date(iso);
    if (Number.isNaN(date.getTime())) return "";
    const diffSec = Math.floor((Date.now() - date.getTime()) / 1000);
    if (diffSec < 60) return "just now";
    if (diffSec < 3600) return `${Math.floor(diffSec / 60)}m ago`;
    if (diffSec < 86400) return `${Math.floor(diffSec / 3600)}h ago`;
    return date.toLocaleDateString(undefined, { month: "short", day: "numeric" });
  }

  async function apiJson(url, options = {}) {
    const res = await fetch(url, {
      credentials: "same-origin",
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    if (res.status === 401 && window.NovaAuth) {
      window.NovaAuth.handleUnauthorized();
      throw new Error("Please sign in to continue.");
    }
    const text = await res.text();
    let data = null;
    try {
      data = text ? JSON.parse(text) : null;
    } catch {
      data = { detail: text };
    }
    if (!res.ok) {
      const msg = (data && (data.detail || data.error)) || `Request failed (${res.status})`;
      throw new Error(msg);
    }
    return data;
  }

  // ---------- Safe Markdown + Syntax Highlighter (Offline) ----------
  function highlightCode(rawCode, lang = "") {
    let code = escapeHtml(rawCode);
    const l = (lang || "").toLowerCase();
    // Comments & strings are tokenized via placeholders so later regexes don't corrupt spans
    const tokens = [];
    const stash = (cls, match) => {
      const idx = tokens.length;
      tokens.push(`<span class="${cls}">${match}</span>`);
      return `\u0000TOK${idx}\u0000`;
    };

    if (["python", "py", "bash", "sh", "yaml", "yml"].includes(l)) {
      code = code.replace(/(#[^\n]*)/g, (m) => stash("tok-com", m));
    } else if (["js", "javascript", "ts", "typescript", "css", "java", "c", "cpp", "cs", "go", "rust", "json"].includes(l)) {
      code = code.replace(/(\/\/[^\n]*|\/\*[\s\S]*?\*\/)/g, (m) => stash("tok-com", m));
    } else if (["sql"].includes(l)) {
      code = code.replace(/(--[^\n]*)/g, (m) => stash("tok-com", m));
    }

    // Strings
    code = code.replace(/(&quot;(?:\\.|[^&]|&(?!quot;))*?&quot;|&#39;(?:\\.|[^&]|&(?!#39;))*?&#39;|`[^`]*`)/g, (m) =>
      stash("tok-str", m)
    );

    // Keywords
    const kwMap = {
      python: /\b(def|class|return|import|from|as|async|await|if|elif|else|for|while|try|except|finally|with|lambda|yield|pass|break|continue|True|False|None|and|or|not|in|is|raise)\b/g,
      py: /\b(def|class|return|import|from|as|async|await|if|elif|else|for|while|try|except|finally|with|lambda|yield|pass|break|continue|True|False|None|and|or|not|in|is|raise)\b/g,
      js: /\b(const|let|var|function|return|async|await|if|else|for|while|try|catch|finally|class|import|export|default|new|this|true|false|null|undefined|typeof|switch|case|break)\b/g,
      javascript: /\b(const|let|var|function|return|async|await|if|else|for|while|try|catch|finally|class|import|export|default|new|this|true|false|null|undefined|typeof|switch|case|break)\b/g,
      ts: /\b(const|let|var|function|return|async|await|if|else|for|while|try|catch|finally|class|interface|type|import|export|default|new|this|true|false|null|undefined)\b/g,
      typescript: /\b(const|let|var|function|return|async|await|if|else|for|while|try|catch|finally|class|interface|type|import|export|default|new|this|true|false|null|undefined)\b/g,
      sql: /\b(SELECT|FROM|WHERE|INSERT|INTO|VALUES|UPDATE|SET|DELETE|CREATE|TABLE|DROP|JOIN|LEFT|RIGHT|INNER|ON|ORDER|BY|GROUP|LIMIT|AS|AND|OR|NOT|NULL|PRIMARY|KEY|INDEX)\b/gi,
    };
    const kwRegex = kwMap[l] || /\b(def|class|function|const|let|var|return|async|await|import|from|if|else|for|while|try|catch|except|true|false|True|False|None|null)\b/g;
    code = code.replace(kwRegex, (m) => `<span class="tok-kw">${m}</span>`);

    // Numbers
    code = code.replace(/\b(\d+(?:\.\d+)?)\b/g, '<span class="tok-num">$1</span>');

    // Restore placeholders
    code = code.replace(/\u0000TOK(\d+)\u0000/g, (_, idx) => tokens[Number(idx)] || "");
    return code;
  }

  function renderMarkdown(rawText) {
    const text = String(rawText || "").replace(/\r\n/g, "\n");
    const codeBlocks = [];

    // Extract fenced code blocks first
    let processed = text.replace(/```([a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
      const idx = codeBlocks.length;
      const safeLang = escapeHtml(lang || "text");
      const trimmedCode = code.replace(/\n$/, "");
      codeBlocks.push(
        `<div class="code-block-wrap">` +
          `<div class="code-block-header"><span>${safeLang}</span>` +
          `<button class="code-copy-btn" type="button" data-copy-code="${idx}">Copy</button></div>` +
          `<pre><code>${highlightCode(trimmedCode, lang)}</code></pre>` +
        `</div>`
      );
      return `\n\u0000CODE${idx}\u0000\n`;
    });

    // Escape remaining HTML safely
    processed = escapeHtml(processed);

    // Inline formatting
    const formatInline = (line) => {
      let s = line;
      s = s.replace(/`([^`]+)`/g, '<code class="inline-code">$1</code>');
      s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      s = s.replace(/\*([^*]+)\*/g, "<em>$1</em>");
      s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
      return s;
    };

    const lines = processed.split("\n");
    const out = [];
    let inUl = false;
    let inOl = false;

    const closeLists = () => {
      if (inUl) { out.push("</ul>"); inUl = false; }
      if (inOl) { out.push("</ol>"); inOl = false; }
    };

    for (const line of lines) {
      const trimmed = line.trim();
      const codeMatch = trimmed.match(/^\u0000CODE(\d+)\u0000$/);
      if (codeMatch) {
        closeLists();
        out.push(codeBlocks[Number(codeMatch[1])] || "");
        continue;
      }
      if (!trimmed) {
        closeLists();
        continue;
      }
      const hMatch = trimmed.match(/^(#{1,4})\s+(.*)$/);
      if (hMatch) {
        closeLists();
        const level = hMatch[1].length;
        out.push(`<h${level}>${formatInline(hMatch[2])}</h${level}>`);
        continue;
      }
      if (trimmed.startsWith("&gt; ")) {
        closeLists();
        out.push(`<blockquote>${formatInline(trimmed.slice(5))}</blockquote>`);
        continue;
      }
      const ulMatch = trimmed.match(/^[-*•]\s+(.*)$/);
      if (ulMatch) {
        if (inOl) { out.push("</ol>"); inOl = false; }
        if (!inUl) { out.push("<ul>"); inUl = true; }
        out.push(`<li>${formatInline(ulMatch[1])}</li>`);
        continue;
      }
      const olMatch = trimmed.match(/^\d+\.\s+(.*)$/);
      if (olMatch) {
        if (inUl) { out.push("</ul>"); inUl = false; }
        if (!inOl) { out.push("<ol>"); inOl = true; }
        out.push(`<li>${formatInline(olMatch[1])}</li>`);
        continue;
      }
      closeLists();
      out.push(`<p>${formatInline(line)}</p>`);
    }
    closeLists();

    return {
      html: out.join(""),
      rawCodes: Array.from(text.matchAll(/```(?:[a-zA-Z0-9_+-]*)\n?([\s\S]*?)```/g)).map((m) => m[1].replace(/\n$/, "")),
    };
  }

  // ---------- Navigation & Theme ----------
  function navigateTo(page) {
    if (!PAGE_META[page]) page = "chat";
    state.currentPage = page;

    document.querySelectorAll(".page").forEach((el) => el.classList.toggle("active", el.id === `page-${page}`));
    document.querySelectorAll(".nav-item").forEach((btn) => btn.classList.toggle("active", btn.dataset.page === page));

    $("topbarTitle").textContent = PAGE_META[page].title;
    $("topbarSubtitle").textContent = PAGE_META[page].subtitle;

    // Close mobile sidebar
    $("sidebar").classList.remove("open");
    $("sidebarBackdrop").classList.remove("open");

    if (page === "history") {
      loadHistory($("historySearchInput").value.trim());
    } else if (page === "settings") {
      refreshHealth();
      loadModelsAndVoices();
    } else if (page === "voice") {
      startWaveformLoop();
    }
  }

  function applyTheme(theme) {
    const valid = ["glossy", "midnight", "nebula", "obsidian"].includes(theme) ? theme : "glossy";
    document.documentElement.setAttribute("data-theme", valid);
    state.settings.theme = valid;
    document.querySelectorAll(".theme-swatch").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.themeChoice === valid);
    });
  }

  function applyLanguageUI(lang) {
    state.settings.language = lang;
    document.querySelectorAll(".lang-pill").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.lang === lang);
    });
    const langSelect = $("settingLanguageSelect");
    if (langSelect) langSelect.value = lang;
  }

  function setOrbState(nextState, label = "") {
    state.orbState = nextState;
    ["voiceStudioOrb", "chatHeroOrb"].forEach((id) => {
      const el = $(id);
      if (el) el.setAttribute("data-state", nextState);
    });
    const textMap = {
      idle: "Ready to listen",
      listening: "Listening… speak now",
      thinking: "Thinking with Qwen 2.5…",
      speaking: "NOVA is speaking…",
    };
    const badge = $("voiceStateText");
    if (badge) badge.textContent = label || textMap[nextState] || "Ready";
  }

  // ---------- Health, Models, Voices & Settings ----------
  async function refreshHealth() {
    try {
      const data = await apiJson("/api/health");
      state.health = data;

      const isOpenAI = data.provider === "openai";
      const ollamaOnline = data.ollama && data.ollama.status === "online";
      const openaiConfigured = data.openai && data.openai.configured;
      const aiOnline = isOpenAI ? openaiConfigured : ollamaOnline;
      const dot = $("ollamaStatusDot");
      dot.className = `status-dot ${aiOnline ? "online" : "offline"}`;

      const modelName = isOpenAI
        ? (data.openai && data.openai.default_model) || "gpt-4o-mini"
        : state.settings.model || data.ollama.default_model || "qwen2.5:3b";
      $("sidebarModelLabel").textContent = modelName;
      $("activeModelHint").textContent = `Model: ${modelName}`;
      $("sidebarStatusText").textContent = isOpenAI
        ? openaiConfigured
          ? "OpenAI online • Cloud ready"
          : "OpenAI key missing"
        : ollamaOnline
        ? data.ollama.default_model_available
          ? "Ollama online • Local ready"
          : "Ollama online • Pull model"
        : "Ollama offline • Start app";

      // GPU Chip
      if (data.gpu && data.gpu.available) {
        const shortName = data.gpu.name.replace("NVIDIA GeForce ", "").replace(" Laptop GPU", "");
        const freeGb = (data.gpu.vram_free_mb / 1024).toFixed(1);
        $("gpuChipText").textContent = `${shortName} • ${freeGb}G free`;
      } else {
        $("gpuChipText").textContent = "CPU Mode";
      }

      // Diagnostics Panel
      $("diagOllama").textContent = ollamaOnline
        ? `Online (${data.ollama.model_count} model${data.ollama.model_count === 1 ? "" : "s"})`
        : "Offline";
      $("diagWhisper").textContent = data.whisper.available
        ? `Ready (${data.whisper.engine} / ${data.whisper.model})`
        : "Not installed";
      $("diagPiper").textContent = data.piper.available
        ? `Ready (${data.piper.installed_voices} voice${data.piper.installed_voices === 1 ? "" : "s"})`
        : data.piper.engine_installed
        ? "Needs .onnx voices"
        : "Not installed";
      $("diagGpu").textContent = data.gpu.available
        ? `${data.gpu.name} (${data.gpu.vram_used_mb}/${data.gpu.vram_total_mb} MB)`
        : "No NVIDIA GPU detected";
      $("diagDb").textContent = `SQLite OK (${data.database.conversations} chats, ${data.database.messages} msgs)`;

      const ollamaBadge = $("settingsOllamaBadge");
      ollamaBadge.textContent = ollamaOnline ? "Online" : "Offline";
      ollamaBadge.className = `status-pill ${ollamaOnline ? "ok" : "warn"}`;

      const piperBadge = $("settingsPiperBadge");
      piperBadge.textContent = data.piper.available ? "Ready" : "Setup needed";
      piperBadge.className = `status-pill ${data.piper.available ? "ok" : "warn"}`;
    } catch {
      $("sidebarStatusText").textContent = "Backend unreachable";
    }
  }

  async function loadModelsAndVoices() {
    try {
      const [modelsData, voicesData] = await Promise.all([
        apiJson("/api/models"),
        apiJson("/api/voices"),
      ]);

      // Populate model select
      const modelSelect = $("settingModelSelect");
      modelSelect.innerHTML = "";
      const seenModels = new Set();
      (modelsData.installed || []).forEach((m) => {
        seenModels.add(m.name);
        const opt = document.createElement("option");
        opt.value = m.name;
        opt.textContent = `${m.name} (Installed • ${m.size_gb} GB)`;
        modelSelect.appendChild(opt);
      });
      (modelsData.recommended || []).forEach((m) => {
        if (seenModels.has(m.name)) return;
        const opt = document.createElement("option");
        opt.value = m.name;
        opt.textContent = `${m.name} — ${m.vram} (Recommended)`;
        modelSelect.appendChild(opt);
      });
      modelSelect.value = state.settings.model || modelsData.default_model || "qwen2.5:3b";
      if (!modelSelect.value && modelSelect.options.length > 0) {
        modelSelect.selectedIndex = 0;
      }

      // Populate voice select
      const voiceSelect = $("settingVoiceSelect");
      voiceSelect.innerHTML = "";
      const seenVoices = new Set();
      (voicesData.installed || []).forEach((v) => {
        seenVoices.add(v.id);
        const opt = document.createElement("option");
        opt.value = v.id;
        opt.textContent = `${v.label} (Installed • ${v.language.toUpperCase()})`;
        voiceSelect.appendChild(opt);
      });
      (voicesData.recommended || []).forEach((v) => {
        if (seenVoices.has(v.id)) return;
        const opt = document.createElement("option");
        opt.value = v.id;
        opt.textContent = `${v.label} (${v.language.toUpperCase()} — download .onnx)`;
        voiceSelect.appendChild(opt);
      });
      voiceSelect.value = state.settings.voice || voicesData.default_voice;
    } catch {
      // Quiet fail when backend still starting
    }
  }

  async function loadSettings() {
    try {
      const saved = await apiJson("/api/settings");
      state.settings = { ...state.settings, ...saved };
      applyTheme(state.settings.theme);
      applyLanguageUI(state.settings.language);
      $("settingTempRange").value = state.settings.temperature ?? 0.7;
      $("settingTempValue").textContent = Number(state.settings.temperature ?? 0.7).toFixed(1);
      $("settingSpeedRange").value = state.settings.speech_speed ?? 1.0;
      $("settingSpeedValue").textContent = `${Number(state.settings.speech_speed ?? 1.0).toFixed(2).replace(/\.00$/, ".0")}x`;
      $("settingAutoSpeak").checked = Boolean(state.settings.auto_speak);
      $("settingBrowserFallback").checked = state.settings.browser_tts_fallback !== false;
      $("sidebarModelLabel").textContent = state.settings.model;
      $("activeModelHint").textContent = `Model: ${state.settings.model}`;
    } catch {
      // Defaults remain active
    }
  }

  async function saveSettings(showNotice = true) {
    const payload = {
      model: $("settingModelSelect").value || state.settings.model,
      voice: $("settingVoiceSelect").value || state.settings.voice,
      speech_speed: parseFloat($("settingSpeedRange").value) || 1.0,
      temperature: parseFloat($("settingTempRange").value),
      language: $("settingLanguageSelect").value || state.settings.language,
      theme: state.settings.theme,
      auto_speak: $("settingAutoSpeak").checked,
      browser_tts_fallback: $("settingBrowserFallback").checked,
    };
    try {
      const updated = await apiJson("/api/settings", {
        method: "PUT",
        body: JSON.stringify(payload),
      });
      state.settings = { ...state.settings, ...updated };
      applyTheme(state.settings.theme);
      applyLanguageUI(state.settings.language);
      $("sidebarModelLabel").textContent = state.settings.model;
      $("activeModelHint").textContent = `Model: ${state.settings.model}`;
      if (showNotice) showToast("Settings saved locally", "success");
    } catch (err) {
      showToast(`Failed to save settings: ${err.message}`, "error");
    }
  }

  // ---------- Chat History ----------
  async function loadHistory(search = "") {
    try {
      const url = `/api/history?limit=100${search ? `&q=${encodeURIComponent(search)}` : ""}`;
      const data = await apiJson(url);
      state.conversations = data.conversations || [];
      renderSidebarRecent();
      if (state.currentPage === "history") {
        renderHistoryGrid(search);
      }
    } catch {
      // ignore transient error
    }
  }

  function renderSidebarRecent() {
    const list = $("recentChatsList");
    if (!state.conversations.length) {
      list.innerHTML = `<div class="recent-empty">No conversations yet</div>`;
      return;
    }
    list.innerHTML = "";
    state.conversations.slice(0, 12).forEach((conv) => {
      const item = document.createElement("div");
      item.className = `recent-item ${conv.id === state.currentChatId ? "active" : ""}`;
      item.innerHTML = `
        <span class="recent-item-title">${escapeHtml(conv.title)}</span>
        <div class="recent-item-actions">
          <button class="recent-action-btn" title="Rename" data-rename="${conv.id}">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 20h9"/><path d="M16.5 3.5a2.121 2.121 0 0 1 3 3L7 19l-4 1 1-4L16.5 3.5z"/></svg>
          </button>
          <button class="recent-action-btn del" title="Delete" data-delete="${conv.id}">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14H6L5 6"/><path d="M10 11v6M14 11v6"/></svg>
          </button>
        </div>
      `;
      item.addEventListener("click", (e) => {
        if (e.target.closest("[data-rename]")) {
          e.stopPropagation();
          openRenameModal(conv.id, conv.title);
          return;
        }
        if (e.target.closest("[data-delete]")) {
          e.stopPropagation();
          confirmDeleteChat(conv.id, conv.title);
          return;
        }
        openConversation(conv.id);
      });
      list.appendChild(item);
    });
  }

  function renderHistoryGrid(search = "") {
    const grid = $("historyGrid");
    $("historyCountLabel").textContent = `${state.conversations.length} chat${state.conversations.length === 1 ? "" : "s"}`;
    if (!state.conversations.length) {
      grid.innerHTML = `<div class="history-empty-state">${
        search ? `No conversations matching "<strong>${escapeHtml(search)}</strong>".` : "Your saved conversations will appear here."
      }</div>`;
      return;
    }
    grid.innerHTML = "";
    state.conversations.forEach((conv) => {
      const card = document.createElement("article");
      card.className = "history-card";
      card.innerHTML = `
        <h3 class="history-card-title">${escapeHtml(conv.title)}</h3>
        <p class="history-card-preview">${escapeHtml(conv.preview || "Empty conversation")}</p>
        <div class="history-card-footer">
          <span>${conv.message_count || 0} msgs • ${formatRelativeTime(conv.updated_at)}</span>
          <div class="history-card-btns">
            <button class="btn-ghost-sm" data-rename="${conv.id}">Rename</button>
            <button class="btn-danger-outline" data-delete="${conv.id}">Delete</button>
          </div>
        </div>
      `;
      card.addEventListener("click", (e) => {
        if (e.target.closest("[data-rename]")) {
          e.stopPropagation();
          openRenameModal(conv.id, conv.title);
          return;
        }
        if (e.target.closest("[data-delete]")) {
          e.stopPropagation();
          confirmDeleteChat(conv.id, conv.title);
          return;
        }
        openConversation(conv.id);
      });
      grid.appendChild(card);
    });
  }

  async function startNewChat() {
    stopSpeaking();
    state.currentChatId = null;
    state.messages = [];
    renderMessages();
    renderSidebarRecent();
    navigateTo("chat");
    $("chatInput").focus();
  }

  async function openConversation(chatId) {
    try {
      const conv = await apiJson(`/api/history/${chatId}`);
      state.currentChatId = conv.id;
      state.messages = conv.messages || [];
      const lastAsst = [...state.messages].reverse().find((m) => m.role === "assistant");
      if (lastAsst) {
        state.lastAssistantReply = lastAsst.content;
      }
      renderMessages();
      renderSidebarRecent();
      navigateTo("chat");
    } catch (err) {
      showToast(`Could not open conversation: ${err.message}`, "error");
    }
  }

  function openRenameModal(chatId, currentTitle) {
    state.renameTargetId = chatId;
    $("renameInput").value = currentTitle || "";
    $("renameModal").classList.remove("hidden");
    setTimeout(() => $("renameInput").focus(), 30);
  }

  async function confirmRename() {
    const newTitle = $("renameInput").value.trim();
    if (!newTitle || !state.renameTargetId) return;
    try {
      await apiJson(`/api/history/${state.renameTargetId}`, {
        method: "PATCH",
        body: JSON.stringify({ title: newTitle }),
      });
      $("renameModal").classList.add("hidden");
      showToast("Conversation renamed", "success");
      loadHistory($("historySearchInput").value.trim());
    } catch (err) {
      showToast(`Rename failed: ${err.message}`, "error");
    }
  }

  function openConfirmModal(title, body, onConfirm, btnLabel = "Delete") {
    $("confirmModalTitle").textContent = title;
    $("confirmModalBody").textContent = body;
    $("acceptConfirmBtn").textContent = btnLabel;
    state.confirmCallback = onConfirm;
    $("confirmModal").classList.remove("hidden");
  }

  function confirmDeleteChat(chatId, title) {
    openConfirmModal(
      "Delete Conversation",
      `Delete "${title}" permanently from local SQLite storage?`,
      async () => {
        try {
          await apiJson(`/api/history/${chatId}`, { method: "DELETE" });
          if (state.currentChatId === chatId) {
            state.currentChatId = null;
            state.messages = [];
            renderMessages();
          }
          showToast("Conversation deleted", "success");
          loadHistory($("historySearchInput").value.trim());
        } catch (err) {
          showToast(`Delete failed: ${err.message}`, "error");
        }
      }
    );
  }

  function confirmClearAllHistory() {
    openConfirmModal(
      "Clear All History",
      "This will permanently delete every saved conversation and message from SQLite.",
      async () => {
        try {
          await apiJson("/api/history", { method: "DELETE" });
          state.currentChatId = null;
          state.messages = [];
          state.conversations = [];
          renderMessages();
          renderSidebarRecent();
          renderHistoryGrid();
          showToast("All conversation history cleared", "success");
          refreshHealth();
        } catch (err) {
          showToast(`Failed to clear history: ${err.message}`, "error");
        }
      },
      "Clear All"
    );
  }

  // ---------- Chat Rendering ----------
  function renderMessages() {
    const container = $("chatMessages");
    const welcome = $("welcomeScreen");

    // Clear old message rows while keeping welcome node safely
    Array.from(container.querySelectorAll(".msg-row")).forEach((el) => el.remove());

    if (!state.messages.length) {
      welcome.classList.remove("hidden");
      return;
    }
    welcome.classList.add("hidden");

    state.messages.forEach((msg, index) => {
      const isLastAssistant = msg.role === "assistant" && index === state.messages.length - 1;
      container.appendChild(createMessageElement(msg, isLastAssistant));
    });
    container.scrollTop = container.scrollHeight;
  }

  function createMessageElement(msg, isLastAssistant = false) {
    const row = document.createElement("div");
    row.className = `msg-row ${msg.role}`;
    if (msg.id) row.dataset.msgId = msg.id;

    const avatar = document.createElement("div");
    avatar.className = "msg-avatar";
    if (msg.role === "user") {
      avatar.textContent = "Y";
    } else {
      avatar.innerHTML = `<img src="/static/assets/nova-logo.jpg" alt="NOVA" />`;
    }

    const wrap = document.createElement("div");
    wrap.className = "msg-content-wrap";

    const bubble = document.createElement("div");
    bubble.className = `msg-bubble ${msg.error ? "error-bubble" : ""}`;

    let rawCodes = [];
    if (msg.role === "user") {
      bubble.textContent = msg.content;
    } else if (msg.typing) {
      bubble.innerHTML = `<div class="typing-dots"><span></span><span></span><span></span></div>`;
    } else {
      const rendered = renderMarkdown(msg.content);
      bubble.innerHTML = rendered.html;
      rawCodes = rendered.rawCodes;
      attachCodeCopyHandlers(bubble, rawCodes);
    }

    wrap.appendChild(bubble);

    if (msg.role === "assistant" && !msg.typing && !msg.error) {
      const actions = document.createElement("div");
      actions.className = "msg-actions";
      actions.innerHTML = `
        <button class="msg-action-btn" data-act="copy" title="Copy response">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
          <span>Copy</span>
        </button>
        <button class="msg-action-btn" data-act="speak" title="Read aloud">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/></svg>
          <span>Speak</span>
        </button>
        ${
          isLastAssistant
            ? `<button class="msg-action-btn" data-act="regen" title="Regenerate response">
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="23 4 23 10 17 10"/><path d="M20.49 15a9 9 0 1 1-2.12-9.36L23 10"/></svg>
                <span>Regenerate</span>
              </button>`
            : ""
        }
        ${msg.model ? `<span class="msg-meta">${escapeHtml(msg.model)}</span>` : ""}
      `;

      actions.querySelector('[data-act="copy"]').addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(msg.content);
          showToast("Response copied to clipboard", "success", 2000);
        } catch {
          showToast("Clipboard permission denied", "error");
        }
      });

      actions.querySelector('[data-act="speak"]').addEventListener("click", () => {
        speakText(msg.content, msg.language || state.settings.language);
      });

      const regenBtn = actions.querySelector('[data-act="regen"]');
      if (regenBtn) {
        regenBtn.addEventListener("click", () => regenerateLastResponse());
      }

      wrap.appendChild(actions);
    }

    row.appendChild(avatar);
    row.appendChild(wrap);
    return row;
  }

  function attachCodeCopyHandlers(container, rawCodes) {
    container.querySelectorAll("[data-copy-code]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const idx = Number(btn.dataset.copyCode);
        try {
          await navigator.clipboard.writeText(rawCodes[idx] || "");
          const old = btn.textContent;
          btn.textContent = "Copied!";
          setTimeout(() => (btn.textContent = old), 1600);
        } catch {
          showToast("Could not copy code", "error");
        }
      });
    });
  }

  // ---------- Sending & Streaming Messages ----------
  async function handleDocumentUpload(file) {
    if (!file) return;
    const btn = $("uploadDocBtn");
    btn.classList.add("uploading");
    btn.disabled = true;
    showToast(`Reading ${file.name}…`, "info", 2400);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/api/documents/upload", {
        method: "POST",
        credentials: "same-origin",
        body: formData,
      });
      if (res.status === 401 && window.NovaAuth) {
        window.NovaAuth.handleUnauthorized();
        return;
      }
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `Upload failed (${res.status})`);
      }

      state.attachedDocument = data;
      $("attachedDocType").textContent = data.file_type || "DOC";
      $("attachedDocName").textContent = data.filename;
      const kb = (data.size_bytes / 1024).toFixed(1);
      const trimNote = data.truncated ? " • trimmed to fit context" : "";
      $("attachedDocInfo").textContent = `${kb} KB • ${data.char_count.toLocaleString()} chars extracted${trimNote}`;
      $("attachedDocBar").classList.remove("hidden");
      showToast(`Attached ${data.filename} — ask anything or hit Send to summarize!`, "success", 3600);
      $("chatInput").focus();
    } catch (err) {
      showToast(err.message, "error", 4500);
    } finally {
      btn.classList.remove("uploading");
      btn.disabled = false;
      $("documentFileInput").value = "";
    }
  }

  function clearAttachedDocument() {
    state.attachedDocument = null;
    const bar = $("attachedDocBar");
    if (bar) bar.classList.add("hidden");
    const input = $("documentFileInput");
    if (input) input.value = "";
  }

  async function sendMessage(text, options = {}) {
    const attachedDoc = options.fromVoice ? null : state.attachedDocument;
    let userPrompt = (text || "").trim();
    if (!userPrompt && attachedDoc) {
      userPrompt = "Please summarize this document and highlight the key points.";
    }
    if (!userPrompt || state.isSending) return;

    const displayContent = attachedDoc
      ? `📎 ${attachedDoc.filename}\n\n${userPrompt}`
      : userPrompt;
    const messageForApi = attachedDoc
      ? `[Attached Document: ${attachedDoc.filename} (${attachedDoc.file_type})]\n---\n${attachedDoc.content}\n---\n\nUser request: ${userPrompt}`
      : userPrompt;

    if (attachedDoc) {
      clearAttachedDocument();
    }

    state.isSending = true;
    $("sendChatBtn").disabled = true;
    setOrbState("thinking");

    const fromVoice = Boolean(options.fromVoice);
    const shouldSpeak = fromVoice || Boolean(state.settings.auto_speak);

    // Push user message locally
    const userMsg = { role: "user", content: displayContent, language: state.settings.language };
    state.messages.push(userMsg);
    const assistantPlaceholder = { role: "assistant", content: "", typing: true, model: state.settings.model };
    state.messages.push(assistantPlaceholder);
    renderMessages();

    const container = $("chatMessages");
    const lastRow = container.lastElementChild;
    const bubble = lastRow ? lastRow.querySelector(".msg-bubble") : null;

    if (fromVoice) {
      $("voiceAssistantCaption").textContent = "Thinking…";
    }

    try {
      const payload = {
        message: messageForApi,
        chat_id: state.currentChatId,
        model: state.settings.model,
        language: state.settings.language,
        temperature: Number(state.settings.temperature ?? 0.7),
      };

      const res = await fetch("/api/chat/stream", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (res.status === 401 && window.NovaAuth) {
        window.NovaAuth.handleUnauthorized();
        throw new Error("Your session expired. Please sign in again.");
      }

      if (!res.ok || !res.body) {
        const errBody = await res.json().catch(() => ({}));
        throw new Error(errBody.detail || `Server error (${res.status})`);
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let streamedText = "";
      let streamError = null;
      let usedModel = state.settings.model;
      let assistantId = null;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";

        for (const block of events) {
          const line = block.split("\n").find((l) => l.startsWith("data: "));
          if (!line) continue;
          let evt;
          try {
            evt = JSON.parse(line.slice(6));
          } catch {
            continue;
          }

          if (evt.type === "meta") {
            state.currentChatId = evt.chat_id;
            usedModel = evt.model || usedModel;
          } else if (evt.type === "token") {
            streamedText += evt.token;
            if (bubble) {
              const rendered = renderMarkdown(streamedText);
              bubble.innerHTML = rendered.html;
              container.scrollTop = container.scrollHeight;
            }
            if (fromVoice) {
              $("voiceAssistantCaption").textContent = streamedText;
            }
          } else if (evt.type === "done") {
            assistantId = evt.assistant_message_id;
            usedModel = evt.model || usedModel;
          } else if (evt.type === "error") {
            streamError = evt.detail || "Local model error.";
          }
        }
      }

      if (streamError) {
        throw new Error(streamError);
      }

      const finalText = streamedText.trim() || "No response received from Ollama.";
      assistantPlaceholder.typing = false;
      assistantPlaceholder.content = finalText;
      assistantPlaceholder.model = usedModel;
      assistantPlaceholder.id = assistantId;
      assistantPlaceholder.language = state.settings.language;

      state.lastAssistantReply = finalText;
      if (fromVoice) $("voiceAssistantCaption").textContent = finalText;

      renderMessages();
      loadHistory();

      if (shouldSpeak) {
        await speakText(finalText, state.settings.language);
      } else {
        setOrbState("idle");
      }
    } catch (err) {
      assistantPlaceholder.typing = false;
      assistantPlaceholder.error = true;
      assistantPlaceholder.content = `⚠️ ${err.message}\n\nTip: Make sure Ollama is running and you have pulled the model (ollama pull ${state.settings.model}).`;
      renderMessages();
      if (fromVoice) $("voiceAssistantCaption").textContent = err.message;
      showToast(err.message, "error", 5000);
      setOrbState("idle");
    } finally {
      state.isSending = false;
      $("sendChatBtn").disabled = false;
    }
  }

  async function regenerateLastResponse() {
    if (!state.currentChatId || state.isSending) return;
    state.isSending = true;
    setOrbState("thinking");

    const last = state.messages[state.messages.length - 1];
    if (last && last.role === "assistant") {
      state.messages.pop();
    }
    const placeholder = { role: "assistant", content: "", typing: true, model: state.settings.model };
    state.messages.push(placeholder);
    renderMessages();

    try {
      const data = await apiJson(`/api/history/${state.currentChatId}/regenerate`, {
        method: "POST",
        body: JSON.stringify({
          model: state.settings.model,
          language: state.settings.language,
          temperature: Number(state.settings.temperature ?? 0.7),
        }),
      });
      placeholder.typing = false;
      placeholder.content = data.reply;
      placeholder.model = data.model;
      placeholder.id = data.assistant_message_id;
      state.lastAssistantReply = data.reply;
      renderMessages();
      showToast("Response regenerated", "success", 2000);
      setOrbState("idle");
    } catch (err) {
      placeholder.typing = false;
      placeholder.error = true;
      placeholder.content = `⚠️ ${err.message}`;
      renderMessages();
      showToast(`Regenerate failed: ${err.message}`, "error");
      setOrbState("idle");
    } finally {
      state.isSending = false;
    }
  }

  // ---------- Local TTS (Piper) + Optional Browser Fallback ----------
  function setSpeakingUI(active, engineLabel = "Piper TTS") {
    state.isSpeaking = active;
    if (engineLabel) $("voiceEngineLabel").textContent = engineLabel;
    if (active) {
      setOrbState("speaking");
    } else if (state.orbState === "speaking") {
      setOrbState("idle");
    }
  }

  function stopSpeaking() {
    if (state.currentAudio) {
      state.currentAudio.pause();
      state.currentAudio.currentTime = 0;
      state.currentAudio = null;
    }
    if (state.currentAudioUrl) {
      URL.revokeObjectURL(state.currentAudioUrl);
      state.currentAudioUrl = null;
    }
    if (window.speechSynthesis) {
      window.speechSynthesis.cancel();
    }
    setSpeakingUI(false);
  }

  function stripMarkdownForSpeech(text) {
    return String(text || "")
      .replace(/```[\s\S]*?```/g, " Code snippet omitted. ")
      .replace(/`([^`]+)`/g, "$1")
      .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
      .replace(/[#*_~>|]+/g, " ")
      .replace(/\s+/g, " ")
      .trim()
      .slice(0, 2400);
  }

  function selectBestBrowserVoice(langTag) {
    if (!window.speechSynthesis) return null;
    const voices = window.speechSynthesis.getVoices() || [];
    if (!voices.length) return null;
    const prefix = (langTag || "en-US").split("-")[0].toLowerCase();
    const candidates = voices.filter((v) => (v.lang || "").toLowerCase().startsWith(prefix));
    if (!candidates.length) return null;
    const score = (v) => {
      const n = (v.name || "").toLowerCase();
      let s = 0;
      if (v.lang.toLowerCase() === langTag.toLowerCase()) s += 4;
      if (n.includes("natural") || n.includes("neural")) s += 10;
      if (n.includes("google") || n.includes("aria") || n.includes("jenny") || n.includes("neerja") || n.includes("swara") || n.includes("shruti")) s += 6;
      if (n.includes("microsoft")) s += 2;
      return s;
    };
    return candidates.sort((a, b) => score(b) - score(a))[0];
  }

  function speakWithBrowserFallback(text, lang) {
    if (!window.speechSynthesis) {
      showToast("No speech engine available in this browser.", "error");
      setSpeakingUI(false);
      return;
    }
    const clean = stripMarkdownForSpeech(text);
    const utter = new SpeechSynthesisUtterance(clean);
    const langTagMap = { en: "en-US", hi: "hi-IN", te: "te-IN" };
    const langTag = langTagMap[lang] || "en-US";
    utter.lang = langTag;
    const preferredVoice = selectBestBrowserVoice(langTag);
    if (preferredVoice) utter.voice = preferredVoice;
    utter.rate = Math.max(0.5, Math.min(2.0, Number(state.settings.speech_speed || 1.0)));
    utter.onstart = () => setSpeakingUI(true, preferredVoice ? "Natural Voice" : "Browser Voice");
    utter.onend = () => setSpeakingUI(false, preferredVoice ? "Natural Voice" : "Browser Voice");
    utter.onerror = () => setSpeakingUI(false, preferredVoice ? "Natural Voice" : "Browser Voice");
    window.speechSynthesis.speak(utter);
  }

  async function speakText(text, language = "en") {
    stopSpeaking();
    const chosenLang = language === "auto" ? "en" : language;

    try {
      const res = await fetch("/api/voice/speak", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: stripMarkdownForSpeech(text),
          voice: state.settings.voice,
          speed: Number(state.settings.speech_speed || 1.0),
          language: chosenLang,
        }),
      });

      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Piper TTS unavailable (${res.status})`);
      }

      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const audio = new Audio(url);
      state.currentAudio = audio;
      state.currentAudioUrl = url;

      setSpeakingUI(true, "Local Piper TTS");
      audio.onended = () => stopSpeaking();
      audio.onerror = () => stopSpeaking();
      await audio.play();
    } catch (err) {
      if (state.settings.browser_tts_fallback && window.speechSynthesis) {
        showToast("Piper voice not installed — using browser voice fallback", "info", 3200);
        speakWithBrowserFallback(text, chosenLang);
      } else {
        showToast(err.message, "error", 4500);
        setSpeakingUI(false);
      }
    }
  }

  // ---------- Voice Recording (Whisper STT) ----------
  function pickAudioMimeType() {
    const candidates = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
    return candidates.find((m) => MediaRecorder.isTypeSupported && MediaRecorder.isTypeSupported(m)) || "";
  }

  async function startRecording(mode) {
    if (state.recordingMode) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showToast("Microphone access is not supported in this browser.", "error");
      return;
    }

    stopSpeaking();

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      state.audioStream = stream;
      state.audioChunks = [];
      state.recordingMode = mode;

      // Connect live audio analyser for waveform canvas
      try {
        const AudioCtx = window.AudioContext || window.webkitAudioContext;
        state.audioContext = new AudioCtx();
        const source = state.audioContext.createMediaStreamSource(stream);
        state.analyser = state.audioContext.createAnalyser();
        state.analyser.fftSize = 256;
        source.connect(state.analyser);
      } catch {
        state.analyser = null;
      }

      const mimeType = pickAudioMimeType();
      const recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      state.mediaRecorder = recorder;

      // Capture live browser speech recognition alongside recording as a seamless fallback
      state._liveTranscript = "";
      state._speechRec = null;
      const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (SpeechRec) {
        try {
          const rec = new SpeechRec();
          const recLangMap = { en: "en-US", hi: "hi-IN", te: "te-IN", auto: "en-US" };
          rec.lang = recLangMap[state.settings.language] || "en-US";
          rec.continuous = true;
          rec.interimResults = true;
          rec.onresult = (ev) => {
            let text = "";
            for (let i = 0; i < ev.results.length; i++) {
              text += ev.results[i][0].transcript + " ";
            }
            const nextText = text.trim();
            if (nextText && nextText !== state._liveTranscript) {
              state._liveTranscript = nextText;
              state._speechActive = true;
              clearTimeout(state._speechPulseTimer);
              state._speechPulseTimer = setTimeout(() => { state._speechActive = false; }, 350);
            }
            if (mode === "voice" && state._liveTranscript) {
              $("voiceUserTranscript").textContent = state._liveTranscript;
            }
          };
          rec.onerror = () => {};
          rec.start();
          state._speechRec = rec;
        } catch {
          state._speechRec = null;
        }
      }

      recorder.ondataavailable = (e) => {
        if (e.data && e.data.size > 0) state.audioChunks.push(e.data);
      };

      recorder.onstop = async () => {
        const usedMode = state.recordingMode;
        const cancelled = state._cancelNextRecording;
        const fallbackTranscript = (state._liveTranscript || "").trim();
        state._cancelNextRecording = false;
        state._liveTranscript = "";
        cleanupAudioStream();
        updateRecordingUI(null);

        if (cancelled || !state.audioChunks.length) {
          setOrbState("idle");
          return;
        }

        const ext = (mimeType || "audio/webm").includes("ogg") ? "ogg" : (mimeType || "").includes("mp4") ? "m4a" : "webm";
        const blob = new Blob(state.audioChunks, { type: mimeType || "audio/webm" });
        await transcribeAndHandle(blob, ext, usedMode, fallbackTranscript);
      };

      recorder.start();
      updateRecordingUI(mode);
      setOrbState("listening", "Listening… speak now");
      if (mode === "voice") startWaveformLoop();
      startAutoSilenceDetector(mode);
    } catch (err) {
      cleanupAudioStream();
      showToast(`Microphone error: ${err.message}`, "error");
      setOrbState("idle");
    }
  }

  function startAutoSilenceDetector(mode) {
    stopAutoSilenceDetector();
    if (!state.analyser) return;

    const buffer = new Uint8Array(state.analyser.fftSize);
    const startedAt = performance.now();
    let hasSpoken = false;
    let firstSpeechAt = 0;
    let lastSpeechAt = startedAt;
    let noiseFloor = 0.01;
    let calibratedSamples = 0;

    const SILENCE_MS = 1400;      // Auto-send after 1.4s pause once user finishes speaking
    const MIN_SPEECH_MS = 280;    // Ignore tiny clicks/bumps
    const NO_SPEECH_TIMEOUT = 12000;

    const updateStatus = (text) => {
      if (mode === "voice") {
        $("voiceStateText").textContent = text;
        $("voiceHintText").textContent = text;
      } else {
        const lbl = $("chatRecordingLabel");
        if (lbl) lbl.textContent = text;
      }
    };

    state._vadTimer = setInterval(() => {
      if (!state.analyser || !state.mediaRecorder || state.mediaRecorder.state !== "recording") {
        stopAutoSilenceDetector();
        return;
      }

      state.analyser.getByteTimeDomainData(buffer);
      let sumSquares = 0;
      for (let i = 0; i < buffer.length; i++) {
        const sample = (buffer[i] - 128) / 128;
        sumSquares += sample * sample;
      }
      const rms = Math.sqrt(sumSquares / buffer.length);
      const now = performance.now();

      // Quick baseline ambient noise calibration during first ~300ms
      if (!hasSpoken && calibratedSamples < 5) {
        noiseFloor = Math.max(noiseFloor, rms);
        calibratedSamples++;
      }

      const speechThreshold = Math.max(0.028, Math.min(0.12, noiseFloor * 2.2));
      const speechDetected = rms >= speechThreshold || Boolean(state._speechActive);

      if (speechDetected) {
        if (!hasSpoken) {
          hasSpoken = true;
          firstSpeechAt = now;
          updateStatus("Hearing you… keep speaking");
        }
        lastSpeechAt = now;
      } else if (hasSpoken) {
        const spokenDuration = lastSpeechAt - firstSpeechAt;
        const silentFor = now - lastSpeechAt;
        if (spokenDuration >= MIN_SPEECH_MS && silentFor >= SILENCE_MS) {
          updateStatus("Got it! Generating answer…");
          stopAutoSilenceDetector();
          stopRecording(false);
          return;
        }
      } else if (now - startedAt >= NO_SPEECH_TIMEOUT) {
        stopAutoSilenceDetector();
        showToast("Didn't hear any speech — tap the mic to try again.", "info", 2800);
        stopRecording(true);
      }
    }, 60);
  }

  function stopAutoSilenceDetector() {
    if (state._vadTimer) {
      clearInterval(state._vadTimer);
      state._vadTimer = null;
    }
    state._speechActive = false;
  }

  function stopRecording(cancel = false) {
    state._cancelNextRecording = cancel;
    if (state.mediaRecorder && state.mediaRecorder.state !== "inactive") {
      state.mediaRecorder.stop();
    } else {
      cleanupAudioStream();
      updateRecordingUI(null);
      setOrbState("idle");
    }
  }

  function cleanupAudioStream() {
    stopAutoSilenceDetector();
    if (state._speechPulseTimer) {
      clearTimeout(state._speechPulseTimer);
      state._speechPulseTimer = null;
    }
    if (state._speechRec) {
      try { state._speechRec.stop(); } catch {}
      state._speechRec = null;
    }
    if (state.audioStream) {
      state.audioStream.getTracks().forEach((t) => t.stop());
      state.audioStream = null;
    }
    if (state.audioContext) {
      state.audioContext.close().catch(() => {});
      state.audioContext = null;
    }
    state.analyser = null;
    state.mediaRecorder = null;
    state.recordingMode = null;
  }

  function updateRecordingUI(mode) {
    $("chatMicBtn").classList.toggle("recording", mode === "chat");
    $("chatRecordingBanner").classList.toggle("hidden", mode !== "chat");
    $("voiceMasterMicBtn").classList.toggle("recording", mode === "voice");
    if (mode === "chat") {
      $("chatRecordingLabel").textContent = "Listening… speak now (auto-sends when you pause)";
    }
    if (mode === "voice") {
      $("voiceHintText").textContent = "Listening… just speak, NOVA will answer automatically when you pause";
    } else {
      $("voiceHintText").textContent = "Tap the glowing microphone once — speak and NOVA answers automatically";
    }
  }

  async function transcribeAndHandle(blob, ext, mode, fallbackTranscript = "") {
    setOrbState("thinking", "Transcribing…");
    if (mode === "voice") {
      $("voiceUserTranscript").textContent = fallbackTranscript || "Transcribing your speech…";
    }

    const formData = new FormData();
    formData.append("audio", blob, `nova_recording.${ext}`);
    formData.append("language", state.settings.language || "auto");

    let transcript = "";
    let serverErrMsg = "";
    try {
      const res = await fetch("/api/voice/transcribe", {
        method: "POST",
        credentials: "same-origin",
        body: formData,
      });
      if (res.status === 401 && window.NovaAuth) {
        window.NovaAuth.handleUnauthorized();
        return;
      }
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        throw new Error(data.detail || `Transcription failed (${res.status})`);
      }
      transcript = (data.text || "").trim();
    } catch (err) {
      serverErrMsg = err.message;
    }

    // Seamless fallback to live browser transcript if server Whisper failed or returned blank
    if (!transcript && fallbackTranscript) {
      transcript = fallbackTranscript;
    }

    try {
      if (!transcript) {
        if (serverErrMsg) throw new Error(serverErrMsg);
        showToast("No speech detected. Try speaking a bit closer to the microphone.", "info");
        if (mode === "voice") $("voiceUserTranscript").textContent = "No speech detected. Please try again.";
        setOrbState("idle");
        return;
      }

      if (mode === "voice") {
        $("voiceUserTranscript").textContent = transcript;
        await sendMessage(transcript, { fromVoice: true });
      } else {
        const input = $("chatInput");
        input.value = transcript;
        autoResizeTextarea(input);
        await sendMessage(transcript, { fromVoice: true });
        input.value = "";
        autoResizeTextarea(input);
      }
    } catch (err) {
      showToast(err.message, "error", 5000);
      if (mode === "voice") $("voiceUserTranscript").textContent = `Error: ${err.message}`;
      setOrbState("idle");
    }
  }

  // ---------- Waveform Canvas ----------
  function startWaveformLoop() {
    if (state.waveformRaf) return;
    const canvas = $("voiceWaveformCanvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");

    let phase = 0;
    const render = () => {
      if (state.currentPage !== "voice") {
        state.waveformRaf = null;
        return;
      }
      const w = canvas.width;
      const h = canvas.height;
      ctx.clearRect(0, 0, w, h);

      const grad = ctx.createLinearGradient(0, 0, w, 0);
      if (state.orbState === "listening") {
        grad.addColorStop(0, "#fb7185");
        grad.addColorStop(0.5, "#a855f7");
        grad.addColorStop(1, "#38bdf8");
      } else if (state.orbState === "speaking") {
        grad.addColorStop(0, "#22d3ee");
        grad.addColorStop(0.5, "#6366f1");
        grad.addColorStop(1, "#c084fc");
      } else {
        grad.addColorStop(0, "rgba(56,189,248,0.65)");
        grad.addColorStop(0.5, "rgba(99,102,241,0.8)");
        grad.addColorStop(1, "rgba(168,85,247,0.65)");
      }

      ctx.strokeStyle = grad;
      ctx.lineWidth = 3;
      ctx.lineCap = "round";

      if (state.analyser && state.recordingMode === "voice") {
        const bufferLen = state.analyser.frequencyBinCount;
        const data = new Uint8Array(bufferLen);
        state.analyser.getByteFrequencyData(data);
        const bars = 56;
        const step = w / bars;
        ctx.fillStyle = grad;
        for (let i = 0; i < bars; i++) {
          const val = data[Math.floor((i / bars) * bufferLen)] / 255;
          const barH = Math.max(6, val * (h - 18));
          const x = i * step + step * 0.25;
          const y = (h - barH) / 2;
          ctx.beginPath();
          ctx.roundRect(x, y, Math.max(3, step * 0.45), barH, 4);
          ctx.fill();
        }
      } else {
        const amp = state.orbState === "speaking" ? 28 : state.orbState === "thinking" ? 18 : 7;
        const freq = state.orbState === "speaking" ? 0.032 : 0.018;
        ctx.beginPath();
        for (let x = 0; x <= w; x += 4) {
          const env = Math.sin((x / w) * Math.PI);
          const y = h / 2 + Math.sin(x * freq + phase) * amp * env + Math.sin(x * freq * 1.9 - phase * 1.3) * (amp * 0.35) * env;
          if (x === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      }

      phase += state.orbState === "speaking" ? 0.16 : state.orbState === "thinking" ? 0.12 : 0.05;
      state.waveformRaf = requestAnimationFrame(render);
    };
    state.waveformRaf = requestAnimationFrame(render);
  }

  function autoResizeTextarea(el) {
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 160)}px`;
  }

  // ---------- Event Bindings ----------
  function bindEvents() {
    // Navigation
    document.querySelectorAll("[data-page]").forEach((btn) => {
      btn.addEventListener("click", () => navigateTo(btn.dataset.page));
    });
    document.querySelectorAll("[data-nav]").forEach((el) => {
      el.addEventListener("click", (e) => {
        e.preventDefault();
        navigateTo(el.dataset.nav);
      });
    });
    $("viewAllHistoryBtn").addEventListener("click", () => navigateTo("history"));

    // Mobile Sidebar
    $("openSidebarBtn").addEventListener("click", () => {
      $("sidebar").classList.add("open");
      $("sidebarBackdrop").classList.add("open");
    });
    const closeSidebar = () => {
      $("sidebar").classList.remove("open");
      $("sidebarBackdrop").classList.remove("open");
    };
    $("closeSidebarBtn").addEventListener("click", closeSidebar);
    $("sidebarBackdrop").addEventListener("click", closeSidebar);

    // New Chat
    $("newChatBtn").addEventListener("click", startNewChat);
    $("historyNewChatBtn").addEventListener("click", startNewChat);

    // Sidebar status refresh
    $("sidebarStatusCard").addEventListener("click", () => {
      refreshHealth();
      showToast("Status refreshed", "info", 1600);
    });

    // Language pills
    document.querySelectorAll(".lang-pill").forEach((pill) => {
      pill.addEventListener("click", async () => {
        const lang = pill.dataset.lang;
        applyLanguageUI(lang);
        try {
          await apiJson("/api/settings", {
            method: "PUT",
            body: JSON.stringify({ language: lang }),
          });
        } catch {
          // ignore
        }
      });
    });

    // Starter prompt cards
    document.querySelectorAll(".starter-card").forEach((card) => {
      card.addEventListener("click", () => {
        const prompt = card.dataset.prompt;
        sendMessage(prompt);
      });
    });

    // Chat input
    const chatInput = $("chatInput");
    chatInput.addEventListener("input", () => autoResizeTextarea(chatInput));
    chatInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        const text = chatInput.value;
        chatInput.value = "";
        autoResizeTextarea(chatInput);
        sendMessage(text);
      }
    });
    $("sendChatBtn").addEventListener("click", () => {
      const text = chatInput.value;
      chatInput.value = "";
      autoResizeTextarea(chatInput);
      sendMessage(text);
    });

    // Document upload button
    $("uploadDocBtn").addEventListener("click", () => $("documentFileInput").click());
    $("documentFileInput").addEventListener("change", (e) => {
      const file = e.target.files && e.target.files[0];
      if (file) handleDocumentUpload(file);
    });
    $("removeDocBtn").addEventListener("click", clearAttachedDocument);

    // Chat microphone
    $("chatMicBtn").addEventListener("click", () => {
      if (state.recordingMode === "chat") stopRecording(false);
      else startRecording("chat");
    });
    $("chatStopRecBtn").addEventListener("click", () => stopRecording(false));
    $("chatCancelRecBtn").addEventListener("click", () => stopRecording(true));

    // Voice Studio Controls
    $("voiceMasterMicBtn").addEventListener("click", () => {
      if (state.recordingMode === "voice") stopRecording(false);
      else startRecording("voice");
    });

    // History search & clear
    let searchTimer = null;
    $("historySearchInput").addEventListener("input", (e) => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => loadHistory(e.target.value.trim()), 200);
    });
    $("historyClearAllBtn").addEventListener("click", confirmClearAllHistory);

    // Settings
    $("settingTempRange").addEventListener("input", (e) => {
      $("settingTempValue").textContent = Number(e.target.value).toFixed(1);
    });
    $("settingSpeedRange").addEventListener("input", (e) => {
      $("settingSpeedValue").textContent = `${Number(e.target.value).toFixed(2).replace(/\.00$/, ".0")}x`;
    });
    document.querySelectorAll(".theme-swatch").forEach((btn) => {
      btn.addEventListener("click", () => applyTheme(btn.dataset.themeChoice));
    });
    $("saveSettingsBtn").addEventListener("click", () => saveSettings(true));
    $("testVoiceBtn").addEventListener("click", () => {
      const samples = {
        en: "Hello! I am NOVA AI, your local personal voice assistant.",
        hi: "नमस्ते! मैं नोवा एआई हूँ, आपका लोकल वॉइस असिस्टेंट।",
        te: "నమస్కారం! నేను నోవా ఏఐ, మీ లోకల్ వాయిస్ అసిస్టెంట్.",
      };
      const lang = $("settingLanguageSelect").value === "auto" ? "en" : $("settingLanguageSelect").value;
      speakText(samples[lang] || samples.en, lang);
    });
    $("settingsClearHistoryBtn").addEventListener("click", confirmClearAllHistory);
    $("refreshHealthBtn").addEventListener("click", () => {
      refreshHealth();
      loadModelsAndVoices();
      showToast("Diagnostics refreshed", "info", 1800);
    });

    // Rename Modal
    $("cancelRenameBtn").addEventListener("click", () => $("renameModal").classList.add("hidden"));
    $("confirmRenameBtn").addEventListener("click", confirmRename);
    $("renameInput").addEventListener("keydown", (e) => {
      if (e.key === "Enter") confirmRename();
    });

    // Confirm Modal
    $("cancelConfirmBtn").addEventListener("click", () => {
      state.confirmCallback = null;
      $("confirmModal").classList.add("hidden");
    });
    $("acceptConfirmBtn").addEventListener("click", async () => {
      const cb = state.confirmCallback;
      state.confirmCallback = null;
      $("confirmModal").classList.add("hidden");
      if (cb) await cb();
    });
  }

  // ---------- Init ----------
  let dashboardBooted = false;
  let healthIntervalId = null;

  async function bootDashboard() {
    if (!dashboardBooted) {
      dashboardBooted = true;
      bindEvents();
    }
    await loadSettings();
    await Promise.all([refreshHealth(), loadHistory(), loadModelsAndVoices()]);
    startWaveformLoop();
    if (!healthIntervalId) {
      healthIntervalId = setInterval(refreshHealth, 30000);
    }
  }

  function resetDashboardOnLogout() {
    stopSpeaking();
    state.currentChatId = null;
    state.conversations = [];
    state.messages = [];
    state.lastAssistantReply = "";
    renderMessages();
    renderSidebarRecent();
    if (healthIntervalId) {
      clearInterval(healthIntervalId);
      healthIntervalId = null;
    }
  }

  async function init() {
    if (window.NovaAuth) {
      await window.NovaAuth.init({
        onAuthenticated: () => bootDashboard(),
        onLoggedOut: () => resetDashboardOnLogout(),
      });
    } else {
      await bootDashboard();
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();
