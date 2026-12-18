/* PolicyLens workbench. Plain JS, no build step.
   A run = one document + the questions asked about it. Runs are kept in this browser. */
(() => {
  "use strict";

  const SAMPLE = {
    file: "/static/samples/sample-health-policy.pdf",
    name: "sample-health-policy.pdf",
    questions: [
      "What is the grace period for premium payment?",
      "How long is the waiting period for pre-existing diseases?",
      "Is maternity covered, and on what conditions?",
      "Is there a cap on room rent?",
    ],
  };
  const GENERIC_QUESTIONS = [
    "What does this document cover?",
    "What are the main exclusions?",
    "What are the waiting periods?",
    "How do I make a claim?",
  ];
  // Question packs: one click asks every question in the pack.
  const PACKS = [
    { icon: "i-med", name: "Hospitalisation and limits", questions: [
      "Is there a cap on room rent?", "What are the limits on ICU charges?",
      "Are pre and post hospitalisation expenses covered, and for how many days?",
      "Is day care treatment covered?", "Is ambulance cover included, and up to what amount?"] },
    { icon: "i-clock", name: "Waiting periods", questions: [
      "What is the initial waiting period?", "What is the waiting period for pre-existing diseases?",
      "Which illnesses have a specific waiting period?", "What is the waiting period for maternity?"] },
    { icon: "i-shield", name: "Exclusions and claims", questions: [
      "What are the main exclusions?", "How do I make a cashless claim?",
      "What is the deadline for submitting reimbursement documents?", "How long does claim settlement take?"] },
    { icon: "i-gavel", name: "Contract liability and exit", questions: [
      "What is the limitation of liability?", "How can either party terminate the agreement?",
      "What notice period is required for termination?", "Are there penalties for ending early?"] },
  ];
  const NOT_FOUND = "The document does not contain enough information to answer this question.";
  const STOP = new Set("a an and are as at be by can do does for from has have how if in is it its of on or the this that to under what when where which who will with within any there their your you yes not".split(" "));
  const MAX_CHATS = 30;

  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const icon = (id, size = 18) => `<svg width="${size}" height="${size}" aria-hidden="true"><use href="#${id}"/></svg>`;
  const store = {
    get(k, d) { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch { return d; } },
    set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); return true; } catch { return false; } },
  };

  let limits = { mb: 25, questions: 50 };
  let chats = store.get("pl-chats", []);
  let current = null;
  const files = new Map();       // run id -> File (kept only while the page is open)
  let busy = false;
  let filter = "all";

  /* ------------------------------------------------------------ helpers */
  function toast(msg) {
    const t = $("toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(toast._t);
    toast._t = setTimeout(() => t.classList.remove("show"), 2400);
  }
  async function copy(text, label = "Copied") {
    try { await navigator.clipboard.writeText(text); toast(label); }
    catch { toast("Couldn't copy. Select the text and copy it manually."); }
  }
  function download(name, text, type) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([text], { type }));
    a.download = name;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }
  const uid = () => Date.now().toString(36) + Math.random().toString(36).slice(2, 7);
  const authHeaders = () => {
    const t = $("token").value.trim();
    return t ? { Authorization: "Bearer " + t } : {};
  };
  const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;

  function save() {
    const list = chats.filter((c) => c.messages.length || c.doc).slice(0, MAX_CHATS);
    while (!store.set("pl-chats", list) && list.length > 1) list.pop(); // storage full: drop oldest
    chats = list.concat(chats.filter((c) => !c.messages.length && !c.doc));
  }

  /* ------------------------------------------------------------ theme */
  function effectiveTheme() {
    return document.documentElement.dataset.theme || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  }
  function paintThemeIcon() {
    $("themeIcon").setAttribute("href", effectiveTheme() === "dark" ? "#i-sun" : "#i-moon");
  }
  $("themeBtn").onclick = () => {
    const next = effectiveTheme() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    store.set("pl-theme", next);
    paintThemeIcon();
  };
  paintThemeIcon();

  /* ------------------------------------------------------------ server status */
  (window.plHealth || Promise.resolve(null)).then((h) => {
    if (!h) return;
    if (h.max_document_mb) limits.mb = h.max_document_mb;
    if (h.max_questions) limits.questions = h.max_questions;
    $("ver").textContent = `v${h.version}`;
    updateComposer();
    if (h.auth_required && !$("token").value) toggleToken(true);
    if (h.status !== "ok" && h.problems?.length) {
      if (sessionStorage.getItem("pl-hide-setup") === h.problems.join()) return;
      const n = $("setupNotice");
      n.innerHTML = `${icon("i-warn", 20)}<div><strong>The server isn't fully set up</strong>${h.problems.map(esc).join("<br>")}</div>
        <button type="button" class="wb-iconbtn dismiss" aria-label="Hide this message">${icon("i-x", 18)}</button>`;
      n.querySelector(".dismiss").onclick = () => { n.hidden = true; try { sessionStorage.setItem("pl-hide-setup", h.problems.join()); } catch {} };
      n.hidden = false;
    }
    if (current && !current.messages.length) renderThread();
  });

  /* ------------------------------------------------------------ token */
  $("token").value = store.get("pl-token", "");
  function toggleToken(open) {
    const p = $("tokenPanel");
    p.hidden = open === undefined ? !p.hidden : !open;
    $("tokenBtn").setAttribute("aria-expanded", String(!p.hidden));
    if (!p.hidden) $("token").focus();
  }
  $("tokenBtn").onclick = () => { toggleToken(); closeSide(); };
  $("tokenSave").onclick = () => { store.set("pl-token", $("token").value.trim()); toggleToken(false); toast("Token saved"); };
  $("token").addEventListener("keydown", (e) => { if (e.key === "Enter") $("tokenSave").click(); });

  /* ------------------------------------------------------------ sidebar */
  function runMeta(c) {
    const answers = c.messages.filter((m) => m.role === "bot").length;
    if (!answers) return c.doc ? "No questions yet" : "";
    const parts = [plural(answers, "answer", "answers")];
    if (c.lastMs != null) parts.push(`${(c.lastMs / 1000).toFixed(1)} s`);
    return parts.join(", ");
  }
  function renderList() {
    const saved = chats.filter((c) => c.messages.length || c.doc);
    $("chatListEmpty").hidden = saved.length > 0;
    $("clearAll").hidden = saved.length === 0;
    $("chatList").innerHTML = saved.map((c) => `
      <li class="wb-run" ${current && c.id === current.id ? 'aria-current="true"' : ""}>
        <button type="button" class="open" data-open="${c.id}">
          <span class="wb-run-title">${esc(c.doc?.name || c.title || "New run")}</span>
          <span class="wb-mono wb-run-meta">${esc(runMeta(c) || "No document yet")}</span>
        </button>
        <button type="button" class="wb-run-del" data-del="${c.id}" aria-label="Delete this run">${icon("i-x", 16)}</button>
      </li>`).join("");
  }
  $("chatList").addEventListener("click", (e) => {
    const open = e.target.closest("[data-open]");
    const del = e.target.closest("[data-del]");
    if (del) {
      const id = del.dataset.del;
      chats = chats.filter((c) => c.id !== id);
      files.delete(id);
      save();
      if (current?.id === id) newChat(); else renderList();
      toast("Run deleted");
    } else if (open) {
      openChat(open.dataset.open);
      closeSide();
    }
  });

  // "Clear history" asks for a second click instead of a browser dialog.
  $("clearAll").addEventListener("click", (e) => {
    const b = e.currentTarget;
    if (!b.classList.contains("confirm")) {
      b.classList.add("confirm");
      b.textContent = "Click again to delete all runs";
      clearTimeout(b._t);
      b._t = setTimeout(() => { b.classList.remove("confirm"); b.textContent = "Clear history"; }, 4000);
      return;
    }
    chats = [];
    files.clear();
    store.set("pl-chats", []);
    store.set("pl-draft", "");
    b.classList.remove("confirm");
    b.textContent = "Clear history";
    newChat();
    toast("History cleared");
  });

  $("packs").innerHTML = PACKS.map((p, i) => `<button type="button" class="wb-sidelink" data-pack="${i}">${icon(p.icon, 20)}${esc(p.name)}</button>`).join("");
  $("packs").addEventListener("click", (e) => {
    const b = e.target.closest("[data-pack]");
    if (!b) return;
    closeSide();
    if (!current.doc) { toast("Add a document first, then pick a question pack."); return; }
    ask(PACKS[+b.dataset.pack].questions);
  });

  // Mobile drawer
  const openSide = () => { $("shell").classList.add("side-open"); $("scrim").hidden = false; $("menuBtn").setAttribute("aria-expanded", "true"); };
  const closeSide = () => { $("shell").classList.remove("side-open"); $("scrim").hidden = true; $("menuBtn").setAttribute("aria-expanded", "false"); };
  $("menuBtn").onclick = openSide;
  $("sideClose").onclick = closeSide;
  $("scrim").onclick = closeSide;

  /* ------------------------------------------------------------ runs */
  function newChat() {
    current = { id: uid(), title: "", doc: null, messages: [], updated: Date.now() };
    chats.unshift(current);
    filter = "all";
    render();
    $("input").focus();
  }
  $("newChat").onclick = () => { newChat(); closeSide(); };
  $("changeDoc").onclick = (e) => { e.stopPropagation(); toggleMenu(true); };

  function openChat(id) {
    const c = chats.find((x) => x.id === id);
    if (!c) return;
    chats = chats.filter((x) => x === c || x.messages.length || x.doc);
    current = c;
    filter = "all";
    render();
  }

  function touch() {
    current.updated = Date.now();
    chats = [current, ...chats.filter((c) => c !== current)];
    save();
    renderList();
  }

  /* ------------------------------------------------------------ rendering */
  function render() {
    renderHead();
    renderThread();
    renderSuggestions();
    renderList();
    updateComposer();
  }

  function renderHead() {
    const d = current.doc;
    $("docChip").hidden = !d;
    $("changeDoc").hidden = !d;
    if (d) {
      $("docName").textContent = d.name;
      $("docMeta").textContent = plural(d.pages, "page", "pages");
    }
  }

  const bots = () => current.messages.filter((m) => m.role === "bot");
  const confOf = (a) => (a.answer.trim() === NOT_FOUND ? "missing" : a.confidence || "medium");

  function renderThread() {
    const t = $("thread");
    const hasAnswers = bots().length > 0;
    if (!current.doc && !current.messages.length) {
      t.innerHTML = welcomeHtml();
    } else if (!hasAnswers && !current.messages.some((m) => m.role === "thinking" || m.role === "error")) {
      t.innerHTML = readyHtml() + current.messages.filter((m) => m.role === "warn" || m.role === "error").map(itemHtml).join("");
    } else {
      let n = 0;
      t.innerHTML = (hasAnswers ? toolbarHtml() : "") + `<div class="wb-items">${current.messages.map((m, i) => {
        if (m.role === "bot") { n++; return botHtml(m, i, n); }
        return itemHtml(m, i);
      }).join("")}</div>`;
    }
    wireThread(t);
  }

  function welcomeHtml() {
    return `
      <section class="wb-hero">
        <div>
          <h1>Ask your policy anything.</h1>
          <p class="lede">Add an insurance policy, contract, HR handbook or email, then ask questions in plain words. Every answer shows the exact clause and page it came from, so you can check it.</p>
        </div>
        <div class="wb-cards">
          <button type="button" class="wb-card" data-start="upload">${icon("i-upload", 28)}<strong>Upload a file</strong><span>PDF, Word, email or text, up to ${limits.mb} MB</span></button>
          <button type="button" class="wb-card" data-start="link">${icon("i-link", 28)}<strong>Paste a link</strong><span>A direct link to the document file</span></button>
          <button type="button" class="wb-card" data-start="sample">${icon("i-book", 28)}<strong>Try the sample policy</strong><span>A fictional 3-page health policy with suggested questions</span></button>
        </div>
        <div class="wb-hero-foot">
          <span>You can also drop a file anywhere on this page.</span>
          <div class="wb-chips"><span class="wb-mono">Try asking:</span>
            <button type="button" class="wb-chip" data-try="Is maternity covered, and on what conditions?">Is maternity covered?</button>
            <button type="button" class="wb-chip" data-try="Which illnesses have a specific waiting period?">Cataract waiting period?</button>
          </div>
        </div>
        <ol class="wb-how">
          <li><b>1. Add a document</b><p>Upload it or paste a link. It's read once and kept ready for follow-up questions.</p></li>
          <li><b>2. Ask in your own words</b><p>One question per line, or pick a question pack in the sidebar.</p></li>
          <li><b>3. Check the source</b><p>Each answer cites the clause and page, with the answering sentence highlighted.</p></li>
        </ol>
      </section>`;
  }

  function readyHtml() {
    const d = current.doc;
    return `
      <section class="wb-ready">
        <h1>What would you like to know?</h1>
        <p>Ask about <b>${esc(d.name)}</b> in the box below, or use a suggestion or a question pack.</p>
        <div class="wb-docfacts">
          <div class="wb-fact"><b>${d.pages}</b><span>${d.pages === 1 ? "page" : "pages"} read</span></div>
          ${d.chunks ? `<div class="wb-fact"><b>${d.chunks}</b><span>passages indexed</span></div>` : ""}
          <div class="wb-fact"><b>${limits.questions}</b><span>questions per run, max</span></div>
        </div>
      </section>`;
  }

  function toolbarHtml() {
    const counts = { all: 0, high: 0, medium: 0, low: 0, missing: 0 };
    bots().forEach((m) => { counts.all++; counts[confOf(m.answer)]++; });
    const btn = (key, label) => (key === "all" || counts[key])
      ? `<button type="button" class="wb-filter" data-filter="${key}" aria-pressed="${filter === key}">${label} (${counts[key]})</button>` : "";
    return `
      <div class="wb-toolbar">
        <div class="wb-filters" role="group" aria-label="Filter answers by confidence">
          ${btn("all", "All")}${btn("high", "High")}${btn("medium", "Medium")}${btn("low", "Low")}${btn("missing", "Not in document")}
        </div>
        <div class="wb-exports">
          <button type="button" class="wb-btn wb-btn-sm" id="copyAll">${icon("i-copy", 16)}Copy all</button>
          <button type="button" class="wb-btn wb-btn-sm" id="dlReport">Markdown</button>
          <button type="button" class="wb-btn wb-btn-sm" id="dlJson">JSON</button>
        </div>
      </div>`;
  }

  function itemHtml(m, i) {
    if (m.role === "user") return "";
    if (m.role === "note") return `<div class="wb-note"><span>${m.html}</span></div>`;
    if (m.role === "warn") return `<div class="wb-alert wb-alert-warn">${icon("i-warn", 20)}<div><strong>Answers may be less accurate</strong>${esc(m.text)}</div></div>`;
    if (m.role === "thinking") return workingHtml(m);
    if (m.role === "error") {
      const parts = String(m.text).split(" | ");
      return `<div class="wb-alert wb-alert-error" role="alert">${icon("i-warn", 20)}<div>
        <strong>${esc(m.title || "Something went wrong")}</strong>${esc(parts[0])}
        ${parts.length > 1 ? `<ul>${parts.slice(1).map((p) => `<li>${esc(p)}</li>`).join("")}</ul>` : ""}
        ${m.retry?.questions ? `<ul>${m.retry.questions.map((q) => `<li>${esc(q)}</li>`).join("")}</ul>` : ""}
        ${m.retry ? `<button type="button" class="wb-btn wb-btn-sm" data-retry="${i}">Try again</button>` : ""}
        ${m.reattach ? `<button type="button" class="wb-btn wb-btn-sm" data-reattach="1">Attach the file again</button>` : ""}
      </div></div>`;
    }
    return "";
  }

  function workingHtml(m) {
    const qs = m.questions || [];
    const reading = m.stage === "reading";
    return `
      <section class="wb-working" aria-busy="true">
        <div class="wb-working-head">
          <h2>${esc(reading ? `Reading ${m.name}` : `Finding ${plural(qs.length, "answer", "answers")}`)}</h2>
          <span class="wb-mono" id="thinkTime">0 s</span>
        </div>
        <div class="wb-progress" role="progressbar" aria-label="Working"></div>
        <ul class="wb-steps">
          ${reading ? `
            <li class="active">${icon("i-dot", 20)}Extracting text and page numbers</li>
            <li>${icon("i-dot", 20)}Indexing passages for search</li>` : `
            <li class="done">${icon("i-check", 20)}Document ready (${plural(current.doc.pages, "page", "pages")})</li>
            <li class="active">${icon("i-dot", 20)}Matching clauses and writing answers with citations</li>`}
        </ul>
        ${qs.length ? `<ol class="wb-qlist">${qs.map((q) => `<li>${esc(q)}</li>`).join("")}</ol>` : ""}
        <p class="wb-mono" id="thinkHint" hidden></p>
      </section>`;
  }

  /* ---- answers */
  const isCited = (c) => c.cited ?? !(c.explanation || "").startsWith("Retrieved by hybrid search");
  const confLabel = { high: "High confidence", medium: "Medium confidence", low: "Low confidence", missing: "Not in document" };
  const confIcon = { high: "i-check", medium: "i-info", low: "i-warn", missing: "i-help" };

  function terms(text) {
    return new Set((text.toLowerCase().match(/[a-z0-9]+(?:[.'][a-z0-9]+)*/g) || []).filter((t) => t.length > 2 && !STOP.has(t)));
  }
  // Mark the one or two sentences of a passage that share the most words with the answer.
  function highlightClause(text, answer, question) {
    const want = terms(answer + " " + question);
    const sentences = text.split(/(?<=[.!?;]["')\]]*\s)/);
    const scored = sentences.map((s) => {
      const t = terms(s); let hit = 0;
      t.forEach((w) => { if (want.has(w)) hit++; });
      return hit / Math.sqrt(Math.max(t.size, 4));
    });
    const best = Math.max(...scored);
    if (best < 0.5) return { html: esc(text), marked: false };
    const keep = new Set(scored.map((s, i) => [s, i]).filter(([s]) => s >= best * 0.8).sort((a, b) => b[0] - a[0]).slice(0, 2).map(([, i]) => i));
    return { html: sentences.map((s, i) => (keep.has(i) ? `<mark>${esc(s.trimEnd())}</mark>${s.match(/\s*$/)[0]}` : esc(s))).join(""), marked: true };
  }

  function quoteHtml(c, a, q, cited) {
    const h = cited ? highlightClause(c.text, a.answer, q) : { html: esc(c.text) };
    const long = c.text.length > 700;
    return `
      <div class="wb-quote${cited ? "" : " more"}${long ? " wb-quote-clamp" : ""}">
        <div class="wb-quote-head">
          <span class="wb-page">${c.page != null ? "Page " + esc(c.page) : "Source"}</span>
          ${c.score != null ? `<span class="wb-mono">Relevance ${c.score.toFixed(2)}</span>` : ""}
          ${cited && c.explanation ? `<span class="wb-cited">Cited: ${esc(c.explanation)}</span>` : ""}
        </div>
        <blockquote>${h.html}</blockquote>
        ${long ? `<button type="button" class="wb-textbtn wb-expand" data-expand>Show the whole passage</button>` : ""}
      </div>`;
  }

  function botHtml(m, i, n) {
    const a = m.answer;
    const q = m.question;
    const conf = confOf(a);
    const clauses = a.clauses || [];
    const cited = clauses.filter(isCited);
    const rest = clauses.filter((c) => !isCited(c));
    const hidden = filter !== "all" && filter !== conf;
    const missing = conf === "missing";
    const shown = missing ? [] : cited;
    const related = missing ? clauses.slice(0, 2) : rest;
    return `
      <article class="wb-answer" data-conf="${conf}"${hidden ? " hidden" : ""}>
        <header class="wb-answer-head">
          <h3>${n}. ${esc(q)}</h3>
          <div class="wb-answer-tools">
            <span class="wb-badge ${conf}" role="status">${icon(confIcon[conf], 15)}${confLabel[conf]}</span>
            <button type="button" class="wb-textbtn" data-copy="${i}">Copy</button>
          </div>
        </header>
        <div class="wb-answer-body${shown.length || related.length ? "" : " single"}">
          <div class="wb-direct">
            <h4 class="wb-label">Direct answer</h4>
            <p class="wb-answer-text${missing ? " missing" : ""}">${esc(missing ? "The document doesn't say. Try rephrasing, or check that this is the right document." : a.answer)}</p>
            ${a.decision_rationale && !missing ? `<p class="wb-why">${esc(a.decision_rationale)}</p>` : ""}
          </div>
          ${shown.length || related.length ? `
          <div class="wb-sources">
            ${shown.map((c) => quoteHtml(c, a, q, true)).join("")}
            ${related.length ? `
            <details class="wb-related"${missing ? " open" : ""}>
              <summary>${missing ? plural(related.length, "closest passage checked", "closest passages checked") : `${plural(related.length, "other related passage", "other related passages")} not used`}</summary>
              ${related.map((c) => quoteHtml(c, a, q, false)).join("")}
            </details>` : ""}
          </div>` : ""}
        </div>
      </article>`;
  }

  function wireThread(t) {
    t.querySelectorAll("[data-start]").forEach((b) => (b.onclick = () => startAction(b.dataset.start)));
    t.querySelectorAll("[data-try]").forEach((b) => (b.onclick = async () => {
      await addSample();
      if (current.doc) ask([b.dataset.try]);
    }));
    t.querySelectorAll("[data-copy]").forEach((b) => (b.onclick = () => copy(current.messages[+b.dataset.copy].answer.answer, "Answer copied")));
    t.querySelectorAll("[data-expand]").forEach((b) => (b.onclick = () => {
      const box = b.closest(".wb-quote-clamp");
      box.classList.toggle("open");
      b.textContent = box.classList.contains("open") ? "Show less" : "Show the whole passage";
    }));
    t.querySelectorAll("[data-filter]").forEach((b) => (b.onclick = () => { filter = b.dataset.filter; renderThread(); }));
    t.querySelectorAll("[data-retry]").forEach((b) => (b.onclick = () => {
      const m = current.messages[+b.dataset.retry];
      current.messages.splice(+b.dataset.retry, 1);
      if (m.retry?.type === "ask") ask(m.retry.questions, { retry: true });
      else render();
    }));
    t.querySelectorAll("[data-reattach]").forEach((b) => (b.onclick = () => reattach()));
    if ($("copyAll")) {
      $("copyAll").onclick = () => copy(bots().map((m) => `Q: ${m.question}\nA: ${m.answer.answer}`).join("\n\n"), "All answers copied");
      $("dlJson").onclick = () => download("policylens-answers.json", JSON.stringify(exportData(), null, 2), "application/json");
      $("dlReport").onclick = () => download("policylens-report.md", markdown(), "text/markdown");
    }
  }

  /* ---- suggestions: shown as buttons, never written into the draft */
  function renderSuggestions() {
    const box = $("suggest");
    const asked = new Set(bots().map((m) => m.question.toLowerCase()));
    let list = [];
    if (current.doc && !busy && bots().length < 2) {
      list = (current.doc.kind === "sample" ? SAMPLE.questions : GENERIC_QUESTIONS).filter((q) => !asked.has(q.toLowerCase()));
    }
    box.innerHTML = list.map((q) => `<button type="button" class="wb-chip" data-q="${esc(q)}">${esc(q)}</button>`).join("");
    box.querySelectorAll("[data-q]").forEach((b) => (b.onclick = () => ask([b.dataset.q])));
  }

  function scrollToEnd() {
    const s = $("scroller");
    s.scrollTop = s.scrollHeight;
  }

  /* ------------------------------------------------------------ adding a document */
  function startAction(kind) {
    if (kind === "upload") $("fileInput").click();
    if (kind === "link") showLinkRow();
    if (kind === "sample") addSample();
  }

  function showLinkRow() {
    $("linkRow").hidden = false;
    $("linkInput").focus();
  }
  $("linkCancel").onclick = () => { $("linkRow").hidden = true; $("input").focus(); };
  $("linkAdd").onclick = () => {
    const url = $("linkInput").value.trim();
    if (!/^https?:\/\/\S+$/i.test(url)) { toast("Enter a full link starting with http:// or https://"); $("linkInput").focus(); return; }
    $("linkRow").hidden = true;
    $("linkInput").value = "";
    addDocument({ url, kind: "url", name: url.split("?")[0].split("/").pop() || url });
  };
  $("linkInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); $("linkAdd").click(); }
    if (e.key === "Escape") $("linkCancel").click();
  });

  $("fileInput").addEventListener("change", (e) => {
    const f = e.target.files[0];
    e.target.value = "";
    if (f) addDocument({ file: f, kind: "file", name: f.name });
  });

  async function addSample() {
    try {
      const res = await fetch(SAMPLE.file);
      if (!res.ok) throw new Error();
      const blob = await res.blob();
      addDocument({ file: new File([blob], SAMPLE.name, { type: "application/pdf" }), kind: "sample", name: SAMPLE.name });
    } catch {
      toast("The sample policy file is missing from app/static/samples.");
    }
  }

  // Drag and drop anywhere
  let dragDepth = 0;
  window.addEventListener("dragenter", (e) => { if (e.dataTransfer?.types?.includes("Files")) { dragDepth++; $("dropOverlay").hidden = false; } });
  window.addEventListener("dragleave", () => { if (--dragDepth <= 0) { dragDepth = 0; $("dropOverlay").hidden = true; } });
  window.addEventListener("dragover", (e) => e.preventDefault());
  window.addEventListener("drop", (e) => {
    e.preventDefault();
    dragDepth = 0;
    $("dropOverlay").hidden = true;
    const f = e.dataTransfer?.files?.[0];
    if (f) addDocument({ file: f, kind: "file", name: f.name });
  });

  async function registerDocument(src) {
    const fd = new FormData();
    if (src.file) fd.append("file", src.file); else fd.append("url", src.url);
    const res = await fetch("/api/v1/documents", { method: "POST", headers: authHeaders(), body: fd });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw Object.assign(new Error(friendlyError(res.status, data.detail)), { status: res.status });
    return data;
  }

  async function addDocument(src) {
    if (busy) return;
    if (src.file && src.file.size > limits.mb * 1024 * 1024) {
      toast(`That file is ${(src.file.size / 1048576).toFixed(1)} MB. The limit is ${limits.mb} MB.`);
      return;
    }
    // A chat is about one document: adding a different one starts a new chat.
    if (current.doc || current.messages.length) newChat();
    setBusy(true);
    current.messages.push({ role: "thinking", stage: "reading", name: src.name });
    renderThread();
    const stopTimer = startTimer();
    try {
      const info = await registerDocument(src);
      current.messages.pop();
      current.doc = { id: info.id, name: src.kind === "url" ? info.name : src.name, pages: info.pages, chunks: info.chunks, kind: src.kind, url: src.url || null };
      if (src.file) files.set(current.id, src.file);
      current.title = current.title || current.doc.name;
      current.messages.push({ role: "note", html: `Added <b>${esc(current.doc.name)}</b>, ${info.pages} ${info.pages === 1 ? "page" : "pages"}` });
      if (info.warning) current.messages.push({ role: "warn", text: info.warning });
      touch();
    } catch (err) {
      current.messages.pop();
      current.messages.push({ role: "error", title: "Couldn't add the document", text: err.status ? err.message : "Couldn't reach the server. Check that it's running." });
    } finally {
      stopTimer();
      setBusy(false);
      render();
      $("input").focus();
    }
  }

  // Elapsed-time counter for the "working" card.
  function startTimer() {
    const started = Date.now();
    const tick = setInterval(() => {
      const s = Math.round((Date.now() - started) / 1000);
      if ($("thinkTime")) $("thinkTime").textContent = `${s} s`;
      const hint = $("thinkHint");
      if (hint && s >= 20) {
        hint.hidden = false;
        hint.textContent = "Taking longer than usual. Big documents take a while the first time, and if the AI model is busy a backup model is tried automatically.";
      }
    }, 1000);
    return () => clearInterval(tick);
  }

  /* ------------------------------------------------------------ asking */
  function friendlyError(status, detail) {
    const d = typeof detail === "string" ? detail : Array.isArray(detail) ? detail.map((x) => x.msg).join(". ") : "";
    switch (status) {
      case 401: return "This server needs an access token. Paste it in the Access token panel above.";
      case 413: return d || `The document is larger than ${limits.mb} MB.`;
      case 415: return d || "That file type isn't supported. Use a PDF, Word (.docx), email (.eml) or text file.";
      case 422: return d.replace(/^Value error, /, "") || "Check the document and questions, then try again.";
      case 502: return d.startsWith("Every AI provider failed.")
        ? "The AI service couldn't answer. | " + d.replace("Every AI provider failed. ", "")
        : "The AI service couldn't answer: " + (d || "unknown error.");
      default: return d || "Something went wrong on the server. Try again in a moment.";
    }
  }

  async function postAsk(docId, questions) {
    const res = await fetch(`/api/v1/documents/${encodeURIComponent(docId)}/ask`, {
      method: "POST",
      headers: { ...authHeaders(), "Content-Type": "application/json" },
      body: JSON.stringify({ questions }),
    });
    const data = await res.json().catch(() => ({}));
    return { res, data };
  }

  // The server forgets documents when it restarts. Re-add automatically when we can.
  async function reloadDocument() {
    const d = current.doc;
    let src = null;
    if (d.kind === "url") src = { url: d.url, kind: "url", name: d.name };
    else if (d.kind === "sample") {
      const blob = await (await fetch(SAMPLE.file)).blob();
      src = { file: new File([blob], SAMPLE.name, { type: "application/pdf" }) };
    } else if (files.has(current.id)) src = { file: files.get(current.id) };
    if (!src) return false;
    const info = await registerDocument(src);
    d.id = info.id;
    return true;
  }

  async function ask(questions, opts = {}) {
    if (busy) return;
    questions = questions.map((q) => q.trim()).filter(Boolean);
    if (!questions.length) return;
    if (!current.doc) {
      toast("Add a document first: upload a file, paste a link or try the sample.");
      $("attachBtn").focus();
      return;
    }
    if (questions.length > limits.questions) {
      toast(`Up to ${limits.questions} questions at a time.`);
      return;
    }
    if (!opts.retry) questions.forEach((q) => current.messages.push({ role: "user", text: q }));
    if (!current.title) current.title = questions[0].slice(0, 80);
    const thinking = { role: "thinking", questions };
    const before = bots().length;
    current.messages.push(thinking);
    setBusy(true);
    filter = "all";
    touch();
    render();
    scrollToEnd();
    const stopTimer = startTimer();

    try {
      let { res, data } = await postAsk(current.doc.id, questions);
      if (res.status === 404) {
        if (await reloadDocument()) ({ res, data } = await postAsk(current.doc.id, questions));
        else {
          current.messages.splice(current.messages.indexOf(thinking), 1);
          current.messages.push({ role: "error", title: "Please attach the file again",
            text: "The server no longer has this document loaded (it was probably restarted). Attach the same file again to keep asking.", reattach: true });
          return;
        }
      }
      if (!res.ok) throw Object.assign(new Error(friendlyError(res.status, data.detail)), { status: res.status });
      current.messages.splice(current.messages.indexOf(thinking), 1);
      (data.warnings || []).forEach((w) => current.messages.push({ role: "warn", text: w }));
      data.answers.forEach((a, i) => current.messages.push({ role: "bot", question: questions[i], answer: a, at: Date.now() }));
      current.lastMs = data.processing_time_ms ?? null;
      setTimeout(() => {
        // Bring the first new answer to the top of the view.
        const card = $("thread").querySelectorAll(".wb-answer")[before];
        if (before === 0) $("scroller").scrollTop = 0;
        else if (card) card.scrollIntoView({ block: "start" });
      }, 0);
    } catch (err) {
      current.messages.splice(current.messages.indexOf(thinking), 1);
      current.messages.push({
        role: "error", title: "No answer this time",
        text: err.status ? err.message : "Couldn't reach the server. Check that it's running and try again.",
        retry: { type: "ask", questions },
      });
      if (err.status === 401) toggleToken(true);
      setTimeout(scrollToEnd, 0);
    } finally {
      stopTimer();
      setBusy(false);
      touch();
      render();
    }
  }

  // Re-attach a file to an existing run (after a server restart)
  function reattach() {
    const input = $("fileInput");
    const handler = async (ev) => {
      input.removeEventListener("change", handler, true);
      ev.stopImmediatePropagation();
      const f = ev.target.files[0];
      ev.target.value = "";
      if (!f) return;
      try {
        files.set(current.id, f);
        const info = await registerDocument({ file: f });
        current.doc.id = info.id;
        current.messages = current.messages.filter((m) => !m.reattach);
        current.messages.push({ role: "note", html: `Re-attached <b>${esc(f.name)}</b>` });
        touch(); render();
      } catch (err) { toast(err.message); }
    };
    input.addEventListener("change", handler, true);
    input.click();
  }

  /* ------------------------------------------------------------ composer */
  const input = $("input");
  function grow() {
    input.style.height = "auto";
    input.style.height = Math.min(input.scrollHeight, 220) + "px";
  }
  function updateComposer() {
    const lines = input.value.split("\n").map((l) => l.trim()).filter(Boolean);
    $("send").disabled = busy || !lines.length || lines.length > limits.questions;
    input.placeholder = current?.doc ? `Ask about ${current.doc.name} (each line is asked separately)` : "Add a document, then ask a question";
    const count = $("qCount");
    count.textContent = `${lines.length} / ${limits.questions}`;
    count.classList.toggle("over", lines.length > limits.questions);
  }
  function setBusy(v) {
    busy = v;
    $("attachBtn").disabled = v;
    $("changeDoc").disabled = v;
    updateComposer();
    renderSuggestions();
  }

  // Only text the user typed is saved as a draft (suggestions never fill the box).
  input.value = store.get("pl-draft", "");
  input.addEventListener("input", () => { grow(); updateComposer(); store.set("pl-draft", input.value); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      $("composer").requestSubmit();
    }
  });
  input.addEventListener("paste", (e) => {
    // Strip list markers like "1." or "-" when a list of questions is pasted.
    const text = e.clipboardData.getData("text");
    if (!text.includes("\n")) return;
    e.preventDefault();
    const cleaned = text.split(/\r?\n/).map((l) => l.replace(/^\s*(\d+[.)]|[-*•])\s*/, "").trim()).filter(Boolean).join("\n");
    document.execCommand("insertText", false, cleaned);
  });
  $("composer").addEventListener("submit", (e) => {
    e.preventDefault();
    if (busy) return;
    const qs = input.value.split("\n").map((l) => l.trim()).filter(Boolean);
    if (!qs.length) return;
    if (!current.doc) {
      toast("Add a document first: upload a file, paste a link or try the sample.");
      return;
    }
    input.value = "";
    store.set("pl-draft", "");
    grow();
    ask(qs);
  });

  // Attach menu
  const menu = $("attachMenu");
  const toggleMenu = (open) => {
    menu.hidden = !open;
    $("attachBtn").setAttribute("aria-expanded", String(open));
    if (open) menu.querySelector("button").focus();
  };
  $("attachBtn").onclick = () => toggleMenu(menu.hidden);
  document.addEventListener("click", (e) => { if (!e.target.closest(".attach")) toggleMenu(false); });
  menu.addEventListener("keydown", (e) => {
    const items = [...menu.querySelectorAll("button")];
    const i = items.indexOf(document.activeElement);
    if (e.key === "ArrowDown") { e.preventDefault(); items[(i + 1) % items.length].focus(); }
    if (e.key === "ArrowUp") { e.preventDefault(); items[(i - 1 + items.length) % items.length].focus(); }
    if (e.key === "Escape") { toggleMenu(false); $("attachBtn").focus(); }
  });
  $("menuUpload").onclick = () => { toggleMenu(false); $("fileInput").click(); };
  $("menuLink").onclick = () => { toggleMenu(false); showLinkRow(); };
  $("menuSample").onclick = () => { toggleMenu(false); addSample(); };

  /* ------------------------------------------------------------ exports */
  function exportData() {
    return {
      document: current.doc?.name,
      exported: new Date().toISOString(),
      answers: bots().map((m) => ({ question: m.question, ...m.answer })),
    };
  }
  function markdown() {
    const d = exportData();
    const lines = [`# Questions about ${d.document}`, "", `Exported ${new Date().toLocaleString()}`, ""];
    d.answers.forEach((a, i) => {
      lines.push(`## ${i + 1}. ${a.question}`, "", a.answer, "");
      if (a.confidence) lines.push(`Confidence: ${a.confidence}`, "");
      (a.clauses || []).filter(isCited).forEach((c) => lines.push(`> ${c.text.replace(/\n/g, " ")}`, `> (page ${c.page ?? "?"}: ${c.explanation})`, ""));
    });
    return lines.join("\n");
  }

  /* ------------------------------------------------------------ start */
  // Drop "working" placeholders left behind by a closed tab.
  chats.forEach((c) => (c.messages = c.messages.filter((m) => m.role !== "thinking")));
  const params = new URLSearchParams(location.search);
  newChat();
  grow();
  updateComposer();
  if (params.get("sample")) { history.replaceState(null, "", "/"); addSample(); }
})();
