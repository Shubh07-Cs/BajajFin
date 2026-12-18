/* Shared by every page: server status badge, footer version, active nav link. */
(() => {
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  document.querySelectorAll(".topbar nav a").forEach((a) => {
    if (a.getAttribute("href") === location.pathname) a.setAttribute("aria-current", "page");
  });

  window.plHealth = fetch("/health?check=providers")
    .then((r) => r.json())
    .then((h) => {
      const ok = h.status === "ok";
      const geminiBad = h.providers?.gemini && !h.providers.gemini.ok;
      if ($("statusDot")) $("statusDot").className = "status-dot " + (ok ? "ok" : "bad");
      if ($("statusText")) $("statusText").textContent = ok ? "Ready" : geminiBad ? "Gemini key problem" : "Needs setup";
      if (!ok && h.problems?.length && $("status")) $("status").title = h.problems.join("\n");
      if ($("ver") && h.version) $("ver").textContent = "v" + h.version;
      return h;
    })
    .catch(() => {
      if ($("statusDot")) $("statusDot").className = "status-dot bad";
      if ($("statusText")) $("statusText").textContent = "Server offline";
      return null;
    });
  window.plEsc = esc;
})();
