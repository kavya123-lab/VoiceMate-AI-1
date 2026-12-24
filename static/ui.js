"use strict";

/* =====================================================================
   VoiceMate AI - UI helpers
   Purely visual. It does not call the server and does not change any
   feature in script.js or manager.js. It only:
     1. switches between the two History parts (Conversation history / Saved recordings)
     2. keeps the small counts on those two tabs up to date
     3. updates the page title when you move between Home / History / Manager
   ===================================================================== */
(function () {
  const byId = (id) => document.getElementById(id);

  /* ---------- 1. History tabs ---------- */
  const tabs = Array.from(document.querySelectorAll("[data-history-tab]"));
  const panels = {
    conversations: byId("panel-conversations"),
    recordings: byId("panel-recordings"),
  };

  function showTab(name, moveFocus) {
    if (!panels[name]) return;
    tabs.forEach((tab) => {
      const active = tab.dataset.historyTab === name;
      tab.classList.toggle("is-active", active);
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
      if (active && moveFocus) tab.focus();
    });
    Object.entries(panels).forEach(([key, panel]) => {
      if (panel) panel.hidden = key !== name;
    });
  }

  tabs.forEach((tab, index) => {
    tab.addEventListener("click", () => showTab(tab.dataset.historyTab, false));
    // Arrow keys move between tabs, like a standard tab list
    tab.addEventListener("keydown", (event) => {
      let next = null;
      if (event.key === "ArrowRight") next = tabs[(index + 1) % tabs.length];
      else if (event.key === "ArrowLeft") next = tabs[(index - 1 + tabs.length) % tabs.length];
      else if (event.key === "Home") next = tabs[0];
      else if (event.key === "End") next = tabs[tabs.length - 1];
      if (next) {
        event.preventDefault();
        showTab(next.dataset.historyTab, true);
      }
    });
  });

  /* ---------- 2. Live count on Saved recordings tab ---------- */
  const recCount = byId("tab-count-recordings");
  const convBadge = byId("history-count-badge");   // script.js keeps this number up to date
  const recList = byId("sessions-list");

  function syncRecordingCount() {
    if (!recCount) return;
    if (convBadge) {
      recCount.textContent = convBadge.hidden ? "0" : convBadge.textContent;
    } else if (recList) {
      recCount.textContent = String(recList.children.length);
    }
  }

  if (convBadge) {
    new MutationObserver(syncRecordingCount).observe(convBadge, {
      childList: true, characterData: true, subtree: true,
      attributes: true, attributeFilter: ["hidden"],
    });
  }
  if (recList) new MutationObserver(syncRecordingCount).observe(recList, { childList: true });
  syncRecordingCount();

  /* ---------- 3. Page title follows the current view ---------- */
  const titleEl = byId("page-title");
  const subtitleEl = byId("page-subtitle");
  const views = [
    ["home-view", "AI Voice Assistant", "Ask by voice or by typing, in English, Hindi or Gujarati."],
    ["history-view", "History", "Replay or reopen your saved conversation recordings."],
    ["manager-view", "Manager Dashboard", "Review handoff requests, accept them and reply live."],
  ];

  function syncTitle() {
    if (!titleEl || !subtitleEl) return;
    const current = views.find(([id]) => {
      const section = byId(id);
      return section && !section.hidden;
    });
    if (!current) return;
    titleEl.textContent = current[1];
    subtitleEl.textContent = current[2];
  }

  views.forEach(([id]) => {
    const section = byId(id);
    if (section) new MutationObserver(syncTitle).observe(section, { attributes: true, attributeFilter: ["hidden"] });
  });
  syncTitle();
})();
