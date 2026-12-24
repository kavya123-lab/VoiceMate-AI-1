"use strict";

(function (global) {
  function el(tag, className = "", text = "") {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function formatTs(iso) {
    if (!iso) return "";
    const d = new Date(iso);
    return Number.isNaN(d.getTime())
      ? iso
      : d.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" });
  }

  async function mgrApi(url, options = {}) {
    const res = await fetch(url, options);
    const data = await res.json().catch(() => null);
    if (!res.ok || !data || data.success === false) {
      throw new Error((data && data.error && data.error.message) || "Request failed.");
    }
    return data;
  }

  function createManagerConsole({
    prefix = "mgr",
    filterRoot = document,
    onToast = null,
    onQueueLoaded = null,
    onResolved = null,
  } = {}) {
    const byId = (suffix) => document.getElementById(`${prefix}-${suffix}`);

    let statusFilter = "all";
    let queuePollTimer = null;

    function showDashAlert(msg, isError = false) {
      const box = byId("alert");
      if (!box) return;
      if (!msg) {
        box.hidden = true;
        box.textContent = "";
        return;
      }
      box.textContent = msg;
      box.classList.toggle("is-error", Boolean(isError));
      box.hidden = false;
    }

    function notify(msg, kind = "info") {
      if (typeof onToast === "function") {
        onToast(msg, kind);
        return;
      }
      const t = byId("toast");
      if (!t) return;
      t.textContent = msg;
      t.classList.toggle("is-info", kind === "info");
      t.hidden = false;
      setTimeout(() => { t.hidden = true; }, 5000);
    }

    function makeTrashIcon() {
      const SVG_NS = "http://www.w3.org/2000/svg";
      const svg = document.createElementNS(SVG_NS, "svg");
      svg.setAttribute("class", "icon");
      svg.setAttribute("width", "16");
      svg.setAttribute("height", "16");
      svg.setAttribute("viewBox", "0 0 24 24");
      svg.innerHTML =
        '<polyline points="3 6 5 6 21 6"/>' +
        '<path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/>' +
        '<path d="M10 11v6M14 11v6"/>' +
        '<path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/>';
      return svg;
    }

    function renderQueue(handoffs) {
      const list = byId("handoff-list");
      const empty = byId("empty");
      if (!list) return;
      list.replaceChildren();
      if (empty) empty.hidden = handoffs.length > 0;

      handoffs.forEach((h) => {
        const item = el("li", "handoff-item");
        const head = el("div", "handoff-item-head");
        const headRight = el("div", "handoff-head-actions");
        const delBtn = el("button", "handoff-delete-btn");
        delBtn.type = "button";
        delBtn.setAttribute("aria-label", `Delete request from ${h.customer_name || `Conversation #${h.conversation_id}`}`);
        delBtn.title = "Delete request";
        delBtn.appendChild(makeTrashIcon());
        delBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          deleteHandoff(h);
        });
        headRight.append(el("span", `handoff-badge is-${h.status}`, h.status), delBtn);
        head.append(
          el("strong", "", h.customer_name || `Conversation #${h.conversation_id}`),
          headRight
        );

        const convLine = el("div", "handoff-meta", `Conversation ID: #${h.conversation_id} · ${formatTs(h.created_at)}`);

        const contactLine = el("div", "handoff-meta");
        contactLine.appendChild(document.createTextNode("Contact: "));
        if (h.customer_whatsapp) {
          const tel = el("a", "handoff-phone-link", h.customer_whatsapp);
          tel.href = `tel:${h.customer_whatsapp}`;
          tel.title = "Call using your phone";
          contactLine.appendChild(tel);
        } else {
          contactLine.appendChild(document.createTextNode("Not provided"));
        }

        const reason = el(
          "div",
          "handoff-meta",
          `Reason: ${h.reason || "kb_unavailable"}${h.manager_name ? ` · Manager: ${h.manager_name}` : ""}`
        );
        const statusLine = el("div", "handoff-meta", `Status: ${String(h.status || "pending").toUpperCase()}`);
        const actions = el("div", "handoff-actions");

        if (h.status === "pending") {
          const acceptBtn = el("button", "modal-primary-btn", "Accept");
          acceptBtn.type = "button";
          acceptBtn.style.padding = "5px 12px";
          acceptBtn.style.fontSize = "12.5px";
          acceptBtn.addEventListener("click", () => acceptHandoff(h.id));
          actions.appendChild(acceptBtn);
        }

        item.append(head, convLine, contactLine, reason, statusLine, actions);
        list.appendChild(item);
      });
    }

    async function loadQueue() {
      try {
        const data = await mgrApi(`/api/handoffs?status=${encodeURIComponent(statusFilter)}`);
        renderQueue(data.handoffs || []);
        if (typeof onQueueLoaded === "function") onQueueLoaded(data);
      } catch (err) {
        notify(err.message, "error");
      }
    }

    async function acceptHandoff(id) {
      const nameInput = byId("name-input");
      const mgrName = ((nameInput && nameInput.value) || "Manager").trim() || "Manager";
      try {
        const data = await mgrApi(`/api/handoffs/${id}/accept`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ manager_name: mgrName }),
        });
        const convLabel = data.handoff ? ` (Conversation #${data.handoff.conversation_id})` : "";
        showDashAlert(`Handoff request accepted successfully.${convLabel}`, false);
        notify("Handoff request accepted successfully.", "info");
        await loadQueue();
        if (typeof onResolved === "function") onResolved(data);
      } catch (err) {
        showDashAlert(err.message, true);
        notify(err.message, "error");
      }
    }

    async function deleteHandoff(h) {
      const promptMsg = h.status === "pending"
        ? "Delete this pending request? The customer will be notified that no manager is available."
        : "Delete this handoff request?";
      if (!window.confirm(promptMsg)) return;
      try {
        const data = await mgrApi(`/api/handoffs/${h.id}`, { method: "DELETE" });
        notify(
          data.manager_unavailable
            ? "Request deleted. Customer notified that manager is not available."
            : "Handoff request deleted.",
          "info"
        );
        await loadQueue();
        if (typeof onResolved === "function") onResolved(data);
      } catch (err) {
        notify(err.message, "error");
      }
    }

    const refreshBtn = byId("refresh-btn");
    if (refreshBtn) refreshBtn.addEventListener("click", loadQueue);
    const rootEl = typeof filterRoot === "string" ? document.getElementById(filterRoot) : filterRoot;
    if (rootEl) {
      rootEl.querySelectorAll("[data-status]").forEach((btn) => {
        btn.addEventListener("click", () => {
          statusFilter = btn.dataset.status || "all";
          rootEl.querySelectorAll("[data-status]").forEach((b) => b.classList.toggle("is-active", b === btn));
          loadQueue();
        });
      });
    }

    function startQueuePolling() {
      loadQueue();
      if (!queuePollTimer) {
        queuePollTimer = setInterval(loadQueue, 4000);
      }
    }

    function stopPolling() {
      clearInterval(queuePollTimer);
      queuePollTimer = null;
    }

    return {
      loadQueue,
      acceptHandoff,
      startQueuePolling,
      stopPolling,
    };
  }

  global.VoiceMateManagerConsole = { create: createManagerConsole };

  // Standalone /manager page auto-initialization
  if (document.getElementById("mgr-handoff-list")) {
    const standalone = createManagerConsole({ prefix: "mgr", filterRoot: document });
    standalone.startQueuePolling();
  }
})(window);
