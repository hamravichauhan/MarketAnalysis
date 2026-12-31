/* Causal Lab — Advanced Two-Layer Number-Locked AI Assistant (v3)
 * Uses read-only GET /api/chat?q=...&h=... so it works seamlessly through
 * the read-only Cloudflare public gateway, with persistent localStorage memory.
 */
(function () {
  var STORE_KEY = 'causallab_chat_v3';
  var history = [];

  function loadHistory() {
    try {
      var raw = localStorage.getItem(STORE_KEY);
      var arr = JSON.parse(raw || '[]');
      return Array.isArray(arr) ? arr.slice(-12) : [];
    } catch (_) {
      return [];
    }
  }
  function saveHistory() {
    try {
      localStorage.setItem(STORE_KEY, JSON.stringify(history.slice(-12)));
    } catch (_) {}
  }

  function escHtml(s) {
    return String(s || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function renderMdSafe(text) {
    var safe = escHtml(text);
    safe = safe.replace(/\*\*(.+?)\*\*/g, '<strong>$1</strong>');
    safe = safe.replace(/\*(.+?)\*/g, '<em>$1</em>');
    safe = safe.replace(/`([^`]+)`/g, '<code class="cl-chat-code">$1</code>');
    safe = safe.replace(/^- (.+)$/gm, '<li>$1</li>');
    safe = safe.replace(/(<li>.*<\/li>\n?)+/g, function (m) {
      return '<ul class="cl-chat-list">' + m + '</ul>';
    });
    safe = safe.replace(/\n/g, '<br>');
    safe = safe.replace(/<\/ul><br>/g, '</ul>');
    safe = safe.replace(/<\/li><br>/g, '</li>');
    return safe;
  }

  function renderSuggestions(chipsWrap, suggestions, container) {
    if (!chipsWrap || !Array.isArray(suggestions) || !suggestions.length) return;
    chipsWrap.innerHTML = '';
    suggestions.slice(0, 4).forEach(function (label) {
      var b = document.createElement('button');
      b.type = 'button';
      b.className = 'chip';
      b.textContent = String(label);
      b.addEventListener('click', function () {
        askServer(label, container, chipsWrap);
      });
      chipsWrap.appendChild(b);
    });
  }

  function appendMsg(container, role, rawText, links, mode) {
    var div = document.createElement('div');
    div.className = 'cl-msg ' + (role === 'user' ? 'user' : 'bot');
    if (role === 'user') {
      div.textContent = String(rawText || '');
    } else {
      div.innerHTML = renderMdSafe(rawText);
      if (Array.isArray(links) && links.length) {
        var row = document.createElement('div');
        row.className = 'cl-msg-links';
        links.forEach(function (lk) {
          if (!lk || !lk.href || !lk.label) return;
          var href = String(lk.href);
          if (href.charAt(0) !== '/') return;
          var a = document.createElement('a');
          a.href = href;
          a.className = 'chip';
          a.textContent = String(lk.label);
          row.appendChild(a);
        });
        div.appendChild(row);
      }
      var meta = document.createElement('div');
      meta.className = 'cl-msg-meta';
      meta.style.cssText = 'display:flex;justify-content:space-between;align-items:center;gap:8px;';

      var badge = document.createElement('span');
      badge.textContent = mode === 'layer2_qwen_verified' ? 'Qwen AI · Number-Locked' : 'Verified Data · Number-Locked';
      meta.appendChild(badge);

      var copyBtn = document.createElement('button');
      copyBtn.type = 'button';
      copyBtn.textContent = 'Copy';
      copyBtn.style.cssText = 'background:none;border:none;color:var(--text-sec);cursor:pointer;font-size:10.5px;padding:0;text-decoration:underline;';
      copyBtn.addEventListener('click', function () {
        if (navigator.clipboard) {
          navigator.clipboard.writeText(String(rawText || '')).then(function () {
            copyBtn.textContent = 'Copied';
            setTimeout(function () { copyBtn.textContent = 'Copy'; }, 1200);
          });
        }
      });
      meta.appendChild(copyBtn);
      div.appendChild(meta);
    }
    container.appendChild(div);
    container.scrollTop = container.scrollHeight;
  }

  function hydrateContainer(container) {
    if (!container || !history.length) return;
    history.slice(-8).forEach(function (m) {
      appendMsg(container, m.role === 'user' ? 'user' : 'bot', m.content, m.links || [], m.mode || 'layer1_verified');
    });
  }

  async function askServer(q, container, chipsWrap) {
    var trimmed = String(q || '').trim();
    if (!trimmed) return;
    appendMsg(container, 'user', trimmed);
    var thinking = document.createElement('div');
    thinking.className = 'cl-msg bot muted';
    thinking.textContent = 'Analyzing verified data…';
    container.appendChild(thinking);
    container.scrollTop = container.scrollHeight;

    try {
      var ctxTicker = '';
      for (var i = history.length - 1; i >= 0; i--) {
        var m = history[i];
        var hit = String(m.content || '').match(/\/companies\/([A-Za-z0-9._-]+)/);
        if (hit && hit[1]) { ctxTicker = hit[1]; break; }
        var tk = (Array.isArray(m.links) ? m.links : []).find(function (l) { return l && /^\/companies\/[A-Za-z0-9._-]+$/.test(String(l.href || '')); });
        if (tk) { ctxTicker = String(tk.href).split('/').pop(); break; }
      }
      var url = '/api/chat?q=' + encodeURIComponent(trimmed) + (ctxTicker ? '&ctx=' + encodeURIComponent(ctxTicker) : '');
      var res = await fetch(url, { method: 'GET', credentials: 'same-origin' });
      var data = await res.json();
      thinking.remove();
      var ans = data.answer || (data.error ? 'Assistant gateway error: ' + data.error : 'No answer returned.');
      appendMsg(container, 'bot', ans, data.links || [], data.mode);
      history.push({ role: 'user', content: trimmed });
      history.push({ role: 'assistant', content: ans.slice(0, 700), links: data.links || [], mode: data.mode || 'layer1_verified' });
      if (history.length > 12) history = history.slice(-12);
      saveHistory();
      renderSuggestions(chipsWrap, data.suggestions, container);
    } catch (_) {
      thinking.remove();
      appendMsg(container, 'bot', 'Could not reach the assistant right now. Please try again.');
    }
  }

  function wireForm(formEl, inputEl, msgsEl, chipSelector, chipsWrap) {
    if (!formEl || !inputEl || !msgsEl) return;
    formEl.addEventListener('submit', function (e) {
      e.preventDefault();
      var q = inputEl.value;
      inputEl.value = '';
      askServer(q, msgsEl, chipsWrap);
    });
    if (chipSelector) {
      document.querySelectorAll(chipSelector).forEach(function (btn) {
        btn.addEventListener('click', function () {
          askServer(btn.textContent || '', msgsEl, chipsWrap);
        });
      });
    }
  }

  history = loadHistory();

  var askChipsWrap = document.querySelector('#askForm') ? document.querySelector('#askForm').previousElementSibling : null;
  var askMsgs = document.getElementById('askMessages');
  hydrateContainer(askMsgs);
  wireForm(document.getElementById('askForm'), document.getElementById('askInput'), askMsgs, '.js-ask-chip', askChipsWrap);

  var askClear = document.getElementById('askClearBtn');
  if (askClear && askMsgs) {
    askClear.addEventListener('click', function () {
      history = [];
      saveHistory();
      askMsgs.innerHTML = '<div class="cl-msg bot">Chat cleared. Ask me about any company, ranking, hub comparison, market mood, or tool.</div>';
    });
  }

  var fab = document.getElementById('clChatFab');
  var panel = document.getElementById('clChatPanel');
  var closeBtn = document.getElementById('clChatClose');
  var wInput = document.getElementById('clChatInput');
  var wMsgs = document.getElementById('clChatMessages');
  var wChipsWrap = document.querySelector('.cl-chat-chips');
  hydrateContainer(wMsgs);
  if (fab && panel) {
    fab.addEventListener('click', function () {
      var open = !panel.hidden;
      panel.hidden = open;
      fab.setAttribute('aria-expanded', open ? 'false' : 'true');
      if (!open && wInput) setTimeout(function () { wInput.focus(); }, 60);
    });
  }
  if (closeBtn && panel && fab) {
    closeBtn.addEventListener('click', function () {
      panel.hidden = true;
      fab.setAttribute('aria-expanded', 'false');
    });
  }
  wireForm(document.getElementById('clChatForm'), wInput, wMsgs, '.js-cl-chip', wChipsWrap);
})();
