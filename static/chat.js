/* Causal Lab — Advanced Two-Layer Number-Locked AI Assistant (v2) */
(function () {
  var history = [];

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
      meta.style.display = 'flex';
      meta.style.justifyContent = 'space-between';
      meta.style.alignItems = 'center';
      meta.style.gap = '8px';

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

  async function askServer(q, container, chipsWrap) {
    var trimmed = String(q || '').trim();
    if (!trimmed) return;
    appendMsg(container, 'user', trimmed);
    var thinking = document.createElement('div');
    thinking.className = 'cl-msg bot muted';
    thinking.textContent = 'Checking verified data…';
    container.appendChild(thinking);
    container.scrollTop = container.scrollHeight;

    try {
      var res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        credentials: 'same-origin',
        body: JSON.stringify({ question: trimmed, history: history.slice(-6) }),
      });
      var data = await res.json();
      thinking.remove();
      var ans = data.answer || 'No answer returned.';
      appendMsg(container, 'bot', ans, data.links || [], data.mode);
      history.push({ role: 'user', content: trimmed });
      history.push({ role: 'assistant', content: ans.slice(0, 450) });
      if (history.length > 10) history = history.slice(-10);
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

  var askChipsWrap = document.querySelector('#askForm') ? document.querySelector('#askForm').previousElementSibling : null;
  var askMsgs = document.getElementById('askMessages');
  wireForm(
    document.getElementById('askForm'),
    document.getElementById('askInput'),
    askMsgs,
    '.js-ask-chip',
    askChipsWrap
  );
  var askClear = document.getElementById('askClearBtn');
  if (askClear && askMsgs) {
    askClear.addEventListener('click', function () {
      history = [];
      askMsgs.innerHTML = '<div class="cl-msg bot">Chat cleared. Ask me about any company, ranking, market mood, or tool.</div>';
    });
  }

  var fab = document.getElementById('clChatFab');
  var panel = document.getElementById('clChatPanel');
  var closeBtn = document.getElementById('clChatClose');
  var wInput = document.getElementById('clChatInput');
  var wChipsWrap = document.querySelector('.cl-chat-chips');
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
  wireForm(
    document.getElementById('clChatForm'),
    wInput,
    document.getElementById('clChatMessages'),
    '.js-cl-chip',
    wChipsWrap
  );
})();
