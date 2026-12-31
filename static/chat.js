/* Causal Lab — Number-Locked AI Assistant (Floating Widget + /ask Page) */
(function () {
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

  function appendMsg(container, role, htmlOrText, links, mode) {
    var div = document.createElement('div');
    div.className = 'cl-msg ' + (role === 'user' ? 'user' : 'bot');
    if (role === 'user') {
      div.textContent = String(htmlOrText || '');
    } else {
      div.innerHTML = renderMdSafe(htmlOrText);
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
      if (mode === 'layer2_qwen_verified') {
        var tag = document.createElement('div');
        tag.className = 'cl-msg-meta';
        tag.textContent = 'Local LLM phrasing · Number-Locked';
        div.appendChild(tag);
      }
    }
    container.appendChild(div);
    container.scrollTop = container.scrollHeight;
  }

  async function askServer(q, container) {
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
        body: JSON.stringify({ question: trimmed }),
      });
      var data = await res.json();
      thinking.remove();
      appendMsg(container, 'bot', data.answer || 'No answer returned.', data.links || [], data.mode);
    } catch (_) {
      thinking.remove();
      appendMsg(container, 'bot', 'Could not reach the local assistant right now. Please try again.');
    }
  }

  function wireForm(formEl, inputEl, msgsEl, chipSelector) {
    if (!formEl || !inputEl || !msgsEl) return;
    formEl.addEventListener('submit', function (e) {
      e.preventDefault();
      var q = inputEl.value;
      inputEl.value = '';
      askServer(q, msgsEl);
    });
    if (chipSelector) {
      document.querySelectorAll(chipSelector).forEach(function (btn) {
        btn.addEventListener('click', function () {
          askServer(btn.textContent || '', msgsEl);
        });
      });
    }
  }

  // Full /ask page
  wireForm(
    document.getElementById('askForm'),
    document.getElementById('askInput'),
    document.getElementById('askMessages'),
    '.js-ask-chip'
  );

  // Floating widget on every page
  var fab = document.getElementById('clChatFab');
  var panel = document.getElementById('clChatPanel');
  var closeBtn = document.getElementById('clChatClose');
  var wInput = document.getElementById('clChatInput');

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
    '.js-cl-chip'
  );
})();
