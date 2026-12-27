/* Causal Lab — Meridian-Grade UX + Watchlist, Dismissible Guide & Copy Summary */
(function () {
  function esc(s) {
    return String(s || '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  // Toast helper
  var toastEl = document.getElementById('clToast');
  var toastTimer = null;
  function showToast(msg) {
    if (!toastEl) return;
    toastEl.textContent = msg;
    toastEl.classList.add('is-open');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(function () { toastEl.classList.remove('is-open'); }, 2200);
  }
  window.causalToast = showToast;

  // 1. Theme Toggle
  var themeBtn = document.getElementById('themeBtn');
  var themeMeta = document.getElementById('themeColorMeta');
  function syncThemeBtn() {
    var cur = document.documentElement.getAttribute('data-theme') || 'light';
    if (themeBtn) {
      themeBtn.textContent = cur === 'dark' ? 'Light' : 'Dark';
      themeBtn.setAttribute('aria-pressed', cur === 'dark' ? 'true' : 'false');
    }
    if (themeMeta) {
      themeMeta.setAttribute('content', cur === 'dark' ? '#12161C' : '#F7F8FA');
    }
  }
  if (themeBtn) {
    themeBtn.addEventListener('click', function () {
      var cur = document.documentElement.getAttribute('data-theme') || 'light';
      var nxt = cur === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', nxt);
      localStorage.setItem('causallab_theme', nxt);
      syncThemeBtn();
      window.dispatchEvent(new Event('causallab:themechange'));
    });
  }
  syncThemeBtn();

  // 2. Dismissible 3-Step Quick-Start Guide (localStorage)
  var GUIDE_KEY = 'causallab_hide_guide';
  var guideWrap = document.getElementById('quickStartGuide');
  var hideGuideBtn = document.getElementById('hideGuideBtn');
  var showGuideWrap = document.getElementById('guideRestoreWrap');
  var showGuideBtn = document.getElementById('showGuideBtn');
  function syncGuide() {
    if (!guideWrap) return;
    var hidden = localStorage.getItem(GUIDE_KEY) === '1';
    guideWrap.style.display = hidden ? 'none' : '';
    if (showGuideWrap) showGuideWrap.classList.toggle('is-visible', hidden);
  }
  if (hideGuideBtn) {
    hideGuideBtn.addEventListener('click', function () {
      localStorage.setItem(GUIDE_KEY, '1');
      syncGuide();
    });
  }
  if (showGuideBtn) {
    showGuideBtn.addEventListener('click', function () {
      localStorage.removeItem(GUIDE_KEY);
      syncGuide();
    });
  }
  syncGuide();

  // 3. Zero-Login Personal Watchlist (localStorage)
  var WL_KEY = 'causallab_watchlist';
  function getWatchlist() {
    try {
      var raw = localStorage.getItem(WL_KEY) || '[]';
      var arr = JSON.parse(raw);
      return Array.isArray(arr) ? arr.map(function (t) { return String(t).toUpperCase(); }) : [];
    } catch (_) {
      return [];
    }
  }
  function setWatchlist(arr) {
    try { localStorage.setItem(WL_KEY, JSON.stringify(arr)); } catch (_) {}
  }
  function syncStars() {
    var list = getWatchlist();
    document.querySelectorAll('.js-star-btn').forEach(function (btn) {
      var tk = String(btn.getAttribute('data-ticker') || '').toUpperCase();
      var on = list.indexOf(tk) !== -1;
      btn.classList.toggle('is-starred', on);
      btn.textContent = on ? '★' : '☆';
      btn.setAttribute('aria-pressed', on ? 'true' : 'false');
      btn.setAttribute('title', on ? 'Remove ' + tk + ' from My Watchlist' : 'Add ' + tk + ' to My Watchlist');
    });
    document.querySelectorAll('.js-watchlist-count').forEach(function (el) {
      el.textContent = String(list.length);
    });
    var trig = document.getElementById('wlDrawerBtn');
    if (trig) trig.classList.toggle('has-items', list.length > 0);
  }
  document.addEventListener('click', function (e) {
    var btn = e.target && e.target.closest ? e.target.closest('.js-star-btn') : null;
    if (!btn) return;
    e.preventDefault();
    e.stopPropagation();
    var tk = String(btn.getAttribute('data-ticker') || '').toUpperCase();
    if (!tk) return;
    var list = getWatchlist();
    var idx = list.indexOf(tk);
    if (idx === -1) {
      list.push(tk);
      showToast('Added ' + tk + ' to My Watchlist');
    } else {
      list.splice(idx, 1);
      showToast('Removed ' + tk + ' from My Watchlist');
    }
    setWatchlist(list);
    syncStars();
    // Re-apply active watchlist filter if turned on
    var activeFilter = document.querySelector('.js-watchlist-filter.active');
    if (activeFilter) applyWatchlistFilter(true);
    var drawerEl = document.getElementById('wlDrawer');
    if (drawerEl && !drawerEl.hidden) renderWatchlistDrawer();
  });

  // 3b. Slide-Over Watchlist Drawer
  var wlBtn = document.getElementById('wlDrawerBtn');
  var wlDrawer = document.getElementById('wlDrawer');
  var wlBackdrop = document.getElementById('wlDrawerBackdrop');
  var wlClose = document.getElementById('wlDrawerClose');
  var wlBody = document.getElementById('wlDrawerBody');
  var wlFoot = document.getElementById('wlDrawerFoot');
  var wlCache = {};

  async function renderWatchlistDrawer() {
    if (!wlBody) return;
    var list = getWatchlist();
    if (!list.length) {
      wlBody.innerHTML =
        '<div class="empty-state-card" style="padding:20px 14px;">' +
        '<h3>No starred companies yet</h3>' +
        '<p>Click the <strong>&#9734;</strong> star on any company across Causal Lab to track its latest move here.</p>' +
        '</div>';
      if (wlFoot) wlFoot.innerHTML = '<a href="/companies" class="btn sm primary" style="flex:1; justify-content:center;">Browse Companies &rarr;</a>';
      return;
    }
    wlBody.innerHTML = list.map(function (tk) {
      return '<div class="wl-item" data-wl-row="' + esc(tk) + '">' +
        '<div><a href="/companies/' + encodeURIComponent(tk) + '" class="mono" style="font-weight:700; text-decoration:underline;">' + esc(tk) + '</a>' +
        '<div class="muted" style="font-size:12px;" data-wl-name="' + esc(tk) + '">Loading…</div></div>' +
        '<div style="display:flex; align-items:center; gap:8px;">' +
        '<div class="num" style="font-size:12.5px;" data-wl-px="' + esc(tk) + '">—</div>' +
        '<button type="button" class="star-btn is-starred js-star-btn" data-ticker="' + esc(tk) + '" aria-label="Remove ' + esc(tk) + '">★</button>' +
        '</div></div>';
    }).join('');

    if (wlFoot) {
      var cmpBtn = '';
      if (list.length >= 2) {
        var qs = list.slice(0, 4).map(function (t) { return 't=' + encodeURIComponent(t); }).join('&');
        cmpBtn = '<a href="/compare?view=companies&' + qs + '&days=252" class="btn sm primary" style="flex:1; justify-content:center;">Compare Top ' + Math.min(4, list.length) + ' &rarr;</a>';
      }
      wlFoot.innerHTML = cmpBtn + '<a href="/companies" class="btn sm" style="flex:1; justify-content:center;">All Companies</a>';
    }

    list.forEach(async function (tk) {
      try {
        var d = wlCache[tk];
        if (!d) {
          var resp = await fetch('/api/v1/companies/' + encodeURIComponent(tk), { credentials: 'same-origin' });
          if (resp.ok) {
            d = await resp.json();
            wlCache[tk] = d;
          }
        }
        var nmEl = wlBody.querySelector('[data-wl-name="' + CSS.escape(tk) + '"]');
        var pxEl = wlBody.querySelector('[data-wl-px="' + CSS.escape(tk) + '"]');
        if (d && d.company && nmEl) nmEl.textContent = d.company.name;
        if (d && d.latest_price && pxEl) {
          var p = d.latest_price;
          var r1 = p.return_1d_pct;
          var cls = r1 > 0 ? 'up' : (r1 < 0 ? 'down' : 'flat');
          var arr = r1 > 0 ? '▲ ' : (r1 < 0 ? '▼ ' : '');
          var deltaHtml = r1 !== null && r1 !== undefined
            ? '<div class="dir-pill ' + cls + '" style="margin-top:2px; font-size:11px; padding:1px 6px;">' + arr + (r1 >= 0 ? '+' : '') + Number(r1).toFixed(2) + '%</div>'
            : '';
          pxEl.innerHTML = '<strong>' + Number(p.close_val).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 }) + '</strong>' + deltaHtml;
        } else if (pxEl) {
          pxEl.textContent = '—';
        }
      } catch (_) {}
    });
  }

  var lastDrawerFocus = null;
  function openWlDrawer() {
    if (!wlDrawer || !wlBackdrop) return;
    lastDrawerFocus = document.activeElement;
    wlBackdrop.hidden = false;
    wlDrawer.hidden = false;
    if (wlBtn) wlBtn.setAttribute('aria-expanded', 'true');
    renderWatchlistDrawer();
    if (wlClose) wlClose.focus();
  }
  function closeWlDrawer(restoreFocus) {
    if (!wlDrawer || !wlBackdrop || wlDrawer.hidden) return;
    wlBackdrop.hidden = true;
    wlDrawer.hidden = true;
    if (wlBtn) wlBtn.setAttribute('aria-expanded', 'false');
    if (restoreFocus !== false) {
      if (lastDrawerFocus && typeof lastDrawerFocus.focus === 'function') lastDrawerFocus.focus();
      else if (wlBtn) wlBtn.focus();
    }
  }
  if (wlBtn) wlBtn.addEventListener('click', function () { wlDrawer && !wlDrawer.hidden ? closeWlDrawer(true) : openWlDrawer(); });
  if (wlClose) wlClose.addEventListener('click', function () { closeWlDrawer(true); });
  if (wlBackdrop) wlBackdrop.addEventListener('click', function () { closeWlDrawer(true); });

  function applyWatchlistFilter(onlyStarred) {
    var list = getWatchlist();
    document.querySelectorAll('.js-watchlist-filter').forEach(function (chip) {
      chip.classList.toggle('active', Boolean(onlyStarred));
    });
    var emptyBanner = document.getElementById('watchlistEmptyNotice');
    var shownCount = 0;
    document.querySelectorAll('[data-watch-tickers]').forEach(function (card) {
      if (!onlyStarred) {
        card.classList.remove('wl-hidden');
        card.style.display = '';
        shownCount += 1;
        return;
      }
      var raw = String(card.getAttribute('data-watch-tickers') || '').toUpperCase();
      var tickers = raw.split(',').map(function (s) { return s.trim(); }).filter(Boolean);
      var match = list.length > 0 && tickers.some(function (tk) { return list.indexOf(tk) !== -1; });
      if (match) {
        card.classList.remove('wl-hidden');
        card.classList.remove('feed-card-hidden');
        card.style.display = '';
        shownCount += 1;
      } else {
        card.classList.add('wl-hidden');
        card.style.display = 'none';
      }
    });
    if (emptyBanner) {
      emptyBanner.style.display = (onlyStarred && shownCount === 0) ? 'block' : 'none';
    }
  }
  document.querySelectorAll('.js-watchlist-filter').forEach(function (chip) {
    chip.addEventListener('click', function (e) {
      e.preventDefault();
      var nextState = !chip.classList.contains('active');
      applyWatchlistFilter(nextState);
    });
  });
  syncStars();

  // 4. 1-Click Copy 1-Min Brief Summary
  var copyBtn = document.getElementById('copyBriefBtn');
  if (copyBtn) {
    copyBtn.addEventListener('click', async function () {
      var targetId = copyBtn.getAttribute('data-copy-target') || 'briefCopyText';
      var src = document.getElementById(targetId);
      var text = src ? (src.value || src.textContent || '').trim() : '';
      if (!text) return;
      try {
        await navigator.clipboard.writeText(text);
        showToast('Copied 1-Min Brief summary!');
      } catch (_) {
        var ta = document.createElement('textarea');
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand('copy');
        document.body.removeChild(ta);
        showToast('Copied 1-Min Brief summary!');
      }
    });
  }

  // 5. Instant Command Palette (Cmd+K / Ctrl+K / /)
  var overlay = document.getElementById('cmdOverlay');
  var cmdIn = document.getElementById('cmdInput');
  var cmdRes = document.getElementById('cmdResults');
  var openBtn = document.getElementById('openCmdBtn');
  var closeBtn = document.getElementById('closeCmdBtn');
  var defaultHtml = cmdRes ? cmdRes.innerHTML : '';

  var lastCmdFocus = null;
  function trapFocus(container, e) {
    if (e.key !== 'Tab' || !container || container.hidden) return;
    var focusables = Array.prototype.slice.call(
      container.querySelectorAll('a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])')
    ).filter(function (el) { return el.offsetParent !== null; });
    if (!focusables.length) return;
    var first = focusables[0];
    var last = focusables[focusables.length - 1];
    if (e.shiftKey && document.activeElement === first) {
      e.preventDefault();
      last.focus();
    } else if (!e.shiftKey && document.activeElement === last) {
      e.preventDefault();
      first.focus();
    }
  }

  function openCmd() {
    if (!overlay) return;
    lastCmdFocus = document.activeElement;
    overlay.hidden = false;
    if (cmdIn) {
      cmdIn.value = '';
      requestAnimationFrame(function () { cmdIn.value = ''; cmdIn.focus(); });
    }
    if (cmdRes) cmdRes.innerHTML = defaultHtml;
  }
  function closeCmd(restoreFocus) {
    if (!overlay || overlay.hidden) return;
    overlay.hidden = true;
    if (restoreFocus !== false) {
      if (lastCmdFocus && typeof lastCmdFocus.focus === 'function') lastCmdFocus.focus();
      else if (openBtn) openBtn.focus();
    }
  }
  if (openBtn) openBtn.addEventListener('click', openCmd);
  if (closeBtn) closeBtn.addEventListener('click', function () { closeCmd(true); });
  if (overlay) {
    overlay.addEventListener('click', function (e) { if (e.target === overlay) closeCmd(true); });
  }
  document.addEventListener('keydown', function (e) {
    if (overlay && !overlay.hidden) { trapFocus(overlay, e); }
    else if (wlDrawer && !wlDrawer.hidden) { trapFocus(wlDrawer, e); }

    var tag = (e.target && e.target.tagName || '').toLowerCase();
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') {
      e.preventDefault();
      openCmd();
    } else if (e.key === '/' && tag !== 'input' && tag !== 'textarea' && tag !== 'select') {
      e.preventDefault();
      openCmd();
    } else if (e.key === 'Escape') {
      closeCmd(true);
      closeWlDrawer(true);
    }
  });

  var timer = null;
  if (cmdIn && cmdRes) {
    cmdIn.addEventListener('input', function () {
      clearTimeout(timer);
      var q = (cmdIn.value || '').trim();
      if (!q) { cmdRes.innerHTML = defaultHtml; return; }
      cmdRes.innerHTML =
        '<div class="skel-lines" aria-label="Searching">' +
        '<span class="skel-bar" style="width:72%;"></span>' +
        '<span class="skel-bar" style="width:94%;"></span>' +
        '<span class="skel-bar" style="width:58%;"></span>' +
        '</div>';

      timer = setTimeout(async function () {
        var html = '';
        var tokens = q.split(/[\s,]+/).filter(Boolean);
        if (tokens.length >= 2 && tokens.length <= 4 && tokens.every(function (tk) { return /^[A-Za-z0-9._-]{2,14}$/.test(tk); })) {
          var qs = tokens.map(function (tk) { return 't=' + encodeURIComponent(tk.toUpperCase()); }).join('&');
          html +=
            '<div style="margin-bottom:10px;">' +
            '<a class="btn primary" href="/compare?view=companies&' + qs + '">Compare ' + esc(tokens.map(function (x) { return x.toUpperCase(); }).join(' vs ')) + ' &rarr;</a>' +
            '</div>';
        }
        try {
          var r = await fetch('/api/v1/search?q=' + encodeURIComponent(q) + '&limit=6', { credentials: 'same-origin' });
          if (r.ok) {
            var d = await r.json();
            var cos = d.companies || [];
            var evs = d.events || [];
            if (cos.length) {
              html += '<div class="muted" style="font-size:11px; font-weight:700; margin-bottom:6px;">COMPANIES</div><div style="display:flex; gap:6px; flex-wrap:wrap; margin-bottom:10px;">';
              cos.slice(0, 6).forEach(function (c) {
                var semTag = c.match_type === 'semantic' ? ' <span class="muted" style="font-size:10.5px;">&middot; related</span>' : '';
                html += '<a href="/companies/' + encodeURIComponent(c.ticker) + '" class="chip"><strong>' + esc(c.ticker) + '</strong> ' + esc(c.name) + semTag + '</a>';
              });
              html += '</div>';
            }
            if (evs.length) {
              html += '<div class="muted" style="font-size:11px; font-weight:700; margin-bottom:6px;">MATCHING NEWS</div>';
              evs.slice(0, 6).forEach(function (ev) {
                var semTag = ev.match_type === 'semantic' ? ' &middot; Related topic' : '';
                html +=
                  '<a href="/events/' + encodeURIComponent(ev.slug) + '" class="cmd-row">' +
                  '<div style="font-weight:600; font-size:14px; color:var(--ink);">' + esc(ev.title) + '</div>' +
                  '<div class="mono muted" style="font-size:11px;">Impact ' + esc(ev.market_impact_score) + '/100 &middot; ' + esc(ev.event_date) + semTag + '</div>' +
                  '</a>';
              });
            }
          }
        } catch (_) {}
        if (!html) {
          html = '<div class="muted" style="font-size:13.5px;">No matches for "' + esc(q) + '".</div>';
        }
        cmdRes.innerHTML = html;
      }, 150);
    });
  }

  // 6. Progressive Load More (Explicit Click + Live Counter + Optional Show All — keeps footer reachable)
  function initLazyFeeds() {
    var containers = document.querySelectorAll('[data-lazy-feed]');
    containers.forEach(function (container) {
      var batchSize = parseInt(container.getAttribute('data-lazy-batch') || '10', 10);
      var btnId = container.getAttribute('data-lazy-btn');
      var btn = btnId ? document.getElementById(btnId) : null;
      var allBtn = btnId ? document.getElementById(btnId + 'All') : null;
      var countEl = btnId ? document.getElementById(btnId + 'Count') : null;

      function updateMeta() {
        var totalItems = container.querySelectorAll('.js-lazy-item:not(.wl-hidden)').length;
        var hiddenItems = container.querySelectorAll('.js-lazy-item.feed-card-hidden:not(.wl-hidden)').length;
        var shown = Math.max(0, totalItems - hiddenItems);
        if (countEl) {
          countEl.textContent = 'Showing ' + shown + ' of ' + totalItems + ' on this page';
        }
        if (btn) {
          if (hiddenItems <= 0) {
            btn.style.display = 'none';
            if (allBtn) allBtn.style.display = 'none';
          } else {
            btn.style.display = '';
            btn.textContent = 'Load ' + Math.min(batchSize, hiddenItems) + ' More (' + hiddenItems + ' left)';
            if (allBtn) allBtn.style.display = '';
          }
        }
      }

      function revealNext(count) {
        var hidden = container.querySelectorAll('.js-lazy-item.feed-card-hidden:not(.wl-hidden)');
        var take = Math.min(count, hidden.length);
        for (var i = 0; i < take; i++) {
          hidden[i].classList.remove('feed-card-hidden');
          hidden[i].classList.add('feed-card-reveal');
        }
        updateMeta();
      }

      if (btn) {
        btn.addEventListener('click', function () { revealNext(batchSize); });
      }
      if (allBtn) {
        allBtn.addEventListener('click', function () { revealNext(9999); });
      }
      updateMeta();
    });
  }
  initLazyFeeds();

  // 6b. Client-Side Sortable Table Headers (th[data-sortable])
  function parseSortVal(txt) {
    var clean = String(txt || '').trim();
    if (!clean || clean === '—' || clean === '-') return { num: NaN, str: clean.toLowerCase() };
    var first = clean.split(/[\n\/]/)[0].trim();
    var m = first.match(/^([+-]?)\s*[$₹€£]?\s*([+-]?\d{1,3}(?:,\d{3})*(?:\.\d+)?|[+-]?\d+(?:\.\d+)?)\s*(%|x|bps|d|B|M|Cr)?/i);
    if (m) {
      var sign = m[1] === '-' ? -1 : 1;
      var raw = m[2].replace(/,/g, '');
      var n = parseFloat(raw);
      if (!isNaN(n)) {
        if (m[1] === '-' && n > 0) n = -n;
        else if (m[1] === '+' && n < 0) n = -n;
        else n = sign === -1 && raw.charAt(0) === '-' ? n : n;
        return { num: n, str: clean.toLowerCase() };
      }
    }
    return { num: NaN, str: clean.toLowerCase() };
  }

  // Make sortable headers keyboard-accessible (tabindex + aria-sort + Enter/Space)
  document.querySelectorAll('th[data-sortable]').forEach(function (th) {
    if (!th.hasAttribute('tabindex')) th.setAttribute('tabindex', '0');
    if (!th.hasAttribute('role')) th.setAttribute('role', 'button');
    if (!th.hasAttribute('aria-sort')) th.setAttribute('aria-sort', 'none');
  });

  function sortByHeader(th) {
    var table = th.closest('table');
    if (!table || !table.tBodies || !table.tBodies[0]) return;
    var tbody = table.tBodies[0];
    var headers = Array.prototype.slice.call(th.parentNode.children);
    var colIdx = headers.indexOf(th);
    if (colIdx < 0) return;

    var curAsc = th.classList.contains('sort-asc');
    var nextAsc = !curAsc;
    headers.forEach(function (h) {
      h.classList.remove('sort-asc', 'sort-desc');
      if (h.hasAttribute('data-sortable')) h.setAttribute('aria-sort', 'none');
    });
    th.classList.add(nextAsc ? 'sort-asc' : 'sort-desc');
    th.setAttribute('aria-sort', nextAsc ? 'ascending' : 'descending');

    var rows = Array.prototype.slice.call(tbody.querySelectorAll('tr'));
    if (rows.length <= 1) return;
    rows.sort(function (ra, rb) {
      var ca = ra.children[colIdx];
      var cb = rb.children[colIdx];
      var a = parseSortVal(ca ? (ca.getAttribute('data-sort') || ca.textContent) : '');
      var b = parseSortVal(cb ? (cb.getAttribute('data-sort') || cb.textContent) : '');
      var aIsNum = !isNaN(a.num);
      var bIsNum = !isNaN(b.num);
      if (aIsNum && bIsNum) return nextAsc ? (a.num - b.num) : (b.num - a.num);
      if (aIsNum && !bIsNum) return -1;
      if (!aIsNum && bIsNum) return 1;
      return nextAsc ? a.str.localeCompare(b.str) : b.str.localeCompare(a.str);
    });
    rows.forEach(function (r) { tbody.appendChild(r); });
  }

  document.addEventListener('click', function (e) {
    var th = e.target && e.target.closest ? e.target.closest('th[data-sortable]') : null;
    if (!th) return;
    sortByHeader(th);
  });
  document.addEventListener('keydown', function (e) {
    if (e.key !== 'Enter' && e.key !== ' ') return;
    var th = e.target && e.target.closest ? e.target.closest('th[data-sortable]') : null;
    if (!th || (e.target && e.target.classList && e.target.classList.contains('tip-icon'))) return;
    e.preventDefault();
    sortByHeader(th);
  });

  // 7. Zero-Latency Hover/Touch Link Prefetching
  var prefetched = {};
  function prefetchLink(e) {
    var a = e.target && e.target.closest ? e.target.closest('a[href^="/"]') : null;
    if (!a) return;
    var href = a.getAttribute('href') || '';
    if (!href || prefetched[href] || href.indexOf('/api/') === 0 || href.indexOf('/_internal/') === 0 || href.indexOf('#') === 0) return;
    if (navigator.connection && (navigator.connection.saveData || /2g/.test(navigator.connection.effectiveType || ''))) return;
    prefetched[href] = true;
    var lnk = document.createElement('link');
    lnk.rel = 'prefetch';
    lnk.as = 'document';
    lnk.href = href;
    document.head.appendChild(lnk);
  }
  document.addEventListener('pointerover', prefetchLink, { passive: true });
  document.addEventListener('touchstart', prefetchLink, { passive: true });

  // 8. Top 2.5px Instant Navigation Progress Bar
  var navBar = document.getElementById('navProgressBar');
  function startNavProgress() {
    if (!navBar) return;
    navBar.classList.add('is-active');
    navBar.style.width = '38%';
    setTimeout(function () { if (navBar.classList.contains('is-active')) navBar.style.width = '76%'; }, 160);
    setTimeout(function () { if (navBar.classList.contains('is-active')) navBar.style.width = '90%'; }, 850);
  }
  function resetNavProgress() {
    if (!navBar) return;
    navBar.classList.remove('is-active');
    navBar.style.width = '0%';
  }
  document.addEventListener('click', function (e) {
    if (e.defaultPrevented || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button !== 0) return;
    var a = e.target && e.target.closest ? e.target.closest('a[href]') : null;
    if (!a || a.target === '_blank' || a.hasAttribute('download')) return;
    var href = a.getAttribute('href') || '';
    if (!href || href.charAt(0) === '#' || href.indexOf('javascript:') === 0 || href.indexOf('.csv') !== -1) return;
    if (href.charAt(0) === '/' || href.indexOf(window.location.origin) === 0) startNavProgress();
  });
  window.addEventListener('pageshow', resetNavProgress);

  // 9. Polite Citation Attribution on Long Copy (>= 220 chars)
  document.addEventListener('copy', function (e) {
    try {
      var sel = window.getSelection ? window.getSelection().toString() : '';
      if (sel && sel.length >= 220 && e.clipboardData) {
        e.preventDefault();
        e.clipboardData.setData('text/plain', sel + '\n\nSource: Causal Lab — ' + window.location.href);
      }
    } catch (_) {}
  });
})();
