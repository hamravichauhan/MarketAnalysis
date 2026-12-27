/* Causal Lab — Zero-Backend Static Site Adapter (ONLY loaded in static dist/ builds)
 * Lets Search (/), What-If Simulator, 3M/1Y/5Y Price Toggles, Ripple Graph & Sector Replay
 * run 100% client-side with zero server needed (HF Static Space / Cloudflare Pages).
 */
(function () {
  var _cache = {};
  var _origFetch = window.fetch ? window.fetch.bind(window) : null;
  if (!_origFetch) return;

  function loadJson(url) {
    if (_cache[url]) return Promise.resolve(_cache[url]);
    return _origFetch(url).then(function (r) {
      if (!r.ok) throw new Error('HTTP ' + r.status);
      return r.json();
    }).then(function (d) {
      _cache[url] = d;
      return d;
    });
  }

  function jsonResp(obj) {
    return new Response(JSON.stringify(obj), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    });
  }

  function shockSim(betasData, params) {
    var brent = Number(params.get('brent_pct') || 0);
    var us10yBps = Number(params.get('us10y_bps') || 0);
    var inr = Number(params.get('usd_inr_pct') || 0);
    var jpy = Number(params.get('usd_jpy_pct') || 0);
    var cu = Number(params.get('copper_pct') || 0);
    var us10yLvl = Number(betasData.us10y_level || 4.2);
    var us10yPct = us10yLvl > 0 ? ((us10yBps / 100.0) / us10yLvl) * 100.0 : 0;

    var hasShock = Math.abs(brent) + Math.abs(us10yBps) + Math.abs(inr) + Math.abs(jpy) + Math.abs(cu) > 0.01;
    var rows = [];
    (betasData.companies || []).forEach(function (c) {
      var b = c.betas || {};
      var est =
        (b.BRENT || 0) * brent +
        (b.US10Y || 0) * us10yPct +
        (b.USD_INR || 0) * inr +
        (b.USD_JPY || 0) * jpy +
        (b.COPPER || 0) * cu;
      est = Math.max(-35, Math.min(35, est));
      if (hasShock && Math.abs(est) >= 0.01) {
        rows.push({
          ticker: c.ticker,
          name: c.name,
          hub: c.hub,
          sector: c.sector,
          est_move_pct: Number(est.toFixed(2)),
          analog_5y: null,
        });
      }
    });
    rows.sort(function (a, b) { return b.est_move_pct - a.est_move_pct; });
    var ben = rows.slice(0, 5);
    var pres = rows.slice(-5).reverse();
    var chartRows = ben.concat(pres.slice().reverse());
    return {
      has_shock: hasShock,
      dominant_factor: hasShock ? 'Custom Shock' : 'None',
      dominant_direction: '',
      company_count: (betasData.companies || []).length,
      beneficiaries: ben,
      pressured: pres,
      chart: {
        type: 'hbar',
        unit: '%',
        left: 96,
        labels: chartRows.map(function (r) { return r.ticker; }),
        values: chartRows.map(function (r) { return r.est_move_pct; }),
      },
    };
  }

  var SHOCK_DEFS = {
    none: { label: 'None (Neutral)', betas: {} },
    oil_up: { label: 'Oil +15%', betas: { BRENT: 15.0 } },
    chip_curb: { label: 'Chip Export Curb', betas: {}, channel: 'semi_export_controls' },
    rates_up: { label: 'Rates +50 bps', betas: { US10Y: 11.9 } },
    copper_up: { label: 'Copper +15%', betas: { COPPER: 15.0 } },
    strong_usd: { label: 'Strong USD (+5%)', betas: { DXY: 5.0, USD_INR: 5.0, USD_JPY: 5.0 } },
  };

  function applyShockToNode(node, shockKey, betaMap) {
    if (!node) return node;
    var out = Object.assign({}, node);
    var def = SHOCK_DEFS[shockKey] || SHOCK_DEFS.none;
    var rec = betaMap[String(node.id || '').toUpperCase()];
    if (shockKey === 'none' || !rec) {
      out.effect = { tone: 'neutral', est_pct: null, label: '' };
      return out;
    }
    var est = 0;
    var used = false;
    Object.keys(def.betas || {}).forEach(function (mk) {
      if (rec.betas && rec.betas[mk] !== undefined) {
        est += Number(rec.betas[mk]) * Number(def.betas[mk]);
        used = true;
      }
    });
    if (used && Math.abs(est) >= 0.4) {
      est = Math.max(-25, Math.min(25, est));
      out.effect = { tone: est > 0 ? 'boost' : 'pressure', est_pct: Number(est.toFixed(1)), label: (est >= 0 ? '+' : '') + est.toFixed(1) + '%' };
    } else if (def.channel && rec.sens && rec.sens[def.channel]) {
      var sv = Number(rec.sens[def.channel]);
      out.effect = { tone: sv > 0 ? 'boost' : 'pressure', est_pct: null, label: sv > 0 ? 'Boost' : 'Pressure' };
    } else {
      out.effect = { tone: 'neutral', est_pct: null, label: '' };
    }
    return out;
  }

  window.fetch = function (input, init) {
    var rawUrl = typeof input === 'string' ? input : (input && input.url) || '';
    if (!rawUrl || rawUrl.indexOf('/api/v1/') === -1) return _origFetch(input, init);
    var u;
    try { u = new URL(rawUrl, window.location.origin); } catch (_) { return _origFetch(input, init); }
    var path = u.pathname;

    if (path === '/api/v1/search') {
      var q = String(u.searchParams.get('q') || '').trim().toLowerCase();
      return loadJson('/api/v1/search-index.json').then(function (idx) {
        var cos = (idx.companies || []).filter(function (c) {
          return (c.ticker + ' ' + c.name + ' ' + (c.sector || '')).toLowerCase().indexOf(q) !== -1;
        }).slice(0, 6);
        var evs = (idx.events || []).filter(function (e) {
          return (e.title + ' ' + (e.summary || '')).toLowerCase().indexOf(q) !== -1;
        }).slice(0, 6);
        return jsonResp({ query: q, companies: cos, events: evs });
      });
    }

    var mPrice = path.match(/^\/api\/v1\/companies\/([^/]+)\/prices$/);
    if (mPrice) {
      var tk = decodeURIComponent(mPrice[1]).toUpperCase();
      var rng = (u.searchParams.get('range') || '3m').toLowerCase();
      return loadJson('/api/v1/companies/' + encodeURIComponent(tk) + '/prices/' + rng + '.json').then(jsonResp);
    }

    var mNet = path.match(/^\/api\/v1\/network\/([^/]+)$/);
    if (mNet) {
      var ntk = decodeURIComponent(mNet[1]).toUpperCase();
      var shock = u.searchParams.get('shock') || 'none';
      return Promise.all([
        loadJson('/api/v1/network/' + encodeURIComponent(ntk) + '.json'),
        loadJson('/api/v1/compare/betas.json'),
      ]).then(function (pair) {
        var net = pair[0];
        var betas = pair[1];
        var bMap = {};
        (betas.companies || []).forEach(function (c) { bMap[c.ticker.toUpperCase()] = c; });
        var cloned = Object.assign({}, net, {
          shock: shock,
          shock_label: (SHOCK_DEFS[shock] || SHOCK_DEFS.none).label,
          focus: applyShockToNode(net.focus, shock, bMap),
          upstream: (net.upstream || []).map(function (n) { return applyShockToNode(n, shock, bMap); }),
          downstream: (net.downstream || []).map(function (n) { return applyShockToNode(n, shock, bMap); }),
          competitors: (net.competitors || []).map(function (n) { return applyShockToNode(n, shock, bMap); }),
        });
        return jsonResp(cloned);
      });
    }

    if (path === '/api/v1/compare/simulate') {
      return loadJson('/api/v1/compare/betas.json').then(function (betas) {
        return jsonResp(shockSim(betas, u.searchParams));
      });
    }

    if (path === '/api/v1/playground/sector-replay') {
      return loadJson('/api/v1/playground/sector-replay/1.json').then(jsonResp);
    }

    return _origFetch(input, init);
  };

  // Rewrite query-param tab links cleanly to pre-rendered static directories
  function rewriteLinks() {
    document.querySelectorAll('a[href]').forEach(function (a) {
      var href = a.getAttribute('href') || '';
      if (href.indexOf('?') === -1 || href.charAt(0) !== '/') return;
      var parts = href.split('?');
      var base = parts[0];
      var qs = new URLSearchParams(parts[1]);
      if (base === '/playground' && qs.has('tab')) {
        var tab = qs.get('tab');
        if (tab === 'heatmap') {
          var tf = qs.get('tf') || '1m';
          var lens = qs.get('lens') || 'price';
          if (tf === '1m' && lens === 'price') a.setAttribute('href', '/playground/');
        } else if (['network', 'correlation', 'replay'].indexOf(tab) !== -1) {
          a.setAttribute('href', '/playground/' + tab + '/');
        }
      } else if (base === '/compare' && qs.has('view')) {
        var view = qs.get('view');
        if (view === 'thesis') a.setAttribute('href', '/compare/');
        else if (['companies', 'sectors', 'sources', 'simulator'].indexOf(view) !== -1) {
          a.setAttribute('href', '/compare/' + view + '/');
        }
      }
    });
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', rewriteLinks);
  else rewriteLinks();
})();
