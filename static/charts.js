/* Causal Lab — Editorial Intelligence Unified ECharts Engine (v11, Zero CDN) */
(function () {
  var _echartsPromise = null;
  var _instances = [];

  function loadEcharts() {
    if (window.echarts) return Promise.resolve(window.echarts);
    if (_echartsPromise) return _echartsPromise;
    _echartsPromise = new Promise(function (resolve, reject) {
      var s = document.createElement('script');
      s.src = '/static/echarts.common.min.js';
      s.async = true;
      s.onload = function () { resolve(window.echarts); };
      s.onerror = reject;
      document.head.appendChild(s);
    });
    return _echartsPromise;
  }

  function cssVar(name, fallback) {
    try {
      var v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
      return v || fallback;
    } catch (_) {
      return fallback;
    }
  }

  function themeColors() {
    var dark = document.documentElement.getAttribute('data-theme') === 'dark';
    var accent = cssVar('--accent', dark ? '#6E8BFF' : '#3B4CCA');
    var up = cssVar('--up', dark ? '#4CC38A' : '#137A4B');
    var down = cssVar('--down', dark ? '#FF7A70' : '#B42318');
    var mixed = cssVar('--mixed', dark ? '#E5B454' : '#8A5A00');
    return {
      dark: dark,
      text: cssVar('--text-sec', dark ? '#9AA5B1' : '#5B6673'),
      ink: cssVar('--text', dark ? '#E8EBEF' : '#17202A'),
      grid: cssVar('--line', dark ? '#2A323D' : '#E3E7EC'),
      zero: cssVar('--line-strong', dark ? '#3E4A59' : '#C5CDD8'),
      accent: down,
      brand: accent,
      pos: up,
      info: accent,
      warn: mixed,
      muted: cssVar('--ink-400', dark ? '#6D7A89' : '#8B96A4'),
      bg: cssVar('--card', dark ? '#13161B' : '#FFFFFF'),
      palette: dark
        ? [accent, up, mixed, down, '#7CC4FA']
        : [accent, up, mixed, down, '#1D6FA5'],
    };
  }

  function baseTooltip(c, extraFormatter) {
    var tt = {
      trigger: 'axis',
      backgroundColor: c.bg,
      borderColor: c.zero,
      borderWidth: 1,
      padding: [8, 11],
      extraCssText: 'border-radius:8px; box-shadow:0 8px 24px rgba(0,0,0,' + (c.dark ? '0.45' : '0.12') + ');',
      textStyle: { color: c.ink, fontFamily: 'Inter, sans-serif', fontSize: 12 },
    };
    if (extraFormatter) tt.formatter = extraFormatter;
    return tt;
  }

  function summarizeSpecAria(spec) {
    if (!spec) return 'Interactive market chart';
    if (spec.aria_label) return spec.aria_label;
    var kind = spec.type || 'line';
    if (spec.label) return spec.label + ' ' + kind + ' chart';
    if (Array.isArray(spec.labels) && spec.labels.length) {
      return kind + ' chart across ' + spec.labels.length + ' items';
    }
    if (Array.isArray(spec.series) && spec.series.length) {
      return 'Comparison chart: ' + spec.series.map(function (s) { return s.name; }).join(', ');
    }
    return 'Interactive ' + kind + ' chart';
  }

  function buildOption(spec, c, width) {
    var unit = spec.unit !== undefined ? spec.unit : '%';
    var animMs = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches ? 0 : 150;
    var gridLine = { lineStyle: { color: c.grid, type: 'dashed' } };
    var isNarrow = (width || window.innerWidth || 800) < 460;

    if (spec.type === 'bar') {
      var labelsList = spec.labels || [];
      var many = labelsList.length > 7 || (isNarrow && labelsList.length >= 4);
      var hasLong = labelsList.some(function (l) { return String(l).length > (isNarrow ? 6 : 10); });
      var rot = many || hasLong;
      return {
        animationDuration: animMs,
        grid: { left: rot ? (isNarrow ? 26 : 36) : 14, right: 16, top: 20, bottom: rot ? 14 : 10, containLabel: true },
        tooltip: baseTooltip(c),
        xAxis: {
          type: 'category',
          data: labelsList,
          axisLabel: {
            color: c.text,
            fontFamily: 'Inter, sans-serif',
            fontSize: isNarrow ? 9 : 10,
            interval: 0,
            rotate: rot ? (isNarrow ? 34 : 28) : 0,
            width: isNarrow && rot ? 74 : undefined,
            overflow: isNarrow && rot ? 'truncate' : 'none',
          },
          axisLine: { lineStyle: { color: c.zero } },
          axisTick: { show: false },
        },
        yAxis: {
          type: 'value',
          axisLabel: {
            color: c.text,
            formatter: unit === '$'
              ? function (v) { return (v < 0 ? '-$' : '$') + Math.abs(v); }
              : '{value}' + unit,
            fontFamily: 'Inter, sans-serif',
            fontSize: 11,
          },
          splitLine: gridLine,
        },
        series: [{
          type: 'bar',
          barMaxWidth: 34,
          data: (spec.values || []).map(function (v) {
            var num = Number(v);
            return {
              value: v,
              itemStyle: {
                color: num >= 0 ? c.pos : c.accent,
                borderRadius: num >= 0 ? [4, 4, 0, 0] : [0, 0, 4, 4],
              },
            };
          }),
          markLine: {
            silent: true,
            symbol: 'none',
            label: { show: false },
            lineStyle: { color: c.zero, width: 1, type: 'solid' },
            data: [{ yAxis: 0 }],
          },
        }],
      };
    }

    if (spec.type === 'hbar') {
      var labels = (spec.labels || []).slice().reverse();
      var values = (spec.values || []).slice().reverse();
      var isScore = spec.color_mode === 'score';
      var isSwing = spec.tooltip_mode === 'swing';
      var nums = values.map(Number).filter(function (n) { return !isNaN(n); });
      var minVal = nums.length ? Math.min.apply(null, nums) : 0;
      var maxVal = nums.length ? Math.max.apply(null, nums) : 0;
      var xMin = minVal < 0 ? Math.floor(minVal * (isNarrow ? 1.42 : 1.28) * 10) / 10 : undefined;
      var xMax = spec.max !== undefined
        ? spec.max
        : (maxVal > 0 ? Math.ceil(maxVal * (isNarrow ? 1.35 : 1.22) * 10) / 10 : undefined);
      return {
        animationDuration: animMs,
        grid: { left: isNarrow ? 8 : (spec.left || 134), right: isNarrow ? 34 : 48, top: 14, bottom: 26, containLabel: isNarrow },
        tooltip: baseTooltip(c, isSwing ? function (params) {
          var p = Array.isArray(params) ? params[0] : params;
          var n = Number(p.value);
          var dir = n >= 0 ? 'higher than usual' : 'lower than usual';
          return '<strong>' + p.name + '</strong><br/>' +
            Math.abs(n).toFixed(1) + 'x normal daily swing (' + dir + ')';
        } : undefined),
        xAxis: {
          type: 'value',
          min: xMin,
          max: xMax,
          axisLabel: { color: c.text, formatter: '{value}' + unit, fontFamily: 'Inter, sans-serif', fontSize: 10 },
          splitLine: gridLine,
        },
        yAxis: {
          type: 'category',
          data: labels,
          axisLabel: {
            color: c.text,
            fontFamily: 'Inter, sans-serif',
            fontSize: isNarrow ? 9.5 : 10.5,
            width: isNarrow ? 88 : undefined,
            overflow: isNarrow ? 'truncate' : 'none',
          },
          axisLine: { lineStyle: { color: c.zero } },
          axisTick: { show: false },
        },
        series: [{
          type: 'bar',
          barMaxWidth: 18,
          data: values.map(function (v) {
            var n = Number(v);
            var col = isScore
              ? (n >= 62 ? c.pos : (n <= 42 ? c.accent : c.info))
              : (n >= 0 ? c.pos : c.accent);
            return {
              value: v,
              itemStyle: {
                color: col,
                borderRadius: n >= 0 ? [0, 4, 4, 0] : [4, 0, 0, 4],
              },
              label: {
                show: true,
                position: n >= 0 ? 'right' : 'left',
                distance: 5,
                color: c.text,
                fontFamily: 'Inter, sans-serif',
                fontSize: 10,
                formatter: function (p) {
                  var val = Number(p.value);
                  return (isSwing ? val.toFixed(1) : p.value) + unit;
                },
              },
            };
          }),
          markLine: isScore ? undefined : {
            silent: true,
            symbol: 'none',
            label: { show: false },
            lineStyle: { color: c.zero, width: 1, type: 'solid' },
            data: [{ xAxis: 0 }],
          },
        }],
      };
    }

    if (spec.type === 'stacked_hbar') {
      var sLabels = (spec.labels || []).slice().reverse();
      var sSeries = (spec.series || []).map(function (s, idx) {
        return {
          name: s.name,
          type: 'bar',
          stack: 'total',
          barMaxWidth: 18,
          itemStyle: { color: c.palette[idx % c.palette.length] },
          data: (s.values || []).slice().reverse(),
        };
      });
      return {
        animationDuration: animMs,
        legend: { top: 0, textStyle: { color: c.text, fontFamily: 'Inter, sans-serif', fontSize: 10 } },
        grid: { left: spec.left || 148, right: 20, top: 30, bottom: 24 },
        tooltip: Object.assign(baseTooltip(c), { axisPointer: { type: 'shadow' } }),
        xAxis: {
          type: 'value',
          max: spec.max || 100,
          axisLabel: { color: c.text, fontFamily: 'Inter, sans-serif', fontSize: 10 },
          splitLine: gridLine,
        },
        yAxis: {
          type: 'category',
          data: sLabels,
          axisLabel: { color: c.text, fontFamily: 'Inter, sans-serif', fontSize: 10.5 },
          axisLine: { lineStyle: { color: c.zero } },
          axisTick: { show: false },
        },
        series: sSeries,
      };
    }

    if (spec.type === 'grouped_bar') {
      var gSeries = (spec.series || []).map(function (s, idx) {
        return {
          name: s.name,
          type: 'bar',
          barMaxWidth: 22,
          itemStyle: { color: c.palette[idx % c.palette.length], borderRadius: [4, 4, 0, 0] },
          data: s.values || [],
        };
      });
      return {
        animationDuration: animMs,
        legend: { top: 0, textStyle: { color: c.text, fontFamily: 'Inter, sans-serif', fontSize: 10.5 } },
        grid: { left: 48, right: 16, top: 34, bottom: 28 },
        tooltip: baseTooltip(c),
        xAxis: {
          type: 'category',
          data: spec.labels || [],
          axisLabel: { color: c.text, fontFamily: 'Inter, sans-serif', fontSize: 10.5, interval: 0 },
          axisLine: { lineStyle: { color: c.zero } },
          axisTick: { show: false },
        },
        yAxis: {
          type: 'value',
          axisLabel: { color: c.text, formatter: '{value}' + unit, fontFamily: 'Inter, sans-serif', fontSize: 10.5 },
          splitLine: gridLine,
        },
        series: gSeries,
      };
    }

    if (spec.type === 'scatter') {
      var pts = (spec.points || []).map(function (pt) {
        var col = pt.group === 'TAILWIND' || pt.group === 'LEADING'
          ? c.pos
          : (pt.group === 'HEADWIND' || pt.group === 'PRESSURED' ? c.accent : c.info);
        return {
          name: pt.name || '',
          value: [pt.x, pt.y, pt.size || 12],
          itemStyle: { color: col, opacity: pt.opacity !== undefined ? pt.opacity : 0.88 },
        };
      });
      var markLines = [{ xAxis: 0 }, { yAxis: 0 }];
      if (Array.isArray(spec.regression) && spec.regression.length === 2) {
        markLines.push([
          { coord: spec.regression[0], lineStyle: { color: c.info, width: 1.8, type: 'solid' } },
          { coord: spec.regression[1] },
        ]);
      }
      var graphic = spec.quadrants ? [
        { type: 'text', right: 34, top: 38, silent: true, style: { text: 'LEADING', fill: c.pos, opacity: 0.48, font: '700 10px Inter, sans-serif' } },
        { type: 'text', left: 64, top: 38, silent: true, style: { text: 'IMPROVING', fill: c.info, opacity: 0.48, font: '700 10px Inter, sans-serif' } },
        { type: 'text', right: 34, bottom: 52, silent: true, style: { text: 'WEAKENING', fill: c.warn, opacity: 0.48, font: '700 10px Inter, sans-serif' } },
        { type: 'text', left: 64, bottom: 52, silent: true, style: { text: 'LAGGING', fill: c.accent, opacity: 0.48, font: '700 10px Inter, sans-serif' } },
      ] : [];

      return {
        animationDuration: animMs,
        graphic: graphic,
        grid: { left: 56, right: 28, top: 34, bottom: 44 },
        tooltip: {
          trigger: 'item',
          backgroundColor: c.bg,
          borderColor: c.zero,
          borderWidth: 1,
          padding: [8, 11],
          extraCssText: 'border-radius:8px; box-shadow:0 8px 24px rgba(0,0,0,' + (c.dark ? '0.45' : '0.12') + ');',
          textStyle: { color: c.ink, fontFamily: 'Inter, sans-serif', fontSize: 12 },
          formatter: function (p) {
            return '<strong>' + p.data.name + '</strong><br/>' +
              (spec.x_label || 'X') + ': ' + p.data.value[0] + '<br/>' +
              (spec.y_label || 'Y') + ': ' + p.data.value[1];
          },
        },
        xAxis: {
          type: 'value',
          name: spec.x_label || '',
          nameLocation: 'middle',
          nameGap: 26,
          nameTextStyle: { color: c.text, fontFamily: 'Inter, sans-serif', fontSize: 11 },
          axisLabel: { color: c.text, fontFamily: 'Inter, sans-serif', fontSize: 10 },
          splitLine: gridLine,
        },
        yAxis: {
          type: 'value',
          name: spec.y_label || '',
          nameGap: 14,
          nameTextStyle: { color: c.text, fontFamily: 'Inter, sans-serif', fontSize: 11 },
          axisLabel: { color: c.text, fontFamily: 'Inter, sans-serif', fontSize: 10 },
          splitLine: gridLine,
        },
        series: [{
          type: 'scatter',
          symbolSize: function (val) { return Math.max(7, Math.min(22, Number(val[2] || 12))); },
          label: {
            show: spec.show_labels !== false,
            position: 'top',
            distance: 5,
            formatter: function (p) { return (p.data.name || '').slice(0, 12); },
            color: c.text,
            fontFamily: 'Inter, sans-serif',
            fontSize: 9.5,
          },
          labelLayout: { hideOverlap: true },
          data: pts,
          markLine: {
            silent: true,
            symbol: 'none',
            label: { show: false },
            lineStyle: { color: c.zero, width: 1, type: 'dashed' },
            data: markLines,
          },
        }],
      };
    }

    if (spec.type === 'donut') {
      var dData = (spec.items || []).map(function (it, idx) {
        var col = it.tone === 'pos' ? c.pos
          : (it.tone === 'neg' ? c.accent
            : (it.tone === 'info' ? c.info
              : (it.tone === 'muted' ? c.muted : c.palette[idx % c.palette.length])));
        return { name: it.name, value: it.value, itemStyle: { color: col } };
      });
      return {
        animationDuration: animMs,
        tooltip: {
          trigger: 'item', backgroundColor: c.bg, borderColor: c.zero, borderWidth: 1,
          extraCssText: 'border-radius:8px;',
          textStyle: { color: c.ink, fontFamily: 'Inter, sans-serif', fontSize: 12 },
          formatter: '{b}: {c} ({d}%)',
        },
        legend: { bottom: 0, textStyle: { color: c.text, fontFamily: 'Inter, sans-serif', fontSize: 11 } },
        series: [{
          type: 'pie',
          radius: ['48%', '73%'],
          center: ['50%', '44%'],
          avoidLabelOverlap: true,
          itemStyle: { borderColor: c.bg, borderWidth: 2 },
          label: { color: c.text, fontFamily: 'Inter, sans-serif', fontSize: 11, formatter: '{b}: {c}' },
          data: dData,
        }],
      };
    }

    if (spec.type === 'multiline') {
      var mlZoom = spec.zoom === true;
      var seriesList = (spec.series || []).map(function (s, idx) {
        return {
          name: s.name || ('Series ' + (idx + 1)),
          type: 'line',
          showSymbol: false,
          smooth: false,
          connectNulls: true,
          lineStyle: { width: 2.2, color: c.palette[idx % c.palette.length] },
          itemStyle: { color: c.palette[idx % c.palette.length] },
          data: s.values || [],
        };
      });
      return {
        animationDuration: animMs,
        legend: { top: 0, textStyle: { color: c.text, fontFamily: 'Inter, sans-serif', fontSize: 11 } },
        grid: { left: 10, right: 18, top: 34, bottom: mlZoom ? 46 : 12, containLabel: true },
        tooltip: baseTooltip(c),
        dataZoom: mlZoom ? [
          { type: 'inside', throttle: 50 },
          { type: 'slider', height: 20, bottom: 8, borderColor: c.grid, fillerColor: 'rgba(200,69,30,0.12)', textStyle: { color: c.text, fontSize: 10 } },
        ] : [],
        xAxis: {
          type: 'category',
          data: spec.dates || [],
          axisLabel: { color: c.text, fontFamily: 'Inter, sans-serif', fontSize: 10 },
          axisLine: { lineStyle: { color: c.zero } },
        },
        yAxis: {
          type: 'value',
          scale: true,
          name: spec.y_label || '',
          nameTextStyle: { color: c.text, fontFamily: 'Inter, sans-serif', fontSize: 10 },
          axisLabel: {
            color: c.text,
            fontFamily: 'Inter, sans-serif',
            fontSize: 11,
            formatter: unit === '$'
              ? function (v) { return (v < 0 ? '-$' : '$') + Math.abs(v); }
              : '{value}',
          },
          splitLine: gridLine,
        },
        series: seriesList,
      };
    }

    var lineZoom = spec.zoom === true;
    var pins = Array.isArray(spec.pins) ? spec.pins : [];
    var markPt = pins.length ? {
      symbol: 'pin',
      symbolSize: 28,
      label: { show: true, fontSize: 9, color: '#fff', formatter: function (p) { return (p.data.kind || 'E').slice(0, 1); } },
      data: pins.map(function (pn) {
        var pCol = pn.tone === 'boost' ? c.pos : (pn.tone === 'pressure' ? c.accent : c.info);
        return {
          name: pn.kind + ': ' + pn.title,
          coord: [pn.date, pn.price],
          value: pn.kind,
          kind: pn.kind,
          url: pn.url,
          external: Boolean(pn.external),
          itemStyle: { color: pCol },
        };
      }),
    } : undefined;

    return {
      animationDuration: animMs,
      grid: { left: 10, right: 24, top: 24, bottom: lineZoom ? 46 : 10, containLabel: true },
      tooltip: baseTooltip(c, function (params) {
        var arr = Array.isArray(params) ? params : [params];
        var p = arr[0];
        if (!p) return '';
        var html = '<strong>' + p.axisValue + '</strong><br/>' + (spec.label || 'Price') + ': ' + Number(p.data).toLocaleString('en-US', { maximumFractionDigits: 2 });
        if (pins.length) {
          pins.forEach(function (pn) {
            if (pn.date === p.axisValue) {
              html += '<br/><span style="color:' + (pn.tone === 'boost' ? c.pos : (pn.tone === 'pressure' ? c.accent : c.info)) + ';">● ' + pn.kind + ':</span> ' + pn.title;
            }
          });
        }
        return html;
      }),
      dataZoom: lineZoom ? [
        { type: 'inside', throttle: 50 },
        { type: 'slider', height: 20, bottom: 8, borderColor: c.grid, fillerColor: 'rgba(200,69,30,0.12)', textStyle: { color: c.text, fontSize: 10 } },
      ] : [],
      xAxis: { type: 'category', data: spec.dates || [], axisLabel: { color: c.text, fontFamily: 'Inter, sans-serif', fontSize: 10 }, axisLine: { lineStyle: { color: c.zero } } },
      yAxis: { type: 'value', scale: true, axisLabel: { color: c.text, fontFamily: 'Inter, sans-serif', fontSize: 11 }, splitLine: gridLine },
      series: [{
        name: spec.label || '',
        type: 'line',
        showSymbol: false,
        smooth: false,
        lineStyle: { width: 2.2, color: c.brand },
        areaStyle: { color: c.brand, opacity: 0.08 },
        data: spec.values || [],
        markPoint: markPt,
      }],
    };
  }

  function bindChartEvents(el, chart) {
    if (el.dataset.evBound !== '1') {
      el.dataset.evBound = '1';
      var lastTs = 0;
      chart.on('click', function (params) {
        lastTs = Date.now();
        el.dispatchEvent(new CustomEvent('causal:chartclick', { bubbles: true, detail: params }));
      });
      var zr = chart.getZr && chart.getZr();
      if (zr) {
        zr.on('click', function (ev) {
          if (Date.now() - lastTs < 80) return;
          var curSpec;
          try { curSpec = JSON.parse(el.dataset.chart || '{}'); } catch (_) { return; }
          var pt = [ev.offsetX, ev.offsetY];
          if (!chart.containPixel('grid', pt)) return;
          var coord = chart.convertFromPixel({ seriesIndex: 0 }, pt);
          if (!coord || !coord.length) return;
          var idx = Math.round(coord[0]);
          if (curSpec.type === 'line' && Array.isArray(curSpec.dates) && idx >= 0 && idx < curSpec.dates.length) {
            lastTs = Date.now();
            el.dispatchEvent(new CustomEvent('causal:chartclick', {
              bubbles: true,
              detail: { componentType: 'series', seriesType: 'line', dataIndex: idx, name: curSpec.dates[idx], value: curSpec.values[idx] },
            }));
          } else if (curSpec.type === 'bar' && Array.isArray(curSpec.labels) && idx >= 0 && idx < curSpec.labels.length) {
            lastTs = Date.now();
            el.dispatchEvent(new CustomEvent('causal:chartclick', {
              bubbles: true,
              detail: { componentType: 'series', seriesType: 'bar', dataIndex: idx, name: curSpec.labels[idx], value: curSpec.values[idx] },
            }));
          } else if (curSpec.type === 'hbar' && Array.isArray(curSpec.labels)) {
            var revIdx = Math.round(coord[1]);
            var labels = curSpec.labels.slice().reverse();
            var vals = (curSpec.values || []).slice().reverse();
            if (revIdx >= 0 && revIdx < labels.length) {
              lastTs = Date.now();
              el.dispatchEvent(new CustomEvent('causal:chartclick', {
                bubbles: true,
                detail: { componentType: 'series', seriesType: 'bar', dataIndex: revIdx, name: labels[revIdx], value: vals[revIdx] },
              }));
            }
          }
        });
      }
    }
  }

  function renderChart(el) {
    if (el.dataset.rendered === '1') return;
    var raw = el.dataset.chart;
    if (!raw) return;
    var spec;
    try { spec = JSON.parse(raw); } catch (e) { return; }

    el.setAttribute('role', 'img');
    if (!el.getAttribute('aria-label')) {
      el.setAttribute('aria-label', summarizeSpecAria(spec));
    }

    loadEcharts().then(function (echarts) {
      var c = themeColors();
      var existing = echarts.getInstanceByDom(el);
      var chart = existing || echarts.init(el);
      var w = el.clientWidth || window.innerWidth;
      chart.setOption(buildOption(spec, c, w), true);
      bindChartEvents(el, chart);
      el.dataset.rendered = '1';
      if (!existing) _instances.push({ el: el, chart: chart });
    });
  }

  window.causalRenderChart = function (el, specObj) {
    if (!el || !specObj) return;
    el.dataset.chart = JSON.stringify(specObj);
    el.dataset.rendered = '0';
    renderChart(el);
  };
  window.causalThemeColors = themeColors;

  function initCharts() {
    var nodes = document.querySelectorAll('.js-echart');
    if (!nodes.length) return;
    if ('IntersectionObserver' in window) {
      var obs = new IntersectionObserver(function (entries) {
        entries.forEach(function (entry) {
          if (entry.isIntersecting) {
            renderChart(entry.target);
            obs.unobserve(entry.target);
          }
        });
      }, { rootMargin: '140px' });
      nodes.forEach(function (n) { obs.observe(n); });
    } else {
      nodes.forEach(renderChart);
    }
  }

  var _resizeTimer = null;
  function handleResize() {
    clearTimeout(_resizeTimer);
    _resizeTimer = setTimeout(function () {
      var c = themeColors();
      _instances.forEach(function (it) {
        try {
          var w = it.el.clientWidth || window.innerWidth;
          it.chart.resize({ width: w });
          var spec = JSON.parse(it.el.dataset.chart || '{}');
          if (spec && (spec.type === 'bar' || spec.type === 'hbar')) {
            it.chart.setOption(buildOption(spec, c, w), true);
          }
        } catch (_) {
          it.chart.resize();
        }
      });
    }, 90);
  }
  window.addEventListener('resize', handleResize);

  window.addEventListener('causallab:themechange', function () {
    var prev = _instances.slice();
    _instances = [];
    prev.forEach(function (it) {
      it.chart.dispose();
      it.el.dataset.rendered = '0';
      renderChart(it.el);
    });
  });

  if (document.readyState === 'loading') {
    document.addEventListener('DOMContentLoaded', initCharts);
  } else {
    initCharts();
  }
})();
