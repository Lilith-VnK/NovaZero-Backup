import * as S from './state.js';

const PAGE_SIZE = 50;
const CLASSES = ['CLEAN', 'EXPERIMENTAL', 'SUPERSEDED_PRE_FIX'];

const app = {
  cs: S.createClientState(),
  lb: null,
  catalog: null,
  matrix: null,
  compare: { key: '', data: null, loading: false, error: null },
  games: null,
  boardPrev: null,
  ui: {
    tab: 'live',
    selectedGameId: null,
    replay: null,
    followLive: true,
    navIdx: null,
    flip: false,
    lbClasses: new Set(CLASSES),
    compareA: '',
    compareB: '',
    filter: { model: '', eligibility: 'all', pairing: '', result: '', status: 'completed', page: 0 },
    recentFinished: [],
    pending: null,
    toast: null,
    lastError: null,
    hydration: new Map(),
    es: null,
    reconnectAttempt: 0,
    reconnectTimer: null,
    reconnectAt: null,
    refreshTimer: null,
    renderQueued: false,
  },
};

const $ = (id) => document.getElementById(id);

function esc(v) {
  return String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}

function cap(s) {
  return s ? s[0].toUpperCase() + s.slice(1) : s;
}

function fmtTime(iso) {
  if (!iso) return '\u2014';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return String(iso);
  return d.toISOString().slice(11, 19) + 'Z';
}

function fmtNum(v, digits = 1) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return '\u2014';
  return Number(v).toFixed(digits);
}

function fmtP(p) {
  if (p === null || p === undefined || !Number.isFinite(Number(p))) return '\u2014';
  const v = Number(p);
  if (v === 0) return '<1e-12';
  if (v < 1e-4) return v.toExponential(2);
  return v.toFixed(4);
}

function ciText(ci) {
  if (!ci || ci[0] === null || ci[0] === undefined || ci[1] === null || ci[1] === undefined) return '\u2014';
  return `[${fmtNum(ci[0], 1)}, ${fmtNum(ci[1], 1)}]`;
}

function tcLabel(tc) {
  if (!tc) return '10+0';
  if (tc.label) return tc.label;
  const m = tc.initial_ms !== undefined ? tc.initial_ms / 60000 : 10;
  const inc = tc.increment_ms !== undefined ? tc.increment_ms / 1000 : 0;
  return `${m}+${inc}`;
}

function badgeHtml(elig) {
  if (!elig) return '';
  return `<span class="badge ${esc(elig)}">${esc(S.ELIGIBILITY_LABELS[elig] || elig)}</span>`;
}

function toast(kind, msg) {
  app.ui.toast = { kind, msg, at: Date.now() };
  renderToast();
}

function renderToast() {
  const el = $('toast');
  if (!el) return;
  const t = app.ui.toast;
  if (!t) { el.textContent = ''; el.className = 'toast'; return; }
  el.textContent = t.msg;
  el.className = `toast ${t.kind === 'error' ? 'err' : t.kind}`;
}

function noteError(err) {
  app.ui.lastError = { message: err && err.message ? err.message : String(err), at: Date.now() };
  scheduleRender();
}

async function apiGet(url) {
  const res = await fetch(url, { headers: { Accept: 'application/json' }, cache: 'no-store' });
  let body = null;
  try { body = await res.json(); } catch { /* ignore */ }
  if (!res.ok) {
    const message = (body && body.error && body.error.message) || `HTTP ${res.status}`;
    const err = new Error(message);
    err.code = body && body.error ? body.error.code : null;
    err.status = res.status;
    err.details = body && body.error ? body.error : null;
    throw err;
  }
  return body;
}

async function apiPost(url, payload = {}) {
  const res = await fetch(url, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify(payload),
  });
  let body = null;
  try { body = await res.json(); } catch { /* ignore */ }
  if (!res.ok) {
    const message = (body && body.error && body.error.message) || `HTTP ${res.status}`;
    const err = new Error(message);
    err.code = body && body.error ? body.error.code : null;
    err.status = res.status;
    err.details = body && body.error ? body.error : null;
    throw err;
  }
  return body;
}

function modelIndex() {
  const map = new Map();
  if (app.catalog && Array.isArray(app.catalog.discovered)) {
    for (const m of app.catalog.discovered) map.set(m.model_id, m);
  }
  for (const m of app.cs.models || []) {
    if (m && m.model_id) map.set(m.model_id, { ...(map.get(m.model_id) || {}), ...m });
  }
  return map;
}

function compareModelIds() {
  const seen = new Set();
  const list = [];
  const add = (id) => { if (id && !seen.has(id)) { seen.add(id); list.push(id); } };
  for (const m of app.cs.tournament.models || []) add(m.model_id || m);
  for (const m of (app.catalog && app.catalog.registered) || []) add(m.model_id || m);
  for (const id of (app.catalog && app.catalog.manifest && app.catalog.manifest.registered_models) || []) add(id);
  for (const m of (app.catalog && app.catalog.discovered) || []) add(m.model_id);
  return list;
}

// ---------------------------------------------------------------------------
// Data refresh
// ---------------------------------------------------------------------------

async function refreshState() {
  try {
    const snap = await apiGet('/api/state');
    S.applySnapshot(app.cs, snap);
    for (const g of app.cs.activeGames.values()) {
      if (g.needs_timeline || g.timeline_stale) hydrateGame(g.game_id);
    }
    if (app.ui.tab === 'live' && app.ui.selectedGameId && !app.ui.replay && !app.cs.activeGames.has(app.ui.selectedGameId)) {
      app.ui.selectedGameId = null;
    }
    scheduleRender();
  } catch (err) {
    noteError(err);
  }
}

async function refreshLeaderboard() {
  try {
    app.lb = await apiGet('/api/leaderboard');
    if (app.lb && Array.isArray(app.lb.rows)) app.cs.leaderboard = app.lb.rows;
    if (app.lb && app.lb.games_completed !== undefined) {
      app.cs.statsMeta = { ...app.cs.statsMeta, final_available: !!app.lb.final, provisional: app.lb.provisional };
    }
    scheduleRender();
  } catch (err) {
    noteError(err);
  }
}

async function refreshMatrix() {
  try {
    app.matrix = await apiGet('/api/matrix');
    scheduleRender();
  } catch (err) {
    noteError(err);
  }
}

async function refreshCatalog() {
  try {
    app.catalog = await apiGet('/api/models');
    scheduleRender();
  } catch (err) {
    noteError(err);
  }
}

function hydrateGame(id) {
  if (app.ui.hydration.has(id)) return app.ui.hydration.get(id);
  const p = (async () => {
    try {
      const data = await apiGet(`/api/games/${encodeURIComponent(id)}`);
      const g = app.cs.activeGames.get(id);
      if (g && data.status === 'active' && data.game) {
        S.mergeLiveRecord(g, data.game);
        scheduleRender();
      } else if (g && data.status === 'completed') {
        g.needs_timeline = false;
        g.timeline_stale = false;
      }
    } catch {
      /* game may have finished while hydrating */
      const g = app.cs.activeGames.get(id);
      if (g) g.needs_timeline = false;
    } finally {
      app.ui.hydration.delete(id);
    }
  })();
  app.ui.hydration.set(id, p);
  return p;
}

function scheduleStatsRefresh() {
  clearTimeout(app.ui.refreshTimer);
  app.ui.refreshTimer = setTimeout(() => {
    refreshState();
    refreshLeaderboard();
    refreshMatrix();
    if (app.ui.tab === 'compare') ensureCompare(true);
    if (app.ui.tab === 'games') fetchGames();
  }, 350);
}

async function fetchGames() {
  const f = app.ui.filter;
  const params = new URLSearchParams({ status: f.status, limit: String(PAGE_SIZE), offset: String(f.page * PAGE_SIZE) });
  if (f.model) params.set('model', f.model);
  if (f.eligibility && f.eligibility !== 'all') params.set('eligibility', f.eligibility);
  if (f.pairing) params.set('pairing', f.pairing);
  if (f.result) params.set('result', f.result);
  try {
    app.games = await apiGet(`/api/games?${params}`);
    if (app.ui.tab === 'games') scheduleRender();
  } catch (err) {
    noteError(err);
  }
}

async function ensureCompare(force = false) {
  const models = compareModelIds();
  if (!models.length) return;
  let a = app.ui.compareA;
  let b = app.ui.compareB;
  if (!models.includes(a)) a = models[0];
  if (!models.includes(b) || b === a) b = models.find((m) => m !== a) || '';
  app.ui.compareA = a;
  app.ui.compareB = b;
  if (!a || !b) return;
  if (a === b) {
    app.compare.key = '';
    app.compare.data = null;
    app.compare.loading = false;
    app.compare.error = 'Choose two different models.';
    scheduleRender();
    return;
  }
  const key = `${a}|${b}`;
  if (!force && app.compare.key === key && app.compare.data) return;
  app.compare.key = key;
  app.compare.loading = true;
  app.compare.error = null;
  if (app.ui.tab === 'compare') scheduleRender();
  try {
    const data = await apiGet(`/api/compare?a=${encodeURIComponent(a)}&b=${encodeURIComponent(b)}`);
    if (app.compare.key !== key) return;
    app.compare.data = data;
  } catch (err) {
    if (app.compare.key !== key) return;
    app.compare.error = err.message;
    app.compare.data = null;
  } finally {
    if (app.compare.key === key) app.compare.loading = false;
    if (app.ui.tab === 'compare') scheduleRender();
  }
}

// ---------------------------------------------------------------------------
// SSE connection with backoff + resume
// ---------------------------------------------------------------------------

function setConnection(state) {
  app.cs.connection = state;
  renderHeader();
}

function closeSSE() {
  if (app.ui.es) {
    try { app.ui.es.close(); } catch { /* ignore */ }
    app.ui.es = null;
  }
}

function connectSSE() {
  closeSSE();
  clearTimeout(app.ui.reconnectTimer);
  const after = app.cs.lastSeq;
  const es = new EventSource(`/api/events?after=${after}`);
  app.ui.es = es;
  setConnection(app.ui.reconnectAttempt > 0 ? 'reconnecting' : 'connecting');
  es.onopen = () => {
    app.ui.reconnectAttempt = 0;
    app.ui.reconnectAt = null;
    setConnection('live');
    refreshState();
    refreshLeaderboard();
    refreshMatrix();
    if (app.ui.tab === 'games') fetchGames();
    if (app.ui.tab === 'compare') ensureCompare(true);
  };
  es.onmessage = (msg) => {
    let parsed;
    try { parsed = JSON.parse(msg.data); } catch { return; }
    handleServerEvent(parsed);
  };
  es.onerror = () => {
    if (es !== app.ui.es) return;
    closeSSE();
    scheduleReconnect();
  };
}

function scheduleReconnect() {
  app.ui.reconnectAttempt += 1;
  const base = Math.min(15000, 1000 * 2 ** Math.min(app.ui.reconnectAttempt - 1, 4));
  const delay = base + Math.floor(Math.random() * 250);
  app.ui.reconnectAt = Date.now() + delay;
  setConnection('reconnecting');
  clearTimeout(app.ui.reconnectTimer);
  app.ui.reconnectTimer = setTimeout(connectSSE, delay);
}

function handleServerEvent(ev) {
  const type = ev.type;
  const d = ev.data || {};
  const prevSelected = app.ui.selectedGameId ? app.cs.activeGames.get(app.ui.selectedGameId) : null;
  const selectedFinished = type === 'game_finished' && app.ui.selectedGameId === d.game_id;
  const applied = S.applyEvent(app.cs, ev);
  if (!applied) return;

  if (type === 'game_started') {
    if (app.ui.tab === 'live' && !app.ui.replay && !app.ui.selectedGameId) {
      app.ui.selectedGameId = d.game_id;
      app.ui.followLive = true;
      app.ui.navIdx = null;
    }
    scheduleRender();
    return;
  }

  if (type === 'game_finished') {
    const finished = { ...d, ts: ev.ts };
    app.ui.recentFinished.unshift(finished);
    if (app.ui.recentFinished.length > 12) app.ui.recentFinished.pop();
    if (selectedFinished) {
      const base = prevSelected || {
        game_id: d.game_id, pairing_id: d.pairing_id, white: d.white, black: d.black,
        white_is_a: d.white_is_a, game_number: d.game_number, opening_idx: d.opening_idx,
        opening_name: d.opening_name, opening_family: d.opening_family,
        moves: [], opening_moves: [], initial_clock_ms: 600000,
        result: d.result, termination: d.termination, winner: d.winner, status: 'finished',
        white_info: (modelIndex().get(d.white) || null), black_info: (modelIndex().get(d.black) || null),
      };
      const frames = S.buildLiveFrames(base);
      app.ui.replay = { record: base, frames, idx: Math.max(0, frames.length - 1), origin: 'live-finished' };
      app.ui.selectedGameId = null;
      app.ui.followLive = true;
      app.ui.navIdx = null;
    }
    scheduleStatsRefresh();
    scheduleRender();
    return;
  }

  if (type === 'leaderboard_updated') {
    app.lb = null;
    if (Array.isArray(d.leaderboard)) app.cs.leaderboard = d.leaderboard;
    scheduleRender();
    return;
  }

  if (type === 'tournament_started' || type === 'tournament_paused' || type === 'tournament_resumed' || type === 'tournament_stopped' || type === 'tournament_completed') {
    if (type === 'tournament_started' && !d.resumed) {
      app.ui.recentFinished = [];
      app.ui.selectedGameId = null;
      app.ui.replay = null;
      app.ui.followLive = true;
      app.ui.navIdx = null;
      app.ui.filter.page = 0;
      app.lb = null;
      refreshCatalog();
    }
    if (type === 'tournament_paused' || type === 'tournament_stopped' || type === 'tournament_completed') {
      app.ui.pending = null;
      if (app.ui.selectedGameId && !app.cs.activeGames.has(app.ui.selectedGameId) && !app.ui.replay) {
        app.ui.selectedGameId = null;
      }
    }
    if (type === 'tournament_resumed') app.ui.pending = null;
    refreshState();
    refreshLeaderboard();
    refreshMatrix();
    if (type === 'tournament_completed') {
      refreshCatalog();
      if (app.ui.tab === 'compare') ensureCompare(true);
    }
    scheduleRender();
    return;
  }

  if (type === 'pairing_started' || type === 'pairing_updated' || type === 'pairing_extended' || type === 'pairing_finished') {
    refreshState();
    scheduleRender();
    return;
  }

  if (type === 'game_aborted' || type === 'game_failed' || type === 'model_failed') {
    if (type === 'game_failed') {
      toast('error', `Game failed: ${d.game_id || ''} — ${d.reason || 'unknown reason'}`);
    } else if (type === 'model_failed') {
      toast('error', `Model failed: ${d.model_id || ''} — ${d.reason || ''}`);
    }
    if (app.ui.selectedGameId && !app.cs.activeGames.has(app.ui.selectedGameId) && !app.ui.replay) {
      app.ui.selectedGameId = null;
    }
    refreshState();
    scheduleRender();
    return;
  }

  if (type === 'move_played') {
    if (app.ui.tab === 'live' && app.ui.followLive) app.ui.navIdx = null;
    scheduleRender();
    return;
  }

  scheduleRender();
}

// ---------------------------------------------------------------------------
// Rendering: header, controls, banners, stats
// ---------------------------------------------------------------------------

function effectiveStatus() {
  const st = app.cs.tournament.status || 'idle';
  const rs = app.cs.runnerState && app.cs.runnerState.status;
  if (rs && ['pausing', 'stopping'].includes(rs) && ['running', 'paused'].includes(st)) return rs;
  const pend = app.ui.pending;
  if (pend && Date.now() - pend.at < 15000) return pend.expected;
  return st;
}

function renderHeader() {
  const st = effectiveStatus();
  const pill = $('status-pill');
  if (pill) {
    pill.textContent = S.statusLabel(st);
    pill.className = `pill ${st}`;
  }
  renderConnPill();
  const seq = $('seq-label');
  if (seq) {
    seq.textContent = `event #${app.cs.lastSeq}${app.cs.lastEventAt ? ` \u00b7 ${fmtTime(app.cs.lastEventAt)}` : ''}`;
  }
}

function renderConnPill() {
  const el = $('conn-pill');
  if (!el) return;
  const conn = app.cs.connection;
  let text = 'SSE: connecting';
  if (conn === 'live') text = 'SSE: live';
  else if (conn === 'reconnecting') {
    const secs = app.ui.reconnectAt ? Math.max(0, Math.ceil((app.ui.reconnectAt - Date.now()) / 1000)) : 1;
    text = `SSE: reconnecting in ${secs}s (attempt ${app.ui.reconnectAttempt})`;
  } else if (conn === 'connecting') text = 'SSE: connecting';
  el.textContent = text;
  el.className = `pill ghost conn-${conn}`;
}

function runnerLikelyAlive() {
  const st = app.cs.tournament.status;
  if (['running', 'paused', 'pausing', 'stopping'].includes(st)) return true;
  return !!(app.cs.tournament.runner_alive || app.cs.runnerState);
}

function renderControls() {
  const st = effectiveStatus();
  const alive = runnerLikelyAlive();
  const pending = !!(app.ui.pending && Date.now() - app.ui.pending.at < 15000);
  const server = app.cs.serverMeta || {};
  const configMissing = server.config_present === false;
  const startBtn = $('btn-start');
  const pauseBtn = $('btn-pause');
  const resumeBtn = $('btn-resume');
  const stopBtn = $('btn-stop');
  if (startBtn) startBtn.disabled = alive || pending || st === 'completed' || configMissing;
  if (pauseBtn) pauseBtn.disabled = !alive || pending || st !== 'running';
  if (resumeBtn) resumeBtn.disabled = !alive || pending || st !== 'paused';
  if (stopBtn) stopBtn.disabled = !alive || pending || !(st === 'running' || st === 'paused');
  const reason = $('control-reason');
  if (reason) {
    let text = '';
    if (configMissing) text = 'Tournament config missing — run all_vs_all_prepare.py first.';
    else if (pending) text = `${cap(app.ui.pending.action)} requested\u2026`;
    else if (st === 'completed') text = 'Tournament completed.';
    else if (st === 'paused') text = 'Paused \u2014 resume to continue.';
    else if (st === 'stopped') text = 'Stopped \u2014 start resumes from completed games.';
    else if (!alive && st === 'idle') text = 'Runner idle. Start launches the Python tournament runner.';
    reason.textContent = text;
  }
}

function renderBanners() {
  const slot = $('banner-slot');
  if (!slot) return;
  const parts = [];
  if (app.ui.lastError) {
    const details = app.ui.lastError.details && app.ui.lastError.details.runner_log_tail
      ? `<pre>${esc(app.ui.lastError.details.runner_log_tail)}</pre>` : '';
    parts.push(`<div class="banner err"><div><strong>Request error:</strong> ${esc(app.ui.lastError.message)} ${details}</div><button type="button" class="btn sm" data-action="dismiss-error">Dismiss</button></div>`);
  }
  if (app.cs.tournament.mode === 'smoke') {
    parts.push('<div class="banner info">This arena is attached to a <strong>smoke-test</strong> data directory (mode: smoke). Results are not the full tournament.</div>');
  }
  if (effectiveStatus() === 'completed') {
    const meta = app.cs.statsMeta || {};
    const finalReady = !!meta.final_available;
    if (finalReady) {
      parts.push(`<div class="banner info"><span class="badge final">Final</span> Final statistics loaded from STATISTICS.json${meta.generated_utc ? ` (generated ${esc(meta.generated_utc)})` : ''}. Live board data remains available for replay.</div>`);
    } else {
      parts.push('<div class="banner warn"><span class="badge provisional">Provisional</span> Tournament games are complete, but final statistical analysis (STATISTICS.json / Holm-corrected significance) is not present yet. Rankings below are the live Bradley\u2013Terry estimate until the analysis is generated.</div>');
    }
  }
  const server = app.cs.serverMeta || {};
  if (app.cs.connection !== 'live') {
    parts.push(`<div class="banner warn">Live event stream is ${esc(app.cs.connection)}. The interface will reconnect automatically and replay missed events from event #${app.cs.lastSeq}.</div>`);
  }
  slot.innerHTML = parts.join('');
}

function renderStats() {
  const grid = $('stats-grid');
  if (!grid) return;
  const st = effectiveStatus();
  const counts = app.cs.counts || {};
  const regIds = (app.cs.tournament.models && app.cs.tournament.models.length)
    ? app.cs.tournament.models.map((m) => m.model_id)
    : ((app.catalog && app.catalog.manifest && app.catalog.manifest.registered_models) || []);
  const registered = regIds.length || counts.models_registered || 0;
  const discovered = app.catalog && app.catalog.discovered ? app.catalog.discovered.length : null;
  const excluded = app.catalog && app.catalog.excluded ? app.catalog.excluded.length : null;
  const pairingsTotal = app.cs.tournament.pairings_total || counts.pairings_total || 0;
  const pairingsDone = (counts.pairings_completed || 0) + (counts.pairings_incomplete || 0);
  const pairingsPending = counts.pairings_pending ?? Math.max(0, pairingsTotal - pairingsDone);
  const gamesCompleted = counts.games_completed ?? 0;
  const planned = counts.games_planned_current || app.cs.tournament.games_base_expected || 0;
  const remaining = Math.max(0, planned - gamesCompleted);
  const failed = Math.max(counts.games_failed || 0, (app.cs.failedGames || []).length);
  const pct = Math.max(0, Math.min(100, Number(app.cs.progressPct) || 0));
  const leader = (app.cs.leaderboard || [])[0] || null;
  const finalLb = !!(app.lb && app.lb.final) || !!(app.cs.statsMeta && app.cs.statsMeta.final_available);
  const extended = [...app.cs.pairings.values()].filter((p) => p.extended === true || (p.final_games_planned || 0) > (p.games_planned_base || 0)).length;
  const active = app.cs.activeGames.size;
  const sse = app.cs.serverMeta && app.cs.serverMeta.sse_clients !== undefined ? app.cs.serverMeta.sse_clients : '\u2014';

  const cards = [
    `<div class="card"><div class="label">Registered models</div><div class="value">${registered}</div><div class="sub">${discovered !== null ? `${discovered} discovered${excluded !== null ? ` \u00b7 ${excluded} excluded` : ''}` : 'Phase 14 inventory'}</div></div>`,
    `<div class="card"><div class="label">Pairings</div><div class="value">${pairingsDone} / ${pairingsTotal}</div><div class="sub">${counts.pairings_incomplete || 0} incomplete \u00b7 ${pairingsPending} pending</div></div>`,
    `<div class="card"><div class="label">Games completed</div><div class="value">${gamesCompleted}${planned ? ` / ${planned}` : ''}</div><div class="sub">${remaining} remaining \u00b7 ${failed} failed</div></div>`,
    `<div class="card"><div class="label">Progress</div><div class="value">${pct.toFixed(1)}%</div><div class="progress"><span style="width:${pct.toFixed(1)}%"></span></div><div class="sub">extensions applied: ${extended} \u00b7 status: ${esc(S.statusLabel(st))}</div></div>`,
    `<div class="card"><div class="label">Active matches</div><div class="value">${active}</div><div class="sub">workers: ${esc(app.cs.tournament.workers ?? '\u2014')} \u00b7 SSE clients: ${esc(sse)}</div></div>`,
    leader
      ? `<div class="card leader"><div class="label">${finalLb ? 'Final leader' : 'Provisional leader'}</div><div class="value sm-value leader-name">${esc(leader.model_id).replace(/_/g, '_<wbr>')}</div><div class="sub"><span class="elo">Elo ${S.formatElo(leader.elo)}</span> ${esc(S.formatEloCI(leader))} \u00b7 ${S.formatPct(leader.score_pct)} (${leader.games} g) \u00b7 ${finalLb ? 'final' : 'provisional \u2014 not final'}</div></div>`
      : '<div class="card leader"><div class="label">Provisional leader</div><div class="value sm-value">\u2014</div><div class="sub">Waiting for completed games</div></div>',
  ];
  grid.innerHTML = cards.join('');
}

function scheduleRender() {
  if (app.ui.renderQueued) return;
  app.ui.renderQueued = true;
  requestAnimationFrame(() => {
    app.ui.renderQueued = false;
    render();
  });
}

function render() {
  renderHeader();
  renderControls();
  renderBanners();
  renderStats();
  renderToast();
  const view = $('view');
  if (!view) return;
  const ae = document.activeElement;
  if ((app.ui.tab === 'compare' || app.ui.tab === 'games' || app.ui.tab === 'leaderboard') && ae && ['SELECT', 'INPUT'].includes(ae.tagName) && view.contains(ae)) {
    return;
  }
  const focusDesc = captureViewFocus(view, ae);
  if (app.ui.tab === 'live') view.innerHTML = liveTabHtml();
  else if (app.ui.tab === 'leaderboard') view.innerHTML = leaderboardHtml();
  else if (app.ui.tab === 'compare') view.innerHTML = compareHtml();
  else if (app.ui.tab === 'games') view.innerHTML = gamesHtml();
  else if (app.ui.tab === 'models') view.innerHTML = modelsHtml();
  afterRender(view);
  restoreViewFocus(view, focusDesc);
}

const FOCUS_ATTRS = ['data-nav', 'data-flip', 'data-page', 'data-mv', 'data-action', 'data-game', 'data-preset', 'data-sort'];

function captureViewFocus(view, ae) {
  if (!ae || ae === view || !view.contains(ae)) return null;
  for (const attr of FOCUS_ATTRS) {
    const value = ae.getAttribute(attr);
    if (value !== null) return { attr, value };
  }
  return null;
}

function restoreViewFocus(view, desc) {
  if (!desc) return;
  const el = view.querySelector(`[${desc.attr}="${CSS.escape(desc.value)}"]`);
  if (el && typeof el.focus === 'function') el.focus({ preventScroll: true });
}

function afterRender(view) {
  const cur = view.querySelector('.movelist .mv.current');
  if (cur) {
    const box = cur.closest('.movelist');
    if (box) {
      const cr = cur.getBoundingClientRect();
      const br = box.getBoundingClientRect();
      if (cr.bottom > br.bottom || cr.top < br.top) {
        box.scrollTop += (cr.top - br.top) - box.clientHeight / 2;
      }
    }
  }
  const board = view.querySelector('.board');
  if (board) animateBoardTransition(board);
}

function animateBoardTransition(board) {
  const key = board.dataset.boardKey || '';
  const idx = Number(board.dataset.boardIdx || 0);
  const fen = board.dataset.fen || '';
  const lmFrom = board.dataset.lmFrom || '';
  const lmTo = board.dataset.lmTo || '';
  const flip = board.dataset.flip === '1';
  const prev = app.boardPrev;
  app.boardPrev = { key, idx, fen, lmFrom, lmTo, flip };
  if (!prev || !prev.fen || !prev.lmFrom || !prev.lmTo) return;
  if (prev.key !== key || prev.flip !== flip) return;
  if (Math.abs(idx - prev.idx) !== 1 || prev.fen === fen) return;
  if (window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches) return;
  // Stepping back undoes the previous frame's move, not the new frame's.
  const stepBack = idx < prev.idx;
  const moveFrom = stepBack ? prev.lmFrom : lmFrom;
  const moveTo = stepBack ? prev.lmTo : lmTo;
  const prevBoard = new Map(S.fenToBoard(prev.fen).map((sq) => [sq.square, sq]));
  const curBoard = new Map(S.fenToBoard(fen).map((sq) => [sq.square, sq]));
  const pf = prevBoard.get(moveFrom);
  const pt = prevBoard.get(moveTo);
  const nf = curBoard.get(moveFrom);
  const nt = curBoard.get(moveTo);
  const forward = !!(pf && pf.type && nt && nt.type === pf.type && nt.color === pf.color);
  const backward = !!(pt && pt.type && nf && nf.type === pt.type && nf.color === pt.color);
  if (!forward && !backward) return;
  const src = forward ? moveFrom : moveTo;
  const dst = forward ? moveTo : moveFrom;
  const moving = curBoard.get(dst);
  if (!moving || !moving.type) return;
  const br = board.getBoundingClientRect();
  const sqEl = (name) => board.querySelector(`.sq[data-square="${name}"]`);
  const rectOf = (name) => {
    const el = sqEl(name);
    return el ? el.getBoundingClientRect() : null;
  };
  const makeGhost = (square, type, color, z) => {
    const r = rectOf(square);
    if (!r) return null;
    const g = document.createElement('span');
    g.className = `piece board-ghost ${color}`;
    g.style.left = `${r.left - br.left}px`;
    g.style.top = `${r.top - br.top}px`;
    g.style.width = `${r.width}px`;
    g.style.height = `${r.height}px`;
    g.style.zIndex = String(z);
    g.innerHTML = pieceSvg(type, color);
    board.appendChild(g);
    return g;
  };
  const movingEls = [{ type: moving.type, color: moving.color, src, dst }];
  if (moving.type === 'k' && Math.abs(dst.charCodeAt(0) - src.charCodeAt(0)) === 2) {
    const rank = dst[1];
    const kingSide = dst[0] === 'g';
    const rookSrc = (kingSide ? 'h' : 'a') + rank;
    const rookDst = (kingSide ? 'f' : 'd') + rank;
    const rook = curBoard.get(rookDst);
    if (rook && rook.type === 'r') movingEls.push({ type: 'r', color: rook.color, src: rookSrc, dst: rookDst });
  }
  const captured = [];
  if (forward) {
    if (pt && pt.type && pt.color !== moving.color) {
      captured.push({ square: moveTo, type: pt.type, color: pt.color });
    } else if (moving.type === 'p' && src[0] !== dst[0] && !(pt && pt.type)) {
      const epSq = src[0] + dst[1];
      const ep = prevBoard.get(epSq);
      if (ep && ep.type === 'p' && ep.color !== moving.color) captured.push({ square: epSq, type: ep.type, color: ep.color });
    }
  }
  for (const cap of captured) {
    const g = makeGhost(cap.square, cap.type, cap.color, 2);
    if (g) g.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 200, easing: 'ease-out', fill: 'forwards' }).onfinish = () => g.remove();
  }
  for (const m of movingEls) {
    const dstEl = sqEl(m.dst);
    const destPiece = dstEl ? dstEl.querySelector('.piece') : null;
    if (destPiece) destPiece.style.visibility = 'hidden';
    const ghost = makeGhost(m.src, m.type, m.color, 4);
    const fromR = rectOf(m.src);
    const toR = rectOf(m.dst);
    if (!ghost || !fromR || !toR) {
      if (destPiece) destPiece.style.visibility = '';
      if (ghost) ghost.remove();
      continue;
    }
    const dx = toR.left - fromR.left;
    const dy = toR.top - fromR.top;
    const anim = ghost.animate(
      [{ transform: 'translate(0, 0)' }, { transform: `translate(${dx}px, ${dy}px)` }],
      { duration: 240, easing: 'cubic-bezier(0.22, 0.85, 0.3, 1)', fill: 'forwards' },
    );
    const done = () => {
      ghost.remove();
      if (destPiece) destPiece.style.visibility = '';
    };
    anim.onfinish = done;
    anim.oncancel = done;
  }
}

// ---------------------------------------------------------------------------
// Live tab: board, players, clocks, move list, navigation
// ---------------------------------------------------------------------------

function navControlsHtml({ following = false, showLive = false } = {}) {
  return `<div class="board-controls">
    <div class="nav-group">
      <button type="button" class="btn sm" data-nav="first" title="First position (Home)">|&lt;</button>
      <button type="button" class="btn sm" data-nav="prev" title="Previous move (Left arrow)">&lt;</button>
      <button type="button" class="btn sm" data-nav="next" title="Next move (Right arrow)">&gt;</button>
      <button type="button" class="btn sm" data-nav="last" title="Latest position (End)">&gt;|</button>
    </div>
    ${showLive ? `<button type="button" class="btn sm${following ? ' active' : ''}" data-nav="live">${following ? 'Following live' : 'Jump to live'}</button>` : ''}
    <span class="spacer"></span>
    <button type="button" class="btn sm" data-flip="1" title="Flip board">Flip</button>
  </div>`;
}

function playerBarHtml(color, name, info, clockMs, { turn = false, low = false } = {}) {
  const cls = `player-bar${turn ? ' turn' : ''}${low ? ' low' : ''}`;
  const clockText = clockMs === null || clockMs === undefined ? '\u2014' : S.formatClock(clockMs);
  return `<div class="${cls}">
    <span class="pb-side">${color === 'white' ? 'White' : 'Black'}</span>
    <span class="pb-name">${esc(name || '\u2014')} ${badgeHtml(info && info.eligibility)}</span>
    <span class="pb-clock" data-clock="${color}">${clockText}</span>
  </div>`;
}

function clockMsOf(clocks, color) {
  if (!clocks) return null;
  if (color === 'white') return clocks.white_clock_ms ?? clocks.white ?? null;
  return clocks.black_clock_ms ?? clocks.black ?? null;
}

function clocksAt(frames, idx, initial = 600000) {
  for (let i = Math.min(idx, frames.length - 1); i >= 0; i -= 1) {
    if (frames[i] && frames[i].clocks) return frames[i].clocks;
  }
  return { white_clock_ms: initial, black_clock_ms: initial };
}

function frameSearch(frame, white, black) {
  if (!frame || frame.ply === 0 || frame.is_opening) return null;
  if (frame.elapsed_ms === null || frame.elapsed_ms === undefined) return null;
  return {
    mover: frame.color,
    mover_model: frame.color === 'white' ? white : black,
    san: frame.san,
    depth: frame.depth ?? null,
    seldepth: frame.seldepth ?? null,
    nodes: frame.nodes ?? null,
    nps: frame.nps ?? null,
    score: frame.score ?? null,
    elapsed_ms: frame.elapsed_ms ?? null,
    soft_budget_ms: frame.soft_budget_ms ?? null,
  };
}

function searchCardHtml(search, frame) {
  if (!search) {
    let msg = 'Waiting for the first engine search\u2026';
    if (frame && frame.ply === 0) msg = 'Initial position \u2014 no engine search yet.';
    else if (frame && frame.is_opening) msg = 'Opening move from the frozen opening bank \u2014 no engine search.';
    else if (frame && frame.ply > 0) msg = 'No search data recorded for this move.';
    return `<div class="info-card"><div class="ic-title">Engine search</div><div class="note">${esc(msg)}</div></div>`;
  }
  const hasEta = search.elapsed_ms !== null && search.elapsed_ms !== undefined;
  const rows = [
    ['Mover', `${esc(search.mover_model || search.mover || '\u2014')}${search.mover ? ` (${esc(cap(String(search.mover)))})` : ''}`],
    ['Move', `<span class="mono">${esc(search.san || '\u2014')}</span>`],
    ['Depth', search.depth !== null && search.depth !== undefined ? `${esc(search.depth)}${search.seldepth ? ` / ${esc(search.seldepth)}` : ''}` : '\u2014'],
    ['Score', esc(S.formatScore(search.score))],
    ['Nodes', esc(S.formatNodes(search.nodes))],
    ['NPS', esc(S.formatNodes(search.nps))],
    ['Think time', hasEta ? `${fmtNum(search.elapsed_ms, 1)} ms${search.soft_budget_ms ? ` \u00b7 soft budget ${fmtNum(search.soft_budget_ms, 0)} ms` : ''}` : '\u2014'],
  ];
  return `<div class="info-card"><div class="ic-title">Last engine search</div><div class="kv">${rows.map(([k, v]) => `<span class="k">${esc(k)}</span><span class="v">${v}</span>`).join('')}</div></div>`;
}

const PIECE_SVG = {
  p: '<circle cx="50" cy="31" r="12"/><path d="M40 43h20l2 8c6 9 9 19 10 29H28c1-10 4-20 10-29z"/><rect x="23" y="78" width="54" height="13" rx="5"/>',
  r: '<path d="M26 16h13v10h6.5V16h9v10H61V16h13v20H63l3 30h10v15H24V66h10l3-30H26z"/>',
  b: '<circle cx="50" cy="12" r="5"/><path d="M50 20c-12 9-19 22-19 33 0 6 3 10 7 13h24c4-3 7-7 7-13 0-11-7-24-19-33z"/><path class="pc-line" d="M50 27l7 13"/><rect x="36" y="64" width="28" height="7" rx="3.5"/><path d="M38 71h24l7 12H31z"/><rect x="23" y="82" width="54" height="9" rx="4"/>',
  n: '<path d="M29 80c1-16 6-28 18-36l-6-7-9 7-2-19 13-3c3-8 10-12 18-12l2-6 6 8 7-4-2 10c7 9 9 24 8 40l-2 22z"/><path class="pc-line" d="M56 46c9-2 16 3 20 12"/><circle class="pc-eye" cx="58" cy="22" r="2.6"/>',
  q: '<circle cx="20" cy="25" r="4.5"/><circle cx="35" cy="18" r="5"/><circle cx="50" cy="13" r="5.5"/><circle cx="65" cy="18" r="5"/><circle cx="80" cy="25" r="4.5"/><path d="M20 28l7 26h46l7-26-16 14-14-22-14 22z"/><rect x="31" y="54" width="38" height="7" rx="3.5"/><path d="M36 61h28l8 20H28z"/><rect x="22" y="81" width="56" height="10" rx="5"/>',
  k: '<path d="M45 4h10v8h8v9h-8v9H45v-9h-8v-9h8z"/><path d="M30 48c0-8 8-12 20-12s20 4 20 12l-3 16H33z"/><path d="M32 64h36l6 17H26z"/><rect x="22" y="81" width="56" height="10" rx="5"/>',
};

function pieceSvg(type, color) {
  const cls = color === 'w' ? 'pc-w' : 'pc-b';
  return `<svg class="pc ${cls}" viewBox="0 0 100 100" aria-hidden="true" focusable="false">${PIECE_SVG[type] || ''}</svg>`;
}

function normalizeLastMove(lastMove) {
  if (!lastMove) return null;
  const from = lastMove.from || String(lastMove.uci || '').slice(0, 2);
  const to = lastMove.to || String(lastMove.uci || '').slice(2, 4);
  if (!/^[a-h][1-8]$/.test(from) || !/^[a-h][1-8]$/.test(to)) return null;
  return { ...lastMove, from, to };
}

function boardHtml(fen, { lastMove = null, flip = false, check = false, key = '', idx = 0 } = {}) {
  let board = S.fenToBoard(fen);
  if (flip) board = board.slice().reverse();
  const side = String(fen || '').split(' ')[1] === 'b' ? 'b' : 'w';
  const lm = normalizeLastMove(lastMove);
  const cells = board.map((sq, i) => {
    const light = (sq.row + sq.col) % 2 === 0;
    const cls = ['sq', light ? 'light' : 'dark'];
    if (lm && sq.square === lm.from) cls.push('lastmove', 'lm-from');
    if (lm && sq.square === lm.to) cls.push('lastmove', 'lm-to');
    if (check && sq.piece && sq.type === 'k' && sq.color === side) cls.push('in-check');
    const dispRow = Math.floor(i / 8);
    const dispCol = i % 8;
    let coord = '';
    if (dispRow === 7) coord += `<span class="coord file">${sq.square[0]}</span>`;
    if (dispCol === 0) coord += `<span class="coord rank">${sq.square[1]}</span>`;
    const piece = sq.type ? `<span class="piece ${sq.color}">${pieceSvg(sq.type, sq.color)}</span>` : '';
    return `<div class="${cls.join(' ')}" data-square="${sq.square}">${coord}${piece}</div>`;
  }).join('');
  const label = `Chess position: ${esc(fen)}${lm ? `. Last move ${esc(lm.san || lm.uci || `${lm.from}${lm.to}`)}` : ''}`;
  const data = `data-board-key="${esc(key)}" data-board-idx="${Number(idx) || 0}" data-fen="${esc(fen)}" data-lm-from="${lm ? lm.from : ''}" data-lm-to="${lm ? lm.to : ''}" data-flip="${flip ? '1' : '0'}"`;
  return `<div class="board-frame"><div class="board" role="img" aria-label="${label}" ${data}>${cells}</div></div>`;
}

function moveListHtml(frames, idx) {
  const pairs = S.movePairs(frames);
  if (!pairs.length) return '<div class="movelist"><div class="empty">No moves yet.</div></div>';
  const btn = (m) => {
    if (!m) return '';
    const f = m.frame || {};
    return `<button type="button" class="mv${m.index === idx ? ' current' : ''}" data-mv="${m.index}">${esc(m.san)}${f.is_opening ? ' <span class="opening-tag">book</span>' : ''}</button>`;
  };
  const rows = pairs.map((p) => `<tr><td class="mn">${esc(p.move_number)}.</td><td>${btn(p.white)}</td><td>${btn(p.black)}</td></tr>`).join('');
  return `<div class="movelist"><table><tbody>${rows}</tbody></table></div>`;
}

function infoCardHtml(title, rows) {
  return `<div class="info-card"><div class="ic-title">${esc(title)}</div><div class="kv">${rows.map(([k, v]) => `<span class="k">${esc(k)}</span><span class="v">${v}</span>`).join('')}</div></div>`;
}

function openingSub(game) {
  const parts = [];
  if (game.opening_name) parts.push(game.opening_name);
  if (game.opening_family) parts.push(game.opening_family);
  let text = parts.join(' \u00b7 ') || 'Opening unknown';
  if (game.opening_source) text += ` \u2014 ${game.opening_source}`;
  return text;
}

function idBadge(status) {
  const [text, cls] = status;
  return `<span class="badge ${cls}">${esc(text)}</span>`;
}

function livePanelHtml(g, mi, now) {
  const frames = S.buildLiveFrames(g);
  const last = Math.max(0, frames.length - 1);
  const following = app.ui.followLive || app.ui.navIdx === null;
  const idx = following ? last : Math.max(0, Math.min(last, app.ui.navIdx ?? last));
  const frame = frames[idx];
  const atLive = idx === last;
  const clocks = atLive ? S.displayClocks(g, now, true) : clocksAt(frames, idx, g.initial_clock_ms || 600000);
  const check = !!S.isKingInCheck(frame.fen);
  const checkmate = atLive && !!g.checkmate;
  const sideToMove = String(frame.fen || '').split(' ')[1] === 'b' ? 'black' : 'white';
  const topColor = app.ui.flip ? 'black' : 'white';
  const bottomColor = topColor === 'white' ? 'black' : 'white';
  const nameOf = (c) => (c === 'white' ? g.white : g.black);
  const infoOf = (c) => (c === 'white' ? (g.white_info || mi.get(g.white)) : (g.black_info || mi.get(g.black)));
  const clockOf = (c) => clockMsOf(clocks, c);
  const isLive = g.status !== 'finished';
  const bar = (c) => playerBarHtml(c, nameOf(c), infoOf(c), clockOf(c), {
    turn: atLive && isLive && sideToMove === c,
    low: atLive && isLive && Number(clockOf(c)) < 30000,
  });
  let statusText;
  if (!isLive) {
    statusText = `<span class="result">${esc(g.result || '*')}</span> \u00b7 ${esc(g.termination || 'finished')}`;
  } else {
    statusText = `Side to move: <strong>${esc(cap(sideToMove))}</strong> \u00b7 ply ${esc(frame.ply)}`;
    if (checkmate) statusText += ' \u00b7 <span class="alert">Checkmate</span>';
    else if (check) statusText += ' \u00b7 <span class="alert">Check</span>';
    if (!atLive) statusText += ` \u00b7 viewing move ${idx} / ${last}`;
  }
  const lastMove = (frame.lastMove || (atLive ? g.last_move : null));
  const liveSearch = atLive ? (g.last_search || frameSearch(frame, g.white, g.black)) : frameSearch(frame, g.white, g.black);
  const search = frameSearch(frame, g.white, g.black) || liveSearch;
  const plyNow = Number(g.ply ?? (g.moves || []).length ?? 0);
  const infoRows = [
    ['Time control', esc(tcLabel(app.cs.tournament.time_control || g.time_control))],
    ['Pairing', `<span class="mono">${esc(g.pairing_id || '\u2014')}</span>`],
    ['Opening', `#${esc(g.opening_idx ?? '\u2014')} \u00b7 ${esc(g.opening_name || '\u2014')}`],
    ['Ply', `${esc(plyNow)}${frame.ply !== plyNow ? ` (viewing ${esc(frame.ply)})` : ''}`],
    ['White', `${esc(g.white)} ${badgeHtml(infoOf('white') && infoOf('white').eligibility)}`],
    ['Black', `${esc(g.black)} ${badgeHtml(infoOf('black') && infoOf('black').eligibility)}`],
    ['Started', esc(fmtTime(g.started_utc))],
  ];
  return `<div class="panel board-panel">
    <div class="game-head">
      <div class="gh-title">${esc(g.pairing_id || '')} \u00b7 Game #${esc(g.game_number ?? '?')} ${idBadge([isLive ? 'Live' : 'Finished', isLive ? 'live' : 'provisional'])}</div>
      <div class="gh-sub">${esc(openingSub(g))} \u00b7 <span class="mono">${esc(g.game_id || '')}</span></div>
    </div>
    <div class="board-columns">
      <div class="board-shell">
        ${bar(topColor)}
        ${boardHtml(frame.fen, { lastMove, flip: app.ui.flip, check, key: `live:${g.game_id}`, idx })}
        ${bar(bottomColor)}
        <div class="status-line">${statusText}</div>
        ${navControlsHtml({ following: atLive && following, showLive: true })}
      </div>
      <div class="side-info">
        ${searchCardHtml(search, frame)}
        ${infoCardHtml('Game info', infoRows)}
        <div class="info-card moves-card">
          <div class="ic-title">Moves (${last})</div>
          ${moveListHtml(frames, idx)}
        </div>
      </div>
    </div>
  </div>`;
}

function replayPanelHtml() {
  const r = app.ui.replay;
  const rec = r.record || {};
  const frames = r.frames || [];
  const last = Math.max(0, frames.length - 1);
  const idx = Math.max(0, Math.min(last, r.idx ?? last));
  const frame = frames[idx];
  const initial = (rec.time_control && rec.time_control.initial_ms) || rec.initial_clock_ms || 600000;
  const clocks = (frame && frame.clocks) || clocksAt(frames, idx, initial);
  const check = !!S.isKingInCheck(frame.fen);
  const mi = modelIndex();
  const whiteInfo = rec.white_info || mi.get(rec.white);
  const blackInfo = rec.black_info || mi.get(rec.black);
  const topColor = app.ui.flip ? 'black' : 'white';
  const bottomColor = topColor === 'white' ? 'black' : 'white';
  const nameOf = (c) => (c === 'white' ? rec.white : rec.black);
  const infoOf = (c) => (c === 'white' ? whiteInfo : blackInfo);
  const clockOf = (c) => clockMsOf(clocks, c);
  const bar = (c) => playerBarHtml(c, nameOf(c), infoOf(c), clockOf(c));
  const badge = r.origin === 'live-finished' ? idBadge(['Finished', 'provisional']) : idBadge(['Replay', 'provisional']);
  const hasLive = app.cs.activeGames.size > 0;
  const statusText = `<span class="result">${esc(rec.result || '*')}</span> \u00b7 ${esc(rec.termination || 'completed')}${rec.winner && rec.winner !== 'draw' ? ` \u00b7 winner ${esc(rec.winner)}` : ''}${r.origin === 'live-finished' ? ' \u00b7 just finished' : ''} \u00b7 move ${idx} / ${last}`;
  const search = frameSearch(frame, rec.white, rec.black);
  const infoRows = [
    ['Result', `<span class="mono">${esc(rec.result || '*')}</span>`],
    ['Termination', esc(rec.termination || '\u2014')],
    ['Plies', esc(rec.plies ?? last)],
    ['Duration', esc(S.formatDuration(rec.duration_s))],
    ['Time control', esc(tcLabel(rec.time_control || app.cs.tournament.time_control))],
    ['Opening', `#${esc(rec.opening_idx ?? '\u2014')} \u00b7 ${esc(rec.opening_name || '\u2014')}`],
    ['White', `${esc(rec.white || '\u2014')} ${badgeHtml(whiteInfo && whiteInfo.eligibility)}`],
    ['Black', `${esc(rec.black || '\u2014')} ${badgeHtml(blackInfo && blackInfo.eligibility)}`],
  ];
  return `<div class="panel board-panel">
    <div class="game-head">
      <div class="gh-title">${esc(rec.pairing_id || '')} \u00b7 Game #${esc(rec.game_number ?? '?')} ${badge}</div>
      <div class="gh-sub">${esc(openingSub(rec))} \u00b7 <span class="mono">${esc(rec.game_id || '')}</span></div>
      <div class="form-row" style="margin-top:8px">
        ${hasLive ? '<button type="button" class="btn sm" data-nav="back-live">\u25c0 Back to live</button>' : ''}
        <a class="btn sm" href="/api/games/${encodeURIComponent(rec.game_id || '')}/pgn" download>Download PGN</a>
      </div>
    </div>
    <div class="board-columns">
      <div class="board-shell">
        ${bar(topColor)}
        ${boardHtml(frame.fen, { lastMove: frame.lastMove, flip: app.ui.flip, check, key: `replay:${rec.game_id}`, idx })}
        ${bar(bottomColor)}
        <div class="status-line">${statusText}</div>
        ${navControlsHtml({ following: idx === last, showLive: false })}
      </div>
      <div class="side-info">
        ${searchCardHtml(search, frame)}
        ${infoCardHtml('Game info', infoRows)}
        <div class="info-card moves-card">
          <div class="ic-title">Moves (${last})</div>
          ${moveListHtml(frames, idx)}
        </div>
      </div>
    </div>
  </div>`;
}

function emptyLiveHtml() {
  const st = effectiveStatus();
  let msg = `Tournament is ${S.statusLabel(st).toLowerCase()}. Resume to continue the tournament.`;
  if (st === 'running') msg = 'Waiting for active games\u2026 The runner has started; games will appear here as they begin.';
  else if (st === 'idle' || st === 'stopped') msg = 'No tournament is running. Use \u201cStart tournament\u201d above to launch the all-vs-all runner.';
  else if (st === 'completed') msg = 'Tournament completed. Pick a game under Recent results or in the Games tab to replay it.';
  return `<div class="panel board-panel"><div class="empty">${esc(msg)}</div></div>`;
}

function activeMatchHtml(g, mi, selected, now = Date.now()) {
  const wi = g.white_info || mi.get(g.white);
  const bi = g.black_info || mi.get(g.black);
  const sans = g.moves_san || [];
  const lastSan = sans.length ? sans[sans.length - 1] : ((g.last_move && g.last_move.san) || '');
  const meta = [`ply ${esc(g.ply ?? 0)}`, lastSan ? `<span class="san">${esc(lastSan)}</span>` : '', g.checkmate ? 'Checkmate' : (g.check ? 'Check' : '')].filter(Boolean).join(' \u00b7 ');
  const clocks = g.status === 'live' ? S.displayClocks(g, now, true) : (g.clocks || null);
  const clockText = (c) => {
    const ms = clockMsOf(clocks, c);
    return ms === null || ms === undefined ? '\u2014' : S.formatClock(ms);
  };
  const sideToMove = g.status === 'live' && String(g.fen || '').split(' ')[1] === 'b' ? 'black' : 'white';
  const live = g.status === 'live';
  return `<button type="button" class="match-item${selected ? ' active' : ''}" data-game="${esc(g.game_id)}">
    <div class="mi-top"><span>${esc(g.pairing_id || '')} \u00b7 Game #${esc(g.game_number ?? '?')}</span>${idBadge(['Live', 'live'])}</div>
    <div class="mi-players">
      <div class="mi-player white${live && sideToMove === 'white' ? ' to-move' : ''}"><span class="dot"></span><span class="mi-name">${esc(g.white)}</span>${badgeHtml(wi && wi.eligibility)}<span class="mi-clock" data-mclock="${esc(g.game_id)}:white">${esc(clockText('white'))}</span></div>
      <div class="mi-player black${live && sideToMove === 'black' ? ' to-move' : ''}"><span class="dot"></span><span class="mi-name">${esc(g.black)}</span>${badgeHtml(bi && bi.eligibility)}<span class="mi-clock" data-mclock="${esc(g.game_id)}:black">${esc(clockText('black'))}</span></div>
    </div>
    <div class="mi-meta">${esc(g.opening_name || '')}${meta ? ` \u00b7 ${meta}` : ''}</div>
  </button>`;
}

function liveTabHtml() {
  const cs = app.cs;
  const mi = modelIndex();
  const active = [...cs.activeGames.values()].sort((a, b) => String(a.pairing_id || '').localeCompare(String(b.pairing_id || '')) || (a.game_number || 0) - (b.game_number || 0));
  if (!app.ui.replay) {
    if (!app.ui.selectedGameId || !cs.activeGames.has(app.ui.selectedGameId)) {
      app.ui.selectedGameId = active.length ? active[0].game_id : null;
      app.ui.followLive = true;
      app.ui.navIdx = null;
    }
  }
  const selId = app.ui.selectedGameId;
  const inProgress = [...cs.pairings.values()]
    .filter((p) => p && ['in_progress', 'running'].includes(p.status))
    .map((p) => `${p.pairing_id || ''} (${p.model_a || ''} vs ${p.model_b || ''})`);
  const activeHtml = active.length
    ? `<div class="match-list">${active.map((g) => activeMatchHtml(g, mi, !app.ui.replay && g.game_id === selId, Date.now())).join('')}</div>`
    : `<div class="empty">No games in progress right now.${inProgress.length ? ` In-progress pairings: ${esc(inProgress.join(', '))}.` : ''}</div>`;
  const recent = app.ui.recentFinished || [];
  const recentHtml = `<div class="panel">
    <h2>Recent results</h2>
    ${recent.length
    ? `<div class="match-list">${recent.map((g) => {
      const wi = mi.get(g.white);
      const bi = mi.get(g.black);
      return `<button type="button" class="match-item" data-replay-id="${esc(g.game_id)}">
        <div class="mi-top"><span>${esc(g.pairing_id || '')} \u00b7 Game #${esc(g.game_number ?? '?')}</span><span class="mono">${esc(g.result || '*')}</span></div>
        <div class="mi-players">
          <div class="mi-player white"><span class="dot"></span><span class="mi-name">${esc(g.white)}</span>${badgeHtml(wi && wi.eligibility)}</div>
          <div class="mi-player black"><span class="dot"></span><span class="mi-name">${esc(g.black)}</span>${badgeHtml(bi && bi.eligibility)}</div>
        </div>
        <div class="mi-meta">${esc(g.termination || '')} \u00b7 <span class="san">Replay \u2192</span></div>
      </button>`;
    }).join('')}</div>`
    : '<div class="empty">Finished games appear here while this page is open. The Games tab lists every completed game for replay.</div>'}
  </div>`;
  let main;
  if (app.ui.replay) main = replayPanelHtml();
  else {
    const g = cs.activeGames.get(selId);
    if (!g) { main = emptyLiveHtml(); }
    else {
      if (g.needs_timeline || g.timeline_stale) hydrateGame(g.game_id);
      main = livePanelHtml(g, mi, Date.now());
    }
  }
  return `<div class="live-layout">
    <div class="live-side">
      <div class="panel"><h2>Active matches (${active.length})</h2>${activeHtml}</div>
      ${recentHtml}
    </div>
    <div class="live-main">${main}</div>
  </div>`;
}

// ---------------------------------------------------------------------------
// Leaderboard
// ---------------------------------------------------------------------------

function confidenceCell(r, data, final) {
  if (!final) return '<span class="muted small">Provisional \u2014 not final</span>';
  const sig = data && data.significance ? data.significance[r.model_id] : null;
  if (!sig) return '<span class="muted small">Final ranking (see report)</span>';
  const ahead = Array.isArray(sig.significantly_ahead_of) ? sig.significantly_ahead_of : [];
  const behind = Array.isArray(sig.significantly_behind) ? sig.significantly_behind : [];
  const inc = Array.isArray(sig.inconclusive_with) ? sig.inconclusive_with : [];
  const parts = [];
  if (ahead.length) parts.push(`Ahead of: ${ahead.map(esc).join(', ')}`);
  if (behind.length) parts.push(`Behind: ${behind.map(esc).join(', ')}`);
  if (inc.length) parts.push(`Inconclusive vs: ${inc.map(esc).join(', ')}`);
  if (!parts.length) return '<span class="muted small">No significant differences</span>';
  return `<span class="small">${parts.join('<br>')}</span>`;
}

function leaderboardHtml() {
  const cs = app.cs;
  const lb = app.lb;
  const rowsAll = (lb && Array.isArray(lb.rows) && lb.rows.length ? lb.rows : (cs.leaderboard || []));
  const final = !!(lb && lb.final) || !!(cs.statsMeta && cs.statsMeta.final_available);
  const provisional = lb && lb.provisional !== undefined ? !!lb.provisional : !final;
  const data = {
    significance: (lb && lb.significance) || null,
    generated_utc: lb && lb.generated_utc,
    holm: lb && lb.holm,
  };
  const rows = rowsAll.filter((r) => !r.eligibility || app.ui.lbClasses.has(r.eligibility));
  const checks = CLASSES.map((c) => `<label class="check"><input type="checkbox" data-lb-class="${esc(c)}"${app.ui.lbClasses.has(c) ? ' checked' : ''}> ${esc(S.ELIGIBILITY_LABELS[c] || c)}</label>`).join('');
  const banner = final
    ? `<div class="banner info"><span class="badge final">Final ranking</span> Final statistics from <span class="mono">STATISTICS.json</span>${data.generated_utc ? ` (${esc(fmtTime(data.generated_utc))})` : ''}. Pairwise significance uses paired-opening cluster z-tests with Holm\u2013Bonferroni correction (\u03b1 = 0.05).</div>`
    : `<div class="banner warn"><span class="badge provisional">Provisional ranking</span> Computed live from completed games. <strong>The provisional leader is not the statistically strongest model</strong> \u2014 rankings become final after the tournament completes and the analysis runs with confidence intervals and Holm-corrected significance.</div>`;
  const head1 = `<tr><th>Rank</th><th>Model</th><th class="num">Score</th><th class="num">Elo (95% CI)</th><th class="num">W-D-L</th><th class="num">Games</th><th>Confidence</th></tr>`;
  const body1 = rows.map((r) => `<tr>
    <td class="num">${esc(r.rank ?? '')}</td>
    <td>${esc(r.model_id)} ${badgeHtml(r.eligibility)}</td>
    <td class="num">${fmtNum(r.points, 1)} / ${esc(r.games ?? 0)}<br><span class="small muted">${S.formatPct(r.score_pct)}</span></td>
    <td class="num">${esc(S.formatElo(r.elo))}<br><span class="small muted">${esc(S.formatEloCI(r))}</span></td>
    <td class="num">${esc(r.wins ?? 0)}-${esc(r.draws ?? 0)}-${esc(r.losses ?? 0)}</td>
    <td class="num">${esc(r.games ?? 0)}</td>
    <td>${confidenceCell(r, data, final)}</td>
  </tr>`).join('');
  const head2 = `<tr><th>Model</th><th class="num">White score (g)</th><th class="num">Black score (g)</th><th class="num">Win %</th><th class="num">Draw %</th><th class="num">Avg plies</th><th class="num">Avg game s</th><th class="num">Avg move ms</th><th class="num">Avg nodes/move</th><th class="num">Illegal</th><th class="num">Crashes</th><th class="num">Time forfeits</th></tr>`;
  const body2 = rows.map((r) => `<tr>
    <td>${esc(r.model_id)}</td>
    <td class="num">${S.formatPct(r.white_score_pct)} (${esc(r.white_games ?? 0)})</td>
    <td class="num">${S.formatPct(r.black_score_pct)} (${esc(r.black_games ?? 0)})</td>
    <td class="num">${S.formatPct(r.win_rate_pct)}</td>
    <td class="num">${S.formatPct(r.draw_rate_pct)}</td>
    <td class="num">${fmtNum(r.avg_plies, 1)}</td>
    <td class="num">${fmtNum(r.avg_game_duration_s, 1)}</td>
    <td class="num">${fmtNum(r.avg_thinking_ms_per_move, 1)}</td>
    <td class="num">${esc(S.formatNodes(r.avg_nodes_per_move))}</td>
    <td class="num">${esc(r.illegal_moves ?? 0)}</td>
    <td class="num">${esc(r.crashes ?? 0)}</td>
    <td class="num">${esc(r.time_forfeits ?? 0)}</td>
  </tr>`).join('');
  const methods = (lb && lb.methods) || (cs.statsMeta && cs.statsMeta.methods) || null;
  const methodsNote = methods
    ? `<p class="note">Rating model: ${esc(methods.rating_model || '\u2014')}. Confidence: ${esc(methods.confidence || '\u2014')}. Pairwise tests: ${esc(methods.pairwise_test || '\u2014')}. Bootstrap resamples: ${esc(methods.bootstrap_resamples ?? '\u2014')}, seed: ${esc(methods.bootstrap_seed ?? '\u2014')}, \u03b1 = ${esc(methods.alpha ?? 0.05)}.</p>`
    : '';
  return `<div class="panel">
    <h2>Leaderboard ${final ? '<span class="badge final">Final</span>' : '<span class="badge provisional">Provisional</span>'}</h2>
    ${banner}
    <div class="form-row"><span class="small muted">Show candidates:</span>${checks}</div>
    ${rows.length
    ? `<div class="table-wrap"><table class="data"><thead>${head1}</thead><tbody>${body1}</tbody></table></div>
       <h2 style="margin-top:18px">Performance detail</h2>
       <div class="table-wrap"><table class="data"><thead>${head2}</thead><tbody>${body2}</tbody></table></div>`
    : '<div class="empty">No completed games yet. The leaderboard populates as games finish.</div>'}
    ${methodsNote}
  </div>`;
}

// ---------------------------------------------------------------------------
// Compare + matrix
// ---------------------------------------------------------------------------

function matrixHtml(matrix, selA, selB) {
  if (!matrix || matrix.available === false) {
    return `<div class="empty">${esc(matrix && matrix.reason === 'no_statistics_yet' ? 'The head-to-head matrix appears once statistics are available (after the first completed games).' : 'No head-to-head matrix available yet.')}</div>`;
  }
  const models = matrix.models || [];
  const sm = matrix.score_matrix || {};
  const wm = matrix.wdl_matrix || {};
  const em = matrix.elo_matrix || {};
  if (!models.length) return '<div class="empty">No completed games yet.</div>';
  const head = `<tr><th></th>${models.map((m) => `<th class="colhead${m === selA || m === selB ? ' selected' : ''}">${esc(m)}</th>`).join('')}</tr>`;
  const rows = models.map((ra) => {
    const cells = models.map((cb) => {
      if (ra === cb) return '<td class="cell cell-empty">\u2014</td>';
      const sc = (sm[ra] || {})[cb];
      if (sc === null || sc === undefined) return `<td class="cell cell-empty" data-compare-cell="${esc(ra)}|${esc(cb)}" title="No games yet">\u00b7</td>`;
      const cls = sc >= 60 ? 'cell-pos-strong' : sc > 50 ? 'cell-pos' : sc <= 40 ? 'cell-neg-strong' : sc < 50 ? 'cell-neg' : 'cell-even';
      const wdl = (wm[ra] || {})[cb] || '';
      const elo = (em[ra] || {})[cb];
      const title = `${ra} vs ${cb}: ${fmtNum(sc, 1)}% (${wdl})${elo !== null && elo !== undefined ? ` \u00b7 Elo ${S.formatElo(elo)}` : ''}`;
      return `<td class="cell ${cls}" data-compare-cell="${esc(ra)}|${esc(cb)}" title="${esc(title)}">${fmtNum(sc, 1)}<br><span class="small muted">${esc(wdl)}</span></td>`;
    }).join('');
    return `<tr><th class="rowhead${ra === selA || ra === selB ? ' selected' : ''}">${esc(ra)}</th>${cells}</tr>`;
  }).join('');
  return `<div class="table-wrap"><table class="data matrix"><thead>${head}</thead><tbody>${rows}</tbody></table></div>`;
}

function colorTableHtml(title, block, sc, a, b, mi) {
  const row = (id) => {
    const s = (block || {})[id] || {};
    const c = (sc || {})[id] || {};
    return `<tr>
      <td>${esc(id)} ${badgeHtml((mi.get(id) || {}).eligibility)}</td>
      <td class="num">${esc(s.games ?? 0)}</td>
      <td class="num">${esc(s.wins ?? 0)}</td>
      <td class="num">${esc(s.draws ?? 0)}</td>
      <td class="num">${esc(s.losses ?? 0)}</td>
      <td class="num">${S.formatPct(s.score_pct)}</td>
      <td class="num">${fmtNum(c.avg_move_ms, 0)}</td>
      <td class="num">${S.formatNodes(c.avg_nodes_per_move)}</td>
    </tr>`;
  };
  return `<div><div class="section-title"><h2>${esc(title)}</h2></div>
    <div class="table-wrap"><table class="data">
      <thead><tr><th>Model</th><th class="num">Games</th><th class="num">W</th><th class="num">D</th><th class="num">L</th><th class="num">Score %</th><th class="num">Avg move ms</th><th class="num">Avg nodes/move</th></tr></thead>
      <tbody>${row(a)}${row(b)}</tbody>
    </table></div></div>`;
}

function compareBodyHtml(data, a, b, mi) {
  const pair = data.pair;
  const provisional = !!data.provisional;
  let verdict;
  if (!pair || !pair.games) {
    verdict = `<div class="compare-verdict unsig"><strong>No completed games between ${esc(a)} and ${esc(b)} yet.</strong><div class="note">The head-to-head record, Elo difference and significance test appear once games between this pair finish.</div></div>`;
  } else {
    const ci = ciText(pair.elo_diff_ci95);
    const sig = !!pair.significant_after_holm;
    let statement;
    if (sig) {
      const winner = pair.stronger === b ? b : a;
      const loser = winner === a ? b : a;
      statement = `${esc(winner)} is significantly stronger than ${esc(loser)} in this head-to-head after Holm\u2013Bonferroni correction (raw p = ${esc(fmtP(pair.p_value))}, p_holm = ${esc(fmtP(pair.p_holm))}, \u03b1 = 0.05).`;
    } else {
      statement = `Statistically inconclusive after Holm\u2013Bonferroni correction (\u03b1 = 0.05, raw p = ${esc(fmtP(pair.p_value))}, p_holm = ${esc(fmtP(pair.p_holm))}): this head-to-head result does not establish superiority of either model.`;
    }
    verdict = `<div class="compare-verdict ${sig ? 'sig' : 'unsig'}">
      <strong>${esc(a)} vs ${esc(b)}: ${esc(pair.wins_a)}\u2013${esc(pair.draws)}\u2013${esc(pair.losses_a)} (W-D-L for ${esc(a)}) \u00b7 ${S.formatPct(pair.score_pct_a)} over ${esc(pair.games)} games</strong>
      <div>Elo difference (${esc(a)} \u2212 ${esc(b)}): <strong>${esc(S.formatElo(pair.elo_diff))}</strong>, 95% CI ${esc(ci)} \u00b7 opening clusters: ${esc(pair.opening_clusters ?? '\u2014')}</div>
      <div>${statement}</div>
      ${provisional ? '<div class="note">Provisional live statistics \u2014 the tournament is still running.</div>' : '<div class="note">Final statistics from STATISTICS.json.</div>'}
    </div>`;
  }
  const oa = (data.overall && data.overall.a) || {};
  const ob = (data.overall && data.overall.b) || {};
  const ra = (data.ratings && data.ratings.a) || {};
  const rb = (data.ratings && data.ratings.b) || {};
  const overallRow = (id, o, r) => `<tr>
    <td>${esc(id)} ${badgeHtml((mi.get(id) || {}).eligibility)}</td>
    <td class="num">${esc(o.games ?? 0)}</td>
    <td class="num">${S.formatPct(o.score_pct)}</td>
    <td class="num">${S.formatPct(o.white_score_pct)} (${esc(o.white_games ?? 0)})</td>
    <td class="num">${S.formatPct(o.black_score_pct)} (${esc(o.black_games ?? 0)})</td>
    <td class="num">${esc(S.formatElo(r.elo))} ${esc(ciText(r.ci95))}</td>
    <td class="num">${fmtNum(o.avg_thinking_ms_per_move, 1)}</td>
    <td class="num">${esc(S.formatNodes(o.avg_nodes_per_move))}</td>
    <td class="num">${S.formatPct(o.draw_rate_pct)}</td>
    <td class="num">${fmtNum(o.avg_plies, 1)}</td>
  </tr>`;
  const history = Array.isArray(data.game_history) ? data.game_history : [];
  const histRows = history.map((g) => {
    const scoreA = g.score_a === 1 ? '1' : g.score_a === 0.5 ? '\u00bd' : g.score_a === 0 ? '0' : '\u2014';
    const wi = mi.get(g.white);
    const bi = mi.get(g.black);
    return `<tr>
      <td class="mono small">${esc(g.game_id)}</td>
      <td>${esc(g.opening_name || '\u2014')}</td>
      <td>${esc(g.white)} ${badgeHtml(wi && wi.eligibility)}</td>
      <td>${esc(g.black)} ${badgeHtml(bi && bi.eligibility)}</td>
      <td class="num mono">${esc(g.result || '*')}</td>
      <td class="num">${esc(scoreA)}</td>
      <td>${esc(g.termination || '')}</td>
      <td class="num">${esc(g.plies ?? '\u2014')}</td>
      <td class="num">${esc(S.formatDuration(g.duration_s))}</td>
      <td class="nowrap"><button type="button" class="btn sm" data-replay-id="${esc(g.game_id)}">Watch</button> <a class="btn sm" href="/api/games/${encodeURIComponent(g.game_id)}/pgn" download>PGN</a></td>
    </tr>`;
  }).join('');
  return `${verdict}
    <div class="two-col">
      ${colorTableHtml('As White (head-to-head)', pair && pair.white, pair && pair.search_cost, a, b, mi)}
      ${colorTableHtml('As Black (head-to-head)', pair && pair.black, pair && pair.search_cost, a, b, mi)}
    </div>
    <div class="section-title"><h2>Overall performance</h2></div>
    <div class="table-wrap"><table class="data">
      <thead><tr><th>Model</th><th class="num">Games</th><th class="num">Score %</th><th class="num">White % (g)</th><th class="num">Black % (g)</th><th class="num">BT Elo (95% CI)</th><th class="num">Avg move ms</th><th class="num">Avg nodes/move</th><th class="num">Draw %</th><th class="num">Avg plies</th></tr></thead>
      <tbody>${overallRow(a, oa, ra)}${overallRow(b, ob, rb)}</tbody>
    </table></div>
    <div class="section-title"><h2>Game history (${history.length})</h2></div>
    ${history.length
    ? `<div class="table-wrap"><table class="data">
        <thead><tr><th>Game</th><th>Opening</th><th>White</th><th>Black</th><th class="num">Result</th><th class="num">${esc(a)}</th><th>Termination</th><th class="num">Plies</th><th class="num">Duration</th><th></th></tr></thead>
        <tbody>${histRows}</tbody>
      </table></div>`
    : '<div class="empty">No games between these models yet.</div>'}`;
}

function compareHtml() {
  const models = compareModelIds();
  const mi = modelIndex();
  if (!models.length) return '<div class="panel"><div class="empty">No Phase 14 models are registered yet.</div></div>';
  const a = app.ui.compareA || models[0];
  const b = app.ui.compareB || models.find((m) => m !== a) || '';
  const opts = (sel) => models.map((id) => {
    const m = mi.get(id);
    const lab = m && m.eligibility ? ` [${S.ELIGIBILITY_LABELS[m.eligibility] || m.eligibility}]` : '';
    return `<option value="${esc(id)}"${id === sel ? ' selected' : ''}>${esc(id)}${esc(lab)}</option>`;
  }).join('');
  let body;
  if (a === b) body = '<div class="banner warn">Choose two different models to compare.</div>';
  else if (app.compare.error) body = `<div class="banner err">${esc(app.compare.error)}</div>`;
  else if (app.compare.loading && !app.compare.data) body = '<div class="panel"><div class="empty">Loading comparison\u2026</div></div>';
  else if (!app.compare.data) body = '<div class="panel"><div class="empty">No comparison loaded yet.</div></div>';
  else if (app.compare.data.available === false) body = '<div class="panel"><div class="empty">No completed games or statistics yet. Head-to-head data appears once games finish.</div></div>';
  else body = compareBodyHtml(app.compare.data, a, b, mi);
  const mtx = (app.compare.data && app.compare.data.matrix) || app.matrix;
  return `<div class="panel">
    <h2>Model comparison</h2>
    <div class="form-row">
      <label for="cmp-a">Model A</label>
      <select id="cmp-a" data-compare-select="a">${opts(a)}</select>
      <button type="button" class="btn sm" data-action="swap-compare" title="Swap A and B">\u21c4 Swap</button>
      <label for="cmp-b">Model B</label>
      <select id="cmp-b" data-compare-select="b">${opts(b)}</select>
    </div>
    ${body}
  </div>
  <div class="panel">
    <h2>Head-to-head matrix</h2>
    <p class="note">Row score % against column (row W-D-L below). Click any cell to compare that pair. 50% is even; colors mark \u226560% or \u226440%.</p>
    ${matrixHtml(mtx, a, b)}
  </div>`;
}

// ---------------------------------------------------------------------------
// Games list
// ---------------------------------------------------------------------------

function gamesHtml() {
  const f = app.ui.filter;
  const cs = app.cs;
  const mi = modelIndex();
  const ids = compareModelIds();
  const pairings = [...cs.pairings.values()].map((p) => p.pairing_id).filter(Boolean).sort();
  const option = (value, label, cur) => `<option value="${esc(value)}"${String(cur) === String(value) ? ' selected' : ''}>${esc(label)}</option>`;
  const modelOpts = [option('', 'All models', f.model), ...ids.map((id) => option(id, id, f.model))].join('');
  const eligOpts = [option('all', 'All classes', f.eligibility), ...CLASSES.map((c) => option(c, S.ELIGIBILITY_LABELS[c] || c, f.eligibility))].join('');
  const pairingOpts = [option('', 'All pairings', f.pairing), ...pairings.map((p) => {
    const info = cs.pairings.get(p);
    const label = info && info.model_a ? `${p} — ${info.model_a} vs ${info.model_b}` : p;
    return option(p, label, f.pairing);
  })].join('');
  const resultOpts = [option('', 'All results', f.result), option('1-0', '1-0 (White wins)', f.result), option('0-1', '0-1 (Black wins)', f.result), option('1/2-1/2', '1/2-1/2 (Draw)', f.result)].join('');
  const statusOpts = [option('completed', 'Completed games', f.status), option('active', 'Live games', f.status)].join('');
  const filters = `<div class="panel">
    <h2>Games</h2>
    <div class="form-row">
      <label for="gf-model">Model</label><select id="gf-model" data-filter="model">${modelOpts}</select>
      <label for="gf-elig">Class</label><select id="gf-elig" data-filter="eligibility">${eligOpts}</select>
      <label for="gf-pairing">Pairing</label><select id="gf-pairing" data-filter="pairing">${pairingOpts}</select>
      <label for="gf-result">Result</label><select id="gf-result" data-filter="result">${resultOpts}</select>
      <label for="gf-status">Status</label><select id="gf-status" data-filter="status">${statusOpts}</select>
    </div>
  </div>`;
  const data = app.games;
  if (!data) return `${filters}<div class="panel"><div class="empty">Loading games\u2026</div></div>`;
  const items = Array.isArray(data.items) ? data.items : [];
  const total = Number(data.total) || 0;
  const offset = Number(data.offset) || 0;
  if (!items.length) {
    return `${filters}<div class="panel"><div class="empty">No games match these filters yet.${f.status === 'completed' ? ' Completed games are listed as they finish.' : ''}</div></div>`;
  }
  const rows = items.map((g) => {
    const wi = mi.get(g.white);
    const bi = mi.get(g.black);
    if (g.status === 'active') {
      return `<tr>
        <td>${idBadge(['Live', 'live'])}</td>
        <td class="mono small">${esc(g.game_id)}</td>
        <td class="mono small">${esc(g.pairing_id || '')}</td>
        <td>${esc(g.opening_name || '\u2014')}</td>
        <td>${esc(g.white)} ${badgeHtml(wi && wi.eligibility)}</td>
        <td>${esc(g.black)} ${badgeHtml(bi && bi.eligibility)}</td>
        <td class="num">\u2014</td>
        <td>in progress</td>
        <td class="num">${esc(g.ply ?? 0)}</td>
        <td class="num">\u2014</td>
        <td class="num">\u2014</td>
        <td class="nowrap"><button type="button" class="btn sm" data-game="${esc(g.game_id)}">Watch live</button></td>
      </tr>`;
    }
    const avg = g.avg_move_ms || {};
    return `<tr>
      <td>${idBadge(['Done', 'provisional'])}</td>
      <td class="mono small">${esc(g.game_id)}</td>
      <td class="mono small">${esc(g.pairing_id || '')}</td>
      <td>${esc(g.opening_name || '\u2014')}</td>
      <td>${esc(g.white)} ${badgeHtml(wi && wi.eligibility)}</td>
      <td>${esc(g.black)} ${badgeHtml(bi && bi.eligibility)}</td>
      <td class="num mono">${esc(g.result || '*')}</td>
      <td>${esc(g.termination || '')}</td>
      <td class="num">${esc(g.plies ?? '\u2014')}</td>
      <td class="num">${esc(S.formatDuration(g.duration_s))}</td>
      <td class="num">${fmtNum(avg.white, 0)} / ${fmtNum(avg.black, 0)}</td>
      <td class="nowrap"><button type="button" class="btn sm" data-replay-id="${esc(g.game_id)}">Watch</button> <a class="btn sm" href="/api/games/${encodeURIComponent(g.game_id)}/pgn" download>PGN</a></td>
    </tr>`;
  }).join('');
  const start = total ? offset + 1 : 0;
  const end = Math.min(offset + PAGE_SIZE, total);
  const pagination = `<div class="pagination">
    <span class="small muted">Showing ${start}\u2013${end} of ${total}</span>
    <span class="spacer"></span>
    <button type="button" class="btn sm" data-page="prev"${f.page <= 0 ? ' disabled' : ''}>\u2190 Prev</button>
    <button type="button" class="btn sm" data-page="next"${end >= total ? ' disabled' : ''}>Next \u2192</button>
  </div>`;
  return `${filters}
    <div class="panel">
      <div class="table-wrap"><table class="data">
        <thead><tr><th>Status</th><th>Game</th><th>Pairing</th><th>Opening</th><th>White</th><th>Black</th><th class="num">Result</th><th>Termination</th><th class="num">Plies</th><th class="num">Duration</th><th class="num">Avg ms W / B</th><th></th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>
      ${pagination}
    </div>`;
}

// ---------------------------------------------------------------------------
// Models inventory
// ---------------------------------------------------------------------------

function modelsHtml() {
  const cat = app.catalog;
  if (!cat) return '<div class="panel"><div class="empty">Loading model inventory\u2026</div></div>';
  const discovered = Array.isArray(cat.discovered) ? cat.discovered : [];
  const excluded = Array.isArray(cat.excluded) ? cat.excluded : [];
  const manifest = cat.manifest || null;
  const short = (s) => (s ? `${String(s).slice(0, 12)}\u2026` : '\u2014');
  const rows = discovered.map((m) => `<tr>
    <td><strong>${esc(m.model_id)}</strong></td>
    <td>${badgeHtml(m.eligibility)}</td>
    <td>${esc(m.arch || '\u2014')}</td>
    <td class="num">${m.parameter_count !== null && m.parameter_count !== undefined ? esc(Number(m.parameter_count).toLocaleString('en-US')) : '\u2014'}</td>
    <td>${esc(m.training_data_version || '\u2014')}<br><span class="small muted">${esc(m.fix_status || '')}</span></td>
    <td class="num">${m.train_rows !== null && m.train_rows !== undefined ? esc(Number(m.train_rows).toLocaleString('en-US')) : '\u2014'}</td>
    <td>${m.loadable ? 'yes' : 'no'}${m.engine_loads !== undefined ? ` \u00b7 engine: ${m.engine_loads ? 'yes' : 'no'}` : ''}</td>
    <td>${m.identity_verified ? 'verified' : 'no'}${m.engine_eval_cp !== undefined && m.engine_eval_cp !== null ? `<br><span class="small muted">engine ${esc(m.engine_eval_cp)} cp</span>` : ''}${m.python_eval_cp !== undefined && m.python_eval_cp !== null ? `<br><span class="small muted">python ${esc(m.python_eval_cp)} cp</span>` : ''}</td>
    <td>${esc(m.inclusion || '')}</td>
    <td class="wrap small">${esc(m.inclusion_reason || '')}</td>
    <td class="mono small" title="${esc(m.sha256 || '')}">${esc(short(m.sha256))}</td>
    <td class="mono small wrap">${esc(m.checkpoint_path || '\u2014')}</td>
    <td class="num small">${m.prev_maia2_rank !== null && m.prev_maia2_rank !== undefined ? `#${esc(m.prev_maia2_rank)}` : '\u2014'}${m.prev_maia2_score_pct !== null && m.prev_maia2_score_pct !== undefined ? `<br>${S.formatPct(m.prev_maia2_score_pct)}` : ''}</td>
  </tr>`).join('');
  const excludedTable = excluded.length ? `
    <h2 style="margin-top:18px">Excluded checkpoints (${excluded.length})</h2>
    <div class="table-wrap"><table class="data">
      <thead><tr><th>Model</th><th>Class</th><th>Checkpoint</th><th>Reason</th></tr></thead>
      <tbody>${excluded.map((m) => `<tr><td>${esc(m.model_id || m.checkpoint_path || '\u2014')}</td><td>${badgeHtml(m.eligibility)}</td><td class="mono small wrap">${esc(m.checkpoint_path || '')}</td><td class="small wrap">${esc(m.inclusion_reason || m.reason || '')}</td></tr>`).join('')}</tbody>
    </table></div>` : '';
  const eng = (manifest && manifest.engine) || {};
  const tc = (manifest && manifest.time_control) || {};
  const op = (manifest && manifest.openings) || {};
  const env = (manifest && manifest.environment) || {};
  const pres = (cat.preservation_stable_model) || (manifest && manifest.preservation_stable_model) || null;
  const manifestCard = manifest ? `<div class="panel">
    <h2>Tournament manifest</h2>
    <div class="kv">
      <span class="k">Generated</span><span class="v">${esc(manifest.generated_utc || '\u2014')}</span>
      <span class="k">Mode</span><span class="v">${esc(manifest.mode || '\u2014')}</span>
      <span class="k">Engine binary</span><span class="v mono">${esc(eng.binary || '\u2014')}</span>
      <span class="k">Engine SHA256</span><span class="v mono small">${esc(eng.binary_sha256 || '\u2014')}</span>
      <span class="k">UCI options</span><span class="v">${esc(JSON.stringify(eng.uci_options || {}))}</span>
      <span class="k">Time control</span><span class="v">${esc(tc.label || '\u2014')} (initial ${esc(tc.initial_ms ?? '\u2014')} ms, increment ${esc(tc.increment_ms ?? '\u2014')} ms, soft ${esc(tc.soft_fraction ?? '\u2014')}, max plies ${esc(tc.max_plies ?? '\u2014')})</span>
      <span class="k">Openings file</span><span class="v mono small">${esc(op.file || '\u2014')}</span>
      <span class="k">Openings SHA256</span><span class="v mono small">${esc(op.sha256 || '\u2014')}</span>
      <span class="k">Base / extended games</span><span class="v">${esc(op.base_games_per_pairing ?? '\u2014')} / ${esc(op.extended_games_per_pairing ?? '\u2014')}</span>
      <span class="k">Pairings</span><span class="v">${esc(manifest.pairings_count ?? '\u2014')}</span>
      <span class="k">Config SHA256</span><span class="v mono small">${esc(manifest.config_sha256 || '\u2014')}</span>
      <span class="k">Registered models</span><span class="v">${esc((manifest.registered_models || []).join(', '))}</span>
      <span class="k">Environment</span><span class="v small">${esc(JSON.stringify(env))}</span>
      ${pres ? `<span class="k">Stable model (untouched)</span><span class="v mono small">${esc(pres.path || '')} \u00b7 ${esc(pres.sha256_expected || pres.sha256 || '')}</span>` : ''}
    </div>
  </div>` : '';
  return `<div class="panel">
    <h2>Phase 14 model inventory (${discovered.length} discovered)</h2>
    ${rows
    ? `<div class="table-wrap"><table class="data">
        <thead><tr><th>Model</th><th>Class</th><th>Arch</th><th class="num">Params</th><th>Training data / fix</th><th class="num">Train rows</th><th>Loadable</th><th>Identity</th><th>Inclusion</th><th>Reason</th><th>SHA256</th><th>Checkpoint path</th><th class="num">Prev Maia-2</th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>`
    : '<div class="empty">No model manifest found in the inventory directory.</div>'}
    ${excludedTable}
  </div>${manifestCard}`;
}

// ---------------------------------------------------------------------------
// Replay loading, selection, navigation
// ---------------------------------------------------------------------------

async function openReplay(gameId) {
  try {
    const data = await apiGet(`/api/games/${encodeURIComponent(gameId)}`);
    if (data.status === 'active') { selectLiveGame(gameId); return; }
    if (data.status !== 'completed' || !data.game) throw new Error('Game is not available');
    const record = data.game;
    const frames = S.buildReplayFrames(record);
    app.ui.replay = { record, frames, idx: Math.max(0, frames.length - 1), origin: 'replay' };
    app.ui.selectedGameId = null;
    app.ui.followLive = true;
    app.ui.navIdx = null;
    if (app.ui.tab !== 'live') switchTab('live');
    else render();
  } catch (err) {
    toast('error', `Could not load game: ${err.message}`);
  }
}

function selectLiveGame(id) {
  if (!id) return;
  app.ui.replay = null;
  app.ui.selectedGameId = id;
  app.ui.followLive = true;
  app.ui.navIdx = null;
  hydrateGame(id);
  if (app.ui.tab !== 'live') switchTab('live');
  else render();
}

function currentFramesIdx() {
  if (app.ui.replay) {
    const r = app.ui.replay;
    const last = Math.max(0, r.frames.length - 1);
    return {
      kind: 'replay',
      last,
      idx: Math.max(0, Math.min(last, r.idx ?? last)),
      set: (i) => { r.idx = Math.max(0, Math.min(last, i)); },
    };
  }
  const g = app.cs.activeGames.get(app.ui.selectedGameId);
  if (!g) return null;
  const last = (g.moves || []).length;
  const following = app.ui.followLive || app.ui.navIdx === null;
  return {
    kind: 'live',
    last,
    idx: following ? last : Math.max(0, Math.min(last, app.ui.navIdx ?? last)),
    set: (i) => {
      const c = Math.max(0, Math.min(last, i));
      if (c >= last) { app.ui.followLive = true; app.ui.navIdx = null; }
      else { app.ui.followLive = false; app.ui.navIdx = c; }
    },
  };
}

function navigate(cmd) {
  if (app.ui.tab !== 'live') return;
  if (cmd === 'flip') { app.ui.flip = !app.ui.flip; render(); return; }
  if (cmd === 'back-live') {
    app.ui.replay = null;
    const first = [...app.cs.activeGames.keys()][0] || null;
    app.ui.selectedGameId = first;
    app.ui.followLive = true;
    app.ui.navIdx = null;
    if (first) hydrateGame(first);
    render();
    return;
  }
  const ctx = currentFramesIdx();
  if (!ctx) {
    if (cmd === 'live' || cmd === 'last') { app.ui.followLive = true; app.ui.navIdx = null; render(); }
    return;
  }
  if (cmd === 'first') ctx.set(0);
  else if (cmd === 'prev') ctx.set(ctx.idx - 1);
  else if (cmd === 'next') ctx.set(ctx.idx + 1);
  else if (cmd === 'last') ctx.set(ctx.last);
  else if (cmd === 'live') {
    if (ctx.kind === 'live') ctx.set(ctx.last);
    else { app.ui.followLive = true; app.ui.navIdx = null; }
  }
  render();
}

function goToMove(i) {
  const ctx = currentFramesIdx();
  if (!ctx) return;
  ctx.set(i);
  render();
}

function tickClocks() {
  if (document.hidden || app.ui.replay || app.ui.tab !== 'live') return;
  const now = Date.now();
  for (const g of app.cs.activeGames.values()) {
    if (!g || g.status !== 'live') continue;
    const clocks = S.displayClocks(g, now, true);
    for (const c of ['white', 'black']) {
      const el = document.querySelector(`[data-mclock="${CSS.escape(g.game_id)}:${c}"]`);
      if (el) el.textContent = S.formatClock(clockMsOf(clocks, c));
    }
  }
  const g = app.cs.activeGames.get(app.ui.selectedGameId);
  if (!g || g.status !== 'live') return;
  const ctx = currentFramesIdx();
  if (!ctx || ctx.idx < ctx.last) return;
  const clocks = S.displayClocks(g, now, true);
  const w = document.querySelector('[data-clock="white"]');
  const b = document.querySelector('[data-clock="black"]');
  if (w) w.textContent = S.formatClock(clocks.white);
  if (b) b.textContent = S.formatClock(clocks.black);
}

function switchTab(tab) {
  if (!['live', 'leaderboard', 'compare', 'games', 'models'].includes(tab)) tab = 'live';
  app.ui.tab = tab;
  try { history.replaceState(null, '', `#${tab}`); } catch { /* ignore */ }
  document.querySelectorAll('#tabs [data-tab]').forEach((b) => b.classList.toggle('active', b.dataset.tab === tab));
  if (tab === 'leaderboard') { refreshLeaderboard(); refreshMatrix(); }
  if (tab === 'games') fetchGames();
  if (tab === 'compare') ensureCompare();
  if (tab === 'models') refreshCatalog();
  render();
}

// ---------------------------------------------------------------------------
// Event delegation, controls, init
// ---------------------------------------------------------------------------

function onViewClick(e) {
  const target = e.target;
  if (!(target instanceof Element)) return;
  const nav = target.closest('[data-nav]');
  if (nav) { navigate(nav.dataset.nav); return; }
  const mv = target.closest('[data-mv]');
  if (mv) { goToMove(Number(mv.dataset.mv)); return; }
  const gameBtn = target.closest('[data-game]');
  if (gameBtn) { selectLiveGame(gameBtn.dataset.game); return; }
  const replayBtn = target.closest('[data-replay-id]');
  if (replayBtn) { openReplay(replayBtn.dataset.replayId); return; }
  const cell = target.closest('[data-compare-cell]');
  if (cell) {
    const [a, b] = String(cell.dataset.compareCell || '').split('|');
    if (a && b && a !== b) {
      app.ui.compareA = a;
      app.ui.compareB = b;
      ensureCompare(true);
      scheduleRender();
    }
    return;
  }
  const flip = target.closest('[data-flip]');
  if (flip) { navigate('flip'); return; }
  const action = target.closest('[data-action]');
  if (action) {
    const act = action.dataset.action;
    if (act === 'dismiss-error') { app.ui.lastError = null; render(); return; }
    if (act === 'swap-compare') {
      const a = app.ui.compareA;
      app.ui.compareA = app.ui.compareB;
      app.ui.compareB = a;
      ensureCompare(true);
      scheduleRender();
      return;
    }
  }
  const page = target.closest('[data-page]');
  if (page) {
    if (page.disabled) return;
    const dir = page.dataset.page === 'next' ? 1 : -1;
    app.ui.filter.page = Math.max(0, app.ui.filter.page + dir);
    fetchGames();
  }
}

function onViewChange(e) {
  const target = e.target;
  if (!(target instanceof Element)) return;
  const cmp = target.closest('[data-compare-select]');
  if (cmp) {
    if (cmp.dataset.compareSelect === 'a') app.ui.compareA = cmp.value;
    else app.ui.compareB = cmp.value;
    target.blur();
    ensureCompare(true);
    scheduleRender();
    return;
  }
  const filt = target.closest('[data-filter]');
  if (filt) {
    app.ui.filter[filt.dataset.filter] = filt.value;
    app.ui.filter.page = 0;
    target.blur();
    fetchGames();
    scheduleRender();
    return;
  }
  const cls = target.closest('[data-lb-class]');
  if (cls) {
    if (cls.checked) app.ui.lbClasses.add(cls.dataset.lbClass);
    else app.ui.lbClasses.delete(cls.dataset.lbClass);
    render();
  }
}

async function doControl(action) {
  if (action === 'start') {
    app.ui.pending = { action: 'start', at: Date.now() };
    app.ui.lastError = null;
    renderControls();
    try {
      const res = await apiPost('/api/control/start', {});
      app.ui.pending = null;
      toast('ok', `Tournament runner started (pid ${res.runner_pid}).`);
      await refreshState();
      refreshCatalog();
    } catch (err) {
      app.ui.pending = null;
      app.ui.lastError = { message: err.message, at: Date.now(), details: err.details };
      toast('error', `Start failed: ${err.message}`);
    }
    scheduleRender();
    return;
  }
  const expected = action === 'pause' ? 'pausing' : action === 'stop' ? 'stopping' : 'running';
  app.ui.lastError = null;
  try {
    const res = await apiPost(`/api/control/${encodeURIComponent(action)}`, {});
    app.ui.pending = { action, expected, at: Date.now() };
    toast('info', `${cap(action)} requested (command #${res.cmd_seq}).`);
    setTimeout(() => {
      if (app.ui.pending && app.ui.pending.action === action) app.ui.pending = null;
      refreshState();
      refreshLeaderboard();
      scheduleRender();
    }, 800);
  } catch (err) {
    app.ui.lastError = { message: err.message, at: Date.now(), details: err.details };
    toast('error', `${cap(action)} failed: ${err.message}`);
  }
  scheduleRender();
}

function wireEvents() {
  const tabs = $('tabs');
  if (tabs) tabs.addEventListener('click', (e) => {
    const t = e.target instanceof Element ? e.target.closest('[data-tab]') : null;
    if (t) switchTab(t.dataset.tab);
  });
  const view = $('view');
  if (view) {
    view.addEventListener('click', onViewClick);
    view.addEventListener('change', onViewChange);
  }
  const bind = (id, action) => {
    const el = $(id);
    if (el) el.addEventListener('click', () => doControl(action));
  };
  bind('btn-start', 'start');
  bind('btn-pause', 'pause');
  bind('btn-resume', 'resume');
  bind('btn-stop', 'stop');
  document.addEventListener('keydown', (e) => {
    if (app.ui.tab !== 'live') return;
    const t = e.target;
    if (t instanceof Element && ['INPUT', 'SELECT', 'TEXTAREA'].includes(t.tagName)) return;
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === 'ArrowLeft') { e.preventDefault(); navigate('prev'); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); navigate('next'); }
    else if (e.key === 'Home') { e.preventDefault(); navigate('first'); }
    else if (e.key === 'End') { e.preventDefault(); navigate('last'); }
  });
  window.addEventListener('hashchange', () => {
    const t = (location.hash || '').replace(/^#/, '');
    if (t && t !== app.ui.tab && ['live', 'leaderboard', 'compare', 'games', 'models'].includes(t)) switchTab(t);
  });
}

async function init() {
  const initialTab = (location.hash || '').replace(/^#/, '');
  if (['live', 'leaderboard', 'compare', 'games', 'models'].includes(initialTab)) app.ui.tab = initialTab;
  document.querySelectorAll('#tabs [data-tab]').forEach((b) => b.classList.toggle('active', b.dataset.tab === app.ui.tab));
  wireEvents();
  render();
  await refreshCatalog();
  await Promise.allSettled([refreshState(), refreshLeaderboard(), refreshMatrix()]);
  if (app.ui.tab === 'games') fetchGames();
  if (app.ui.tab === 'compare') ensureCompare();
  connectSSE();
  setInterval(() => { if (app.cs.connection === 'live' && !document.hidden) refreshState(); }, 4000);
  setInterval(tickClocks, 200);
  setInterval(() => { if (app.cs.connection !== 'live' && !document.hidden) renderConnPill(); }, 500);
  setInterval(() => {
    if (app.ui.pending && Date.now() - app.ui.pending.at > 15000) {
      app.ui.pending = null;
      renderControls();
    }
  }, 1000);
}

init();
