import fs from 'node:fs';
import path from 'node:path';

export function createArenaState() {
  return {
    protocolVersion: 1,
    lastSeq: 0,
    tournament: {
      status: 'idle',
      mode: null,
      tournament_id: null,
      run_id: null,
      config_sha256: null,
      started_utc: null,
      updated_utc: null,
      completed_utc: null,
      stopped_utc: null,
      runner_pid: null,
      engine: null,
      time_control: null,
      openings_sha256: null,
      models: [],
      pairings_total: 0,
      games_base_expected: 0,
      games_max_expected: 0,
      workers: null,
      resumed: false,
      resume_count: 0,
      completed_games_before_start: 0,
      corrupt_records_detected: 0,
      duplicate_records_detected: 0,
      incomplete_games_detected: 0,
      pgn_regenerated: 0,
    },
    counts: {
      models_registered: 0,
      pairings_total: 0,
      pairings_completed: 0,
      pairings_incomplete: 0,
      pairings_pending: 0,
      games_completed: 0,
      games_planned_current: 0,
      games_failed: 0,
      games_remaining: 0,
      extensions_applied: 0,
      incomplete_attempts: 0,
    },
    pairings: new Map(),
    activeGames: new Map(),
    completedGames: new Map(),
    failedGames: [],
    incompleteAttempts: [],
    modelFailures: [],
    leaderboard: [],
    leaderboardProvisional: true,
    statsMeta: { provisional: true, generated_utc: null, final_available: false },
  };
}

function normalizeClockPair(data) {
  if (data.clocks) {
    return { white_ms: data.clocks.white_clock_ms, black_ms: data.clocks.black_clock_ms };
  }
  return { white_ms: data.white_clock_ms, black_ms: data.black_clock_ms };
}

/**
 * Apply one versioned event to the arena state (idempotent by seq).
 * Returns true if the event was applied.
 */
export function applyEvent(state, ev) {
  if (!ev || typeof ev.seq !== 'number') return false;
  if (ev.seq <= state.lastSeq) return false;
  state.lastSeq = ev.seq;
  const d = ev.data || {};
  const t = ev.type;
  if (t === 'tournament_started') {
    Object.assign(state.tournament, {
      status: 'running',
      mode: d.mode,
      tournament_id: d.tournament_id,
      run_id: d.run_id,
      config_sha256: d.config_sha256,
      started_utc: d.started_utc || null,
      completed_utc: null,
      stopped_utc: null,
      engine: d.engine || null,
      time_control: d.time_control || null,
      openings_sha256: d.openings_sha256 || null,
      models: d.models || [],
      pairings_total: d.pairings_total || 0,
      games_base_expected: d.games_base_expected || 0,
      games_max_expected: d.games_max_expected || 0,
      workers: d.workers || null,
      resumed: !!d.resumed,
      resume_count: d.resume_count || 0,
      completed_games_before_start: d.completed_games_before_start || 0,
      corrupt_records_detected: d.corrupt_records_detected || 0,
      duplicate_records_detected: d.duplicate_records_detected || 0,
      incomplete_games_detected: d.incomplete_games_detected || 0,
      pgn_regenerated: d.pgn_regenerated || 0,
    });
    if (Array.isArray(d.models)) {
      const registered = new Set(d.models.map((m) => m.model_id));
      state.counts.models_registered = registered.size;
    }
    state.counts.pairings_total = d.pairings_total || state.counts.pairings_total;
    state.counts.games_planned_current = d.games_base_expected || state.counts.games_planned_current;
    state.counts.games_completed = state.completedGames.size;
    if (Array.isArray(d.leaderboard)) {
      state.leaderboard = d.leaderboard;
      state.leaderboardProvisional = true;
    }
    return true;
  }
  if (t === 'tournament_resumed') {
    state.tournament.status = 'running';
    if (d.resume_count !== undefined) state.tournament.resume_count = d.resume_count;
    return true;
  }
  if (t === 'tournament_paused') {
    state.tournament.status = 'paused';
    if (d.counts) Object.assign(state.counts, d.counts);
    return true;
  }
  if (t === 'tournament_stopped') {
    state.tournament.status = 'stopped';
    state.tournament.stopped_utc = ev.ts;
    if (d.counts) Object.assign(state.counts, d.counts);
    return true;
  }
  if (t === 'tournament_completed') {
    state.tournament.status = 'completed';
    state.tournament.completed_utc = d.completed_utc || ev.ts;
    if (d.counts) Object.assign(state.counts, d.counts);
    if (Array.isArray(d.leaderboard)) state.leaderboard = d.leaderboard;
    return true;
  }
  if (t === 'pairing_started') {
    const prev = state.pairings.get(d.pairing_id) || {};
    state.pairings.set(d.pairing_id, { ...prev, ...d, status: 'in_progress' });
    if (d.progress) Object.assign(state.counts, d.progress);
    return true;
  }
  if (t === 'pairing_updated') {
    const prev = state.pairings.get(d.pairing_id) || {};
    state.pairings.set(d.pairing_id, { ...prev, ...d, status: prev.status || 'in_progress' });
    return true;
  }
  if (t === 'pairing_finished') {
    const prev = state.pairings.get(d.pairing_id) || {};
    state.pairings.set(d.pairing_id, { ...prev, ...d, status: d.status || 'completed' });
    if (d.progress) Object.assign(state.counts, d.progress);
    return true;
  }
  if (t === 'game_started') {
    state.activeGames.set(d.game_id, {
      game_id: d.game_id,
      pairing_id: d.pairing_id,
      pairing_dir: d.pairing_dir,
      model_a: d.model_a,
      model_b: d.model_b,
      white: d.white,
      black: d.black,
      white_is_a: d.white_is_a,
      color_tag: d.color_tag,
      game_number: d.game_number,
      opening_idx: d.opening_idx,
      opening_name: d.opening_name,
      opening_family: d.opening_family,
      opening_moves: d.opening_moves || [],
      moves_san: (d.opening_moves || []).map((m) => m.san),
      fen: d.position_fen,
      side_to_move: d.position_fen ? (d.position_fen.split(' ')[1] === 'b' ? 'black' : 'white') : 'white',
      ply: (d.opening_moves || []).length,
      last_move: d.opening_moves && d.opening_moves.length
        ? {
            uci: d.opening_moves[d.opening_moves.length - 1].uci,
            san: d.opening_moves[d.opening_moves.length - 1].san,
            from: d.opening_moves[d.opening_moves.length - 1].from,
            to: d.opening_moves[d.opening_moves.length - 1].to,
            color: d.opening_moves[d.opening_moves.length - 1].color,
          }
        : null,
      clocks: { white_ms: d.clocks.white_clock_ms, black_ms: d.clocks.black_clock_ms },
      check: false,
      checkmate: false,
      last_search: null,
      started_utc: d.started_utc,
      updated_ts: ev.ts,
      status: 'live',
      result: null,
      termination: null,
    });
    return true;
  }
  if (t === 'position_updated') {
    const g = state.activeGames.get(d.game_id);
    if (!g) return true;
    g.fen = d.fen;
    g.side_to_move = d.side_to_move;
    g.ply = d.ply;
    g.last_move = d.last_move || null;
    g.moves_san = d.moves_san || g.moves_san;
    g.clocks = { white_ms: d.white_clock_ms, black_ms: d.black_clock_ms };
    g.check = !!d.check;
    g.checkmate = !!d.checkmate;
    g.updated_ts = ev.ts;
    return true;
  }
  if (t === 'move_played') {
    const g = state.activeGames.get(d.game_id);
    if (!g) return true;
    g.fen = d.fen;
    g.ply = d.ply;
    g.last_move = d.last_move || { uci: d.uci, san: d.san, from: d.uci.slice(0, 2), to: d.uci.slice(2, 4), color: d.color };
    g.clocks = { white_ms: d.clocks.white_clock_ms, black_ms: d.clocks.black_clock_ms };
    g.check = !!d.check;
    g.checkmate = !!d.checkmate;
    g.side_to_move = d.color === 'white' ? 'black' : 'white';
    if (g.moves_san.length !== d.ply - 1) {
      g.moves_san = g.moves_san.slice(0, Math.max(0, d.ply - 1));
      while (g.moves_san.length < d.ply - 1) g.moves_san.push('?');
    }
    g.moves_san.push(d.san);
    g.last_search = {
      ply: d.ply,
      mover: d.color,
      mover_model: d.mover,
      san: d.san,
      depth: d.depth ?? null,
      seldepth: d.seldepth ?? null,
      nodes: d.nodes ?? null,
      nps: d.nps ?? null,
      score: d.score ?? null,
      elapsed_ms: d.elapsed_ms ?? null,
      soft_budget_ms: d.soft_budget_ms ?? null,
    };
    g.updated_ts = ev.ts;
    return true;
  }
  if (t === 'clock_updated') {
    const g = state.activeGames.get(d.game_id);
    if (!g) return true;
    g.clocks = { white_ms: d.white_clock_ms, black_ms: d.black_clock_ms };
    g.side_to_move = d.side_to_move;
    g.updated_ts = ev.ts;
    return true;
  }
  if (t === 'game_finished') {
    state.activeGames.delete(d.game_id);
    if (!state.completedGames.has(d.game_id)) {
      state.completedGames.set(d.game_id, d);
    }
    if (d.progress) Object.assign(state.counts, d.progress);
    return true;
  }
  if (t === 'game_aborted') {
    state.activeGames.delete(d.game_id);
    state.incompleteAttempts.push({
      game_id: d.game_id, pairing_id: d.pairing_id, reason: d.reason,
      ply: d.ply ?? null, ts: ev.ts,
    });
    if (state.incompleteAttempts.length > 500) state.incompleteAttempts.shift();
    return true;
  }
  if (t === 'game_failed') {
    state.activeGames.delete(d.game_id);
    state.failedGames.push({
      game_id: d.game_id, pairing_id: d.pairing_id, white: d.white, black: d.black,
      reason: d.reason, ts: ev.ts,
    });
    if (state.failedGames.length > 500) state.failedGames.shift();
    return true;
  }
  if (t === 'model_failed') {
    state.modelFailures.push({ ...d, ts: ev.ts });
    if (state.modelFailures.length > 200) state.modelFailures.shift();
    return true;
  }
  if (t === 'leaderboard_updated') {
    if (Array.isArray(d.leaderboard)) state.leaderboard = d.leaderboard;
    state.leaderboardProvisional = d.provisional !== false;
    return true;
  }
  if (t === 'pairing_extended' || t === 'game_duplicate_ignored') {
    return true;
  }
  return true;
}

export class ArenaStore {
  constructor({ root, dataDir, log = console }) {
    this.root = root;
    this.dataDir = dataDir;
    this.log = log;
    this.state = createArenaState();
    this.models = new Map();
    this.statsCache = { mtimeMs: 0, path: null, data: null };
    this.indexPath = path.join(dataDir, 'statistics', 'games_index.jsonl');
    this.statePath = path.join(dataDir, 'tournament_state.json');
    this.liveStatsPath = path.join(dataDir, 'statistics', 'live_statistics.json');
    this.finalStatsPath = path.join(dataDir, 'statistics', 'STATISTICS.json');
    this.manifestPath = path.join(dataDir, 'inventory', 'MODEL_MANIFEST.json');
    this.lockPath = path.join(dataDir, 'runtime', 'runner.lock');
    this.loadModels();
    this.loadPersisted();
  }

  loadModels() {
    try {
      const manifest = JSON.parse(fs.readFileSync(this.manifestPath, 'utf8'));
      for (const m of manifest.all_discovered_models || []) {
        this.models.set(m.model_id, m);
      }
      this.manifest = manifest;
    } catch {
      this.manifest = null;
    }
  }

  modelInfo(modelId) {
    const m = this.models.get(modelId);
    if (!m) return { model_id: modelId, eligibility: 'UNKNOWN' };
    return {
      model_id: modelId,
      eligibility: m.eligibility,
      arch: m.arch,
      in_size: m.in_size,
      hidden: m.hidden,
      parameter_count: m.parameter_count,
      sha256: m.sha256,
      fix_status: m.fix_status,
      train_rows: m.train_rows,
    };
  }

  loadPersisted() {
    const st = this.state;
    try {
      const persisted = JSON.parse(fs.readFileSync(this.statePath, 'utf8'));
      Object.assign(st.tournament, {
        status: persisted.status || 'idle',
        mode: persisted.mode || null,
        tournament_id: persisted.tournament_id || null,
        run_id: persisted.run_id || null,
        config_sha256: persisted.config_sha256 || null,
        started_utc: persisted.started_utc || null,
        updated_utc: persisted.updated_utc || null,
        completed_utc: persisted.completed_utc || null,
        stopped_utc: persisted.stopped_utc || null,
        runner_pid: persisted.runner_pid || null,
        engine: persisted.engine || null,
        models: persisted.models || [],
      });
      if (persisted.counts) Object.assign(st.counts, persisted.counts);
      for (const p of persisted.pairings || []) {
        st.pairings.set(p.pairing_id, p);
      }
      if (Array.isArray(persisted.leaderboard)) st.leaderboard = persisted.leaderboard;
      st.lastSeq = persisted.last_event_seq || 0;
      st.tournament.last_seq_persisted = persisted.last_event_seq || 0;
    } catch {
      // fresh or missing state
    }
    try {
      const lines = fs.readFileSync(this.indexPath, 'utf8').split('\n').filter(Boolean);
      for (const line of lines) {
        try {
          const g = JSON.parse(line);
          if (g && g.game_id && !st.completedGames.has(g.game_id)) {
            st.completedGames.set(g.game_id, {
              ...g,
              result: g.result,
              avg_move_ms: {
                white: g.summary ? g.summary.white_avg_move_ms : null,
                black: g.summary ? g.summary.black_avg_move_ms : null,
              },
              avg_nodes: {
                white: g.summary ? g.summary.white_avg_nodes : null,
                black: g.summary ? g.summary.black_avg_nodes : null,
              },
            });
          }
        } catch {
          // skip corrupt index line
        }
      }
    } catch {
      // no index yet
    }
  }

  /** Rebuild live boards for state.active_games from the recent event log. */
  rehydrateActive(eventLog) {
    const ids = [...this.state.activeGames.keys()];
    for (const id of ids) this.state.activeGames.delete(id);
    let activeIds = [];
    try {
      const persisted = JSON.parse(fs.readFileSync(this.statePath, 'utf8'));
      activeIds = (persisted.active_games || []).map((g) => g.game_id);
    } catch {
      activeIds = [];
    }
    if (!activeIds.length) return 0;
    const events = eventLog.recentEventsForGames(activeIds);
    const savedLast = this.state.lastSeq;
    for (const ev of events) {
      if (ev.seq > savedLast) continue;
      const prevLast = this.state.lastSeq;
      this.state.lastSeq = Math.min(this.state.lastSeq, ev.seq - 1);
      if (this.state.lastSeq < 0) this.state.lastSeq = 0;
      // only project board events, never completed bookkeeping
      if (['game_started', 'position_updated', 'move_played', 'clock_updated', 'game_finished', 'game_aborted', 'game_failed'].includes(ev.type)) {
        applyEvent(this.state, ev);
      }
      this.state.lastSeq = Math.max(this.state.lastSeq, prevLast);
    }
    this.state.lastSeq = savedLast;
    for (const [gid, g] of this.state.completedGames) {
      if (activeIds.includes(gid)) this.state.activeGames.delete(gid);
    }
    return this.state.activeGames.size;
  }

  catchUp(eventLog) {
    const after = this.state.lastSeq;
    let applied = 0;
    for (const ev of eventLog.readAfter(after)) {
      if (applyEvent(this.state, ev)) applied += 1;
    }
    if (applied) this.reloadStats();
    return applied;
  }

  apply(ev) {
    const ok = applyEvent(this.state, ev);
    if (ok && ['game_finished', 'leaderboard_updated', 'tournament_completed', 'tournament_started', 'pairing_finished'].includes(ev.type)) {
      this.reloadStats();
    }
    return ok;
  }

  reloadStats() {
    const candidates = [this.finalStatsPath, this.liveStatsPath];
    for (const p of candidates) {
      try {
        const st = fs.statSync(p);
        if (st.size < 10) continue;
        if (this.statsCache.path === p && this.statsCache.mtimeMs === st.mtimeMs) {
          if (this.statsCache.data) {
            this._applyStats(this.statsCache.data);
            return this.statsCache.data;
          }
        }
        const data = JSON.parse(fs.readFileSync(p, 'utf8'));
        this.statsCache = { mtimeMs: st.mtimeMs, path: p, data };
        this._applyStats(data);
        return data;
      } catch {
        // try next candidate
      }
    }
    return null;
  }

  _applyStats(data) {
    if (!data) return;
    const final = data.provisional === false;
    this.state.statsMeta = {
      provisional: !final,
      generated_utc: data.generated_utc || null,
      final_available: final,
      source: final ? 'STATISTICS.json' : 'live_statistics.json',
    };
    if (Array.isArray(data.leaderboard)) {
      this.state.leaderboard = data.leaderboard;
      this.state.leaderboardProvisional = !final;
    }
  }

  currentStats() {
    try {
      const finalStat = fs.existsSync(this.finalStatsPath) ? fs.statSync(this.finalStatsPath) : null;
      const liveStat = fs.existsSync(this.liveStatsPath) ? fs.statSync(this.liveStatsPath) : null;
      const target = finalStat || liveStat;
      if (!target) return null;
      const p = finalStat ? this.finalStatsPath : this.liveStatsPath;
      if (this.statsCache.path === p && this.statsCache.mtimeMs === target.mtimeMs && this.statsCache.data) {
        return this.statsCache.data;
      }
      const data = JSON.parse(fs.readFileSync(p, 'utf8'));
      this.statsCache = { mtimeMs: target.mtimeMs, path: p, data };
      this._applyStats(data);
      return data;
    } catch {
      return this.statsCache.data || null;
    }
  }

  runnerInfo() {
    let alive = false;
    let pid = null;
    let started_ms = null;
    try {
      const lock = JSON.parse(fs.readFileSync(this.lockPath, 'utf8'));
      pid = Number(lock.pid) || null;
      started_ms = lock.started_ms || null;
      if (pid) {
        try {
          process.kill(pid, 0);
          alive = true;
        } catch {
          alive = false;
        }
      }
    } catch {
      alive = false;
    }
    return { alive, pid, started_ms };
  }

  snapshot(extra = {}) {
    const st = this.state;
    const stats = this.currentStats();
    const runner = this.runnerInfo();
    const status = st.tournament.status;
    const counts = { ...st.counts };
    counts.models_registered = st.tournament.models.length || counts.models_registered;
    counts.pairings_total = st.pairings.size || st.tournament.pairings_total || counts.pairings_total;
    counts.games_completed = st.completedGames.size;
    const planned = counts.games_planned_current || counts.games_completed;
    const progress_pct = planned > 0 ? Math.min(100, (100 * counts.games_completed) / planned) : 0;
    const controls = {
      runner_alive: runner.alive,
      runner_pid: runner.pid,
      can_start: !runner.alive && status !== 'completed' && !extra.starting,
      can_pause: runner.alive && status === 'running',
      can_resume: runner.alive && status === 'paused',
      can_stop: runner.alive && ['running', 'paused', 'pausing'].includes(status),
      start_block_reason: status === 'completed'
        ? 'Tournament already completed'
        : (runner.alive || extra.starting ? 'Tournament runner is already active' : null),
    };
    const active = [...st.activeGames.values()].map((g) => ({
      ...g,
      white_info: this.modelInfo(g.white),
      black_info: this.modelInfo(g.black),
    }));
    active.sort((a, b) => (a.pairing_id || '').localeCompare(b.pairing_id || '') || (a.game_number || 0) - (b.game_number || 0));
    return {
      server_time: new Date().toISOString(),
      protocol_version: st.protocolVersion,
      last_event_seq: st.lastSeq,
      tournament: {
        ...st.tournament,
        runner_alive: runner.alive,
        runner_pid: runner.pid,
      },
      counts,
      progress_pct,
      pairings: [...st.pairings.values()].sort((a, b) => String(a.pairing_id).localeCompare(String(b.pairing_id))),
      active_games: active,
      leaderboard: stats && Array.isArray(stats.leaderboard) ? stats.leaderboard : st.leaderboard,
      leader: (stats && Array.isArray(stats.leaderboard) ? stats.leaderboard : st.leaderboard)[0] || null,
      leaderboard_provisional: st.leaderboardProvisional,
      stats_meta: st.statsMeta,
      failed_games: st.failedGames,
      incomplete_attempts: st.incompleteAttempts,
      model_failures: st.modelFailures,
      controls,
      models: st.tournament.models.map((m) => ({ ...m, ...this.modelInfo(m.model_id) })),
      completed_games_count: st.completedGames.size,
    };
  }

  listGames(filters = {}) {
    const { model, eligibility, pairing, result, status, limit = 500, offset = 0 } = filters;
    let items = [];
    if (status === 'active') {
      items = [...this.state.activeGames.values()].map((g) => ({
        game_id: g.game_id, pairing_id: g.pairing_id, white: g.white, black: g.black,
        opening_idx: g.opening_idx, opening_name: g.opening_name, game_number: g.game_number,
        status: 'active', result: null, termination: null, plies: g.ply,
        started_utc: g.started_utc, finished_utc: null,
        white_info: this.modelInfo(g.white), black_info: this.modelInfo(g.black),
      }));
    } else {
      for (const g of this.state.completedGames.values()) {
        if (model && g.white !== model && g.black !== model) continue;
        if (pairing && g.pairing_id !== pairing) continue;
        if (result && g.result !== result) continue;
        const wi = this.modelInfo(g.white);
        const bi = this.modelInfo(g.black);
        if (eligibility && eligibility !== 'all') {
          if (wi.eligibility !== eligibility && bi.eligibility !== eligibility) continue;
        }
        items.push({
          game_id: g.game_id, pairing_id: g.pairing_id, pairing_dir: g.pairing_dir,
          model_a: g.model_a, model_b: g.model_b, white: g.white, black: g.black,
          white_is_a: g.white_is_a, opening_idx: g.opening_idx, opening_name: g.opening_name,
          opening_family: g.opening_family, result: g.result, score_a: g.score_a,
          termination: g.termination, winner: g.winner, plies: g.plies,
          engine_plies: g.engine_plies, duration_s: g.duration_s,
          avg_move_ms: g.summary ? { white: g.summary.white_avg_move_ms, black: g.summary.black_avg_move_ms } : null,
          avg_nodes: g.summary ? { white: g.summary.white_avg_nodes, black: g.summary.black_avg_nodes } : null,
          started_utc: g.started_utc, finished_utc: g.finished_utc,
          status: 'completed', white_info: wi, black_info: bi,
        });
      }
      items.sort((a, b) => String(b.finished_utc || '').localeCompare(String(a.finished_utc || '')) ||
        String(a.game_id).localeCompare(String(b.game_id)));
    }
    const total = items.length;
    return { total, limit, offset, items: items.slice(offset, offset + limit) };
  }

  getGameRecord(gameId) {
    if (!/^[A-Za-z0-9_.-]+$/.test(String(gameId || ''))) return null;
    const summary = this.state.completedGames.get(gameId);
    if (!summary || !summary.game_path) return null;
    const rel = summary.game_path;
    const full = path.resolve(this.dataDir, rel);
    const base = path.resolve(this.dataDir);
    if (!full.startsWith(base + path.sep)) return null;
    try {
      const rec = JSON.parse(fs.readFileSync(full, 'utf8'));
      rec.white_info = this.modelInfo(rec.white);
      rec.black_info = this.modelInfo(rec.black);
      return rec;
    } catch {
      return null;
    }
  }

  getPgn(gameId) {
    if (!/^[A-Za-z0-9_.-]+$/.test(String(gameId || ''))) return null;
    const summary = this.state.completedGames.get(gameId);
    if (!summary || !summary.pgn_path) return null;
    const full = path.resolve(this.dataDir, summary.pgn_path);
    const base = path.resolve(this.dataDir);
    if (!full.startsWith(base + path.sep)) return null;
    try {
      return fs.readFileSync(full, 'utf8');
    } catch {
      return null;
    }
  }

  orientPair(entry, a, b) {
    if (!entry) return null;
    if (entry.model_a === a) return { ...entry, requested_order: [a, b] };
    const swap = (v) => (v === null || v === undefined ? v : -v);
    const ci = entry.elo_diff_ci95 || [null, null];
    const sci = entry.score_diff_ci95 || [null, null];
    const swapped = {
      ...entry,
      model_a: a,
      model_b: b,
      wins_a: entry.losses_a,
      losses_a: entry.wins_a,
      draws: entry.draws,
      points_a: entry.points_b,
      points_b: entry.points_a,
      score_pct_a: entry.score_pct_a === null ? null : 100 - entry.score_pct_a,
      score_diff: swap(entry.score_diff),
      score_diff_ci95: [swap(sci[1]), swap(sci[0])],
      elo_diff: swap(entry.elo_diff),
      elo_diff_ci95: [swap(ci[1]), swap(ci[0])],
      z: swap(entry.z),
      stronger: entry.stronger === entry.model_a ? b : (entry.stronger === entry.model_b ? a : null),
      requested_order: [a, b],
      swapped: true,
    };
    return swapped;
  }

  getMatrixData() {
    const stats = this.currentStats();
    if (!stats) return null;
    return {
      provisional: stats.provisional !== false,
      generated_utc: stats.generated_utc || null,
      games_completed: stats.games_completed ?? this.state.completedGames.size,
      models: stats.models || [],
      score_matrix: stats.score_matrix || {},
      wdl_matrix: stats.wdl_matrix || {},
      elo_matrix: stats.elo_matrix || {},
      pairwise: Object.fromEntries(Object.entries(stats.pairwise || {}).map(([k, v]) => [k, {
        model_a: v.model_a, model_b: v.model_b, games: v.games,
        wins_a: v.wins_a, draws: v.draws, losses_a: v.losses_a,
        score_pct_a: v.score_pct_a, elo_diff: v.elo_diff,
        elo_diff_ci95: v.elo_diff_ci95, p_value: v.p_value,
        p_holm: v.p_holm, significant_after_holm: v.significant_after_holm,
      }])),
      holm: stats.holm || {},
    };
  }

  getCompareData(a, b) {
    if (!a || !b || a === b) return null;
    const stats = this.currentStats();
    if (!stats) return null;
    let entry = (stats.pairwise || {})[`${a}|${b}`] || (stats.pairwise || {})[`${b}|${a}`] || null;
    entry = this.orientPair(entry, a, b);
    const games = [...this.state.completedGames.values()]
      .filter((g) => (g.white === a && g.black === b) || (g.white === b && g.black === a))
      .sort((x, y) => (x.opening_idx - y.opening_idx) || String(x.color_tag).localeCompare(String(y.color_tag)));
    const gameRows = games.map((g) => ({
      game_id: g.game_id, pairing_id: g.pairing_id, white: g.white, black: g.black,
      white_is_a: g.white_is_a, opening_idx: g.opening_idx, opening_name: g.opening_name,
      result: g.result, termination: g.termination, plies: g.plies, duration_s: g.duration_s,
      finished_utc: g.finished_utc,
      score_a: g.white === a ? (g.result === '1-0' ? 1 : g.result === '1/2-1/2' ? 0.5 : 0)
        : (g.result === '0-1' ? 1 : g.result === '1/2-1/2' ? 0.5 : 0),
    }));
    const ratings = stats.bradley_terry ? stats.bradley_terry.ratings : {};
    const ci = stats.bradley_terry ? stats.bradley_terry.ci95 : {};
    return {
      provisional: stats.provisional !== false,
      generated_utc: stats.generated_utc || null,
      model_a: this.modelInfo(a),
      model_b: this.modelInfo(b),
      pair: entry,
      ratings: {
        a: { elo: ratings[a] ?? null, ci95: ci[a] ?? null },
        b: { elo: ratings[b] ?? null, ci95: ci[b] ?? null },
      },
      overall: {
        a: stats.overall ? stats.overall[a] : null,
        b: stats.overall ? stats.overall[b] : null,
      },
      game_history: gameRows,
      matrix: this.getMatrixData(),
    };
  }

  getLeaderboardData() {
    const stats = this.currentStats();
    return {
      provisional: stats ? stats.provisional !== false : true,
      generated_utc: stats ? stats.generated_utc : null,
      games_completed: stats ? stats.games_completed : this.state.completedGames.size,
      methods: stats ? stats.methods : null,
      final: stats ? stats.provisional === false : false,
      rows: stats && Array.isArray(stats.leaderboard) ? stats.leaderboard : this.state.leaderboard,
    };
  }
}
