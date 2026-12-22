/**
 * Client-side state projection and chess display helpers for the NovaZero
 * Phase 14 arena. Pure functions, imported by app.js in the browser and by
 * the Node test suite.
 */

export const START_FEN = 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1';

export const ELIGIBILITY_LABELS = {
  CLEAN: 'Clean',
  EXPERIMENTAL: 'Experimental',
  SUPERSEDED_PRE_FIX: 'Superseded (pre-fix)',
  INVALID: 'Invalid',
};

const PIECE_GLYPHS = { k: '\u265A', q: '\u265B', r: '\u265C', b: '\u265D', n: '\u265E', p: '\u265F' };

export function createClientState() {
  return {
    lastSeq: 0,
    lastEventAt: null,
    connection: 'connecting',
    reconnectAttempt: 0,
    tournament: { status: 'idle' },
    counts: {},
    progressPct: 0,
    pairings: new Map(),
    activeGames: new Map(),
    leaderboard: [],
    leaderboardProvisional: true,
    failedGames: [],
    incompleteAttempts: [],
    modelFailures: [],
    models: [],
    controls: {},
    runnerState: null,
    statsMeta: {},
    serverMeta: null,
    modelsCatalog: null,
    matrix: null,
    leaderboardExtra: null,
  };
}

function clampClock(ms) {
  return Math.max(0, Number(ms) || 0);
}

function normalizeClocks(data) {
  if (!data) return null;
  if (data.clocks) {
    return {
      white_clock_ms: clampClock(data.clocks.white_clock_ms ?? data.clocks.white_ms),
      black_clock_ms: clampClock(data.clocks.black_clock_ms ?? data.clocks.black_ms),
    };
  }
  return {
    white_clock_ms: clampClock(data.white_clock_ms ?? data.white_ms),
    black_clock_ms: clampClock(data.black_clock_ms ?? data.black_ms),
  };
}

function sideFromFen(fen) {
  return String(fen || '').split(' ')[1] === 'b' ? 'black' : 'white';
}

function newLiveGame(d, now) {
  const oc = normalizeClocks(d) || { white_clock_ms: 600000, black_clock_ms: 600000 };
  const openingMoves = (d.opening_moves || []).map((m) => ({
    ply: m.ply, color: m.color, uci: m.uci, san: m.san, from: m.from, to: m.to, fen: m.fen,
  }));
  const lastOpening = openingMoves[openingMoves.length - 1] || null;
  const fen = d.position_fen || (lastOpening ? lastOpening.fen : START_FEN);
  return {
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
    opening_source: d.opening_source || '',
    opening_moves: openingMoves,
    moves: openingMoves.slice(),
    moves_san: openingMoves.map((m) => m.san),
    fen,
    side_to_move: sideFromFen(fen),
    ply: openingMoves.length,
    last_move: lastOpening
      ? { uci: lastOpening.uci, san: lastOpening.san, from: lastOpening.from, to: lastOpening.to, color: lastOpening.color }
      : null,
    clocks: { white_clock_ms: oc.white_clock_ms, black_clock_ms: oc.black_clock_ms },
    initial_clock_ms: d.time_control && d.time_control.initial_ms ? d.time_control.initial_ms : 600000,
    increment_ms: d.time_control && d.time_control.increment_ms ? d.time_control.increment_ms : 0,
    time_control: d.time_control || null,
    check: isKingInCheck(fen),
    checkmate: false,
    last_search: null,
    started_utc: d.started_utc || null,
    updated_at_ms: now,
    timeline_stale: false,
    needs_timeline: false,
    status: 'live',
    result: null,
    termination: null,
    winner: null,
    finished_utc: null,
    white_info: d.white_info || null,
    black_info: d.black_info || null,
  };
}

export function normalizeSnapshotGame(a, now = Date.now()) {
  const oc = normalizeClocks(a) || { white_clock_ms: 600000, black_clock_ms: 600000 };
  const openingMoves = (a.opening_moves || []).map((m) => ({
    ply: m.ply, color: m.color, uci: m.uci, san: m.san, from: m.from, to: m.to, fen: m.fen,
  }));
  const fen = a.fen || (openingMoves.length ? openingMoves[openingMoves.length - 1].fen : START_FEN);
  return {
    game_id: a.game_id,
    pairing_id: a.pairing_id,
    pairing_dir: a.pairing_dir,
    model_a: a.model_a,
    model_b: a.model_b,
    white: a.white,
    black: a.black,
    white_is_a: a.white_is_a,
    color_tag: a.color_tag,
    game_number: a.game_number,
    opening_idx: a.opening_idx,
    opening_name: a.opening_name,
    opening_family: a.opening_family,
    opening_source: a.opening_source || '',
    opening_moves: openingMoves,
    moves: openingMoves.slice(),
    moves_san: a.moves_san || openingMoves.map((m) => m.san),
    fen,
    side_to_move: a.side_to_move || sideFromFen(fen),
    ply: a.ply ?? openingMoves.length,
    last_move: a.last_move || null,
    clocks: { white_clock_ms: oc.white_clock_ms, black_clock_ms: oc.black_clock_ms },
    initial_clock_ms: 600000,
    increment_ms: 0,
    time_control: null,
    check: a.check !== undefined ? !!a.check : isKingInCheck(fen),
    checkmate: !!a.checkmate,
    last_search: a.last_search || null,
    started_utc: a.started_utc || null,
    updated_at_ms: now,
    timeline_stale: false,
    needs_timeline: true,
    status: 'live',
    result: null,
    termination: null,
    winner: null,
    finished_utc: null,
    white_info: a.white_info || null,
    black_info: a.black_info || null,
  };
}

/** Merge a full live game record (from /api/games/:id) into a client live game. */
export function mergeLiveRecord(g, rec) {
  if (!g || !rec) return g;
  const opening = (rec.opening_entries || []).map((m) => ({
    ply: m.ply, color: m.color, uci: m.uci, san: m.san, from: m.from, to: m.to, fen: m.fen,
  }));
  const engineMoves = (rec.moves || []).map((m) => ({
    ply: m.ply,
    move_number: m.move_number,
    color: m.color,
    uci: m.uci,
    san: m.san,
    from: m.from || String(m.uci || '').slice(0, 2),
    to: m.to || String(m.uci || '').slice(2, 4),
    fen: m.fen,
    clocks: m.clocks
      ? { white_clock_ms: clampClock(m.clocks.white_clock_ms), black_clock_ms: clampClock(m.clocks.black_clock_ms) }
      : (m.white_clock_ms !== undefined ? { white_clock_ms: clampClock(m.white_clock_ms), black_clock_ms: clampClock(m.black_clock_ms) } : null),
    elapsed_ms: m.elapsed_ms ?? null,
    soft_budget_ms: m.soft_budget_ms ?? null,
    nodes: m.nodes ?? null,
    depth: m.depth ?? null,
    seldepth: m.seldepth ?? null,
    nps: m.nps ?? null,
    score: m.score ?? null,
    check: !!m.check,
    checkmate: !!m.checkmate,
    stopped_at_soft: m.stopped_at_soft ?? null,
  }));
  const allMoves = opening.concat(engineMoves);
  if (allMoves.length < (g.moves || []).length) return g;
  g.opening_moves = opening;
  g.moves = allMoves;
  g.moves_san = allMoves.map((m) => m.san);
  if (rec.fen) {
    g.fen = rec.fen;
    g.side_to_move = sideFromFen(rec.fen);
  }
  if (rec.ply !== undefined && rec.ply !== null) g.ply = rec.ply;
  const last = allMoves[allMoves.length - 1] || null;
  if (last) {
    g.last_move = { uci: last.uci, san: last.san, from: last.from, to: last.to, color: last.color };
  }
  if (rec.clocks) {
    g.clocks = {
      white_clock_ms: clampClock(rec.clocks.white_clock_ms),
      black_clock_ms: clampClock(rec.clocks.black_clock_ms),
    };
  }
  g.check = isKingInCheck(g.fen);
  const lastEngine = engineMoves[engineMoves.length - 1];
  if (lastEngine) {
    g.last_search = {
      ply: lastEngine.ply, mover: lastEngine.color, mover_model: lastEngine.color === 'white' ? g.white : g.black,
      san: lastEngine.san, depth: lastEngine.depth, seldepth: lastEngine.seldepth, nodes: lastEngine.nodes,
      nps: lastEngine.nps, score: lastEngine.score, elapsed_ms: lastEngine.elapsed_ms,
      soft_budget_ms: lastEngine.soft_budget_ms,
    };
  }
  g.timeline_stale = false;
  g.needs_timeline = false;
  g.updated_at_ms = Date.now();
  return g;
}

/**
 * Apply one versioned event. Idempotent and monotonic by seq.
 * Returns true when the event advanced client state.
 */
export function applyEvent(cs, ev, now = Date.now()) {
  if (!ev || typeof ev.seq !== 'number') return false;
  if (ev.seq <= cs.lastSeq) return false;
  cs.lastSeq = ev.seq;
  cs.lastEventAt = ev.ts || cs.lastEventAt;
  const d = ev.data || {};
  const t = ev.type;

  if (t === 'tournament_started') {
    if (!d.resumed) {
      cs.activeGames.clear();
    }
    cs.tournament = {
      ...cs.tournament,
      status: 'running',
      mode: d.mode,
      tournament_id: d.tournament_id,
      run_id: d.run_id,
      config_sha256: d.config_sha256,
      started_utc: d.started_utc || cs.tournament.started_utc || null,
      completed_utc: null,
      stopped_utc: null,
      engine: d.engine || null,
      time_control: d.time_control || null,
      openings_sha256: d.openings_sha256 || null,
      models: d.models || cs.tournament.models || [],
      pairings_total: d.pairings_total || cs.tournament.pairings_total || 0,
      games_base_expected: d.games_base_expected || 0,
      games_max_expected: d.games_max_expected || 0,
      workers: d.workers || null,
      resumed: !!d.resumed,
      resume_count: d.resume_count || 0,
      completed_games_before_start: d.completed_games_before_start || 0,
      incomplete_games_detected: d.incomplete_games_detected || 0,
    };
    cs.counts = {
      ...cs.counts,
      models_registered: (d.models || []).length,
      pairings_total: d.pairings_total || cs.counts.pairings_total || 0,
      games_planned_current: d.games_base_expected || cs.counts.games_planned_current || 0,
    };
    if (Array.isArray(d.leaderboard)) {
      cs.leaderboard = d.leaderboard;
      cs.leaderboardProvisional = true;
    }
    return true;
  }

  if (t === 'tournament_resumed') {
    cs.tournament = { ...cs.tournament, status: 'running', resume_count: d.resume_count ?? cs.tournament.resume_count };
    return true;
  }

  if (t === 'tournament_paused') {
    cs.tournament = { ...cs.tournament, status: 'paused' };
    if (d.counts) cs.counts = { ...cs.counts, ...d.counts };
    for (const id of [...cs.activeGames.keys()]) cs.activeGames.delete(id);
    return true;
  }

  if (t === 'tournament_stopped') {
    cs.tournament = { ...cs.tournament, status: 'stopped', stopped_utc: d.stopped_utc || ev.ts };
    if (d.counts) cs.counts = { ...cs.counts, ...d.counts };
    for (const id of [...cs.activeGames.keys()]) cs.activeGames.delete(id);
    return true;
  }

  if (t === 'tournament_completed') {
    cs.tournament = { ...cs.tournament, status: 'completed', completed_utc: d.completed_utc || ev.ts };
    if (d.counts) cs.counts = { ...cs.counts, ...d.counts };
    if (Array.isArray(d.leaderboard)) cs.leaderboard = d.leaderboard;
    for (const id of [...cs.activeGames.keys()]) cs.activeGames.delete(id);
    return true;
  }

  if (t === 'pairing_started') {
    const prev = cs.pairings.get(d.pairing_id) || {};
    cs.pairings.set(d.pairing_id, { ...prev, ...d, status: 'in_progress' });
    if (d.progress) cs.counts = { ...cs.counts, ...d.progress };
    return true;
  }

  if (t === 'pairing_updated' || t === 'pairing_extended') {
    const prev = cs.pairings.get(d.pairing_id) || {};
    cs.pairings.set(d.pairing_id, { ...prev, ...d, status: prev.status || 'in_progress' });
    return true;
  }

  if (t === 'pairing_finished') {
    const prev = cs.pairings.get(d.pairing_id) || {};
    cs.pairings.set(d.pairing_id, { ...prev, ...d, status: d.status || 'completed' });
    if (d.progress) cs.counts = { ...cs.counts, ...d.progress };
    return true;
  }

  if (t === 'game_started') {
    cs.activeGames.set(d.game_id, newLiveGame(d, now));
    return true;
  }

  if (t === 'position_updated') {
    const g = cs.activeGames.get(d.game_id);
    if (!g) return true;
    const lm = d.last_move;
    if (lm && d.fen && d.ply > g.moves.length) {
      const from = lm.from || String(lm.uci || '').slice(0, 2);
      const to = lm.to || String(lm.uci || '').slice(2, 4);
      if (from && to) {
        g.moves.push({
          ply: d.ply,
          move_number: lm.move_number ?? Math.ceil(d.ply / 2),
          color: lm.color || (d.side_to_move === 'white' ? 'black' : 'white'),
          uci: lm.uci,
          san: lm.san || lm.uci,
          from,
          to,
          fen: d.fen,
          clocks: null,
          synced: true,
        });
        g.moves_san = g.moves.map((m) => m.san);
      }
    }
    g.fen = d.fen;
    g.side_to_move = d.side_to_move || sideFromFen(d.fen);
    g.ply = d.ply;
    g.last_move = d.last_move || null;
    g.clocks = normalizeClocks(d) || g.clocks;
    g.check = !!d.check;
    g.checkmate = !!d.checkmate;
    g.updated_at_ms = now;
    return true;
  }

  if (t === 'move_played') {
    const g = cs.activeGames.get(d.game_id);
    if (!g) return true;
    const move = {
      ply: d.ply,
      move_number: d.move_number ?? Math.ceil(d.ply / 2),
      color: d.color,
      uci: d.uci,
      san: d.san,
      from: (d.last_move && d.last_move.from) || String(d.uci || '').slice(0, 2),
      to: (d.last_move && d.last_move.to) || String(d.uci || '').slice(2, 4),
      fen: d.fen,
      clocks: normalizeClocks(d),
      elapsed_ms: d.elapsed_ms ?? null,
      soft_budget_ms: d.soft_budget_ms ?? null,
      nodes: d.nodes ?? null,
      depth: d.depth ?? null,
      seldepth: d.seldepth ?? null,
      nps: d.nps ?? null,
      score: d.score ?? null,
      check: !!d.check,
      checkmate: !!d.checkmate,
    };
    // keep timeline dense and ordered; replace an already-known ply in place
    const existing = d.ply >= 1 ? g.moves[d.ply - 1] : null;
    if (existing && existing.ply === d.ply) {
      g.moves[d.ply - 1] = move;
    } else {
      if (g.moves.length >= d.ply) g.moves = g.moves.slice(0, d.ply - 1);
      g.moves.push(move);
    }
    g.moves_san = g.moves.map((m) => m.san);
    g.fen = d.fen;
    g.ply = d.ply;
    g.last_move = d.last_move || { uci: d.uci, san: d.san, from: move.from, to: move.to, color: d.color };
    if (move.clocks) g.clocks = move.clocks;
    g.check = !!d.check;
    g.checkmate = !!d.checkmate;
    g.side_to_move = d.color === 'white' ? 'black' : 'white';
    g.last_search = {
      ply: d.ply,
      mover: d.color,
      mover_model: d.mover || (d.color === 'white' ? g.white : g.black),
      san: d.san,
      depth: d.depth ?? null,
      seldepth: d.seldepth ?? null,
      nodes: d.nodes ?? null,
      nps: d.nps ?? null,
      score: d.score ?? null,
      elapsed_ms: d.elapsed_ms ?? null,
      soft_budget_ms: d.soft_budget_ms ?? null,
    };
    g.updated_at_ms = now;
    return true;
  }

  if (t === 'clock_updated') {
    const g = cs.activeGames.get(d.game_id);
    if (!g) return true;
    g.clocks = normalizeClocks(d) || g.clocks;
    if (d.side_to_move) g.side_to_move = d.side_to_move;
    g.updated_at_ms = now;
    return true;
  }

  if (t === 'game_finished') {
    const g = cs.activeGames.get(d.game_id);
    if (g) {
      g.status = 'finished';
      g.result = d.result;
      g.termination = d.termination;
      g.winner = d.winner;
      g.finished_utc = ev.ts;
    }
    cs.activeGames.delete(d.game_id);
    if (d.progress) cs.counts = { ...cs.counts, ...d.progress };
    return true;
  }

  if (t === 'game_aborted') {
    cs.activeGames.delete(d.game_id);
    cs.incompleteAttempts = [
      ...cs.incompleteAttempts,
      { game_id: d.game_id, pairing_id: d.pairing_id, reason: d.reason || 'aborted', ply: d.ply ?? null, ts: ev.ts },
    ].slice(-500);
    return true;
  }

  if (t === 'game_failed') {
    cs.activeGames.delete(d.game_id);
    cs.failedGames = [
      ...cs.failedGames,
      { game_id: d.game_id, pairing_id: d.pairing_id, white: d.white, black: d.black, reason: d.reason || 'failed', ts: ev.ts },
    ].slice(-500);
    return true;
  }

  if (t === 'model_failed') {
    cs.modelFailures = [{ ...d, ts: ev.ts }, ...cs.modelFailures].slice(0, 200);
    return true;
  }

  if (t === 'leaderboard_updated') {
    if (Array.isArray(d.leaderboard)) cs.leaderboard = d.leaderboard;
    cs.leaderboardProvisional = d.provisional !== false;
    return true;
  }

  return true;
}

/** Reconcile client state with a /api/state snapshot. */
export function applySnapshot(cs, snap, now = Date.now()) {
  if (!snap) return cs;
  const t = snap.tournament || {};
  cs.tournament = { ...cs.tournament, ...t };
  cs.counts = { ...cs.counts, ...(snap.counts || {}) };
  cs.progressPct = snap.progress_pct ?? 0;
  cs.pairings = new Map((snap.pairings || []).map((p) => [p.pairing_id, p]));
  cs.leaderboard = snap.leaderboard || [];
  cs.leaderboardProvisional = !!snap.leaderboard_provisional;
  cs.failedGames = snap.failed_games || [];
  cs.incompleteAttempts = snap.incomplete_attempts || [];
  cs.modelFailures = snap.model_failures || [];
  cs.models = snap.models || [];
  cs.controls = snap.controls || {};
  cs.runnerState = snap.runner_state || null;
  cs.statsMeta = snap.stats_meta || {};
  cs.serverMeta = snap.server || null;
  const incoming = new Map((snap.active_games || []).map((a) => [a.game_id, a]));
  for (const id of [...cs.activeGames.keys()]) {
    if (!incoming.has(id)) cs.activeGames.delete(id);
  }
  for (const [id, a] of incoming) {
    const existing = cs.activeGames.get(id);
    if (existing) {
      const clocks = normalizeClocks(a);
      existing.white = a.white ?? existing.white;
      existing.black = a.black ?? existing.black;
      existing.white_info = a.white_info || existing.white_info;
      existing.black_info = a.black_info || existing.black_info;
      const advance = a.ply === undefined || a.ply === null || a.ply >= existing.ply;
      if (advance) {
        if (a.fen) existing.fen = a.fen;
        if (a.side_to_move) existing.side_to_move = a.side_to_move;
        if (clocks) existing.clocks = clocks;
        if (a.ply !== undefined && a.ply !== null) existing.ply = a.ply;
        existing.last_move = a.last_move || existing.last_move;
        existing.check = !!a.check;
        existing.checkmate = !!a.checkmate;
        if (a.last_search) existing.last_search = a.last_search;
      }
      if ((a.moves_san || []).length > existing.moves.length) existing.timeline_stale = true;
      existing.updated_at_ms = now;
    } else {
      cs.activeGames.set(id, normalizeSnapshotGame(a, now));
    }
  }
  cs.lastSeq = Math.max(cs.lastSeq, Number(snap.last_event_seq) || 0);
  return cs;
}

export function fenToBoard(fen) {
  const rows = String(fen || START_FEN).split(' ')[0].split('/');
  const board = new Array(64);
  let idx = 0;
  for (let r = 0; r < 8; r += 1) {
    const row = rows[r] || '8';
    let f = 0;
    for (const ch of row) {
      if (ch >= '1' && ch <= '8') {
        const n = Number(ch);
        for (let k = 0; k < n; k += 1) {
          board[idx++] = squareInfo(r, f, null);
          f += 1;
        }
      } else {
        const isWhite = ch === ch.toUpperCase();
        const type = ch.toLowerCase();
        board[idx++] = squareInfo(r, f, isWhite ? 'w' : 'b', type);
        f += 1;
      }
    }
  }
  return board;
}

function squareInfo(r, f, color, type = null) {
  const file = 'abcdefgh'[f];
  const rank = 8 - r;
  return {
    square: `${file}${rank}`,
    file: f,
    rank: 7 - r,
    row: r,
    col: f,
    piece: type ? PIECE_GLYPHS[type] : null,
    color,
    type,
  };
}

export function squareToCoords(square) {
  const m = /^([a-h])([1-8])$/.exec(String(square || ''));
  if (!m) return null;
  return { file: m[1].charCodeAt(0) - 97, rank: Number(m[2]) - 1 };
}

export function pieceGlyph(type) {
  return PIECE_GLYPHS[String(type || '').toLowerCase()] || '';
}

/** True if the side to move in `fen` is in check. */
export function isKingInCheck(fen) {
  const parts = String(fen || '').split(' ');
  const rows = (parts[0] || START_FEN.split(' ')[0]).split('/');
  const whiteToMove = parts[1] !== 'b';
  const grid = [];
  for (let r = 0; r < 8; r += 1) {
    const line = [];
    for (const ch of rows[r] || '8') {
      if (ch >= '1' && ch <= '8') {
        for (let k = 0; k < Number(ch); k += 1) line.push(null);
      } else {
        line.push(ch);
      }
    }
    grid.push(line);
  }
  const kingChar = whiteToMove ? 'K' : 'k';
  let kr = -1;
  let kf = -1;
  for (let r = 0; r < 8 && kr < 0; r += 1) {
    for (let f = 0; f < 8; f += 1) {
      if (grid[r][f] === kingChar) {
        kr = r;
        kf = f;
        break;
      }
    }
  }
  if (kr < 0) return false;
  const isWhitePiece = (ch) => ch === ch.toUpperCase();
  const enemy = (ch) => ch && isWhitePiece(ch) !== whiteToMove;
  // pawns
  const pawnRow = whiteToMove ? kr - 1 : kr + 1;
  const pawnChar = whiteToMove ? 'p' : 'P';
  for (const df of [-1, 1]) {
    const f = kf + df;
    if (pawnRow >= 0 && pawnRow < 8 && f >= 0 && f < 8 && grid[pawnRow][f] === pawnChar) return true;
  }
  // knights
  const knightChar = whiteToMove ? 'n' : 'N';
  for (const [dr, df] of [[-2, -1], [-2, 1], [-1, -2], [-1, 2], [1, -2], [1, 2], [2, -1], [2, 1]]) {
    const r = kr + dr;
    const f = kf + df;
    if (r >= 0 && r < 8 && f >= 0 && f < 8 && grid[r][f] === knightChar) return true;
  }
  // king
  const kingAdj = whiteToMove ? 'k' : 'K';
  for (let dr = -1; dr <= 1; dr += 1) {
    for (let df = -1; df <= 1; df += 1) {
      if (!dr && !df) continue;
      const r = kr + dr;
      const f = kf + df;
      if (r >= 0 && r < 8 && f >= 0 && f < 8 && grid[r][f] === kingAdj) return true;
    }
  }
  // sliders
  const rookLike = whiteToMove ? ['r', 'q'] : ['R', 'Q'];
  const bishopLike = whiteToMove ? ['b', 'q'] : ['B', 'Q'];
  const rays = [
    [-1, 0, rookLike], [1, 0, rookLike], [0, -1, rookLike], [0, 1, rookLike],
    [-1, -1, bishopLike], [-1, 1, bishopLike], [1, -1, bishopLike], [1, 1, bishopLike],
  ];
  for (const [dr, df, attackers] of rays) {
    let r = kr + dr;
    let f = kf + df;
    while (r >= 0 && r < 8 && f >= 0 && f < 8) {
      const ch = grid[r][f];
      if (ch) {
        if (enemy(ch) && attackers.includes(ch)) return true;
        break;
      }
      r += dr;
      f += df;
    }
  }
  return false;
}

export function formatClock(ms) {
  const v = Math.max(0, Number(ms) || 0);
  const totalSec = v / 1000;
  const m = Math.floor(totalSec / 60);
  const s = totalSec - m * 60;
  if (v < 20000) return `${m}:${s.toFixed(1).padStart(4, '0')}`;
  return `${m}:${String(Math.floor(s)).padStart(2, '0')}`;
}

export function formatScore(score) {
  if (!score) return '\u2014';
  const v = Number(score.value);
  if (!Number.isFinite(v)) return '\u2014';
  if (score.type === 'mate') return `#${v > 0 ? '+' : ''}${v}`;
  const pawns = v / 100;
  return `${pawns >= 0 ? '+' : ''}${pawns.toFixed(2)}`;
}

export function formatNodes(n) {
  if (n === null || n === undefined || !Number.isFinite(Number(n))) return '\u2014';
  const v = Number(n);
  if (v >= 1e9) return `${(v / 1e9).toFixed(2)}B`;
  if (v >= 1e6) return `${(v / 1e6).toFixed(2)}M`;
  if (v >= 1e3) return `${(v / 1e3).toFixed(1)}K`;
  return String(Math.round(v));
}

export function formatDuration(seconds) {
  const v = Number(seconds);
  if (!Number.isFinite(v)) return '\u2014';
  if (v < 60) return `${v.toFixed(1)}s`;
  const m = Math.floor(v / 60);
  const s = Math.round(v - m * 60);
  return `${m}m ${String(s).padStart(2, '0')}s`;
}

export function formatPct(v, digits = 1) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return '\u2014';
  return `${Number(v).toFixed(digits)}%`;
}

export function formatElo(v) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return '\u2014';
  const n = Number(v);
  return `${n >= 0 ? '+' : ''}${n.toFixed(0)}`;
}

export function formatEloCI(row) {
  if (!row) return '\u2014';
  if (row.bounded_low) return `\u2264 ${formatElo(row.elo_ci95_high ?? row.elo)} (bounded)`;
  if (row.bounded_high) return `\u2265 ${formatElo(row.elo_ci95_low ?? row.elo)} (bounded)`;
  const lo = row.elo_ci95_low ?? row.elo_ci95?.[0];
  const hi = row.elo_ci95_high ?? row.elo_ci95?.[1];
  if (lo === undefined || hi === undefined || lo === null || hi === null) return '\u2014';
  return `[${formatElo(lo)}, ${formatElo(hi)}]`;
}

export function statusLabel(status) {
  const map = {
    idle: 'Idle',
    running: 'Running',
    pausing: 'Pausing\u2026',
    paused: 'Paused',
    stopping: 'Stopping\u2026',
    stopped: 'Stopped',
    completed: 'Completed',
  };
  return map[status] || String(status || 'Unknown');
}

/** Display clocks for a live game, deducting wall time from the side to move. */
export function displayClocks(game, now = Date.now(), live = true) {
  const base = {
    white: Math.max(0, Number(game?.clocks?.white_clock_ms) || 0),
    black: Math.max(0, Number(game?.clocks?.black_clock_ms) || 0),
  };
  if (!live || !game || game.status !== 'live') return base;
  const elapsed = Math.max(0, Math.min(5000, now - (game.updated_at_ms || now)));
  if (game.side_to_move === 'white') base.white = Math.max(0, base.white - elapsed);
  else base.black = Math.max(0, base.black - elapsed);
  return base;
}

/** Build board frames for a live game from START_FEN through all moves. */
export function buildLiveFrames(game) {
  const initial = game.initial_clock_ms || 600000;
  const frames = [{
    fen: START_FEN,
    lastMove: null,
    san: null,
    color: null,
    ply: 0,
    move_number: 0,
    clocks: { white_clock_ms: initial, black_clock_ms: initial },
  }];
  for (const m of game.moves || []) {
    frames.push({
      fen: m.fen || frames[frames.length - 1].fen,
      lastMove: { from: m.from, to: m.to, uci: m.uci, san: m.san, color: m.color },
      san: m.san,
      color: m.color,
      ply: m.ply,
      move_number: m.move_number || Math.ceil(m.ply / 2),
      clocks: m.clocks || null,
      elapsed_ms: m.elapsed_ms ?? null,
      soft_budget_ms: m.soft_budget_ms ?? null,
      nodes: m.nodes ?? null,
      depth: m.depth ?? null,
      seldepth: m.seldepth ?? null,
      nps: m.nps ?? null,
      score: m.score ?? null,
      is_opening: !m.elapsed_ms && m.elapsed_ms !== 0,
    });
  }
  // The live FEN can be ahead of the move list (snapshot refresh, missed move
  // events); never show a board older than the authoritative position.
  const tail = frames[frames.length - 1];
  if (game.fen && game.fen !== tail.fen) {
    const lm = game.last_move || null;
    const from = lm ? (lm.from || String(lm.uci || '').slice(0, 2)) : '';
    const to = lm ? (lm.to || String(lm.uci || '').slice(2, 4)) : '';
    const ply = Number(game.ply) > tail.ply ? Number(game.ply) : tail.ply + 1;
    frames.push({
      fen: game.fen,
      lastMove: lm && from && to ? { from, to, uci: lm.uci, san: lm.san, color: lm.color } : null,
      san: lm && lm.san ? lm.san : null,
      color: lm && lm.color ? lm.color : (String(game.fen).split(' ')[1] === 'b' ? 'white' : 'black'),
      ply,
      move_number: Math.ceil(ply / 2),
      clocks: game.clocks || null,
      synced: true,
    });
  }
  return frames;
}

/** Build board frames for a completed game record. */
export function buildReplayFrames(record) {
  const initial = record.time_control?.initial_ms || 600000;
  const frames = [{
    fen: START_FEN,
    lastMove: null,
    san: null,
    color: null,
    ply: 0,
    move_number: 0,
    clocks: { white_clock_ms: initial, black_clock_ms: initial },
    is_opening: false,
  }];
  for (const m of record.opening_entries || []) {
    frames.push({
      fen: m.fen || frames[frames.length - 1].fen,
      lastMove: { from: m.from, to: m.to, uci: m.uci, san: m.san, color: m.color },
      san: m.san,
      color: m.color,
      ply: m.ply,
      move_number: Math.ceil(m.ply / 2),
      clocks: null,
      is_opening: true,
    });
  }
  for (const m of record.moves || []) {
    frames.push({
      fen: m.fen || frames[frames.length - 1].fen,
      lastMove: {
        from: m.from || String(m.uci || '').slice(0, 2),
        to: m.to || String(m.uci || '').slice(2, 4),
        uci: m.uci, san: m.san, color: m.color,
      },
      san: m.san,
      color: m.color,
      ply: m.ply,
      move_number: m.move_number || Math.ceil(m.ply / 2),
      clocks: m.clocks
        ? { white_clock_ms: m.clocks.white_clock_ms, black_clock_ms: m.clocks.black_clock_ms }
        : (m.white_clock_ms !== undefined ? { white_clock_ms: m.white_clock_ms, black_clock_ms: m.black_clock_ms } : null),
      elapsed_ms: m.elapsed_ms ?? null,
      soft_budget_ms: m.soft_budget_ms ?? null,
      nodes: m.nodes ?? null,
      depth: m.depth ?? null,
      seldepth: m.seldepth ?? null,
      nps: m.nps ?? null,
      score: m.score ?? null,
      is_opening: false,
    });
  }
  return frames;
}

export function movePairs(frames) {
  const pairs = [];
  for (let i = 1; i < frames.length; i += 1) {
    const f = frames[i];
    const moveNumber = f.move_number || Math.ceil(f.ply / 2);
    let entry = pairs[pairs.length - 1];
    if (!entry || entry.move_number !== moveNumber) {
      entry = { move_number: moveNumber, white: null, black: null };
      pairs.push(entry);
    }
    if (f.color === 'white') entry.white = { index: i, san: f.san, frame: f };
    else entry.black = { index: i, san: f.san, frame: f };
  }
  return pairs;
}

export function isCleanEligibility(v) {
  return v === 'CLEAN';
}
