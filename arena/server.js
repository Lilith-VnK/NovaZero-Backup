#!/usr/bin/env node
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { EventLog } from './lib/eventlog.js';
import { SseHub } from './lib/sse.js';
import { ArenaStore } from './lib/store.js';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DEFAULT_ROOT = path.resolve(HERE, '..');

const STATIC_ROUTES = new Map([
  ['/', ['index.html', 'text/html; charset=utf-8']],
  ['/index.html', ['index.html', 'text/html; charset=utf-8']],
  ['/app.js', ['app.js', 'text/javascript; charset=utf-8']],
  ['/state.js', ['state.js', 'text/javascript; charset=utf-8']],
  ['/style.css', ['style.css', 'text/css; charset=utf-8']],
  ['/favicon.svg', ['favicon.svg', 'image/svg+xml']],
]);

const HTML_CSP =
  "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'";

function sendJson(res, status, obj) {
  if (res.writableEnded) return;
  const body = JSON.stringify(obj);
  res.writeHead(status, {
    'Content-Type': 'application/json; charset=utf-8',
    'Cache-Control': 'no-store',
    'X-Content-Type-Options': 'nosniff',
  });
  res.end(body);
}

function sendError(res, status, code, message, extra = {}) {
  sendJson(res, status, { error: { code, message, ...extra } });
}

function readJsonBody(req, limit = 64 * 1024) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    let failed = false;
    req.on('data', (chunk) => {
      if (failed) return;
      size += chunk.length;
      if (size > limit) {
        failed = true;
        reject(Object.assign(new Error('Request body too large'), { status: 413, code: 'payload_too_large' }));
        req.resume();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => {
      if (failed) return;
      if (!size) return resolve({});
      try {
        const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
          return reject(Object.assign(new Error('JSON body must be an object'), { status: 400, code: 'invalid_body' }));
        }
        resolve(parsed);
      } catch {
        reject(Object.assign(new Error('Invalid JSON body'), { status: 400, code: 'invalid_json' }));
      }
    });
    req.on('error', (err) => {
      if (!failed) reject(err);
    });
  });
}

function tailFile(filePath, maxBytes = 2400) {
  try {
    const stat = fs.statSync(filePath);
    const start = Math.max(0, stat.size - maxBytes);
    const fd = fs.openSync(filePath, 'r');
    try {
      const buf = Buffer.alloc(stat.size - start);
      fs.readSync(fd, buf, 0, buf.length, start);
      return buf.toString('utf8');
    } finally {
      fs.closeSync(fd);
    }
  } catch {
    return '';
  }
}

function parseBoundedInt(value, { min = 0, max = Number.MAX_SAFE_INTEGER, fallback = null } = {}) {
  if (value === null || value === undefined || value === '') return fallback;
  const n = Number(value);
  if (!Number.isInteger(n) || n < min || n > max) return NaN;
  return n;
}

export function createArenaServer(options = {}) {
  const root = path.resolve(options.root || DEFAULT_ROOT);
  const dataDir = path.resolve(root, options.dataDir || process.env.ARENA_DATA_DIR || 'artifacts/phase14/all_vs_all_quick100');
  const host = options.host || process.env.ARENA_HOST || '0.0.0.0';
  const port = options.port ?? Number(process.env.ARENA_PORT || process.env.PORT || 3000);
  const publicDir = path.resolve(root, options.publicDir || 'arena/public');
  const python = options.python || process.env.ARENA_PYTHON || 'python3';
  const runnerScript = path.resolve(
    root,
    options.runnerScript || process.env.ARENA_RUNNER_SCRIPT || 'experimental/phase14/tools/all_vs_all_runner.py',
  );
  const runnerConfig = path.resolve(
    root,
    options.runnerConfig || process.env.ARENA_RUNNER_CONFIG || path.join(dataDir, 'configs', 'tournament_config.yaml'),
  );
  const pollMs = Number(options.pollMs ?? process.env.ARENA_POLL_MS ?? 100);
  const maxSseClients = Number(options.maxSseClients ?? process.env.ARENA_MAX_SSE_CLIENTS ?? 64);
  const heartbeatMs = Number(options.heartbeatMs ?? process.env.ARENA_HEARTBEAT_MS ?? 10000);
  const startTimeoutMs = Number(options.startTimeoutMs ?? 20000);
  const log = options.log || console;

  fs.mkdirSync(dataDir, { recursive: true });
  const eventLog = new EventLog(path.join(dataDir, 'events', 'events.jsonl'));
  const store = new ArenaStore({ root, dataDir, log });
  const hub = new SseHub({ maxClients: maxSseClients, heartbeatMs });
  const controlDir = path.join(dataDir, 'control');
  const runnerLogPath = path.join(dataDir, 'logs', 'runner.log');

  let starting = false;
  let lastRunnerSpawn = null;
  let lastTailError = null;
  let stopped = false;

  store.rehydrateActive(eventLog);
  store.catchUp(eventLog);

  function pump() {
    if (stopped) return 0;
    let events;
    try {
      events = eventLog.tail();
    } catch (err) {
      lastTailError = `${new Date().toISOString()} ${err && err.message ? err.message : String(err)}`;
      return 0;
    }
    if (lastTailError && events.length) lastTailError = null;
    for (const ev of events) {
      try {
        store.apply(ev);
        hub.broadcast(ev);
      } catch (err) {
        log.error('arena event apply failed', ev && ev.seq, err);
      }
    }
    return events.length;
  }

  const pollTimer = setInterval(pump, pollMs);
  if (pollTimer.unref) pollTimer.unref();

  function readPersistedState() {
    try {
      return JSON.parse(fs.readFileSync(store.statePath, 'utf8'));
    } catch {
      return null;
    }
  }

  function effectiveStoredStatus() {
    const info = store.runnerInfo();
    if (info.alive) {
      const persisted = readPersistedState();
      if (
        persisted && Number(persisted.runner_pid) === Number(info.pid) &&
        ['running', 'paused', 'pausing', 'stopping'].includes(persisted.status)
      ) {
        return persisted.status;
      }
    }
    return store.state.tournament.status;
  }

  function buildSnapshot() {
    pump();
    const effStatus = effectiveStoredStatus();
    const snap = store.snapshot({ starting });
    const status = store.state.tournament.status;
    if (effStatus !== status) snap.tournament.status = effStatus;
    const runnerAlive = snap.controls.runner_alive;
    snap.controls = {
      ...snap.controls,
      can_start: !runnerAlive && effStatus !== 'completed' && !starting,
      can_pause: runnerAlive && effStatus === 'running',
      can_resume: runnerAlive && effStatus === 'paused',
      can_stop: runnerAlive && (effStatus === 'running' || effStatus === 'paused'),
      start_block_reason: effStatus === 'completed'
        ? 'Tournament already completed'
        : (runnerAlive || starting ? 'Tournament runner is already active' : null),
    };
    const persisted = readPersistedState();
    snap.runner_state = runnerAlive && persisted
      ? { status: persisted.status, updated_utc: persisted.updated_utc || null, runner_pid: persisted.runner_pid || null }
      : null;
    snap.server = {
      sse_clients: hub.size(),
      sse_max_clients: hub.maxClients,
      sse_stats: { ...hub.stats },
      poll_ms: pollMs,
      starting,
      data_dir: path.relative(root, dataDir),
      config_present: fs.existsSync(runnerConfig),
      runner_script_present: fs.existsSync(runnerScript),
      runner_log: path.relative(root, runnerLogPath),
      last_spawn: lastRunnerSpawn,
      last_tail_error: lastTailError,
    };
    return snap;
  }

  function configDataDir() {
    try {
      const text = fs.readFileSync(runnerConfig, 'utf8');
      const m = text.match(/^data_dir:\s*['"]?([^\s'"]+)['"]?\s*$/m);
      return m ? m[1] : null;
    } catch {
      return null;
    }
  }

  function writeCommand(action) {
    fs.mkdirSync(controlDir, { recursive: true });
    const cmdPath = path.join(controlDir, 'command.json');
    let fileSeq = 0;
    try {
      fileSeq = Number(JSON.parse(fs.readFileSync(cmdPath, 'utf8')).cmd_seq) || 0;
    } catch {
      fileSeq = 0;
    }
    let stateSeq = 0;
    try {
      stateSeq = Number(JSON.parse(fs.readFileSync(store.statePath, 'utf8')).last_applied_cmd_seq) || 0;
    } catch {
      stateSeq = 0;
    }
    const cmdSeq = Math.max(fileSeq, stateSeq) + 1;
    const payload = { cmd_seq: cmdSeq, action, ts_ms: Date.now(), source: 'arena' };
    const tmp = `${cmdPath}.tmp-${process.pid}-${Date.now()}`;
    fs.writeFileSync(tmp, JSON.stringify(payload));
    fs.renameSync(tmp, cmdPath);
    return payload;
  }

  const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  async function handleStart(res) {
    pump();
    const info = store.runnerInfo();
    if (info.alive) {
      return sendError(res, 409, 'runner_already_active', 'A tournament runner is already active.', { pid: info.pid });
    }
    if (starting) {
      return sendError(res, 409, 'start_in_progress', 'A tournament start is already in progress.');
    }
    if (effectiveStoredStatus() === 'completed') {
      return sendError(res, 409, 'tournament_already_completed', 'The tournament is already completed. Clear tournament_state.json to start a new run.');
    }
    if (!fs.existsSync(runnerScript)) {
      return sendError(res, 500, 'runner_script_missing', `Runner script not found: ${path.relative(root, runnerScript)}`);
    }
    if (!fs.existsSync(runnerConfig)) {
      return sendError(res, 500, 'config_missing', `Tournament config not found: ${path.relative(root, runnerConfig)}`);
    }
    const cfgDir = configDataDir();
    if (cfgDir && path.resolve(root, cfgDir) !== dataDir) {
      return sendError(
        res, 400, 'config_data_dir_mismatch',
        `Config data_dir (${cfgDir}) does not match arena data dir (${path.relative(root, dataDir)}).`,
      );
    }
    fs.mkdirSync(path.dirname(runnerLogPath), { recursive: true });
    starting = true;
    let exitInfo = null;
    let spawnError = null;
    const stamp = new Date().toISOString();
    let outFd = null;
    let child = null;
    try {
      outFd = fs.openSync(runnerLogPath, 'a');
      fs.writeSync(outFd, `\n===== ${stamp} arena start request =====\n`);
      child = spawn(python, ['-u', runnerScript, '--config', runnerConfig], {
        cwd: root,
        detached: true,
        stdio: ['ignore', outFd, outFd],
        env: { ...process.env, PYTHONUNBUFFERED: '1' },
      });
      child.on('error', (err) => {
        spawnError = err;
      });
      child.on('exit', (code, signal) => {
        exitInfo = { code, signal };
      });
      child.unref();
      lastRunnerSpawn = { pid: child.pid, started_utc: stamp, action: 'start' };
    } catch (err) {
      spawnError = err;
    } finally {
      if (outFd !== null) {
        try { fs.closeSync(outFd); } catch { /* ignore */ }
      }
    }
    const deadline = Date.now() + startTimeoutMs;
    let startedInfo = null;
    while (Date.now() < deadline) {
      pump();
      const info = store.runnerInfo();
      if (info.alive) {
        startedInfo = info;
        break;
      }
      if (spawnError || exitInfo) break;
      await sleep(100);
    }
    starting = false;
    if (startedInfo) {
      return sendJson(res, 200, {
        ok: true,
        action: 'start',
        runner_pid: startedInfo.pid,
        message: 'Tournament runner started.',
      });
    }
    const reason = spawnError
      ? `Failed to spawn runner: ${spawnError.message}`
      : (exitInfo ? `Runner exited early (code ${exitInfo.code}, signal ${exitInfo.signal})` : 'Runner did not acquire its lock in time');
    return sendError(res, 500, 'runner_start_failed', reason, {
      runner_log_tail: tailFile(runnerLogPath),
    });
  }

  function handleCommand(action, res) {
    pump();
    const info = store.runnerInfo();
    if (!info.alive) {
      return sendError(res, 409, 'runner_not_running', 'No tournament runner is active.', { action });
    }
    const status = effectiveStoredStatus();
    if (action === 'pause') {
      if (status === 'running') {
        // allowed
      } else if (status === 'pausing') {
        return sendError(res, 409, 'invalid_state', 'Tournament is already pausing.', { status });
      } else {
        return sendError(res, 409, 'invalid_state', `Cannot pause while tournament status is "${status}".`, { status });
      }
    } else if (action === 'resume') {
      if (status !== 'paused') {
        return sendError(res, 409, 'invalid_state', `Cannot resume while tournament status is "${status}".`, { status });
      }
    } else if (action === 'stop') {
      if (status !== 'running' && status !== 'paused') {
        return sendError(res, 409, 'invalid_state', `Cannot stop while tournament status is "${status}".`, { status });
      }
    } else {
      return sendError(res, 404, 'unknown_action', `Unknown control action: ${action}`);
    }
    let cmd;
    try {
      cmd = writeCommand(action);
    } catch (err) {
      return sendError(res, 500, 'command_write_failed', err.message);
    }
    return sendJson(res, 200, { ok: true, action, cmd_seq: cmd.cmd_seq, ts_ms: cmd.ts_ms, status });
  }

  function enrichLeaderboard() {
    const data = store.getLeaderboardData();
    const stats = store.currentStats();
    const overall = (stats && stats.overall) || {};
    const fields = [
      'white_games', 'black_games', 'white_score_pct', 'black_score_pct', 'win_rate_pct', 'draw_rate_pct',
      'avg_plies', 'avg_game_duration_s', 'avg_thinking_ms_per_move', 'avg_nodes_per_move',
      'illegal_moves', 'crashes', 'time_forfeits', 'terminations',
    ];
    data.rows = (data.rows || []).map((row) => {
      const o = overall[row.model_id] || {};
      const extra = {};
      for (const f of fields) if (o[f] !== undefined) extra[f] = o[f];
      return { ...row, ...extra };
    });
    data.significance = (stats && stats.significance) || null;
    data.holm = (stats && stats.holm) || null;
    data.games_completed = stats ? (stats.games_completed ?? data.games_completed) : data.games_completed;
    return data;
  }

  function listModelsResponse() {
    const snap = store.snapshot();
    const manifest = store.manifest;
    return {
      registered: snap.models,
      discovered: [...store.models.values()],
      excluded: [...store.models.values()].filter((m) => m.inclusion && m.inclusion !== 'INCLUDED'),
      manifest: manifest ? {
        manifest_version: manifest.manifest_version,
        generated_utc: manifest.generated_utc,
        mode: manifest.mode,
        config_path: manifest.config_path,
        config_sha256: manifest.config_sha256,
        engine: manifest.engine,
        openings: manifest.openings,
        time_control: manifest.time_control,
        pairings_count: manifest.pairings_count,
        registered_models: manifest.registered_models,
        environment: manifest.environment,
        preservation_stable_model: manifest.preservation_stable_model,
      } : null,
    };
  }

  function buildLiveRecord(active) {
    const gid = active.game_id;
    const evs = eventLog.recentEventsForGames([gid]);
    const rec = {
      schema_version: 1,
      status: 'live',
      game_id: gid,
      pairing_id: active.pairing_id,
      pairing_dir: active.pairing_dir,
      model_a: active.model_a,
      model_b: active.model_b,
      white: active.white,
      black: active.black,
      white_is_a: active.white_is_a,
      color_tag: active.color_tag,
      game_number: active.game_number,
      opening_idx: active.opening_idx,
      opening_name: active.opening_name,
      opening_family: active.opening_family,
      opening_source: active.opening_source || '',
      opening_entries: [],
      initial_fen: 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1',
      fen: null,
      ply: 0,
      last_move: active.last_move || null,
      clocks: active.clocks
        ? { white_clock_ms: active.clocks.white_ms, black_clock_ms: active.clocks.black_ms }
        : null,
      time_control: null,
      moves: [],
      last_search: active.last_search || null,
      result: null,
      termination: null,
      started_utc: active.started_utc || null,
      white_info: store.modelInfo(active.white),
      black_info: store.modelInfo(active.black),
    };
    for (const ev of evs) {
      const d = ev.data || {};
      if (ev.type === 'game_started') {
        rec.opening_entries = d.opening_moves || [];
        rec.fen = d.position_fen || rec.fen;
        rec.ply = rec.opening_entries.length;
        rec.clocks = {
          white_clock_ms: d.clocks ? d.clocks.white_clock_ms : 600000,
          black_clock_ms: d.clocks ? d.clocks.black_clock_ms : 600000,
        };
        rec.time_control = d.time_control || null;
        rec.started_utc = d.started_utc || rec.started_utc;
        rec.opening_source = d.opening_source || '';
        const last = rec.opening_entries[rec.opening_entries.length - 1];
        if (last) rec.last_move = { uci: last.uci, san: last.san, from: last.from, to: last.to, color: last.color };
      } else if (ev.type === 'position_updated') {
        rec.fen = d.fen;
        rec.ply = d.ply;
        rec.last_move = d.last_move || null;
        rec.clocks = { white_clock_ms: d.white_clock_ms, black_clock_ms: d.black_clock_ms };
      } else if (ev.type === 'move_played') {
        rec.moves.push({
          ply: d.ply,
          move_number: d.move_number,
          color: d.color,
          uci: d.uci,
          san: d.san,
          from: (d.last_move && d.last_move.from) || String(d.uci || '').slice(0, 2),
          to: (d.last_move && d.last_move.to) || String(d.uci || '').slice(2, 4),
          fen: d.fen,
          clocks: d.clocks,
          elapsed_ms: d.elapsed_ms,
          soft_budget_ms: d.soft_budget_ms,
          nodes: d.nodes,
          depth: d.depth,
          seldepth: d.seldepth,
          nps: d.nps,
          score: d.score,
          check: !!d.check,
          checkmate: !!d.checkmate,
        });
        rec.fen = d.fen;
        rec.ply = d.ply;
        rec.last_move = d.last_move || rec.last_move;
        if (d.clocks) rec.clocks = d.clocks;
      } else if (ev.type === 'clock_updated') {
        rec.clocks = { white_clock_ms: d.white_clock_ms, black_clock_ms: d.black_clock_ms };
      }
    }
    return rec;
  }

  function modelKnown(id) {
    if (!id) return false;
    if (store.models.has(id)) return true;
    return store.state.tournament.models.some((m) => m.model_id === id);
  }

  async function handleRequest(req, res) {
    let url;
    try {
      url = new URL(req.url, 'http://arena.local');
    } catch {
      return sendError(res, 400, 'bad_request', 'Malformed request URL');
    }
    const pathname = url.pathname;
    const method = (req.method || 'GET').toUpperCase();

    if (method === 'GET' && STATIC_ROUTES.has(pathname)) {
      const [file, mime] = STATIC_ROUTES.get(pathname);
      fs.readFile(path.join(publicDir, file), (err, buf) => {
        if (err) return sendError(res, 404, 'not_found', 'Static file not found');
        const headers = {
          'Content-Type': mime,
          'Cache-Control': 'no-cache',
          'X-Content-Type-Options': 'nosniff',
        };
        if (file === 'index.html') headers['Content-Security-Policy'] = HTML_CSP;
        res.writeHead(200, headers);
        res.end(buf);
      });
      return;
    }

    if (method === 'GET' && pathname === '/api/healthz') {
      pump();
      const info = store.runnerInfo();
      return sendJson(res, 200, {
        ok: true,
        status: effectiveStoredStatus(),
        runner_alive: info.alive,
        last_event_seq: store.state.lastSeq,
        sse_clients: hub.size(),
      });
    }

    if (method === 'GET' && pathname === '/api/state') {
      return sendJson(res, 200, buildSnapshot());
    }

    if (method === 'GET' && pathname === '/api/models') {
      pump();
      return sendJson(res, 200, listModelsResponse());
    }

    if (method === 'GET' && pathname === '/api/leaderboard') {
      pump();
      return sendJson(res, 200, enrichLeaderboard());
    }

    if (method === 'GET' && pathname === '/api/matrix') {
      pump();
      const matrix = store.getMatrixData();
      if (!matrix) return sendJson(res, 200, { available: false, reason: 'no_statistics_yet' });
      return sendJson(res, 200, { available: true, ...matrix });
    }

    if (method === 'GET' && pathname === '/api/compare') {
      pump();
      const a = url.searchParams.get('a');
      const b = url.searchParams.get('b');
      if (!a || !b) return sendError(res, 400, 'missing_parameters', 'Query parameters a and b are required.');
      if (a === b) return sendError(res, 400, 'same_model', 'Choose two different models.');
      if (!modelKnown(a) || !modelKnown(b)) return sendError(res, 404, 'unknown_model', 'One or both models are not registered.');
      if (!store.currentStats()) {
        return sendJson(res, 200, {
          available: false,
          reason: 'no_statistics_yet',
          model_a: store.modelInfo(a),
          model_b: store.modelInfo(b),
        });
      }
      const data = store.getCompareData(a, b);
      return sendJson(res, 200, { available: true, ...data });
    }

    if (method === 'GET' && pathname === '/api/games') {
      pump();
      const status = url.searchParams.get('status') || 'completed';
      if (!['active', 'completed'].includes(status)) {
        return sendError(res, 400, 'invalid_parameter', 'status must be "active" or "completed".');
      }
      const limit = parseBoundedInt(url.searchParams.get('limit'), { min: 1, max: 500, fallback: 100 });
      const offset = parseBoundedInt(url.searchParams.get('offset'), { min: 0, max: 1000000, fallback: 0 });
      if (Number.isNaN(limit) || Number.isNaN(offset)) {
        return sendError(res, 400, 'invalid_parameter', 'limit/offset are out of range.');
      }
      const result = url.searchParams.get('result') || undefined;
      const pairing = url.searchParams.get('pairing') || undefined;
      const model = url.searchParams.get('model') || undefined;
      const eligibility = url.searchParams.get('eligibility') || 'all';
      if (!['all', 'CLEAN', 'EXPERIMENTAL', 'SUPERSEDED_PRE_FIX'].includes(eligibility)) {
        return sendError(res, 400, 'invalid_parameter', 'Unknown eligibility filter.');
      }
      const data = store.listGames({ status, model, eligibility, pairing, result, limit, offset });
      return sendJson(res, 200, { ...data, status });
    }

    const pgnMatch = method === 'GET' && pathname.match(/^\/api\/games\/([^/]+)\/pgn$/);
    if (pgnMatch) {
      pump();
      let gameId;
      try {
        gameId = decodeURIComponent(pgnMatch[1]);
      } catch {
        return sendError(res, 400, 'bad_request', 'Invalid game id encoding');
      }
      const pgn = store.getPgn(gameId);
      if (pgn === null) return sendError(res, 404, 'game_not_found', 'No PGN for this completed game.');
      res.writeHead(200, {
        'Content-Type': 'application/x-chess-pgn; charset=utf-8',
        'Content-Disposition': `attachment; filename="${gameId.replace(/[^A-Za-z0-9_.-]/g, '_')}.pgn"`,
        'Cache-Control': 'no-store',
        'X-Content-Type-Options': 'nosniff',
      });
      res.end(pgn);
      return;
    }

    const gameMatch = method === 'GET' && pathname.match(/^\/api\/games\/([^/]+)$/);
    if (gameMatch) {
      pump();
      let gameId;
      try {
        gameId = decodeURIComponent(gameMatch[1]);
      } catch {
        return sendError(res, 400, 'bad_request', 'Invalid game id encoding');
      }
      if (!/^[A-Za-z0-9_.-]+$/.test(gameId)) {
        return sendError(res, 400, 'invalid_game_id', 'Invalid game id.');
      }
      const record = store.getGameRecord(gameId);
      if (record) return sendJson(res, 200, { status: 'completed', game: record });
      const active = store.state.activeGames.get(gameId);
      if (active) return sendJson(res, 200, { status: 'active', game: buildLiveRecord(active) });
      if (store.state.completedGames.has(gameId)) {
        return sendError(res, 500, 'record_unreadable', 'Game is recorded as completed but its record file could not be read.');
      }
      return sendError(res, 404, 'game_not_found', 'Unknown game id.');
    }

    if (method === 'GET' && pathname === '/api/events') {
      pump();
      const header = req.headers['last-event-id'];
      let afterSeq;
      if (header !== undefined && String(header).trim() !== '') {
        afterSeq = parseBoundedInt(String(header).trim(), { min: 0 });
      } else if (url.searchParams.has('after')) {
        afterSeq = parseBoundedInt(url.searchParams.get('after'), { min: 0 });
      } else {
        afterSeq = store.state.lastSeq;
      }
      if (Number.isNaN(afterSeq)) {
        return sendError(res, 400, 'invalid_parameter', 'after/Last-Event-ID must be a non-negative integer.');
      }
      try {
        hub.addClient(req, res, { afterSeq, eventLog, log });
      } catch (err) {
        if (!res.headersSent) sendError(res, 500, 'sse_failed', err.message);
      }
      return;
    }

    if (method === 'POST' && pathname.startsWith('/api/control/')) {
      const action = pathname.slice('/api/control/'.length);
      try {
        await readJsonBody(req);
      } catch (err) {
        return sendError(res, err.status || 400, err.code || 'invalid_body', err.message);
      }
      if (action === 'start') return await handleStart(res);
      if (['pause', 'resume', 'stop'].includes(action)) return handleCommand(action, res);
      return sendError(res, 404, 'unknown_action', `Unknown control action: ${action}`);
    }

    if (pathname.startsWith('/api/')) {
      return sendError(res, method === 'GET' || method === 'POST' ? 404 : 405, 'not_found', 'Unknown API endpoint.');
    }
    return sendError(res, 404, 'not_found', 'Not found');
  }

  const server = http.createServer((req, res) => {
    Promise.resolve(handleRequest(req, res)).catch((err) => {
      log.error('arena request failed', req.method, req.url, err);
      if (!res.headersSent) sendError(res, 500, 'internal_error', err && err.message ? err.message : 'Internal error');
      else {
        try { res.end(); } catch { /* ignore */ }
      }
    });
  });
  server.keepAliveTimeout = 65000;

  function start() {
    return new Promise((resolve, reject) => {
      server.once('error', reject);
      server.listen(port, host, () => {
        const addr = server.address();
        resolve({ port: addr.port, host: addr.address });
      });
    });
  }

  function stop() {
    if (stopped) return Promise.resolve();
    stopped = true;
    clearInterval(pollTimer);
    hub.shutdown();
    return new Promise((resolve) => {
      server.close(() => resolve());
      if (server.closeAllConnections) server.closeAllConnections();
      setTimeout(resolve, 500).unref?.();
    });
  }

  return {
    server, store, eventLog, hub, pump, start, stop, buildSnapshot, dataDir, runnerConfig, runnerScript, runnerLogPath,
    get starting() { return starting; },
  };
}

async function main() {
  const app = createArenaServer();
  try {
    const { port, host } = await app.start();
    const rel = path.relative(DEFAULT_ROOT, app.dataDir);
    console.log(`NovaZero Phase 14 arena listening on http://${host}:${port} (data: ${rel})`);
    console.log(`  dashboard: http://127.0.0.1:${port}/`);
    console.log(`  events:    http://127.0.0.1:${port}/api/events`);
  } catch (err) {
    console.error(`arena failed to listen: ${err.message}`);
    process.exit(1);
  }
  const shutdown = async (sig) => {
    console.log(`arena shutting down (${sig})`);
    await app.stop();
    process.exit(0);
  };
  process.on('SIGTERM', () => shutdown('SIGTERM'));
  process.on('SIGINT', () => shutdown('SIGINT'));
}

if (process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href) {
  main();
}
