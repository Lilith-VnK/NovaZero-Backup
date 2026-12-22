import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';

import { createArenaServer } from '../server.js';

const REPO_ROOT = path.resolve(import.meta.dirname, '..', '..');
const QUIET_LOG = { log() {}, warn() {}, error() {} };

const FAKE_RUNNER = String.raw`import argparse, json, os, sys, time, pathlib, chess

def now():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    data_dir = None
    for line in pathlib.Path(args.config).read_text().splitlines():
        if line.strip().startswith('data_dir:'):
            data_dir = line.split(':', 1)[1].strip().strip('"\'')
    if not data_dir:
        sys.exit('missing data_dir in config')
    root = pathlib.Path(data_dir)
    if not root.is_absolute():
        root = (pathlib.Path.cwd() / root).resolve()
    events_path = root / 'events' / 'events.jsonl'
    events_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = root / 'runtime' / 'runner.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    state_path = root / 'tournament_state.json'
    control_path = root / 'control' / 'command.json'
    lock_path.write_text(json.dumps({'pid': os.getpid(), 'started_ms': int(time.time() * 1000)}))

    seq = 0
    completed = 0
    game = None
    finished_games = 0
    game_counter = 0
    status = 'running'
    last_cmd = 0
    resumed_count = 0

    def emit(etype, data):
        nonlocal seq
        seq += 1
        ev = {'v': 1, 'seq': seq, 'ts': now(), 'type': etype, 'data': data}
        with open(events_path, 'a') as f:
            f.write(json.dumps(ev, separators=(',', ':')) + '\n')
            f.flush()
            os.fsync(f.fileno())

    def save_state():
        st = {
            'status': status,
            'last_event_seq': seq,
            'last_applied_cmd_seq': last_cmd,
            'runner_pid': os.getpid(),
            'updated_utc': now(),
            'counts': {'games_completed': completed, 'pairings_total': 1, 'pairings_completed': finished_games},
            'active_games': ([{'game_id': game['game_id']}] if game else []),
        }
        tmp = state_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(st))
        os.replace(tmp, state_path)

    models = [
        {'model_id': 'fake_a', 'eligibility': 'CLEAN', 'arch': 'hybrid'},
        {'model_id': 'fake_b', 'eligibility': 'EXPERIMENTAL', 'arch': 'hybrid'},
    ]
    emit('tournament_started', {
        'mode': 'fake', 'tournament_id': 'fake-t1', 'run_id': 'run-1', 'config_sha256': 'x',
        'started_utc': now(), 'engine': {'binary': 'fake'}, 'time_control': {'label': '10+0', 'initial_ms': 600000, 'increment_ms': 0},
        'openings_sha256': 'y', 'models': models, 'pairings_total': 1, 'games_base_expected': 1,
        'games_max_expected': 1, 'workers': 1,
    })
    emit('pairing_started', {
        'pairing_id': 'p01', 'model_a': 'fake_a', 'model_b': 'fake_b', 'games_planned_base': 1,
        'games_planned_final': 1, 'started_utc': now(),
        'progress': {'models_registered': 2, 'pairings_total': 1, 'pairings_completed': 0, 'games_completed': 0, 'games_planned_current': 1},
    })

    def start_game(number, moves_to_play):
        nonlocal game, game_counter
        game_counter += 1
        gid = 'p01__g%02d' % game_counter
        board = chess.Board()
        opening = []
        for uci in ['e2e4', 'e7e5']:
            m = chess.Move.from_uci(uci)
            san = board.san(m)
            frm, to = uci[:2], uci[2:]
            color = 'white' if board.turn == chess.WHITE else 'black'
            board.push(m)
            opening.append({'ply': board.ply(), 'color': color, 'uci': uci, 'san': san, 'from': frm, 'to': to, 'fen': board.fen()})
        game = {'game_id': gid, 'number': number, 'moves_left': moves_to_play, 'board': board, 'plies': board.ply(), 'started_utc': now()}
        emit('game_started', {
            'game_id': gid, 'pairing_id': 'p01', 'pairing_dir': 'p01__fake_a__vs__fake_b',
            'model_a': 'fake_a', 'model_b': 'fake_b', 'white': 'fake_a', 'black': 'fake_b', 'white_is_a': True,
            'color_tag': 'wA', 'game_number': number, 'opening_idx': 0, 'opening_name': 'Fake Opening',
            'opening_family': '1.e4', 'opening_source': 'test', 'opening_moves': opening,
            'position_fen': board.fen(), 'clocks': {'white_clock_ms': 600000, 'black_clock_ms': 600000},
            'time_control': {'label': '10+0', 'initial_ms': 600000, 'increment_ms': 0}, 'started_utc': game['started_utc'],
        })
        save_state()

    def play_move():
        nonlocal completed, finished_games, game
        if game is None:
            return 'idle'
        g = game
        board = g['board']
        moves_since = []
        for _ in range(0):
            pass
        m = next(iter(board.legal_moves))
        uci = m.uci()
        san = board.san(m)
        frm, to = uci[:2], uci[2:]
        color = 'white' if board.turn == chess.WHITE else 'black'
        board.push(m)
        g['plies'] = board.ply()
        g['moves_left'] -= 1
        g.setdefault('moves', []).append({
            'ply': g['plies'], 'move_number': (g['plies'] + 1) // 2, 'color': color, 'uci': uci, 'san': san,
            'from': frm, 'to': to, 'fen': board.fen(),
        })
        emit('move_played', {
            'game_id': g['game_id'], 'ply': g['plies'], 'move_number': (g['plies'] + 1) // 2, 'color': color,
            'uci': uci, 'san': san, 'last_move': {'from': frm, 'to': to, 'uci': uci, 'san': san, 'color': color},
            'fen': board.fen(),
            'clocks': {'white_clock_ms': 600000 - g['plies'] * 1000, 'black_clock_ms': 600000 - g['plies'] * 1000},
            'elapsed_ms': 120, 'soft_budget_ms': 900, 'nodes': 5000, 'depth': 8, 'seldepth': 10,
            'nps': 40000, 'score': {'type': 'cp', 'value': 15}, 'check': board.is_check(),
            'checkmate': board.is_checkmate(), 'mover': 'fake_a' if color == 'white' else 'fake_b',
        })
        if g['moves_left'] <= 0 or board.is_game_over():
            gid = g['game_id']
            rec = {
                'schema_version': 1, 'status': 'completed', 'game_id': gid, 'pairing_id': 'p01',
                'pairing_dir': 'p01__fake_a__vs__fake_b', 'model_a': 'fake_a', 'model_b': 'fake_b',
                'white': 'fake_a', 'black': 'fake_b', 'white_is_a': True, 'color_tag': 'wA',
                'game_number': g['number'], 'opening_idx': 0, 'opening_name': 'Fake Opening',
                'opening_family': '1.e4', 'opening_entries': [], 'initial_fen': chess.STARTING_FEN,
                'moves': g['moves'], 'result': '1/2-1/2', 'score_a': 0.5, 'termination': 'test_end',
                'winner': 'draw', 'plies': g['plies'], 'duration_s': 0.5, 'started_utc': g['started_utc'],
                'finished_utc': now(),
            }
            gp = root / 'games' / (gid + '.json')
            gp.parent.mkdir(parents=True, exist_ok=True)
            tmp = gp.with_suffix('.tmp')
            tmp.write_text(json.dumps(rec))
            os.replace(tmp, gp)
            pg = root / 'pgn' / (gid + '.pgn')
            pg.parent.mkdir(parents=True, exist_ok=True)
            pg.write_text('[Event "fake"]\n[White "fake_a"]\n[Black "fake_b"]\n[Result "1/2-1/2"]\n\n1/2-1/2\n')
            completed += 1
            finished_games += 1
            idxp = root / 'statistics' / 'games_index.jsonl'
            idxp.parent.mkdir(parents=True, exist_ok=True)
            with open(idxp, 'a') as f:
                f.write(json.dumps({
                    'game_id': gid, 'pairing_id': 'p01', 'model_a': 'fake_a', 'model_b': 'fake_b',
                    'white': 'fake_a', 'black': 'fake_b', 'white_is_a': True, 'color_tag': 'wA',
                    'opening_idx': 0, 'opening_name': 'Fake Opening', 'opening_family': '1.e4',
                    'result': '1/2-1/2', 'termination': 'test_end', 'winner': 'draw', 'plies': g['plies'],
                    'score_a': 0.5, 'game_number': g['number'], 'duration_s': 0.5,
                    'game_path': 'games/' + gid + '.json', 'pgn_path': 'pgn/' + gid + '.pgn',
                    'started_utc': g['started_utc'], 'finished_utc': now(),
                    'summary': {'white_avg_move_ms': 120.0, 'black_avg_move_ms': 120.0, 'white_avg_nodes': 5000, 'black_avg_nodes': 5000},
                }) + '\n')
            emit('game_finished', {
                'game_id': gid, 'pairing_id': 'p01', 'white': 'fake_a', 'black': 'fake_b', 'white_is_a': True,
                'color_tag': 'wA', 'game_number': g['number'], 'opening_idx': 0, 'opening_name': 'Fake Opening',
                'result': '1/2-1/2', 'score_a': 0.5, 'termination': 'test_end', 'winner': 'draw',
                'plies': g['plies'], 'duration_s': 0.5, 'game_path': 'games/' + gid + '.json',
                'pgn_path': 'pgn/' + gid + '.pgn', 'finished_utc': now(),
                'summary': {'white_avg_move_ms': 120.0, 'black_avg_move_ms': 120.0, 'white_avg_nodes': 5000, 'black_avg_nodes': 5000},
                'progress': {'games_completed': completed, 'pairings_completed': 1},
            })
            emit('pairing_finished', {
                'pairing_id': 'p01', 'model_a': 'fake_a', 'model_b': 'fake_b', 'status': 'completed',
                'games_planned': 1, 'games_completed': 1, 'games_failed': 0, 'wins_a': 0, 'draws': 1,
                'losses_a': 0, 'points_a': 0.5, 'score_pct_a': 50.0,
                'progress': {'pairings_completed': 1, 'games_completed': completed},
            })
            game = None
            save_state()
            return 'finished'
        save_state()
        return 'playing'

    def release_lock():
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass

    start_game(1, 16)
    deadline = time.time() + 40
    while time.time() < deadline:
        if control_path.exists():
            try:
                cmd = json.loads(control_path.read_text())
            except Exception:
                cmd = None
            if cmd and cmd.get('cmd_seq', 0) > last_cmd:
                last_cmd = cmd['cmd_seq']
                action = cmd.get('action')
                if action == 'pause' and status == 'running':
                    status = 'pausing'
                    save_state()
                    if game is not None:
                        emit('game_aborted', {'game_id': game['game_id'], 'pairing_id': 'p01', 'ply': game['plies'], 'reason': 'paused'})
                        game = None
                    status = 'paused'
                    emit('tournament_paused', {'counts': {'games_completed': completed}})
                    save_state()
                elif action == 'resume' and status == 'paused':
                    status = 'running'
                    resumed_count += 1
                    emit('tournament_resumed', {'resume_count': resumed_count})
                    save_state()
                    if game is None and finished_games < 1:
                        start_game(1, 6)
                elif action == 'stop' and status in ('running', 'paused'):
                    status = 'stopping'
                    save_state()
                    if game is not None:
                        emit('game_aborted', {'game_id': game['game_id'], 'pairing_id': 'p01', 'ply': game['plies'], 'reason': 'stopped'})
                        game = None
                    status = 'stopped'
                    emit('tournament_stopped', {'counts': {'games_completed': completed}, 'stopped_utc': now()})
                    save_state()
                    release_lock()
                    return
        if status == 'running' and game is not None:
            time.sleep(0.12)
            if play_move() == 'finished':
                status = 'completed'
                emit('tournament_completed', {'counts': {'games_completed': completed, 'pairings_completed': 1}, 'leaderboard': [], 'completed_utc': now()})
                save_state()
                release_lock()
                return
        else:
            time.sleep(0.03)
    release_lock()

if __name__ == '__main__':
    main()
`;

function makeTempDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function makeFakeDataDir() {
  const dataDir = makeTempDir('arena-e2e-');
  fs.mkdirSync(path.join(dataDir, 'configs'), { recursive: true });
  const configPath = path.join(dataDir, 'configs', 'tournament_config.yaml');
  fs.writeFileSync(configPath, `mode: fake\ndata_dir: ${dataDir}\n`);
  const runnerScript = path.join(dataDir, 'fake_runner.py');
  fs.writeFileSync(runnerScript, FAKE_RUNNER);
  return { dataDir, configPath, runnerScript };
}

function request(method, url, body) {
  return new Promise((resolve, reject) => {
    const u = new URL(url);
    const data = body === undefined ? null : JSON.stringify(body);
    const req = http.request({
      method, hostname: u.hostname, port: u.port, path: u.pathname + u.search,
      headers: data ? { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(data) } : {},
    }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => {
        const text = Buffer.concat(chunks).toString('utf8');
        let json = null;
        try { json = JSON.parse(text); } catch { /* not json */ }
        resolve({ status: res.statusCode, headers: res.headers, text, body: json });
      });
    });
    req.on('error', reject);
    if (data) req.write(data);
    req.end();
  });
}

function openSse(base, { after = null, lastEventId = null, pathname = '/api/events' } = {}) {
  const u = new URL(base);
  const headers = { Accept: 'text/event-stream' };
  if (lastEventId !== null) headers['Last-Event-ID'] = String(lastEventId);
  const query = after !== null ? `?after=${encodeURIComponent(after)}` : '';
  const state = {
    events: [],
    raw: '',
    connected: false,
    statusCode: null,
    closed: false,
    req: null,
    res: null,
    error: null,
  };
  const promise = new Promise((resolve) => {
    const req = http.get({ hostname: u.hostname, port: u.port, path: pathname + query, headers }, (res) => {
      state.statusCode = res.statusCode;
      state.res = res;
      if (res.statusCode !== 200) {
        const chunks = [];
        res.on('data', (c) => chunks.push(c));
        res.on('end', () => { state.body = Buffer.concat(chunks).toString('utf8'); state.connected = true; resolve(state); });
        return;
      }
      state.connected = true;
      resolve(state);
      res.setEncoding('utf8');
      res.on('data', (chunk) => {
        state.raw += chunk;
        let idx;
        while ((idx = state.raw.indexOf('\n\n')) !== -1) {
          const block = state.raw.slice(0, idx);
          state.raw = state.raw.slice(idx + 2);
          let id = null;
          let dataLine = null;
          for (const line of block.split('\n')) {
            if (line.startsWith('id: ')) id = line.slice(4).trim();
            else if (line.startsWith('data: ')) dataLine = line.slice(6);
          }
          if (dataLine !== null) {
            let ev = null;
            try { ev = JSON.parse(dataLine); } catch { /* ignore */ }
            if (ev) {
              if (id !== null && Number(id) !== ev.seq) ev.id_mismatch = Number(id);
              ev.receivedAt = Date.now();
              state.events.push(ev);
            }
          }
        }
      });
      res.on('end', () => { state.closed = true; });
      res.on('close', () => { state.closed = true; });
    });
    req.on('error', (err) => { state.error = err; state.closed = true; resolve(state); });
    state.req = req;
  });
  state.ready = promise;
  state.close = () => { try { state.req.destroy(); } catch { /* ignore */ } };
  state.destroy = () => { try { state.req.socket ? state.req.socket.destroy() : state.req.destroy(); } catch { /* ignore */ } };
  state.waitFor = async (pred, timeoutMs = 4000, fromIndex = 0) => {
    const deadline = Date.now() + timeoutMs;
    for (;;) {
      for (let i = fromIndex; i < state.events.length; i += 1) {
        if (pred(state.events[i], i)) return state.events[i];
      }
      if (Date.now() > deadline) throw new Error(`timeout waiting for SSE event (got types: ${state.events.slice(-5).map((e) => `${e.seq}:${e.type}`).join(', ')})`);
      await new Promise((r) => setTimeout(r, 20));
    }
  };
  return state;
}

async function waitUntil(fn, timeoutMs = 5000, label = 'condition') {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const v = await fn();
    if (v) return v;
    if (Date.now() > deadline) throw new Error(`timeout waiting for ${label}`);
    await new Promise((r) => setTimeout(r, 25));
  }
}

function startTestServer(dataDir, extra = {}) {
  return createArenaServer({
    root: REPO_ROOT,
    dataDir,
    runnerScript: extra.runnerScript || path.join(dataDir, 'fake_runner.py'),
    runnerConfig: extra.runnerConfig || path.join(dataDir, 'configs', 'tournament_config.yaml'),
    host: '127.0.0.1',
    port: 0,
    pollMs: 40,
    heartbeatMs: 60000,
    startTimeoutMs: 8000,
    log: QUIET_LOG,
    ...extra,
  });
}

test('live arena e2e: two clients, delivery, replay, vanish, pause/resume, completion, persistence', async () => {
  const { dataDir, configPath, runnerScript } = makeFakeDataDir();
  const app = startTestServer(dataDir, { runnerScript, runnerConfig: configPath });
  const { port } = await app.start();
  const base = `http://127.0.0.1:${port}`;
  const clients = [];
  const open = (opts) => { const c = openSse(base, opts); clients.push(c); return c; };
  try {
    const A = open({ after: 0 });
    const B = open({ after: 0 });
    await Promise.all([A.ready, B.ready]);
    assert.equal(A.statusCode, 200);
    assert.equal(B.statusCode, 200);

    // --- Start (explicit user action) ---
    const started = await request('POST', `${base}/api/control/start`, {});
    assert.equal(started.status, 200, started.text);
    assert.ok(started.body.runner_pid > 0);
    assert.equal(started.body.action, 'start');

    // Both clients see events promptly.
    for (const c of [A, B]) {
      await c.waitFor((e) => e.type === 'tournament_started', 3000);
      await c.waitFor((e) => e.type === 'game_started', 3000);
      await c.waitFor((e) => e.type === 'move_played', 3000);
    }

    // Delivery latency for a steady-state move event stays under a second.
    const movesBefore = A.events.filter((e) => e.type === 'move_played').length;
    const tWait = Date.now();
    await A.waitFor((e) => e.type === 'move_played', 2000, 0);
    const movesAt = await waitUntil(() => A.events.filter((e) => e.type === 'move_played').length > movesBefore && Date.now(), 2000, 'next move');
    const deliveryMs = Date.now() - tWait;
    assert.ok(movesAt);
    assert.ok(deliveryMs < 1000, `live move delivery took ${deliveryMs} ms`);

    // --- Duplicate start is rejected ---
    const dupStart = await request('POST', `${base}/api/control/start`, {});
    assert.equal(dupStart.status, 409);
    assert.equal(dupStart.body.error.code, 'runner_already_active');

    // --- Snapshot while running ---
    const snapRunning = await request('GET', `${base}/api/state`);
    assert.equal(snapRunning.status, 200);
    assert.equal(snapRunning.body.tournament.status, 'running');
    assert.equal(snapRunning.body.tournament.tournament_id, 'fake-t1');
    assert.ok(snapRunning.body.active_games.length >= 1);
    const liveGame = snapRunning.body.active_games[0];
    assert.equal(liveGame.white, 'fake_a');
    assert.equal(liveGame.black, 'fake_b');
    assert.ok(liveGame.ply >= 3, `expected ply >= 3, got ${liveGame.ply}`);
    assert.equal(liveGame.moves_san.length, liveGame.ply);
    assert.ok(liveGame.fen.split(' ').length >= 4);
    assert.equal(snapRunning.body.controls.can_pause, true);
    assert.equal(snapRunning.body.controls.can_start, false);
    assert.equal(snapRunning.body.server.sse_clients, 2);

    // Active game endpoint builds an actual timeline from UCI events.
    const activeRec = await request('GET', `${base}/api/games/${encodeURIComponent(liveGame.game_id)}`);
    assert.equal(activeRec.status, 200);
    assert.equal(activeRec.body.status, 'active');
    assert.equal(activeRec.body.game.opening_entries.length, 2);
    assert.ok(activeRec.body.game.moves.length >= 1);
    const engineMove = activeRec.body.game.moves.find((m) => m.depth);
    assert.ok(engineMove, 'expected at least one engine move with search info');
    assert.equal(engineMove.depth, 8);
    assert.equal(engineMove.nodes, 5000);
    const activeList = await request('GET', `${base}/api/games?status=active`);
    assert.equal(activeList.status, 200);
    assert.ok(activeList.body.total >= 1);
    assert.equal(activeList.body.items[0].status, 'active');

    // --- Reconnect replay: A drops, events continue, A resumes from last seq ---
    const lastASeq = A.events[A.events.length - 1].seq;
    const bMovesAtDrop = B.events.filter((e) => e.type === 'move_played').length;
    A.close();
    await waitUntil(() => {
      const cur = B.events.filter((e) => e.type === 'move_played').length;
      return cur >= bMovesAtDrop + 3;
    }, 3000, 'events while A disconnected');
    const bSeqAtReconnect = B.events[B.events.length - 1].seq;
    const missedSeqs = B.events.filter((e) => e.seq > lastASeq).map((e) => e.seq);
    assert.ok(missedSeqs.length >= 3);
    const A2 = open({ after: lastASeq });
    await A2.ready;
    assert.equal(A2.statusCode, 200);
    await waitUntil(() => A2.events.length >= missedSeqs.length, 3000, 'A2 replay');
    const replayed = A2.events.map((e) => e.seq);
    // Live moves can continue to arrive while A2 reconnects, so replay must start
    // with the exact missed events and then stay contiguous (no gaps, no duplicates).
    assert.ok(replayed.length >= missedSeqs.length, 'reconnect replays all missed events');
    assert.deepEqual(replayed.slice(0, missedSeqs.length), missedSeqs, 'reconnect replays the missed events in order');
    for (let i = 1; i < replayed.length; i += 1) {
      assert.equal(replayed[i], replayed[i - 1] + 1, 'replayed seqs are contiguous');
    }
    assert.ok(replayed.every((s) => s > lastASeq));
    assert.equal(new Set(replayed).size, replayed.length, 'no duplicate seq after replay');
    assert.ok(replayed.some((s) => s <= bSeqAtReconnect));

    // Last-Event-ID header works without ?after.
    const C = open({ lastEventId: lastASeq });
    await C.ready;
    assert.equal(C.statusCode, 200);
    await C.waitFor((e) => e.seq === bSeqAtReconnect, 3000);
    assert.ok(C.events.every((e) => e.seq > lastASeq));
    assert.deepEqual(C.events.slice(0, missedSeqs.length).map((e) => e.seq), missedSeqs);

    // --- Vanished client: abrupt socket destruction does not hurt the server or others ---
    const beforeVanish = B.events.filter((e) => e.type === 'move_played').length;
    A2.destroy();
    await new Promise((r) => setTimeout(r, 150));
    await waitUntil(() => B.events.filter((e) => e.type === 'move_played').length > beforeVanish, 3000, 'B keeps streaming after A2 vanished');
    const healthAfterVanish = await request('GET', `${base}/api/healthz`);
    assert.equal(healthAfterVanish.status, 200);
    assert.equal(healthAfterVanish.body.ok, true);
    const snapAfterVanish = await request('GET', `${base}/api/state`);
    assert.ok(snapAfterVanish.body.server.sse_clients <= 2);
    const D = open({ after: B.events[B.events.length - 1].seq });
    await D.ready;
    await D.waitFor((e) => e.seq > B.events[0].seq && e.type === 'move_played', 3000);

    // --- Pause / resume ---
    const paused = await request('POST', `${base}/api/control/pause`, {});
    assert.equal(paused.status, 200, paused.text);
    await Promise.all([B.waitFor((e) => e.type === 'tournament_paused', 3000), D.waitFor((e) => e.type === 'tournament_paused', 3000)]);
    const snapPaused = await request('GET', `${base}/api/state`);
    assert.equal(snapPaused.body.tournament.status, 'paused');
    assert.equal(snapPaused.body.active_games.length, 0);
    assert.equal(snapPaused.body.controls.can_resume, true);
    assert.equal(snapPaused.body.controls.can_pause, false);
    const pauseAgain = await request('POST', `${base}/api/control/pause`, {});
    assert.equal(pauseAgain.status, 409);
    assert.equal(pauseAgain.body.error.code, 'invalid_state');
    const startWhilePaused = await request('POST', `${base}/api/control/start`, {});
    assert.equal(startWhilePaused.status, 409);
    assert.equal(startWhilePaused.body.error.code, 'runner_already_active');

    const resumed = await request('POST', `${base}/api/control/resume`, {});
    assert.equal(resumed.status, 200, resumed.text);
    await B.waitFor((e) => e.type === 'tournament_resumed', 3000);
    await B.waitFor((e) => e.type === 'game_started', 4000);
    const BStartIdx = B.events.length;
    const finished = await B.waitFor((e) => e.type === 'game_finished', 5000, BStartIdx - 1);
    assert.equal(finished.data.result, '1/2-1/2');
    await B.waitFor((e) => e.type === 'tournament_completed', 4000);
    await D.waitFor((e) => e.type === 'tournament_completed', 4000);

    // --- Completed state, completed game + PGN (replay source) ---
    await waitUntil(async () => {
      const s = await request('GET', `${base}/api/state`);
      return s.body.tournament.status === 'completed';
    }, 3000, 'completed status');
    const snapDone = await request('GET', `${base}/api/state`);
    assert.equal(snapDone.body.controls.can_start, false);
    assert.ok(snapDone.body.counts.games_completed >= 1);
    assert.equal(snapDone.body.active_games.length, 0);

    const completedList = await request('GET', `${base}/api/games?status=completed&limit=10`);
    assert.equal(completedList.status, 200);
    assert.ok(completedList.body.total >= 1);
    const doneId = completedList.body.items[0].game_id;
    const recRes = await request('GET', `${base}/api/games/${encodeURIComponent(doneId)}`);
    assert.equal(recRes.status, 200);
    assert.equal(recRes.body.status, 'completed');
    assert.equal(recRes.body.game.game_id, doneId);
    assert.equal(recRes.body.game.result, '1/2-1/2');
    assert.ok(recRes.body.game.moves.length >= 6);
    const pgnRes = await request('GET', `${base}/api/games/${encodeURIComponent(doneId)}/pgn`);
    assert.equal(pgnRes.status, 200);
    assert.match(pgnRes.text, /Result "1\/2-1\/2"/);
    const missing = await request('GET', `${base}/api/games/does_not_exist`);
    assert.equal(missing.status, 404);

    const lb = await request('GET', `${base}/api/leaderboard`);
    assert.equal(lb.status, 200);
    assert.ok(Array.isArray(lb.body.rows));

    // --- Start after completion is refused ---
    const startDone = await request('POST', `${base}/api/control/start`, {});
    assert.equal(startDone.status, 409);
    assert.equal(startDone.body.error.code, 'tournament_already_completed');

    // --- Event log is persisted and survives a server restart ---
    const allSeqsFromB = B.events.map((e) => e.seq);
    assert.deepEqual(allSeqsFromB, [...allSeqsFromB].sort((x, y) => x - y));
    assert.equal(new Set(allSeqsFromB).size, allSeqsFromB.length);
    const lastSeq = allSeqsFromB[allSeqsFromB.length - 1];

    for (const c of clients) c.close();
    await app.stop();

    const app2 = startTestServer(dataDir, { runnerScript, runnerConfig: configPath });
    const { port: port2 } = await app2.start();
    const base2 = `http://127.0.0.1:${port2}`;
    try {
      const snap2 = await request('GET', `${base2}/api/state`);
      assert.equal(snap2.status, 200);
      assert.equal(snap2.body.tournament.status, 'completed');
      assert.ok(snap2.body.counts.games_completed >= 1);
      assert.equal(snap2.body.last_event_seq, lastSeq);
      const list2 = await request('GET', `${base2}/api/games?status=completed&limit=10`);
      assert.ok(list2.body.total >= 1);
      const rec2 = await request('GET', `${base2}/api/games/${encodeURIComponent(doneId)}`);
      assert.equal(rec2.status, 200);
      assert.equal(rec2.body.status, 'completed');

      // Replay the full history from seq 0 after restart.
      const R = openSse(base2, { after: 0 });
      await R.ready;
      await R.waitFor((e) => e.seq === lastSeq, 4000);
      assert.deepEqual(R.events.map((e) => e.seq), [...Array(lastSeq).keys()].map((i) => i + 1));
      assert.equal(R.events[0].type, 'tournament_started');
      R.close();
    } finally {
      await app2.stop();
    }
  } finally {
    for (const c of clients) c.close();
    await app.stop();
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});

test('stop control halts the runner safely without counting an aborted game', async () => {
  const { dataDir, configPath, runnerScript } = makeFakeDataDir();
  const app = startTestServer(dataDir, { runnerScript, runnerConfig: configPath });
  const { port } = await app.start();
  const base = `http://127.0.0.1:${port}`;
  const watcher = openSse(base, { after: 0 });
  try {
    await watcher.ready;
    assert.equal((await request('POST', `${base}/api/control/stop`, {})).status, 409);
    const started = await request('POST', `${base}/api/control/start`, {});
    assert.equal(started.status, 200, started.text);
    await watcher.waitFor((e) => e.type === 'move_played', 3000);
    const stopped = await request('POST', `${base}/api/control/stop`, {});
    assert.equal(stopped.status, 200, stopped.text);
    await watcher.waitFor((e) => e.type === 'tournament_stopped', 3000);
    await watcher.waitFor((e) => e.type === 'game_aborted', 3000);
    await waitUntil(async () => {
      const s = await request('GET', `${base}/api/state`);
      return s.body.tournament.status === 'stopped' && !s.body.controls.runner_alive;
    }, 4000, 'stopped + runner exit');
    const snap = await request('GET', `${base}/api/state`);
    assert.equal(snap.body.tournament.status, 'stopped');
    assert.equal(snap.body.counts.games_completed || 0, 0);
    assert.equal(snap.body.active_games.length, 0);
    const list = await request('GET', `${base}/api/games?status=completed`);
    assert.equal(list.body.total, 0, 'aborted game must not be counted as completed');
  } finally {
    watcher.close();
    await app.stop();
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});

test('SSE connection limit returns 503 over HTTP for the third client', async () => {
  const dataDir = makeTempDir('arena-limit-');
  const app = startTestServer(dataDir, { maxSseClients: 2 });
  const { port } = await app.start();
  const base = `http://127.0.0.1:${port}`;
  const cs = [];
  try {
    const c1 = openSse(base, { after: 0 });
    const c2 = openSse(base, { after: 0 });
    cs.push(c1, c2);
    await Promise.all([c1.ready, c2.ready]);
    assert.equal(c1.statusCode, 200);
    assert.equal(c2.statusCode, 200);
    const c3 = openSse(base, { after: 0 });
    cs.push(c3);
    await c3.ready;
    assert.equal(c3.statusCode, 503);
    assert.equal(JSON.parse(c3.body).error.code, 'too_many_connections');
    // Closing one frees a slot.
    c1.close();
    await waitUntil(async () => {
      const s = await request('GET', `${base}/api/state`);
      return s.body.server.sse_clients <= 1;
    }, 3000, 'slot released');
    const c4 = openSse(base, { after: 0 });
    cs.push(c4);
    await c4.ready;
    assert.equal(c4.statusCode, 200);
  } finally {
    for (const c of cs) c.close();
    await app.stop();
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});

test('HTTP API against the real smoke fixture: compare orientation, matrix, models, pages', async (t) => {
  const smoke = path.join(REPO_ROOT, 'artifacts', 'phase14', 'all_vs_all_smoke');
  if (!fs.existsSync(path.join(smoke, 'events', 'events.jsonl'))) {
    t.skip('smoke fixture not present');
    return;
  }
  const dataDir = makeTempDir('arena-smoke-');
  fs.cpSync(smoke, dataDir, { recursive: true });
  const app = createArenaServer({
    root: REPO_ROOT, dataDir, host: '127.0.0.1', port: 0, pollMs: 40, heartbeatMs: 60000, log: QUIET_LOG,
  });
  const { port } = await app.start();
  const base = `http://127.0.0.1:${port}`;
  try {
    const models = await request('GET', `${base}/api/models`);
    assert.equal(models.status, 200);
    assert.equal(models.body.discovered.length, 9);
    assert.equal(models.body.registered.length, 2);
    assert.ok(models.body.manifest.preservation_stable_model.sha256_expected.length === 64);

    const lb = await request('GET', `${base}/api/leaderboard`);
    assert.equal(lb.status, 200);
    assert.ok(lb.body.rows.length >= 2);
    for (const r of lb.body.rows) {
      assert.ok(typeof r.model_id === 'string');
      assert.ok(typeof r.wins === 'number');
      assert.ok('elo' in r);
    }

    const mtx = await request('GET', `${base}/api/matrix`);
    assert.equal(mtx.status, 200);
    assert.equal(mtx.body.available, true);
    assert.ok(Array.isArray(mtx.body.models));
    assert.equal(mtx.body.models.length, 2);

    // Orientation regression: the 75% side must stay on A with `stronger === a`.
    const a = 'clean_exp_hyb_h128_sf12';
    const b = 'exp_hyb_h128_sf12';
    const cmp = await request('GET', `${base}/api/compare?a=${a}&b=${b}`);
    assert.equal(cmp.status, 200, cmp.text);
    assert.equal(cmp.body.available, true);
    assert.equal(cmp.body.model_a.model_id, a);
    assert.equal(cmp.body.pair.wins_a, 3);
    assert.equal(cmp.body.pair.score_pct_a, 75);
    assert.equal(cmp.body.pair.stronger, a);
    assert.ok(cmp.body.pair.elo_diff > 0);
    assert.ok(cmp.body.pair.white[a] && cmp.body.pair.black[a]);
    assert.ok(cmp.body.overall.a && cmp.body.overall.b);
    assert.ok(cmp.body.game_history.length >= 1);
    const swapped = await request('GET', `${base}/api/compare?a=${b}&b=${a}`);
    assert.equal(swapped.body.pair.wins_a, 1);
    assert.equal(swapped.body.pair.score_pct_a, 25);
    assert.equal(swapped.body.pair.stronger, a);
    assert.ok(swapped.body.pair.elo_diff < 0);

    assert.equal((await request('GET', `${base}/api/compare?a=${a}`)).status, 400);
    assert.equal((await request('GET', `${base}/api/compare?a=${a}&b=${a}`)).status, 400);
    assert.equal((await request('GET', `${base}/api/compare?a=${a}&b=nope`)).status, 404);

    const games = await request('GET', `${base}/api/games?status=completed&limit=2`);
    assert.equal(games.status, 200);
    assert.ok(games.body.total >= 4);
    assert.equal(games.body.items.length, 2);
    const gid = games.body.items[0].game_id;
    const rec = await request('GET', `${base}/api/games/${encodeURIComponent(gid)}`);
    assert.equal(rec.status, 200);
    assert.equal(rec.body.status, 'completed');
    assert.ok(Array.isArray(rec.body.game.moves));
    const pgn = await request('GET', `${base}/api/games/${encodeURIComponent(gid)}/pgn`);
    assert.equal(pgn.status, 200);
    assert.match(pgn.text, /\[Result /);
    const filtered = await request('GET', `${base}/api/games?status=completed&eligibility=CLEAN&limit=50`);
    assert.equal(filtered.status, 200);
    for (const it of filtered.body.items) assert.ok(it.white_info.eligibility === 'CLEAN' || it.black_info.eligibility === 'CLEAN');

    const html = await request('GET', `${base}/`);
    assert.equal(html.status, 200);
    assert.match(html.headers['content-security-policy'] || '', /default-src 'self'/);
    assert.match(html.text, /id="view"/);
    assert.match(html.text, /src="\/app\.js"/);
    const appJs = await request('GET', `${base}/app.js`);
    assert.equal(appJs.status, 200);
    assert.ok(appJs.text.length > 20000);

    const noRunner = await request('POST', `${base}/api/control/pause`, {});
    assert.equal(noRunner.status, 409);
    assert.equal(noRunner.body.error.code, 'runner_not_running');
    const unknownApi = await request('GET', `${base}/api/nope`);
    assert.equal(unknownApi.status, 404);
    assert.equal(unknownApi.body.error.code, 'not_found');
  } finally {
    await app.stop();
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});
