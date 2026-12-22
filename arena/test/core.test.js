import { test } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { EventEmitter } from 'node:events';

import { EventLog } from '../lib/eventlog.js';
import { SseHub } from '../lib/sse.js';
import { applyEvent as applyServerEvent } from '../lib/store.js';
import * as S from '../public/state.js';

function tmpDir(prefix) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix));
}

function evLine(seq, type, data = {}) {
  return JSON.stringify({ v: 1, seq, ts: '2026-12-21T00:00:00Z', type, data });
}

function makeFakePeer() {
  const req = new EventEmitter();
  const res = new EventEmitter();
  res.statusCode = 0;
  res.headers = {};
  res.body = '';
  res.writes = [];
  res.writeReturn = false;
  res.socket = { destroyed: false, setNoDelay() {}, destroy() { this.destroyed = true; } };
  res.writeHead = (status, headers) => { res.statusCode = status; res.headers = headers || {}; };
  res.write = (chunk) => { res.writes.push(String(chunk)); return res.writeReturn; };
  res.end = (chunk) => { if (chunk) res.body += String(chunk); res.ended = true; };
  return { req, res };
}

test('EventLog tails complete lines only and replays after a seq', () => {
  const dir = tmpDir('arena-eventlog-');
  const file = path.join(dir, 'events.jsonl');
  fs.writeFileSync(file, [evLine(1, 'a'), evLine(2, 'b'), evLine(3, 'c')].join('\n') + '\n');
  const log = new EventLog(file, { checkpointEvery: 2 });
  assert.equal(log.lastSeq, 3);
  assert.deepEqual(log.tail(), []);

  // Partial trailing line is held back until its newline arrives.
  fs.appendFileSync(file, '{"v":1,"seq":4,"ts":"t"');
  assert.deepEqual(log.tail(), []);
  fs.appendFileSync(file, ',"type":"d","data":{}}\n' + evLine(5, 'e') + '\n');
  const tailed = log.tail();
  assert.deepEqual(tailed.map((e) => e.seq), [4, 5]);
  assert.equal(tailed[0].type, 'd');

  // Corrupt lines are skipped without breaking the stream.
  fs.appendFileSync(file, 'not json\n' + evLine(6, 'f') + '\n');
  assert.deepEqual(log.tail().map((e) => e.seq), [6]);

  // readAfter uses the index and yields strictly after the requested seq.
  assert.deepEqual([...log.readAfter(0)].map((e) => e.seq), [1, 2, 3, 4, 5, 6]);
  assert.deepEqual([...log.readAfter(2)].map((e) => e.seq), [3, 4, 5, 6]);
  assert.deepEqual([...log.readAfter(6)].map((e) => e.seq), []);

  // A fresh instance rebuilds the index from disk.
  const log2 = new EventLog(file);
  assert.equal(log2.lastSeq, 6);
  assert.deepEqual([...log2.readAfter(4)].map((e) => e.seq), [5, 6]);
  fs.rmSync(dir, { recursive: true, force: true });
});

test('EventLog recentEventsForGames filters by game_id', () => {
  const dir = tmpDir('arena-eventlog-games-');
  const file = path.join(dir, 'events.jsonl');
  const lines = [
    evLine(1, 'game_started', { game_id: 'g1' }),
    evLine(2, 'move_played', { game_id: 'g2' }),
    evLine(3, 'move_played', { game_id: 'g1', ply: 1 }),
    evLine(4, 'game_finished', { game_id: 'g1' }),
  ];
  fs.writeFileSync(file, lines.join('\n') + '\n');
  const log = new EventLog(file);
  const got = log.recentEventsForGames(['g1']);
  assert.deepEqual(got.map((e) => e.seq), [1, 3, 4]);
  fs.rmSync(dir, { recursive: true, force: true });
});

test('SseHub enforces the connection limit and bounded pending queue (backpressure)', async () => {
  const hub = new SseHub({ maxClients: 2, maxPendingEvents: 3, maxPendingBytes: 1024 * 1024, heartbeatMs: 60000 });
  try {
    const p1 = makeFakePeer();
    p1.res.writeReturn = false;

    const c1 = hub.addClient(p1.req, p1.res, { afterSeq: 0 });
    assert.ok(c1);
    assert.equal(p1.res.statusCode, 200);
    assert.match(p1.res.headers['Content-Type'], /text\/event-stream/);

    await new Promise((r) => setImmediate(r));
    // While the first client is stalled (write returns false), the hub buffers
    // and then drops it once the pending queue exceeds maxPendingEvents.
    hub.broadcast({ v: 1, seq: 1, ts: 't', type: 'move_played', data: {} });
    assert.equal(c1.waitingDrain, true);
    for (let seq = 2; seq <= 8; seq += 1) hub.broadcast({ v: 1, seq, ts: 't', type: 'move_played', data: {} });
    assert.equal(hub.size(), 0);
    assert.equal(hub.stats.closedBackpressure, 1);
    assert.equal(c1.closed, true);
    assert.equal(c1.closeReason, 'backpressure');

    // Connection limit: fill the two slots, the third is rejected with 503.
    const a = makeFakePeer();
    const b = makeFakePeer();
    const c = makeFakePeer();
    a.res.writeReturn = true;
    b.res.writeReturn = true;
    assert.ok(hub.addClient(a.req, a.res, { afterSeq: 0 }));
    assert.ok(hub.addClient(b.req, b.res, { afterSeq: 0 }));
    assert.equal(hub.addClient(c.req, c.res, { afterSeq: 0 }), null);
    assert.equal(c.res.statusCode, 503);
    const err = JSON.parse(c.res.body);
    assert.equal(err.error.code, 'too_many_connections');
    assert.equal(hub.size(), 2);
    assert.equal(hub.stats.rejectedLimit, 1);
  } finally {
    hub.shutdown();
  }
});

test('SseHub drops duplicate/old events and replays after seq', async () => {
  const dir = tmpDir('arena-hub-');
  const file = path.join(dir, 'events.jsonl');
  fs.writeFileSync(file, [evLine(1, 'a'), evLine(2, 'b'), evLine(3, 'c')].join('\n') + '\n');
  const eventLog = new EventLog(file);
  const hub = new SseHub({ maxClients: 4, heartbeatMs: 60000 });
  try {
    const peer = makeFakePeer();
    peer.res.writeReturn = true;
    const client = hub.addClient(peer.req, peer.res, { afterSeq: 1, eventLog });
    await new Promise((r) => setImmediate(r));
    const sent = peer.res.writes
      .filter((w) => w.startsWith('id: '))
      .map((w) => Number(w.split('\n')[0].slice(4)));
    assert.deepEqual(sent, [2, 3]);
    // Broadcasting an old seq is ignored, a new one is delivered.
    hub.broadcast({ v: 1, seq: 2, ts: 't', type: 'a', data: {} });
    hub.broadcast({ v: 1, seq: 4, ts: 't', type: 'd', data: {} });
    assert.equal(peer.res.writes.filter((w) => w.startsWith('id: ')).length, 3);
    assert.equal(client.lastSentSeq, 4);
  } finally {
    hub.shutdown();
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('state helpers: board, check detection, formatting', () => {
  const board = S.fenToBoard(S.START_FEN);
  assert.equal(board.length, 64);
  const a1 = board.find((sq) => sq.square === 'a1');
  assert.equal(a1.type, 'r');
  assert.equal(a1.color, 'w');
  const e8 = board.find((sq) => sq.square === 'e8');
  assert.equal(e8.type, 'k');
  assert.equal(e8.color, 'b');

  assert.equal(S.isKingInCheck(S.START_FEN), false);
  // Black king on e8, white rook on e1 along the open e-file -> check.
  assert.equal(S.isKingInCheck('4k3/8/8/8/8/8/8/4R2K b - - 0 1'), true);
  // Fool's mate: white king in check.
  assert.equal(S.isKingInCheck('rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3'), true);
  // A blocked file is not check.
  assert.equal(S.isKingInCheck('4k3/4p3/8/8/8/8/8/4R2K b - - 0 1'), false);

  assert.equal(S.formatClock(600000), '10:00');
  assert.equal(S.formatClock(9000), '0:09.0');
  assert.equal(S.formatClock(-5), '0:00.0');
  assert.equal(S.formatScore({ type: 'cp', value: 35 }), '+0.35');
  assert.equal(S.formatScore({ type: 'cp', value: -120 }), '-1.20');
  assert.equal(S.formatScore({ type: 'mate', value: 3 }), '#+3');
  assert.equal(S.formatNodes(1500000), '1.50M');
  assert.equal(S.formatDuration(95.4), '1m 35s');
  assert.equal(S.formatPct(62.5), '62.5%');
  assert.equal(S.formatElo(12.4), '+12');
  assert.equal(S.formatEloCI({ elo_ci95_low: 1, elo_ci95_high: 140 }), '[+1, +140]');
  assert.equal(S.formatEloCI({ bounded_low: true, elo: -40, elo_ci95_high: -2 }), '\u2264 -2 (bounded)');
});

test('client state applyEvent is idempotent and monotonic by seq', () => {
  const cs = S.createClientState();
  const started = {
    v: 1, seq: 1, ts: 't', type: 'tournament_started',
    data: {
      mode: 'full', tournament_id: 't1', run_id: 'r1', pairings_total: 1, games_base_expected: 2,
      models: [{ model_id: 'a', eligibility: 'CLEAN' }, { model_id: 'b', eligibility: 'EXPERIMENTAL' }],
    },
  };
  assert.equal(S.applyEvent(cs, started), true);
  assert.equal(S.applyEvent(cs, started), false, 'duplicate seq must be ignored');
  assert.equal(cs.counts.pairings_total, 1);
  assert.equal(cs.tournament.models.length, 2);
  assert.equal(cs.tournament.status, 'running');

  const opening = [
    { ply: 1, color: 'white', uci: 'e2e4', san: 'e4', from: 'e2', to: 'e4', fen: 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1' },
    { ply: 2, color: 'black', uci: 'e7e5', san: 'e5', from: 'e7', to: 'e5', fen: 'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2' },
  ];
  const gs = {
    v: 1, seq: 2, ts: 't', type: 'game_started',
    data: {
      game_id: 'g1', pairing_id: 'p01', model_a: 'a', model_b: 'b', white: 'a', black: 'b',
      white_is_a: true, game_number: 1, opening_idx: 0, opening_name: 'Open Game', opening_moves: opening,
      position_fen: opening[1].fen, clocks: { white_clock_ms: 600000, black_clock_ms: 600000 },
    },
  };
  assert.equal(S.applyEvent(cs, gs), true);
  const g = cs.activeGames.get('g1');
  assert.ok(g);
  assert.equal(g.ply, 2);
  assert.equal(g.moves.length, 2);
  assert.equal(S.buildLiveFrames(g).length, 3);

  const mv = {
    v: 1, seq: 3, ts: 't', type: 'move_played',
    data: {
      game_id: 'g1', ply: 3, move_number: 2, color: 'white', uci: 'g1f3', san: 'Nf3',
      last_move: { from: 'g1', to: 'f3', uci: 'g1f3', san: 'Nf3', color: 'white' },
      fen: 'rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2',
      clocks: { white_clock_ms: 599000, black_clock_ms: 600000 },
      elapsed_ms: 812, soft_budget_ms: 900, nodes: 12345, depth: 9, seldepth: 12, nps: 15000,
      score: { type: 'cp', value: 21 }, check: false, checkmate: false, mover: 'a',
    },
  };
  assert.equal(S.applyEvent(cs, mv), true);
  assert.equal(S.applyEvent(cs, mv), false, 'replayed move must be ignored');
  assert.equal(g.moves.length, 3);
  assert.equal(g.moves[2].san, 'Nf3');
  assert.equal(g.last_search.mover_model, 'a');
  assert.equal(g.side_to_move, 'black');

  // Out-of-order older event is ignored as well.
  assert.equal(S.applyEvent(cs, { ...mv, seq: 1 }), false);
  assert.equal(g.moves.length, 3);

  const frames = S.buildLiveFrames(g);
  assert.equal(frames.length, 4);
  assert.equal(frames[0].fen, S.START_FEN);
  assert.equal(frames[1].is_opening, true);
  assert.equal(frames[3].is_opening, false);
  assert.equal(frames[3].san, 'Nf3');
  assert.equal(frames[3].depth, 9);
  const pairs = S.movePairs(frames);
  assert.equal(pairs.length, 2);
  assert.equal(pairs[0].white.san, 'e4');
  assert.equal(pairs[0].black.san, 'e5');
  assert.equal(pairs[1].white.san, 'Nf3');
  assert.equal(pairs[1].black, null);

  const fin = {
    v: 1, seq: 4, ts: 't', type: 'game_finished',
    data: { game_id: 'g1', pairing_id: 'p01', white: 'a', black: 'b', result: '1-0', termination: 'checkmate', plies: 3 },
  };
  assert.equal(S.applyEvent(cs, fin), true);
  assert.equal(cs.activeGames.has('g1'), false);
});

test('buildReplayFrames and displayClocks', () => {
  const record = {
    game_id: 'g1', white: 'a', black: 'b',
    initial_fen: S.START_FEN,
    opening_entries: [
      { ply: 1, color: 'white', uci: 'e2e4', san: 'e4', from: 'e2', to: 'e4', fen: 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1' },
      { ply: 2, color: 'black', uci: 'e7e5', san: 'e5', from: 'e7', to: 'e5', fen: 'rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2' },
    ],
    moves: [
      {
        ply: 3, move_number: 2, color: 'white', uci: 'g1f3', san: 'Nf3', from: 'g1', to: 'f3',
        fen: 'rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2',
        clocks: { white_clock_ms: 598500, black_clock_ms: 600000 }, elapsed_ms: 1500, nodes: 1000, depth: 7,
      },
    ],
  };
  const frames = S.buildReplayFrames(record);
  assert.equal(frames.length, 4);
  assert.equal(frames[0].fen, S.START_FEN);
  assert.equal(frames[2].san, 'e5');
  assert.equal(frames[3].san, 'Nf3');
  assert.equal(frames[3].is_opening, false);
  assert.equal(frames[3].elapsed_ms, 1500);
  const pairs = S.movePairs(frames);
  assert.equal(pairs.length, 2);

  const live = {
    status: 'live', side_to_move: 'white', ply: 2, updated_at_ms: 1000,
    clocks: { white_clock_ms: 600000, black_clock_ms: 600000 }, moves: [], initial_clock_ms: 600000,
  };
  const now = 1000 + 3500;
  const clocks = S.displayClocks(live, now, true);
  assert.equal(clocks.white, 600000 - 3500);
  assert.equal(clocks.black, 600000);
  const capped = S.displayClocks(live, 1000 + 60000, true);
  assert.equal(capped.white, 600000 - 5000, 'live deduction is clamped to 5s between events');
  const frozen = S.displayClocks(live, now, false);
  assert.equal(frozen.white, 600000);
});

test('applySnapshot does not regress a live position already ahead via SSE', () => {
  const cs = S.createClientState();
  const snapOld = {
    tournament: { status: 'running' },
    counts: { games_completed: 0 },
    active_games: [{
      game_id: 'g1', pairing_id: 'p01', white: 'a', black: 'b', model_a: 'a', model_b: 'b',
      fen: 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1', side_to_move: 'black',
      ply: 1, clocks: { white_ms: 599000, black_ms: 600000 }, opening_moves: [],
    }],
    last_event_seq: 5,
  };
  S.applySnapshot(cs, snapOld, 1000);
  const g = cs.activeGames.get('g1');
  assert.equal(g.ply, 1);

  // SSE delivers a newer position (ply 2).
  const ev = {
    v: 1, seq: 6, ts: 't', type: 'move_played',
    data: {
      game_id: 'g1', ply: 2, move_number: 1, color: 'white', uci: 'e2e4', san: 'e4',
      last_move: { from: 'e2', to: 'e4', uci: 'e2e4', san: 'e4', color: 'white' },
      fen: 'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1',
      clocks: { white_clock_ms: 598000, black_clock_ms: 600000 }, elapsed_ms: 1000, nodes: 10, depth: 3,
    },
  };
  S.applyEvent(cs, ev, 1100);
  assert.equal(g.ply, 2);

  // A stale snapshot (ply 1) arriving late must not roll the board back.
  S.applySnapshot(cs, { ...snapOld, last_event_seq: 5 }, 1200);
  assert.equal(g.ply, 2);
  assert.equal(g.fen, ev.data.fen);
  assert.equal(g.clocks.white_clock_ms, 598000);

  // A newer snapshot (ply 2 with fresher clocks) is applied.
  const snapNew = {
    ...snapOld,
    active_games: [{ ...snapOld.active_games[0], ply: 2, fen: ev.data.fen, side_to_move: 'white', clocks: { white_ms: 597500, black_ms: 600000 } }],
    last_event_seq: 7,
  };
  S.applySnapshot(cs, snapNew, 1300);
  assert.equal(g.ply, 2);
  assert.equal(g.clocks.white_clock_ms, 597500);
  assert.equal(cs.lastSeq, 7);
});

test('server applyEvent is idempotent by seq', () => {
  const state = { lastSeq: 0, tournament: {}, counts: {}, pairings: new Map(), activeGames: new Map(), completedGames: new Map(), failedGames: [], incompleteAttempts: [], modelFailures: [], leaderboard: [] };
  const ev = { v: 1, seq: 1, ts: 't', type: 'tournament_paused', data: {} };
  assert.equal(applyServerEvent(state, ev), true);
  assert.equal(applyServerEvent(state, ev), false);
  assert.equal(state.tournament.status, 'paused');
});
