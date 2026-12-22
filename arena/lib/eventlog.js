import fs from 'node:fs';
import path from 'node:path';

/**
 * Append-only JSONL event log. The runner is the single writer; this class
 * indexes complete lines, tails new events, and replays events after a seq.
 */
export class EventLog {
  constructor(filePath, { checkpointEvery = 500 } = {}) {
    this.filePath = filePath;
    this.checkpointEvery = checkpointEvery;
    this.checkpoints = [];
    this.lastSeq = 0;
    this.offset = 0;
    this.bytes = 0;
    this.corruptLines = 0;
    this._init();
  }

  _init() {
    fs.mkdirSync(path.dirname(this.filePath), { recursive: true });
    if (!fs.existsSync(this.filePath)) {
      fs.writeFileSync(this.filePath, '');
    }
    const size = fs.statSync(this.filePath).size;
    this.bytes = size;
    const fd = fs.openSync(this.filePath, 'r');
    try {
      const CHUNK = 4 * 1024 * 1024;
      let filePos = 0;
      let pending = Buffer.alloc(0);
      let pendingStart = 0;
      while (filePos < size) {
        const buf = Buffer.allocUnsafe(Math.min(CHUNK, size - filePos));
        const n = fs.readSync(fd, buf, 0, buf.length, filePos);
        if (n <= 0) break;
        const chunk = buf.subarray(0, n);
        const data = pending.length ? Buffer.concat([pending, chunk]) : chunk;
        const dataStart = pending.length ? pendingStart : filePos;
        let pos = 0;
        let nl;
        while ((nl = data.indexOf(0x0a, pos)) !== -1) {
          this._indexLine(data.subarray(pos, nl), dataStart + pos);
          pos = nl + 1;
        }
        pending = data.subarray(pos);
        pendingStart = dataStart + pos;
        filePos += n;
      }
      // Leave any incomplete trailing line for the tailer to read once complete.
      this.offset = pendingStart;
    } finally {
      fs.closeSync(fd);
    }
  }

  _indexLine(lineBuf, offset) {
    if (!lineBuf.length) return null;
    const head = lineBuf.toString('latin1', 0, Math.min(lineBuf.length, 96));
    const m = /^\{"v":\d+,"seq":(\d+),/.exec(head);
    if (!m) return null;
    const seq = Number(m[1]);
    if (!Number.isFinite(seq)) return null;
    if (seq > this.lastSeq) this.lastSeq = seq;
    if (seq % this.checkpointEvery === 0) {
      const last = this.checkpoints[this.checkpoints.length - 1];
      if (!last || last[0] !== seq) this.checkpoints.push([seq, offset]);
    }
    return seq;
  }

  tail() {
    let stat;
    try {
      stat = fs.statSync(this.filePath);
    } catch {
      return [];
    }
    if (stat.size < this.offset) {
      this.checkpoints = [];
      this.lastSeq = 0;
      this.offset = 0;
      this._init();
      return [];
    }
    if (stat.size === this.offset) return [];
    const events = [];
    const length = stat.size - this.offset;
    const buf = Buffer.allocUnsafe(length);
    const fd = fs.openSync(this.filePath, 'r');
    let n = 0;
    try {
      n = fs.readSync(fd, buf, 0, length, this.offset);
    } finally {
      fs.closeSync(fd);
    }
    if (n <= 0) return [];
    const chunk = buf.subarray(0, n);
    const base = this.offset;
    let pos = 0;
    let nl;
    while ((nl = chunk.indexOf(0x0a, pos)) !== -1) {
      const line = chunk.subarray(pos, nl);
      const seq = this._indexLine(line, base + pos);
      if (seq !== null) {
        try {
          const ev = JSON.parse(line.toString('utf8'));
          if (ev && typeof ev.seq === 'number') events.push(ev);
          else this.corruptLines += 1;
        } catch {
          this.corruptLines += 1;
        }
      }
      pos = nl + 1;
    }
    this.offset = base + pos;
    this.bytes = stat.size;
    return events;
  }

  _startOffsetFor(afterSeq) {
    if (!afterSeq || afterSeq <= 0) return 0;
    let start = 0;
    for (const [seq, offset] of this.checkpoints) {
      if (seq <= afterSeq) start = offset;
      else break;
    }
    return start;
  }

  /**
   * Replay every complete event with seq > afterSeq in order.
   */
  *readAfter(afterSeq) {
    const start = this._startOffsetFor(afterSeq);
    const size = fs.existsSync(this.filePath) ? fs.statSync(this.filePath).size : 0;
    if (start >= size) return;
    const CHUNK = 2 * 1024 * 1024;
    const fd = fs.openSync(this.filePath, 'r');
    try {
      let filePos = start;
      let pending = Buffer.alloc(0);
      while (filePos < size) {
        const buf = Buffer.allocUnsafe(Math.min(CHUNK, size - filePos));
        const n = fs.readSync(fd, buf, 0, buf.length, filePos);
        if (n <= 0) break;
        const data = pending.length ? Buffer.concat([pending, buf.subarray(0, n)]) : buf.subarray(0, n);
        let pos = 0;
        let nl;
        while ((nl = data.indexOf(0x0a, pos)) !== -1) {
          const line = data.subarray(pos, nl);
          pos = nl + 1;
          if (!line.length) continue;
          let ev;
          try {
            ev = JSON.parse(line.toString('utf8'));
          } catch {
            continue;
          }
          if (typeof ev.seq === 'number' && ev.seq > afterSeq) yield ev;
        }
        pending = data.subarray(pos);
        filePos += n;
      }
    } finally {
      fs.closeSync(fd);
    }
  }

  /**
   * Return recent events (parsed) whose data.game_id is in ids, from the last
   * maxBytes of the log. Used to rebuild live boards after a server restart.
   */
  recentEventsForGames(ids, maxBytes = 48 * 1024 * 1024) {
    const idSet = new Set(ids);
    if (!idSet.size) return [];
    const stat = fs.statSync(this.filePath);
    const start = Math.max(0, stat.size - maxBytes);
    const length = stat.size - start;
    if (length <= 0) return [];
    const buf = Buffer.allocUnsafe(length);
    const fd = fs.openSync(this.filePath, 'r');
    let n = 0;
    try {
      n = fs.readSync(fd, buf, 0, length, start);
    } finally {
      fs.closeSync(fd);
    }
    const out = [];
    let pos = start === 0 ? 0 : buf.indexOf(0x0a) + 1;
    while (pos < n) {
      const nl = buf.indexOf(0x0a, pos);
      if (nl === -1) break;
      const line = buf.subarray(pos, nl);
      pos = nl + 1;
      if (!line.length) continue;
      let ev;
      try {
        ev = JSON.parse(line.toString('utf8'));
      } catch {
        continue;
      }
      const gid = ev && ev.data && ev.data.game_id;
      if (gid && idSet.has(gid)) out.push(ev);
    }
    return out;
  }
}
