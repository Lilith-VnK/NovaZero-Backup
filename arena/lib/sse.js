/**
 * Server-Sent Events hub with bounded per-client queues, connection limits,
 * replay from Last-Event-ID / ?after=, and heartbeats.
 */
export class SseHub {
  constructor({
    maxClients = 64,
    maxPendingEvents = 500,
    maxPendingBytes = 2 * 1024 * 1024,
    heartbeatMs = 10000,
    replayTimeoutMs = 15000,
  } = {}) {
    this.maxClients = maxClients;
    this.maxPendingEvents = maxPendingEvents;
    this.maxPendingBytes = maxPendingBytes;
    this.heartbeatMs = heartbeatMs;
    this.replayTimeoutMs = replayTimeoutMs;
    this.clients = new Map();
    this.nextClientId = 1;
    this.stats = { totalConnections: 0, rejectedLimit: 0, closedBackpressure: 0, closedReplayTimeout: 0 };
    this.heartbeatTimer = setInterval(() => this._heartbeat(), heartbeatMs);
    if (this.heartbeatTimer.unref) this.heartbeatTimer.unref();
  }

  size() {
    return this.clients.size;
  }

  addClient(req, res, { afterSeq = 0, eventLog, log = console } = {}) {
    if (this.clients.size >= this.maxClients) {
      this.stats.rejectedLimit += 1;
      res.writeHead(503, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({
        error: {
          code: 'too_many_connections',
          message: `SSE connection limit reached (${this.maxClients})`,
        },
      }));
      return null;
    }
    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache, no-transform',
      Connection: 'keep-alive',
      'X-Accel-Buffering': 'no',
    });
    if (res.socket && res.socket.setNoDelay) res.socket.setNoDelay(true);
    res.write(`: connected ${new Date().toISOString()}\n\n`);
    const client = {
      id: this.nextClientId++,
      res,
      lastSentSeq: Math.max(0, Number(afterSeq) || 0),
      pending: [],
      pendingBytes: 0,
      waitingDrain: false,
      drainArmed: false,
      replaying: true,
      closed: false,
      connectedAt: Date.now(),
      sentEvents: 0,
    };
    this.clients.set(client.id, client);
    this.stats.totalConnections += 1;
    const cleanup = () => this.closeClient(client, 'client_closed');
    req.on('close', cleanup);
    res.on('close', cleanup);
    res.on('error', cleanup);
    this._replay(client, eventLog, log);
    return client;
  }

  _frame(ev) {
    return `id: ${ev.seq}\ndata: ${JSON.stringify(ev)}\n\n`;
  }

  _write(client, frame) {
    if (client.closed) return false;
    try {
      const ok = client.res.write(frame);
      if (!ok) client.waitingDrain = true;
      return ok;
    } catch {
      this.closeClient(client, 'write_error');
      return false;
    }
  }

  async _writeAwait(client, frame) {
    if (client.closed) return false;
    if (!this._write(client, frame)) {
      if (client.closed) return false;
      return await new Promise((resolve) => {
        let done = false;
        const finish = (ok) => {
          if (done) return;
          done = true;
          clearTimeout(timer);
          client.res.removeListener('drain', onDrain);
          client.res.removeListener('close', onClose);
          client.res.removeListener('error', onClose);
          resolve(ok);
        };
        const onDrain = () => {
          client.waitingDrain = false;
          finish(!client.closed);
        };
        const onClose = () => finish(false);
        const timer = setTimeout(() => {
          this.stats.closedReplayTimeout += 1;
          this.closeClient(client, 'replay_timeout');
          finish(false);
        }, this.replayTimeoutMs);
        client.res.once('drain', onDrain);
        client.res.once('close', onClose);
        client.res.once('error', onClose);
      });
    }
    return true;
  }

  async _replay(client, eventLog, log) {
    try {
      if (eventLog) {
        for (const ev of eventLog.readAfter(client.lastSentSeq)) {
          if (client.closed) break;
          if (ev.seq <= client.lastSentSeq) continue;
          const ok = await this._writeAwait(client, this._frame(ev));
          if (!ok) break;
          client.lastSentSeq = ev.seq;
          client.sentEvents += 1;
        }
      }
    } catch (err) {
      log.error('sse replay error', err);
    } finally {
      client.replaying = false;
      this._flushPending(client);
    }
  }

  _armDrain(client) {
    if (client.drainArmed || client.closed) return;
    client.drainArmed = true;
    const onDrain = () => {
      client.drainArmed = false;
      client.waitingDrain = false;
      this._flushPending(client);
    };
    client.res.once('drain', onDrain);
    client.res.once('close', () => {
      client.drainArmed = false;
    });
  }

  _flushPending(client) {
    if (client.closed || client.replaying) return;
    while (client.pending.length && !client.waitingDrain && !client.closed) {
      const ev = client.pending.shift();
      const frame = this._frame(ev);
      client.pendingBytes = Math.max(0, client.pendingBytes - frame.length);
      if (ev.seq <= client.lastSentSeq) continue;
      const ok = this._write(client, frame);
      client.lastSentSeq = ev.seq;
      client.sentEvents += 1;
      if (!ok) {
        this._armDrain(client);
        break;
      }
    }
  }

  _enqueue(client, ev) {
    if (client.closed) return;
    if (ev.seq <= client.lastSentSeq) return;
    const frameLen = this._frame(ev).length;
    client.pending.push(ev);
    client.pendingBytes += frameLen;
    if (client.pending.length > this.maxPendingEvents || client.pendingBytes > this.maxPendingBytes) {
      this.stats.closedBackpressure += 1;
      this.closeClient(client, 'backpressure');
    }
  }

  broadcast(ev) {
    for (const client of this.clients.values()) {
      if (client.closed) continue;
      if (ev.seq <= client.lastSentSeq) continue;
      if (client.replaying || client.waitingDrain) {
        this._enqueue(client, ev);
        if (client.closed) continue;
        if (!client.replaying && !client.waitingDrain) this._flushPending(client);
        continue;
      }
      const frame = this._frame(ev);
      const ok = this._write(client, frame);
      client.lastSentSeq = ev.seq;
      client.sentEvents += 1;
      if (!ok) this._armDrain(client);
    }
  }

  _heartbeat() {
    const ts = Date.now();
    for (const client of this.clients.values()) {
      if (client.closed) continue;
      if (client.replaying || client.waitingDrain) continue;
      this._write(client, `: heartbeat ${ts}\n\n`);
    }
  }

  closeClient(client, reason) {
    if (client.closed) return;
    client.closed = true;
    client.closeReason = reason;
    this.clients.delete(client.id);
    try {
      client.res.end();
    } catch {
      // ignore
    }
    try {
      if (client.res.socket && !client.res.socket.destroyed && reason !== 'client_closed') {
        client.res.socket.destroy();
      }
    } catch {
      // ignore
    }
  }

  shutdown() {
    clearInterval(this.heartbeatTimer);
    for (const client of [...this.clients.values()]) {
      this.closeClient(client, 'server_shutdown');
    }
  }
}
