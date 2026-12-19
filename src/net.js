// Room-code multiplayer transport for Alpine Descent.
//   * Real play: PeerJS (WebRTC, browser-to-browser; the free PeerJS cloud only introduces peers). The room host is
//     registered as "alpinedescent-v1-<CODE>"; every joiner connects to the host, and the host introduces the newcomer
//     to everybody already in the room, so the room becomes a full mesh (fine for 2-8 skiers).
//   * Testing: ?nettest=bc swaps in a BroadcastChannel transport so two tabs of the same browser can play together offline.
import Peer from "peerjs";

export const NET_PREFIX = "alpinedescent-v1-";
export const NET_ALPHA = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"; // no 0/O/1/I
export const netCode = () => Array.from({ length: 6 }, () => NET_ALPHA[Math.floor(Math.random() * NET_ALPHA.length)]).join("");

// cb: { onStatus(status, info), onJoin(id), onLeave(id), onMsg(id, msg) }
export function createNet(cb, opts = {}) {
  const net = { status: "offline", code: null, isHost: false, id: null, hostId: null, conns: new Map(), peer: null, bc: null, err: "" };
  const setStatus = (s, info) => { if (s !== "joining" && net._t) { clearTimeout(net._t); net._t = null; } net.status = s; net.err = s === "error" ? info || "" : ""; cb.onStatus && cb.onStatus(s, info); };
  const test = opts.test === "bc" && typeof BroadcastChannel !== "undefined";

  net.send = (msg) => {
    if (test) { if (net.bc) net.bc.postMessage({ from: net.id, msg }); return; }
    for (const c of net.conns.values()) if (c.open) { try { c.send(msg); } catch (e) { /* peer going away */ } }
  };
  net.leave = () => {
    try { net.send({ t: "bye" }); } catch (e) { /* ignore */ }
    if (net.bc) { try { net.bc.close(); } catch (e) { /* ignore */ } net.bc = null; }
    if (net.peer) { try { net.peer.destroy(); } catch (e) { /* ignore */ } net.peer = null; }
    net.conns.clear(); net.code = null; net.isHost = false; net.hostId = null; net.id = null; setStatus("offline");
  };

  // ---------- offline test transport ----------
  const openBC = (code, host) => {
    net.code = code; net.isHost = host; net.id = (host ? "H" : "J") + Math.random().toString(36).slice(2, 8); net.hostId = host ? net.id : null;
    net.bc = new BroadcastChannel("alpine-test-" + code);
    const known = new Set();
    net.bc.onmessage = (ev) => {
      const { from, msg } = ev.data || {}; if (!from || from === net.id) return;
      if (!known.has(from)) { known.add(from); net.conns.set(from, { open: true }); if (from[0] === "H") net.hostId = from; cb.onJoin && cb.onJoin(from); net.bc.postMessage({ from: net.id, msg: { t: "hi" } }); }
      if (msg.t === "bye") { known.delete(from); net.conns.delete(from); cb.onLeave && cb.onLeave(from); return; }
      if (msg.t !== "hi") cb.onMsg && cb.onMsg(from, msg);
    };
    net.bc.postMessage({ from: net.id, msg: { t: "hi" } });
    setStatus(host ? "hosting" : "joined");
  };

  // ---------- PeerJS transport ----------
  const wire = (conn) => {
    conn.on("open", () => {
      net.conns.set(conn.peer, conn);
      if (net.isHost && conn.peer !== net.id) conn.send({ t: "peers", list: [...net.conns.keys()].filter((k) => k !== conn.peer) });
      if (conn.peer === net.hostId && net.status === "joining") setStatus("joined");
      cb.onJoin && cb.onJoin(conn.peer);
    });
    conn.on("data", (d) => {
      if (!d || typeof d !== "object") return;
      if (d.t === "peers") { for (const id of d.list || []) if (id !== net.id && !net.conns.has(id) && net.peer) wire(net.peer.connect(id, { reliable: true, serialization: "json" })); return; }
      cb.onMsg && cb.onMsg(conn.peer, d);
    });
    const gone = () => { if (net.conns.get(conn.peer) === conn || net.conns.has(conn.peer)) { net.conns.delete(conn.peer); cb.onLeave && cb.onLeave(conn.peer); } };
    conn.on("close", gone); conn.on("error", gone);
  };
  const startPeer = (id) => {
    net.peer = id ? new Peer(id) : new Peer();
    net.peer.on("connection", (conn) => wire(conn));
    net.peer.on("disconnected", () => { try { net.peer && net.peer.reconnect(); } catch (e) { /* ignore */ } });
    return net.peer;
  };

  net.host = (tries = 0) => {
    net.leave();
    const code = netCode(); net.code = code; net.isHost = true; setStatus("connecting");
    if (test) return openBC("TEST", true);
    const p = startPeer(NET_PREFIX + code);
    p.on("open", (id) => { net.id = id; net.hostId = id; setStatus("hosting"); });
    p.on("error", (e) => {
      if (e.type === "unavailable-id" && tries < 6) { try { p.destroy(); } catch (x) { /* ignore */ } net.peer = null; net.host(tries + 1); return; }
      setStatus("error", e.type === "network" || e.type === "server-error" || e.type === "socket-error" ? "Can't reach the matchmaking server" : "Couldn't start the room (" + e.type + ")");
    });
  };
  net.join = (code) => {
    code = String(code || "").toUpperCase().replace(/[^A-Z0-9]/g, "");
    net.leave();
    if (code.length !== 6 && code.length !== 4) return setStatus("error", "Room codes are 6 characters");
    net.code = code; net.isHost = false; net.hostId = NET_PREFIX + code; setStatus("joining");
    if (test) return openBC(code, false);
    const p = startPeer();
    net._t = setTimeout(() => { if (net.status === "joining") { setStatus("error", "Couldn't connect to that room (it may be full, closed, or blocked by your network)"); } }, 15000);
    p.on("open", (id) => { net.id = id; wire(p.connect(net.hostId, { reliable: true, serialization: "json" })); });
    p.on("error", (e) => { setStatus("error", e.type === "peer-unavailable" ? "No room with that code" : e.type === "network" || e.type === "server-error" || e.type === "socket-error" ? "Can't reach the matchmaking server" : "Couldn't join (" + e.type + ")"); });
  };
  return net;
}
