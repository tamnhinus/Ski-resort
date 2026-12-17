import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";
import { Sky } from "three/examples/jsm/objects/Sky.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { ShaderPass } from "three/examples/jsm/postprocessing/ShaderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { SMAAPass } from "three/examples/jsm/postprocessing/SMAAPass.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import { mergeGeometries, mergeVertices } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import { createNet } from "./net.js"; // room-code multiplayer transport (PeerJS)

/* =====================================================================
   Alpine Descent — first-person ski simulator foundation
   Terrain · lighting · procedural PBR snow · carving physics · audio
   ===================================================================== */

/* ----------------------------- math + noise ----------------------------- */
const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const lerp = (a, b, t) => a + (b - a) * t;
// air-drag presets (upright, tuck): Realistic is the default, Fast is the quicker setup
const SPD_MODES = { real: [0.225, 0.205], fast: [0.165, 0.15] };
const SPD = { d: SPD_MODES.real };
const smoothstep = (a, b, x) => {
  const t = clamp((x - a) / (b - a), 0, 1);
  return t * t * (3 - 2 * t);
};
const damp = (cur, target, rate, dt) => cur + (target - cur) * (1 - Math.exp(-rate * dt));

function hash2(ix, iz, seed = 0) {
  let h = Math.imul(ix | 0, 374761393) ^ Math.imul(iz | 0, 668265263) ^ Math.imul(seed | 0, 1442695041);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  h ^= h >>> 16;
  return (h >>> 0) / 4294967296;
}
function vnoise(x, z, seed = 0) {
  const ix = Math.floor(x), iz = Math.floor(z);
  const fx = x - ix, fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx), uz = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz, seed), b = hash2(ix + 1, iz, seed);
  const c = hash2(ix, iz + 1, seed), d = hash2(ix + 1, iz + 1, seed);
  return lerp(lerp(a, b, ux), lerp(c, d, ux), uz) * 2 - 1;
}
function fbm(x, z, oct = 4, seed = 0) {
  let s = 0, a = 0.5, f = 1, n = 0;
  for (let i = 0; i < oct; i++) {
    s += a * vnoise(x * f, z * f, seed + i * 17);
    n += a; a *= 0.5; f *= 2.03;
  }
  return s / n;
}
function ridged(x, z, oct = 4, seed = 0) {
  let s = 0, a = 0.5, f = 1, n = 0;
  for (let i = 0; i < oct; i++) {
    const v = 1 - Math.abs(vnoise(x * f, z * f, seed + i * 31));
    s += a * v * v; n += a; a *= 0.5; f *= 2.1;
  }
  return s / n;
}
// tileable noise for seamless textures
function tnoise(x, y, p, seed) {
  const ix = Math.floor(x), iy = Math.floor(y);
  const fx = x - ix, fy = y - iy;
  const ux = fx * fx * (3 - 2 * fx), uy = fy * fy * (3 - 2 * fy);
  const w = (v) => ((v % p) + p) % p;
  const x0 = w(ix), x1 = w(ix + 1), y0 = w(iy), y1 = w(iy + 1);
  return lerp(lerp(hash2(x0, y0, seed), hash2(x1, y0, seed), ux), lerp(hash2(x0, y1, seed), hash2(x1, y1, seed), ux), uy) * 2 - 1;
}
function tfbm(u, v, period, oct, seed) {
  let s = 0, a = 0.5, f = 1, n = 0;
  for (let i = 0; i < oct; i++) {
    s += a * tnoise(u * period * f, v * period * f, period * f, seed + i * 13);
    n += a; a *= 0.5; f *= 2;
  }
  return s / n;
}
function mulberry32(a) {
  return function () {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* ------------------------------ mountain ------------------------------ */
const SIZE = 2400, HALF = SIZE / 2, SEG = 512, CELL = SIZE / SEG, N1 = SEG + 1;
const G = 9.81;
const SPAWN = { x: 0, z: -HALF + 70 };

// Groomed corduroy trails (centerline x as a function of z, half-width in m)
const TRAILS = [
  { hw: 34, z0: -430, x: (z) => -290 + 125 * Math.sin(z * 0.0032 + 0.4) + 32 * Math.sin(z * 0.011) },
  { hw: 28, z0: -410, x: (z) => 265 + 105 * Math.sin(z * 0.0041 + 1.7) + 22 * Math.sin(z * 0.013 + 2.0) },
  { hw: 22, z0: -330, x: (z) => 12 + 42 * Math.sin(z * 0.006 + 3.1) },
  { hw: 30, z0: -400, x: (z) => 585 + 85 * Math.sin(z * 0.0036 + 0.8) + 24 * Math.sin(z * 0.012 + 0.5) },   // Sunrise Cruiser (east groomer)
  { hw: 26, z0: -410, x: (z) => -590 + 80 * Math.sin(z * 0.0038 + 2.2) + 20 * Math.sin(z * 0.014 + 1.0) }, // Sundown Cruiser (west groomer)
];
// open, tree-free powder bowls and wide-open runs (no forest is planted inside)
const OPEN_RUNS = [{ x: -165, z: 905, r: 78 }, { x: -222, z: 868, r: 60 }, { x: -470, z: -520, r: 135 }, { x: 175, z: -590, r: 105 }, { x: 600, z: -470, r: 105 }, { x: -60, z: -250, r: 70 },
  // more tree-free bowls and glades, spread over the mountain
  { x: 330, z: -300, r: 85 }, { x: -300, z: -150, r: 80 }, { x: 420, z: 60, r: 95 }, { x: -520, z: 500, r: 85 }, { x: 160, z: 280, r: 80 }, { x: 560, z: 420, r: 90 }, { x: -230, z: 620, r: 70 }, { x: 40, z: -820, r: 100 }, { x: 330, z: -760, r: 90 }, { x: -620, z: -180, r: 80 }, { x: 250, z: -30, r: 60 }];
const inOpenRun = (x, z, pad = 0) => OPEN_RUNS.some((o) => Math.hypot(x - o.x, z - o.z) < o.r + pad);

/* ============ marked run network: 5 long groomers + 10 groomed branches + 13 natural runs + 3 double-black chutes ============ */
const TRAILS0_N = 5; // the five full-length groomers run all the way to the village; the branches below are shorter
Object.assign(TRAILS[0], { name: "Silver Creek Boulevard", diff: "blue", lift: "Eagle Express" });
Object.assign(TRAILS[1], { name: "Big Emma", diff: "blue", lift: "Cirque & Ridge Express", park: true });
Object.assign(TRAILS[2], { name: "Home Run Catwalk", diff: "green", lift: "Snowli Valley Gondola" });
Object.assign(TRAILS[3], { name: "Sunridge Cruiser", diff: "blue", lift: "Cirque & Ridge Express" });
Object.assign(TRAILS[4], { name: "Regulator Johnson", diff: "blue", lift: "West Peak Express" });
// a groomed branch from a lift top (x0,z0) down to (x1,z1), measured along z with a gentle S-curve
const branch = (name, diff, lift, from, to, hw, wob, ph) => {
  const [x0, z0] = from, [x1, z1] = to, L = z1 - z0;
  return { name, diff, lift, hw, z0, z1, x: (z) => { const t = clamp((z - z0) / L, 0, 1), sm = t * t * (3 - 2 * t); return lerp(x0, x1, 0.65 * t + 0.35 * sm) + wob * Math.sin(Math.PI * t) * Math.sin(t * 5.2 + ph); } };
};
TRAILS.push(
  branch("Chip's Run", "blue", "Eagle Express", [-188, -536], [-150, -48], 26, 42, 0.6),
  branch("Lower Silver Creek", "green", "Snowli Valley Gondola", [-72, 44], [-116, 930], 22, 30, 1.9),
  branch("Collins Face", "blue", "Snowli Valley Gondola", [-72, 44], [96, 932], 26, 36, 0.3),
  branch("Sunnyside Traverse", "blue", "Snowli Valley Gondola", [-72, 44], [300, 420], 22, 22, 2.6),
  branch("Lower Primrose", "blue", "Canyon Connector", [-135, 55], [110, 925], 24, -42, 1.1),
  branch("Creekside Return", "green", "Canyon Connector", [-135, 55], [10, 925], 20, -28, 4.0),
  branch("Canyon Connector", "blue", "Canyon Connector", [-135, 55], [-516, 290], 22, 18, 0.9),
  // the learning meadow sits right beside the Base Plaza: three wide, gentle greens feed back into the corral and the plaza
  branch("First Tracks", "green", "Bunny Hill Triple", [-232, 860], [-110, 936], 24, 16, 0.2),
  branch("Beginner's Luck", "green", "Bunny Hill Triple", [-232, 860], [-92, 950], 20, -20, 2.3),
  branch("Aspen Way", "green", "Bunny Hill Triple", [-232, 860], [-66, 948], 18, 22, 3.3),
  // connectivity: a groomed cruiser from every upper lift top, and runs converging on every lift base
  branch("Summit Cruiser", "blue", "Summit Express", [-74, -1080], [-186, -572], 22, 36, 0.8),
  branch("Ridgeline Cruiser", "blue", "Cirque & Ridge Express", [525, -1090], [572, -474], 24, 24, 1.7),
  branch("Wasatch Cruiser", "blue", "West Peak Express", [-700, -900], [-522, -414], 22, 28, 2.1),
  branch("West Peak Catwalk", "green", "West Peak Express", [-522, -418], [-455, -380], 16, 6, 0.5),
  branch("Eagle Return", "green", "Eagle Express", [-152, -26], [-514, 284], 18, 22, 3.6),
);
// natural / ungroomed runs: polylines. kind: bowl | chute | steep | bumps | gully clear the forest; glade thins it
const NATURAL = [
  { name: "Meadow Glade", diff: "green", kind: "glade", hw: 26, lift: "Bunny Hill Triple", pts: [[-232, 860], [-292, 850], [-300, 900], [-215, 930], [-120, 945]] },
  { name: "Mineral Basin Bowl", diff: "blue", kind: "bowl", hw: 55, lift: "Summit Express", pts: [[-74, -1080], [-30, -940], [-60, -800], [-130, -690], [-180, -600]] },
  { name: "Bookends Bowl", diff: "blue", kind: "bowl", hw: 50, lift: "West Peak Express", pts: [[-700, -900], [-640, -760], [-560, -620], [-490, -500], [-452, -392]] },
  { name: "White Pine Chute", diff: "black", kind: "chute", hw: 11, lift: "Summit Express", pts: [[-74, -1080], [30, -1000], [60, -900], [20, -800], [-60, -700], [-170, -610]] },
  { name: "Catherine's Glades", diff: "blue", kind: "glade", hw: 45, lift: "Eagle Express", pts: [[-188, -536], [-262, -420], [-300, -300], [-280, -180], [-190, -62], [-156, -30]] },
  { name: "Gad Valley Trees", diff: "black", kind: "glade", hw: 40, lift: "West Peak Express", pts: [[-720, -880], [-760, -720], [-720, -560], [-640, -440], [-520, -398], [-462, -384]] },
  { name: "Shadow Lake Glades", diff: "blue", kind: "glade", hw: 45, lift: "Eagle Express", pts: [[-188, -536], [-120, -430], [-60, -330], [-80, -200], [-130, -90], [-148, -34]] },
  { name: "Alf's High Rustler", diff: "black", kind: "bumps", hw: 28, lift: "Cirque & Ridge Express", pts: [[525, -1090], [560, -980], [520, -860], [490, -740], [520, -620], [570, -480]] },
  { name: "Silver Fox", diff: "black", kind: "steep", hw: 22, lift: "Cirque & Ridge Express", pts: [[525, -1090], [600, -1000], [650, -880], [640, -740], [610, -600], [575, -480]] },
  { name: "Lone Star", diff: "black", kind: "steep", hw: 22, lift: "Cirque & Ridge Express", pts: [[525, -1090], [700, -1020], [760, -900], [720, -760], [650, -600], [582, -480]] },
  { name: "Baldy Shoulder", diff: "black", kind: "steep", hw: 25, lift: "Summit Express", pts: [[-74, -1080], [-190, -1020], [-300, -930], [-340, -800], [-290, -690], [-200, -600]] },
  { name: "Great Scott", diff: "black", kind: "steep", hw: 24, lift: "Summit Express", pts: [[-74, -1080], [50, -1040], [110, -940], [100, -830], [20, -720], [-90, -640], [-178, -592]] },
];
const natPoly = (n) => n.pts;
// nearest natural run to a point: [distance beyond its half-width (<0 = inside), run]
function natNearest(x, z, kinds) {
  let best = 1e9, run = null;
  for (const n of NATURAL) { if (kinds && !kinds.includes(n.kind)) continue; const d = polyDist(x, z, n.pts) - n.hw; if (d < best) { best = d; run = n; } }
  return [best, run];
}
const inBowlZone = (x, z, pad = 0) => natNearest(x, z, ["bowl", "chute", "steep", "bumps", "gully"])[0] < pad;
const inGladeZone = (x, z) => natNearest(x, z, ["glade"])[0] < 0;

function baseProfile(z) {
  const t = clamp((z + HALF) / SIZE, 0, 1);
  return 820 * Math.pow(1 - t, 1.5) + 30;
}
function cliffParams(x) {
  return {
    active: smoothstep(0.05, 0.35, vnoise(x * 0.005 + 17.3, 3.1)),
    cz: -640 + 50 * vnoise(x * 0.004, 9.7),
    jag: 5 * vnoise(x * 0.09, 1.3) + 2 * vnoise(x * 0.31, 5.5),
  };
}
function cliffHeight(x, z) {
  const c = cliffParams(x);
  if (c.active <= 0) return 0;
  const d = z - c.cz + c.jag;
  const drop = smoothstep(-3, 3, d);
  const recover = 1 - smoothstep(40, 260, d);
  return -32 * c.active * drop * recover;
}
function macroOld(x, z) {
  const t = clamp((z + HALF) / SIZE, 0, 1);
  const ax = Math.abs(x);
  let h = baseProfile(z);
  // side ridges hem the ski area in
  h += smoothstep(650, 1150, ax) * 300 * (1 - 0.4 * t);
  // jagged flank rock
  h += smoothstep(600, 950, ax) * Math.pow(ridged(x * 0.01, z * 0.01, 4, 5), 2) * 70;
  // upper open bowls separated by sharp spines (Back Bowls style)
  const upper = 1 - smoothstep(-520, -200, z);
  const spine = 1 - Math.abs(Math.cos((x * Math.PI) / 420));
  h += upper * (spine * 70 - 20);
  h += fbm(x * 0.0025, z * 0.0025, 4, 1) * 45;
  h += cliffHeight(x, z);
  return h;
}
/* ---- Wasatch-style horseshoe cirque (upper right) with three trail-accessed double-black chutes ---- */
const WIND = (() => { const l = Math.hypot(0.8, 0.6); return { x: 0.8 / l, z: 0.6 / l }; })(); // prevailing wind: snow drifts pile on the downwind (lee) side
const CIRQUE = { cx: 360, cz: -930, rx: 190, rz: 220 };
const inCirque = (x, z, pad = 0) => { const u = (x - CIRQUE.cx) / (CIRQUE.rx + pad), v = (z - CIRQUE.cz) / (CIRQUE.rz + pad); return u * u + v * v < 1.5 * 1.5 && !(v > 0.9); };
function cirqueDelta(x, z) {
  const u = (x - CIRQUE.cx) / CIRQUE.rx, v = (z - CIRQUE.cz) / CIRQUE.rz, r = Math.hypot(u, v);
  if (r > 1.5) return 0;
  const north = 1 - smoothstep(-0.05, 0.6, v / Math.max(r, 1e-3)), outer = 1 - smoothstep(1.1, 1.5, r);
  const dN = -60 + 90 * smoothstep(0.2, 0.97, r), dS = -60 * (1 - smoothstep(0.35, 1.0, r));
  const jag = north * smoothstep(0.55, 1.0, r) * outer * (Math.pow(ridged(x * 0.015, z * 0.015, 3, 31), 1.7) * 38 - 7);
  return lerp(dS, dN, north) * outer + jag;
}
const macroBase = (x, z) => macroOld(x, z) + cirqueDelta(x, z);
const CHUTES = [
  { name: "Peruvian Cirque", gr: 0.84, tx: 262, tz: -1128, dx: 0.18, w: 5.5, wa: 30 },
  { name: "High Rustler Chute", gr: 0.93, tx: 352, tz: -1138, dx: 0.0, w: 5, wa: 26 },
  { name: "Prima Cornice", gr: 1.0, tx: 442, tz: -1128, dx: -0.18, w: 4.6, wa: 24 },
];
for (const c of CHUTES) { const n = Math.hypot(c.dx, 1); c.dx /= n; c.dz = 1 / n; }
function chuteInit(c) {
  c.ytop = macroBase(c.tx, c.tz);
  c.L = 300;
  for (let s = 100; s < 420; s += 3) { if (c.ytop - c.gr * s <= macroBase(c.tx + c.dx * s, c.tz + c.dz * s)) { c.L = s; break; } }
}
// high catwalk traverse from the summit to the chute gates (centreline polyline)
const CATWALK = { hw: 9, pts: [[-12, -1150], [60, -1162], [160, -1154], [262, -1144], [352, -1153], [442, -1144], [515, -1128]] };
function catwalkNearest(x, z) {
  let best = 1e9, bx = 0, bz = 0;
  const P = CATWALK.pts;
  for (let i = 0; i < P.length - 1; i++) {
    const ax = P[i][0], az = P[i][1], bx2 = P[i + 1][0], bz2 = P[i + 1][1], dx = bx2 - ax, dz = bz2 - az;
    const t = clamp(((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz), 0, 1), px = ax + dx * t, pz = az + dz * t, d = Math.hypot(x - px, z - pz);
    if (d < best) { best = d; bx = px; bz = pz; }
  }
  return [best, bx, bz];
}
/* ---- run registry: every marked run, for the trail map, the signs and the (M) map ---- */
const RUN_DIFF = { green: { col: "#1fa341", name: "Easiest" }, blue: { col: "#1f5fe0", name: "More Difficult" }, black: { col: "#15171a", name: "Most Difficult" }, dbl: { col: "#15171a", name: "Experts Only" } };
const RUNS = [];
(function buildRuns() {
  for (const t of TRAILS) {
    const z1 = Math.min(t.z1 ?? 925, 925), pts = [];
    for (let z = t.z0 + 20; z < z1; z += 60) pts.push([t.x(z), z]);
    pts.push([t.x(z1), z1]);
    RUNS.push({ name: t.name, diff: t.diff, groomed: true, lift: t.lift, kind: "groomed", hw: t.hw, pts });
  }
  for (const n of NATURAL) RUNS.push({ name: n.name, diff: n.diff, groomed: false, lift: n.lift, kind: n.kind, hw: n.hw, pts: n.pts });
  const ends = [];
  for (const c of CHUTES) {
    if (c.ytop === undefined) chuteInit(c);
    RUNS.push({ name: c.name, diff: "dbl", groomed: false, lift: "Cirque & Ridge Express", kind: "chute", hw: c.w + 3, pts: [[c.tx, c.tz], [c.tx + c.dx * c.L * 0.5, c.tz + c.dz * c.L * 0.5], [c.tx + c.dx * c.L, c.tz + c.dz * c.L]] });
    ends.push([c.tx + c.dx * (c.L + 50), c.tz + c.dz * (c.L + 50)]);
  }
  const ex = ends.reduce((a, e) => a + e[0], 0) / ends.length, ez = ends.reduce((a, e) => a + e[1], 0) / ends.length;
  // Peruvian Gulch: the natural runout below the chute aprons, funnelling back to the Cirque & Ridge base
  const gulch = { name: "Peruvian Gulch", diff: "blue", groomed: false, lift: "Cirque & Ridge Express", kind: "gully", hw: 30, pts: [[ex, ez], [ex + 40, ez + 80], [500, -640], [545, -560], [570, -480]] };
  RUNS.push(gulch); NATURAL.push(gulch);
  // each chute apron drains through its own short runout into the gulch (so nothing dead-ends in the rocks)
  ends.forEach(([x, z], i) => {
    if (Math.hypot(x - ex, z - ez) < 14) return;
    const fr = { name: CHUTES[i].name + " Runout", diff: "blue", groomed: false, lift: "Cirque & Ridge Express", kind: "gully", hw: 17, pts: [[x, z], [lerp(x, ex, 0.55), lerp(z, ez, 0.55) + 18], [ex + (x < ex ? -8 : 8), ez + 56], [ex + 40, ez + 80]] };
    RUNS.push(fr); NATURAL.push(fr);
  });
})();

function macroHeight(x, z) {
  let h = macroBase(x, z);
  if (x < 120 || z > -820) return h;
  let rib = 0;
  for (const c of CHUTES) {
    if (c.ytop === undefined) chuteInit(c);
    const ex = x - c.tx, ez = z - c.tz, s = ex * c.dx + ez * c.dz, l = ex * c.dz - ez * c.dx, al = Math.abs(l);
    if (s < -75 || s > c.L + 140 || al > 95) continue;
    // erosion gully below the apron (Schuss Gully / Peruvian Gulch style) carries the run back out of the bowl
    if (s > c.L - 25 && al < 14) h -= 5.5 * (1 - smoothstep(2.5, 11, al)) * smoothstep(c.L - 15, c.L + 25, s) * (1 - smoothstep(c.L + 85, c.L + 135, s));
    if (s > c.L + 30) continue;
    const fl = c.ytop - c.gr * Math.max(s, 0);
    const wS = c.w + (c.wa - c.w) * smoothstep(c.L * 0.42, c.L * 0.86, s); // tight throat, then a fan-shaped powder apron
    const m = (1 - smoothstep(wS, wS + 6, al)) * smoothstep(-8, 8, s) * (1 - smoothstep(c.L - 30, c.L, s));
    if (m > 0) h = lerp(h, fl, m);
    // wind-sculpted snow cornice lips rolled into the heightmap: a rounded lip along each rim of the throat + a soft roll-over at the drop-in
    const lipS = smoothstep(-9, -1, s) * (1 - smoothstep(8, 26, s));
    if (lipS > 0) {
      const q1 = (al - (wS + 1.7)) / 1.9;
      h += lipS * 1.4 * Math.exp(-q1 * q1) * (0.78 + 0.22 * Math.sin(s * 0.55 + c.tx));
      const q2 = (s + 3.5) / 3.4;
      h += 0.8 * Math.exp(-q2 * q2) * (1 - smoothstep(wS - 1, wS + 3, al));
    }
    // rocky buttresses flank each couloir, tallest up high, forming a jagged crest above the entrance
    const rp = smoothstep(-70, -10, s) * (1 - smoothstep(c.L * 0.3, c.L * 0.62, s));
    const rr = smoothstep(wS + 3, wS + 18, al) * (1 - smoothstep(48, 92, al)) * rp;
    if (rr > 0) { const rh = rr * (36 + 26 * Math.pow(ridged(x * 0.032, z * 0.032, 3, 77), 1.3)), q = rh / 7, fq = q - Math.floor(q); rib = Math.max(rib, (Math.floor(q) + smoothstep(0.2, 1.0, fq)) * 7 * 0.2 + rh * 0.8); } // stepped strata ledges
  }
  return h + rib;
}
const ALP = { butt: 0, talus: 0, krum: 0, flag: 0, cornice: 0 }; // upper-alpine feature counts (debug / smoke)
const ALT98 = { y: null };
const altGate = (y) => { // 0 below ~9,800 ft, feathering to 1 about 70 ft higher (heights are matched to the HUD's elevation scale)
  if (ALT98.y === null) { const yS = macroBase(SPAWN.x, SPAWN.z), yM = macroBase(LODGES[1].x, LODGES[1].z); ALT98.y = yM + (yS - yM) * (600 / 2300); }
  return smoothstep(ALT98.y - 8, ALT98.y + 22, y);
};
function detailHeight(x, z) {
  const base = fbm(x * 0.018, z * 0.018, 3, 3) * 5 + vnoise(x * 0.07, z * 0.07, 9) * 0.9;
  if (z > -300) return base;
  const g = altGate(macroBase(x, z)); if (g <= 0) return base;
  // high-alpine relief (groomed runs lerp back to their own cross-section afterwards, so this only sculpts the wild upper slopes):
  // leeward snow pillows + scoured hollows, and narrow arete ribs stretched down the fall line that separate parallel chutes
  const pw = fbm(x * 0.022 + 4, z * 0.022 - 9, 2, 71);
  const pillow = smoothstep(0.04, 0.42, pw) * (0.55 + 0.45 * vnoise(x * 0.05, z * 0.05, 5)) * 1.5 - 0.5 * smoothstep(0.0, -0.38, pw);
  const patch = smoothstep(0.08, 0.5, vnoise(x * 0.004 + 9, z * 0.004, 12));
  const rib = Math.pow(ridged(x * 0.034 + 0.35 * vnoise(x * 0.012, z * 0.012, 3), z * 0.0075, 2, 23), 3) * 3.2 * patch * (inBowlZone(x, z, 8) ? 0.2 : 1);
  return base + g * (pillow + rib);
}
/* ------------------------------ resort zones ------------------------------ */
const VILLAGE = { x0: -270, x1: 112, z0: 935, z1: 1180, blend: 45 };
const PAVED = [
  { x0: -132, x1: -78, z0: 1030, z1: 1102 }, // hotel forecourt / porte-cochere drive
  { x0: -252, x1: -130, z0: 1035, z1: 1176 }, // heated parking lots
  { x0: -202, x1: -186, z0: 1170, z1: 1210 }, // access road
];
const LODGES = [
  { name: "summit", x: 80, z: -1122, rot: 0, w: 28, d: 15, r: 30, blend: 75 },
  { name: "mid", x: -110, z: 10, rot: 0, w: 32, d: 16, r: 30, blend: 75 },
];
// ---- lift network (Doppelmayr/Leitner-style detachables): bottom bullwheel a → top bullwheel b ----
const LIFTS = [
  { name: "Snowli Valley Gondola", kind: "gondola", a: [88, 942], b: [-72, 44], g: 3.0, hb: 5.6, v: 6, vs: 0.5, gap: 11, hang: 3.65, H0: 8, clear: 5.2, grade: 0.42 },
  { name: "Eagle Express", kind: "quad", a: [-152, -26], b: [-188, -536], g: 2.7, hb: 5.0, v: 5, vs: 1.0, gap: 7.5, hang: 2.75, H0: 7, clear: 4.6, grade: 0.42 },
  { name: "Summit Express", kind: "quad", a: [-180, -588], b: [-74, -1080], g: 2.7, hb: 5.0, v: 5, vs: 1.0, gap: 7.5, hang: 2.75, H0: 7, clear: 4.6, grade: 0.42 },
  // ---- the four network additions: each distinct in direction, pitch, hardware and station colours ----
  { name: "Bunny Hill Triple", kind: "triple", pal: [0x2f5a46, 0xe9e1cf, 0x1f3d2f, 0xc9a24a], a: [-108, 942], b: [-232, 860], g: 2.4, hb: 4.6, v: 2.3, vs: 0.5, gap: 11, hang: 2.6, H0: 6, clear: 4.0, grade: 0.12 },   // gentle fixed-feel triple over the learning meadow
  { name: "Cirque & Ridge Express", kind: "quad", bubble: false, pal: [0xe07a1f, 0x2a2e36, 0xe07a1f, 0xd8dde2], a: [570, -470], b: [525, -1090], g: 2.7, hb: 5.0, v: 5.8, vs: 1.0, gap: 7.2, hang: 2.75, H0: 7, clear: 4.8, grade: 0.42 }, // steep open quad toward the chutes
  { name: "West Peak Express", kind: "quad", bubble: true, pal: [0x1f6f8b, 0xe9eef2, 0x1f6f8b, 0x2a2e36], a: [-450, -380], b: [-700, -900], g: 2.7, hb: 5.0, v: 5.2, vs: 1.0, gap: 7.5, hang: 2.75, H0: 7, clear: 4.8, grade: 0.42 }, // bubble quad to the west bowls
  { name: "Canyon Connector", kind: "quad", bubble: false, pal: [0xc9a24a, 0x4a4f57, 0xc9a24a, 0x2a2e36], a: [-520, 280], b: [-135, 55], g: 2.7, hb: 4.8, v: 3.4, vs: 0.8, gap: 8.5, hang: 2.75, H0: 6, clear: 4.2, grade: 0.3 }, // mid-mountain crosscut transfer chair
];
const SUMMIT_HUT = { x: -36, z: -1112, rot: -0.35 };
const PATROL_SPOTS = [{ x: -98, z: -1094, rot: 0.6 }, { x: -205, z: -560, rot: 0.2 }, { x: 18, z: -330, rot: -0.4 }, { x: 250, z: -120, rot: 0.8 }];
const PADS = [];
for (const L of LIFTS) {
  const dx = L.b[0] - L.a[0], dz = L.b[1] - L.a[1], len = Math.hypot(dx, dz), ux = dx / len, uz = dz / len;
  L.len = len; L.ux = ux; L.uz = uz;
  // bottom terminal: a flat bench for the station + corral, then a gentle graded approach cut into the slope so the rope never has to leap up a wall
  PADS.push({ x: L.a[0] + ux * 8, z: L.a[1] + uz * 8, r: 17, blend: 28, ramp: { ux, uz, from: 14, gr: L.grade, rl: 15, bl: 24, back: 48, bb: 24, Ls: 60, decay: 140 } });
  // top terminal + unloading deck: one level 30 x 16 m snow plane with 8 m blended snow ramps at its entrance and exit
  PADS.push({ x: L.b[0] - ux * 7, z: L.b[1] - uz * 7, r: 17, blend: 10, rect: { ux, uz, hl: 15, hw: 8, bl: 8 } });
}
PADS.push({ x: SUMMIT_HUT.x, z: SUMMIT_HUT.z, r: 15, blend: 26 });
PADS.push({ x: -67.5, z: 1070, r: 0, blend: 0, rect: { ux: 0, uz: 1, hl: 32, hw: 17, bl: 5 } }); // level footing under the Grand Hotel (walk-in interior)
PADS.push({ x: -105.5, z: 1070, yx: -67.5, yz: 1070, r: 0, blend: 0, rect: { ux: 1, uz: 0, hl: 21.5, hw: 33, bl: 5 } }); // same-height footing under the compound wings, courtyard and spa terrace
for (const p of PATROL_SPOTS) PADS.push({ x: p.x, z: p.z, r: 5.5, blend: 10 });
// lift-local coords of a world point (zl along the line from the bottom bullwheel, xl across it with the up-line at -g)
const liftLocal = (L, x, z) => { const dx = x - L.a[0], dz = z - L.a[1]; return [L.uz * dx - L.ux * dz, L.ux * dx + L.uz * dz]; };
const inCorral = (x, z, pad = 0) => LIFTS.some((L) => { const [xl, zl] = liftLocal(L, x, z); return xl > -L.g - 9 - pad && xl < -L.g + 7 + pad && zl > -46 - pad && zl < -4 + pad; });
const nearLift = (x, z, pad) => inCorral(x, z, pad) || LIFTS.some((L) => segDistG(x, z, L.a[0], L.a[1], L.b[0], L.b[1]) < L.g + pad);
function segDistG(px, pz, ax, az, bx, bz) {
  const dx = bx - ax, dz = bz - az, L = dx * dx + dz * dz, t = L ? Math.max(0, Math.min(1, ((px - ax) * dx + (pz - az) * dz) / L)) : 0;
  return Math.hypot(px - ax - dx * t, pz - az - dz * t);
}
let V0 = null;
const villageY = (z) => {
  if (V0 === null) V0 = macroHeight(5, 1060);
  return V0 + (1060 - z) * 0.035;
};
function rectMask(x, z, r, blend) {
  const dx = Math.max(r.x0 - x, x - r.x1, 0), dz = Math.max(r.z0 - z, z - r.z1, 0);
  return 1 - smoothstep(0, blend, Math.hypot(dx, dz));
}
function inResort(x, z, pad = 0) {
  if (x > VILLAGE.x0 - pad && x < VILLAGE.x1 + pad && z > VILLAGE.z0 - pad && z < VILLAGE.z1 + pad) return true;
  return LODGES.some((l) => Math.hypot(x - l.x, z - l.z) < l.r + pad);
}
function inRoundRect(x, z, r) {
  const cx = clamp(x, r.x0 + r.r, r.x1 - r.r), cz = clamp(z, r.z0 + r.r, r.z1 - r.r);
  return Math.hypot(x - cx, z - cz) <= r.r;
}
/* --------------------- base village layout (Vail-style, pedestrian) --------------------- */
const VGRID = { x0: -270, x1: 114, z0: 936, z1: 1182, res: 1 }; // 1 m heightfield, aligned to the 6 m terrain grid
const CREEK = [[108, 1060], [84, 1088], [44, 1102], [10, 1098], [-22, 1110], [-40, 1132], [-46, 1182]];
const CREEK_HW = 3.4, CREEK_DEPTH = 2.1;
const STREETS = [ // narrow cobblestone streets (polylines get smoothed + densified at build time)
  { name: "Bridge Street", w: 6, pts: [[18, 990], [16, 1022], [22, 1046], [14, 1076], [10, 1098], [6, 1124], [16, 1152], [28, 1180]] },
  { name: "Gore Creek Drive", w: 5, pts: [[-58, 1060], [-36, 1064], [-22, 1072], [-6, 1060], [16, 1048], [44, 1040], [72, 1046], [104, 1034]] },
  { name: "Wall Street", w: 4.5, pts: [[8, 1118], [34, 1122], [62, 1132], [96, 1142]] },
  { name: "Willow Bridge Road", w: 4, pts: [[60, 1045], [66, 1072], [62, 1097], [62, 1124]] },
  { name: "Hanson Lane", w: 4, pts: [[-22, 1072], [-28, 1094], [-24, 1110], [-20, 1134], [6, 1124]] },
  { name: "Lodge Path", w: 4, pts: [[-56, 1104], [-38, 1100], [-28, 1094]] },
];
const WALKS = [ // heated flagstone walkways
  { w: 3.4, pts: [[-50, 1044], [-50, 1100]] },
  { w: 3, pts: [[-79, 1104], [-56, 1104]] },
  { w: 3, pts: [[104, 1034], [108, 1070], [100, 1110], [96, 1142]] },
  { w: 3, pts: [[44, 1040], [48, 1018], [40, 996]] },
];
const SUNKEN = [ // intimate sunken plazas framed by buildings
  { name: "Clock Tower Plaza", x: -22, z: 1072, r: 9, depth: 1.3 },
  { name: "Creekside Plaza", x: 62, z: 1132, r: 7.5, depth: 1.1 },
];
function segDist(px, pz, ax, az, bx, bz) {
  const dx = bx - ax, dz = bz - az, L = dx * dx + dz * dz;
  const t = L ? clamp(((px - ax) * dx + (pz - az) * dz) / L, 0, 1) : 0;
  return Math.hypot(px - ax - dx * t, pz - az - dz * t);
}
function polyDist(x, z, pts) {
  let d = 1e9;
  for (let i = 0; i < pts.length - 1; i++) d = Math.min(d, segDist(x, z, pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]));
  return d;
}
const creekDist = (x, z) => (x > -60 && x < 120 && z > 1040 && z < 1200 ? polyDist(x, z, CREEK) : 1e9);
function pavedAt(x, z) {
  if (PAVED.some((p) => x >= p.x0 && x <= p.x1 && z >= p.z0 && z <= p.z1)) return true;
  if (x < -70 || x > 118 || z < 984 || z > 1186) return false; // (the Ski Beach terrace is packed snow, not paving)
  for (const s of STREETS) if (polyDist(x, z, s.pts) < s.w / 2) return true;
  for (const s of WALKS) if (polyDist(x, z, s.pts) < s.w / 2) return true;
  return SUNKEN.some((s) => Math.hypot(x - s.x, z - s.z) < s.r + 1.6);
}

function computeHeight(x, z, noPads = false) {
  let h = macroHeight(x, z) + detailHeight(x, z);
  for (const tr of TRAILS) {
    const cx = tr.x(z);
    const d = Math.abs(x - cx);
    if (d > tr.hw + 24) continue;
    const m = (1 - smoothstep(tr.hw, tr.hw + 22, d)) * smoothstep(tr.z0, tr.z0 + 80, z) * (tr.z1 === undefined ? 1 : 1 - smoothstep(tr.z1 - 70, tr.z1, z));
    if (m > 0) h = lerp(h, macroHeight(cx, z), m); // flat groomed cross-section
  }
  { // groomed high catwalk
    const [cd, cx2, cz2] = catwalkNearest(x, z);
    if (cd < CATWALK.hw + 20) { const m = 1 - smoothstep(CATWALK.hw, CATWALK.hw + 16, cd); h = lerp(h, macroHeight(cx2, cz2) + 0.1, m); }
  }
  // base village sits on a gently sloping graded plane; lodges get flat pads
  const vm = rectMask(x, z, VILLAGE, VILLAGE.blend);
  if (vm > 0) h = lerp(h, villageY(z), vm);
  for (const l of LODGES) {
    const d = Math.hypot(x - l.x, z - l.z);
    if (d < l.r + l.blend) {
      if (l.y === undefined) l.y = macroHeight(l.x, l.z);
      h = lerp(h, l.y, 1 - smoothstep(l.r, l.r + l.blend, d));
    }
  }
  if (!noPads) for (const p of PADS) { // graded pads under lift terminals, the summit hut, patrol shacks
    if (p.ramp) { // station bench + gentle graded approach (cut into the hill, never filled)
      const q = p.ramp, dx = x - p.x, dz = z - p.z, sp = dx * q.ux + dz * q.uz, lp = dz * q.ux - dx * q.uz;
      const wl = 1 - smoothstep(q.rl, q.rl + q.bl, Math.abs(lp)), end = q.from + q.Ls + q.decay;
      if (wl > 0 && sp > -(q.back + q.bb) && sp < end) {
        if (p.y === undefined) p.y = computeHeight(p.x, p.z, true);
        if (sp < q.from) h = lerp(h, p.y, wl * (sp > -q.back ? 1 : 1 - smoothstep(0, q.bb, -sp - q.back)));
        else { // a cut that eases the bank behind the station into a rope-friendly grade, then tapers back into the natural slope
          const tgt = p.y + q.gr * (sp - q.from);
          h = lerp(h, Math.min(h, tgt), wl * (1 - smoothstep(q.from + q.Ls, end, sp)));
        }
      }
      continue;
    }
    if (p.rect) { // level rectangular deck aligned with the lift line
      const q = p.rect, dx = x - p.x, dz = z - p.z, sp = dx * q.ux + dz * q.uz, lp = dz * q.ux - dx * q.uz, d = Math.hypot(Math.max(Math.abs(sp) - q.hl, 0), Math.max(Math.abs(lp) - q.hw, 0));
      const bl = sp > q.hl ? q.bl : q.bl * 1.75; // 8 m bank on the uphill side, a longer 14 m ramp where skiers glide out
      if (d < bl) { if (p.y === undefined) p.y = computeHeight(p.yx ?? p.x, p.yz ?? p.z, true); h = lerp(h, p.y, 1 - smoothstep(0, bl, d)); }
      continue;
    }
    const d = Math.hypot(x - p.x, z - p.z);
    if (d < p.r + p.blend) {
      if (p.y === undefined) { p.y = computeHeight(p.yx ?? p.x, p.yz ?? p.z, true); if (p.yx !== undefined && Math.abs(p.y - computeHeight(p.x, p.z, true)) < 2.5) p.skip = true; } // a top-terminal deck pad only acts where the station would otherwise hang over a drop
      if (p.skip) continue;
      h = lerp(h, p.y, 1 - smoothstep(p.r, p.r + p.blend, d));
    }
  }
  // frozen mountain creek: walled channel through the village
  const cd = creekDist(x, z);
  if (cd < CREEK_HW + 1) h -= CREEK_DEPTH * (1 - smoothstep(CREEK_HW - 0.2, CREEK_HW + 0.5, cd));
  // sunken plazas
  for (const sp of SUNKEN) {
    const d = Math.hypot(x - sp.x, z - sp.z);
    if (d < sp.r + 2) {
      if (sp.y === undefined) sp.y = villageY(sp.z) - sp.depth;
      h = lerp(h, Math.min(h, sp.y), 1 - smoothstep(sp.r, sp.r + 1.6, d));
    }
  }
  return h;
}
function trailMaskAt(x, z) {
  let m = 0;
  if (x > -40 && z < -1100) { const cd = catwalkNearest(x, z)[0]; m = 1 - smoothstep(CATWALK.hw * 0.85, CATWALK.hw + 4, cd); }
  for (const t of TRAILS) {
    const d = Math.abs(x - t.x(z));
    const mm = (1 - smoothstep(t.hw * 0.85, t.hw + 4, d)) * smoothstep(t.z0, t.z0 + 40, z) * (t.z1 === undefined ? 1 : 1 - smoothstep(t.z1 - 40, t.z1, z));
    if (mm > m) m = mm;
  }
  return m;
}

/* -------------------------- texture generation -------------------------- */
function makeCanvas(w, h) {
  if (typeof OffscreenCanvas !== "undefined") return new OffscreenCanvas(w, h);
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  return c;
}
function fromPixels(size, fn) {
  const c = makeCanvas(size, size);
  const ctx = c.getContext("2d");
  const img = ctx.createImageData(size, size);
  const d = img.data;
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      const [r, g, b] = fn(x, y, x / size, y / size);
      const i = (y * size + x) * 4;
      d[i] = r; d[i + 1] = g; d[i + 2] = b; d[i + 3] = 255;
    }
  ctx.putImageData(img, 0, 0);
  return c;
}
// Generates albedo / bump / roughness canvases in a single pass
function genSet(size, fn) {
  const alb = new Uint8ClampedArray(size * size * 3), bump = new Uint8ClampedArray(size * size), rough = new Uint8ClampedArray(size * size);
  for (let y = 0; y < size; y++)
    for (let x = 0; x < size; x++) {
      const o = fn(x, y, x / size, y / size);
      const i = y * size + x;
      alb[i * 3] = o.a[0] * 255; alb[i * 3 + 1] = o.a[1] * 255; alb[i * 3 + 2] = o.a[2] * 255;
      bump[i] = o.h * 255; rough[i] = o.r * 255;
    }
  return {
    albedo: fromPixels(size, (x, y) => { const i = (y * size + x) * 3; return [alb[i], alb[i + 1], alb[i + 2]]; }),
    bump: fromPixels(size, (x, y) => { const v = bump[y * size + x]; return [v, v, v]; }),
    rough: fromPixels(size, (x, y) => { const v = rough[y * size + x]; return [v, v, v]; }),
  };
}
function genPowder() {
  return genSet(512, (x, y, u, v) => {
    const n1 = tfbm(u, v, 8, 5, 11);
    const n2 = tfbm(u, v, 32, 3, 23);
    const ripple = Math.sin((u * 6 + v + n1 * 0.6) * Math.PI * 2);
    const h = clamp(0.5 + 0.28 * n1 + 0.12 * n2, 0, 1);
    const sparkle = hash2(x, y, 7) > 0.9965;
    const base = 0.975 + 0.02 * n1 + 0.012 * n2;
    const hollow = (0.5 - h) * 0.03;
    return {
      a: sparkle ? [1, 1, 1] : [base - hollow * 1.2, base - hollow * 0.6, Math.min(1, base + 0.02)],
      h,
      r: sparkle ? 0.04 : clamp(0.8 + 0.1 * n2, 0, 1),
    };
  });
}
function genCorduroy() {
  return genSet(512, (x, y, u, v) => {
    const wob = 0.006 * tfbm(u, v, 4, 3, 51);
    const ph = (u + wob) * 64;
    let rib = 0.5 + 0.5 * Math.cos(ph * Math.PI * 2);
    rib = Math.pow(rib, 0.6);
    const n = tfbm(u, v, 16, 4, 31);
    const h = clamp(0.3 + 0.5 * rib + 0.12 * n, 0, 1);
    const sparkle = rib > 0.7 && hash2(x, y, 9) > 0.996;
    const b = 0.86 + 0.1 * rib + 0.03 * n;
    return {
      a: sparkle ? [1, 1, 1] : [b * 0.975, b * 0.99, Math.min(1, b + 0.015)],
      h,
      r: sparkle ? 0.05 : 0.6 + 0.18 * (1 - rib),
    };
  });
}
function genRock() {
  return genSet(256, (x, y, u, v) => {
    const n = tfbm(u, v, 8, 5, 43);
    const strata = Math.sin((v * 6 + 0.8 * tfbm(u, v, 4, 4, 41)) * Math.PI * 2);
    const g = clamp(0.42 + 0.16 * n + 0.06 * strata, 0, 1);
    return { a: [g * 1.02, g, g * 0.96], h: clamp(0.5 + 0.32 * n + 0.15 * strata, 0, 1), r: 0.85 + 0.1 * n };
  });
}
function genSkiTopsheet() {
  const c = makeCanvas(128, 1024);
  const g = c.getContext("2d");
  const grad = g.createLinearGradient(0, 0, 0, 1024);
  grad.addColorStop(0, "#0d1b2a");
  grad.addColorStop(0.5, "#13314a");
  grad.addColorStop(1, "#0d1b2a");
  g.fillStyle = grad; g.fillRect(0, 0, 128, 1024);
  g.fillStyle = "#ff5a1f";
  g.beginPath(); g.moveTo(0, 120); g.lineTo(128, 60); g.lineTo(128, 110); g.lineTo(0, 170); g.fill();
  g.beginPath(); g.moveTo(0, 860); g.lineTo(128, 910); g.lineTo(128, 960); g.lineTo(0, 910); g.fill();
  g.fillStyle = "#e8eef4"; g.fillRect(58, 180, 12, 660);
  g.save(); g.translate(64, 512); g.rotate(-Math.PI / 2);
  g.font = "bold 54px Helvetica, Arial, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle";
  g.fillStyle = "#13314a"; g.fillRect(-170, -30, 340, 60);
  g.fillStyle = "#e8eef4"; g.fillText("AURORA", 0, 2);
  g.restore();
  return c;
}
function genSoftDot() {
  const c = makeCanvas(64, 64);
  const g = c.getContext("2d");
  const r = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  r.addColorStop(0, "rgba(255,255,255,1)");
  r.addColorStop(0.4, "rgba(255,255,255,0.65)");
  r.addColorStop(1, "rgba(255,255,255,0)");
  g.fillStyle = r; g.fillRect(0, 0, 64, 64);
  return c;
}

/* ---------------------- architecture textures (PBR sets) ---------------------- */
function tVoronoi(u, v, nx, ny, seed) {
  const x = u * nx, y = v * ny, ix = Math.floor(x), iy = Math.floor(y);
  let d1 = 9, d2 = 9, id = 0;
  for (let j = -1; j <= 1; j++)
    for (let i = -1; i <= 1; i++) {
      const cx = ix + i, cy = iy + j, wx = ((cx % nx) + nx) % nx, wy = ((cy % ny) + ny) % ny;
      const px = cx + 0.15 + 0.7 * hash2(wx, wy, seed), py = cy + 0.15 + 0.7 * hash2(wy, wx, seed + 9);
      const d = Math.hypot(x - px, (y - py) * 1.35);
      if (d < d1) { d2 = d1; d1 = d; id = wx * 131 + wy; } else if (d < d2) d2 = d;
    }
  return { e: d2 - d1, id };
}
function genTimber() { // vertical board-and-batten larch, weathered
  return genSet(512, (x, y, u, v) => {
    const bu = u * 8, bi = Math.floor(bu), f = bu - bi;
    const groove = smoothstep(0, 0.06, f) * smoothstep(1, 0.94, f);
    const tint = 0.78 + 0.4 * hash2(bi, 3, 21);
    const grain = 0.5 + 0.5 * Math.sin(Math.PI * 2 * (u * 96 + 3 * tfbm(u, v, 4, 3, 71 + bi)));
    const n = tfbm(u, v, 16, 3, 77), age = 0.85 + 0.15 * tfbm(u, v, 2, 3, 79);
    const k = tint * age * (0.8 + 0.12 * grain + 0.08 * n) * (0.55 + 0.45 * groove);
    return { a: [0.42 * k, 0.27 * k, 0.16 * k], h: clamp(groove * (0.6 + 0.25 * grain + 0.15 * n), 0, 1), r: 0.78 + 0.15 * (1 - groove) };
  });
}
function genStone() { // dry-laid fieldstone with recessed mortar
  return genSet(512, (x, y, u, v) => {
    const { e, id } = tVoronoi(u, v, 7, 9, 5);
    const mortar = 1 - smoothstep(0.04, 0.12, e);
    const n = tfbm(u, v, 16, 4, 91);
    const g = 0.42 + 0.22 * hash2(id, 1, 3) + 0.08 * n, warm = hash2(id, 2, 4) * 0.08;
    const st = [g + warm, g + warm * 0.6, g - warm * 0.2], mo = [0.62, 0.6, 0.57];
    return { a: st.map((c, i) => lerp(c, mo[i], mortar)), h: clamp(Math.sqrt(smoothstep(0.02, 0.3, e)) * 0.75 + 0.15 * n, 0, 1), r: 0.82 + 0.12 * mortar };
  });
}
function genSlate() { // staggered slate shingles
  return genSet(256, (x, y, u, v) => {
    const rv = v * 10, ri = Math.floor(rv), fv = rv - ri;
    const cu = u * 6 + (ri % 2) * 0.5, ci = Math.floor(cu), fu = cu - ci;
    const id = hash2(((ci % 6) + 6) % 6, ri, 33);
    const gap = smoothstep(0, 0.04, fu) * smoothstep(1, 0.96, fu);
    const n = tfbm(u, v, 8, 3, 35);
    const g = (0.2 + 0.07 * id + 0.03 * n) * (0.7 + 0.3 * gap);
    return { a: [g * 0.92, g * 0.97, g * 1.08], h: clamp((0.25 + 0.6 * fv) * gap + 0.1 * n, 0, 1), r: 0.5 + 0.2 * (1 - id) };
  });
}
function genAsphalt() { // heated asphalt: dark aggregate, wet melt patches
  return genSet(512, (x, y, u, v) => {
    const n = tfbm(u, v, 32, 3, 51), wet = smoothstep(0.05, 0.3, tfbm(u, v, 4, 4, 53));
    const grit = hash2(x, y, 55), stone = grit > 0.93 ? (0.12 * (grit - 0.93)) / 0.07 : 0;
    const g = (0.14 + 0.03 * n + stone) * (1 - 0.35 * wet);
    return { a: [g, g, g * 1.04], h: clamp(0.5 + 0.3 * n + stone * 2, 0, 1), r: lerp(0.78, 0.3, wet) };
  });
}
function genCobble() { // granite setts with snow in the joints
  return genSet(512, (x, y, u, v) => {
    const rv = v * 12, ri = Math.floor(rv), fv = rv - ri;
    const cu = u * 12 + (ri % 2) * 0.5, ci = Math.floor(cu), fu = cu - ci;
    const wi = ((ci % 12) + 12) % 12, id = hash2(wi, ri, 61);
    const bx = (fu - 0.5) * 2, by = (fv - 0.5) * 2;
    const r = Math.pow(Math.pow(Math.abs(bx), 4) + Math.pow(Math.abs(by), 4), 0.25);
    const joint = smoothstep(0.78, 0.95, r), n = tfbm(u, v, 24, 3, 63);
    const g = 0.36 + 0.2 * id + 0.05 * n, warm = hash2(wi, ri, 65) * 0.06;
    const st = [g + warm, g + warm * 0.5, g - warm * 0.3 + 0.02], sn = [0.86, 0.88, 0.92];
    return { a: st.map((c, i) => lerp(c, sn[i], joint * 0.85)), h: clamp((1 - r * r) * (1 - joint) * 0.8 + 0.1 * n, 0, 1), r: lerp(0.55, 0.9, joint) };
  });
}
function genWindowTex(lit) {
  const c = makeCanvas(64, 96), g = c.getContext("2d");
  const gr = g.createLinearGradient(0, 0, 0, 96);
  if (lit) {
    gr.addColorStop(0, "#ffd9a0"); gr.addColorStop(1, "#ff9a48");
    g.fillStyle = gr; g.fillRect(0, 0, 64, 96);
    g.fillStyle = "rgba(120,50,20,0.75)"; g.fillRect(4, 4, 11, 88); g.fillRect(49, 4, 11, 88);
    g.fillStyle = "rgba(255,244,210,0.95)"; g.beginPath(); g.arc(32, 26, 5, 0, 7); g.fill();
  } else {
    gr.addColorStop(0, "#4a5a6c"); gr.addColorStop(1, "#121821");
    g.fillStyle = gr; g.fillRect(0, 0, 64, 96);
    g.fillStyle = "rgba(255,255,255,0.16)"; g.beginPath(); g.moveTo(8, 96); g.lineTo(38, 0); g.lineTo(50, 0); g.lineTo(20, 96); g.fill();
  }
  g.fillStyle = "#24160c";
  g.fillRect(0, 0, 64, 4); g.fillRect(0, 92, 64, 4); g.fillRect(0, 0, 4, 96); g.fillRect(60, 0, 4, 96); g.fillRect(30, 0, 4, 96); g.fillRect(0, 38, 64, 4);
  return c;
}
function genGlassWallTex() {
  const c = makeCanvas(256, 256), g = c.getContext("2d");
  const gr = g.createLinearGradient(0, 0, 0, 256);
  gr.addColorStop(0, "#5a4a3c"); gr.addColorStop(0.55, "#c98a4e"); gr.addColorStop(1, "#ffcf8a");
  g.fillStyle = gr; g.fillRect(0, 0, 256, 256);
  for (let i = 0; i < 3; i++) { // pendant lamps inside
    const x = 50 + i * 78, rg = g.createRadialGradient(x, 70, 0, x, 70, 26);
    rg.addColorStop(0, "rgba(255,240,200,1)"); rg.addColorStop(1, "rgba(255,200,120,0)");
    g.fillStyle = rg; g.fillRect(x - 26, 44, 52, 52);
  }
  g.fillStyle = "rgba(255,255,255,0.12)"; g.beginPath(); g.moveTo(30, 256); g.lineTo(150, 0); g.lineTo(175, 0); g.lineTo(55, 256); g.fill();
  g.fillStyle = "#2a1a10"; g.fillRect(0, 0, 256, 8); g.fillRect(0, 248, 256, 8); g.fillRect(0, 0, 8, 256); g.fillRect(248, 0, 8, 256); g.fillRect(0, 74, 256, 6);
  return c;
}
function genClockTex() {
  const c = makeCanvas(256, 256), g = c.getContext("2d");
  g.fillStyle = "#2a2622"; g.fillRect(0, 0, 256, 256);
  g.fillStyle = "#f3ead6"; g.beginPath(); g.arc(128, 128, 122, 0, 7); g.fill();
  g.strokeStyle = "#1a1a1a"; g.lineWidth = 6; g.beginPath(); g.arc(128, 128, 116, 0, 7); g.stroke();
  g.fillStyle = "#1a1a1a"; g.font = "bold 24px Georgia, serif"; g.textAlign = "center"; g.textBaseline = "middle";
  ["XII", "I", "II", "III", "IIII", "V", "VI", "VII", "VIII", "IX", "X", "XI"].forEach((t, i) => {
    const a = (i / 12) * Math.PI * 2;
    g.save(); g.translate(128 + Math.sin(a) * 88, 128 - Math.cos(a) * 88); g.rotate(a); g.fillText(t, 0, 0); g.restore();
  });
  for (let i = 0; i < 60; i++) {
    const a = (i / 60) * Math.PI * 2, r0 = i % 5 === 0 ? 102 : 107;
    g.lineWidth = i % 5 === 0 ? 4 : 2;
    g.beginPath(); g.moveTo(128 + Math.sin(a) * r0, 128 - Math.cos(a) * r0); g.lineTo(128 + Math.sin(a) * 113, 128 - Math.cos(a) * 113); g.stroke();
  }
  return c;
}
function genBusSign() {
  const c = makeCanvas(512, 64), g = c.getContext("2d");
  g.fillStyle = "#14365c"; g.fillRect(0, 0, 512, 64);
  g.fillStyle = "#ffffff"; g.beginPath(); g.moveTo(14, 50); g.lineTo(34, 16); g.lineTo(46, 34); g.lineTo(54, 24); g.lineTo(70, 50); g.fill();
  g.font = "bold 30px Helvetica, Arial, sans-serif"; g.textBaseline = "middle"; g.fillText("ALPINE VILLAGE SHUTTLE", 86, 34);
  return c;
}

/* ---------------- village + interior textures ---------------- */
function genStucco() { // hand-troweled lime plaster, tinted per building through vertex colors
  return genSet(256, (x, y, u, v) => {
    const n = tfbm(u, v, 8, 4, 141), m = tfbm(u, v, 32, 3, 143), trowel = 0.5 + 0.5 * Math.sin((u * 3 + v * 2 + n * 1.5) * Math.PI * 2);
    const g = 0.88 + 0.06 * n + 0.03 * m - 0.02 * trowel;
    return { a: [g, g * 0.99, g * 0.97], h: clamp(0.5 + 0.25 * n + 0.15 * m + 0.05 * trowel, 0, 1), r: 0.9 };
  });
}
function genFlagstone() { // heated flagstones: big irregular slabs, wet sheen, no snow
  return genSet(512, (x, y, u, v) => {
    const { e, id } = tVoronoi(u, v, 4, 3, 151);
    const joint = 1 - smoothstep(0.02, 0.07, e), n = tfbm(u, v, 16, 4, 153), wet = smoothstep(0.1, 0.4, tfbm(u, v, 4, 3, 157));
    const t = hash2(id, 5, 155), g = (0.36 + 0.2 * t + 0.06 * n) * (1 - 0.22 * wet);
    const warm = hash2(id, 7, 159) * 0.07;
    const c = [g + warm, g + warm * 0.5, g - warm * 0.2];
    return { a: c.map((k) => lerp(k, 0.16, joint)), h: clamp((1 - joint) * (0.7 + 0.2 * n), 0, 1), r: lerp(lerp(0.75, 0.2, wet), 0.95, joint) };
  });
}
function genAwning() {
  const c = makeCanvas(64, 64), g = c.getContext("2d");
  for (let i = 0; i < 8; i++) { g.fillStyle = i % 2 ? "#ffffff" : "#c8c4bc"; g.fillRect(i * 8, 0, 8, 64); }
  return c;
}
function genPlaid() {
  const c = makeCanvas(128, 128), g = c.getContext("2d");
  g.fillStyle = "#d8d8d8"; g.fillRect(0, 0, 128, 128);
  g.globalAlpha = 0.55; g.fillStyle = "#2a2a2a";
  for (let i = 0; i < 4; i++) { g.fillRect(i * 32 + 4, 0, 10, 128); g.fillRect(0, i * 32 + 4, 128, 10); }
  g.globalAlpha = 0.8; g.fillStyle = "#ffffff";
  for (let i = 0; i < 4; i++) { g.fillRect(i * 32 + 22, 0, 2, 128); g.fillRect(0, i * 32 + 22, 128, 2); }
  return c;
}
function genTrailMap() {
  const W = 1024, Hh = 640, c = makeCanvas(W, Hh), g = c.getContext("2d");
  const sky = g.createLinearGradient(0, 0, 0, Hh); sky.addColorStop(0, "#dbe8f4"); sky.addColorStop(1, "#f4f8fc");
  g.fillStyle = sky; g.fillRect(0, 0, W, Hh);
  // plan view: x east → right, z uphill (negative) → top
  const X0 = -900, X1 = 900, Z0 = -1170, Z1 = 1010, PX = 40, PY = 54, PW = W - 80, PH = Hh - 54 - 56;
  const mx = (x) => PX + ((x - X0) / (X1 - X0)) * PW, my = (z) => PY + ((z - Z0) / (Z1 - Z0)) * PH;
  g.fillStyle = "#ffffff"; g.fillRect(PX, PY, PW, PH);
  g.fillStyle = "#2f5a3a"; g.globalAlpha = 0.2; for (let i = 0; i < 700; i++) { const x = PX + ((i * 0.6180339) % 1) * PW, y = PY + PH * 0.3 + ((i * 0.7548777) % 1) * PH * 0.68; g.fillRect(x, y, 3, 5); } g.globalAlpha = 1;
  g.fillStyle = "#e8eef5"; g.beginPath(); g.ellipse(mx(360), my(-930), 84, 60, 0, 0, 7); g.fill(); // the high-alpine cirque
  g.strokeStyle = "#9bb0c6"; g.lineWidth = 1; g.strokeRect(PX, PY, PW, PH);
  const dcol = { green: "#1fa341", blue: "#1f5fe0", black: "#15171a", dbl: "#15171a" };
  g.lineCap = "round"; g.lineJoin = "round";
  for (const r of RUNS) {
    g.strokeStyle = dcol[r.diff]; g.lineWidth = r.groomed ? 3.4 : r.diff === "dbl" ? 3.6 : 2.4; g.setLineDash(r.groomed ? [] : [7, 4]);
    g.beginPath(); r.pts.forEach(([x, z], i) => (i ? g.lineTo(mx(x), my(z)) : g.moveTo(mx(x), my(z)))); g.stroke();
    if (r.diff === "dbl") { g.strokeStyle = "#f2c200"; g.lineWidth = 1.2; g.setLineDash([]); g.beginPath(); r.pts.forEach(([x, z], i) => (i ? g.lineTo(mx(x), my(z)) : g.moveTo(mx(x), my(z)))); g.stroke(); }
  }
  g.setLineDash([]);
  g.lineWidth = 2.2; g.strokeStyle = "#b3202a";
  for (const L of LIFTS) { g.beginPath(); g.moveTo(mx(L.a[0]), my(L.a[1])); g.lineTo(mx(L.b[0]), my(L.b[1])); g.stroke(); g.fillStyle = "#b3202a"; g.beginPath(); g.arc(mx(L.b[0]), my(L.b[1]), 3.6, 0, 7); g.fill(); }
  g.font = "bold 9.5px Helvetica, Arial, sans-serif"; g.textAlign = "center";
  const label = (txt, x, y, col) => { g.lineWidth = 3; g.strokeStyle = "rgba(255,255,255,0.92)"; g.strokeText(txt, x, y); g.fillStyle = col; g.fillText(txt, x, y); };
  RUNS.forEach((r, i) => { const p = r.pts[Math.floor((r.pts.length - 1) * (0.35 + 0.3 * ((i * 37) % 10) / 10))]; label(r.name, mx(p[0]), my(p[1]) - 4 - (i % 3) * 0.1, dcol[r.diff]); });
  g.font = "bold 10px Helvetica, Arial, sans-serif";
  for (const L of LIFTS) label(L.name, mx(L.b[0]), my(L.b[1]) - 9, "#b3202a");
  g.fillStyle = "rgba(20,30,50,0.92)"; g.fillRect(0, 0, W, 40);
  g.fillStyle = "#ffffff"; g.textAlign = "left"; g.font = "bold 24px Helvetica, Arial, sans-serif"; g.fillText("SNOWLI VALLEY · TRAIL MAP", 16, 28);
  g.font = "13px Helvetica, Arial, sans-serif"; g.textAlign = "right"; g.fillText(RUNS.length + " marked runs · " + LIFTS.length + " lifts · solid = groomed corduroy · dashed = natural / ungroomed", W - 16, 26);
  // legend + you-are-here
  g.textAlign = "left"; g.font = "bold 12px Helvetica, Arial, sans-serif";
  [["green", "Green Circle"], ["blue", "Blue Square"], ["black", "Black Diamond"], ["dbl", "Double Black"]].forEach(([d, t], i) => {
    const x = 20 + i * 150, y = Hh - 30;
    g.fillStyle = dcol[d]; if (d === "green") { g.beginPath(); g.arc(x + 8, y, 8, 0, 7); g.fill(); } else if (d === "blue") g.fillRect(x, y - 8, 16, 16);
    else { const dm = (cx) => { g.beginPath(); g.moveTo(cx, y - 9); g.lineTo(cx + 9, y); g.lineTo(cx, y + 9); g.lineTo(cx - 9, y); g.fill(); }; dm(x + 9); if (d === "dbl") dm(x + 24); }
    g.fillStyle = "#14202c"; g.fillText(t, x + (d === "dbl" ? 40 : 26), y + 4);
  });
  g.fillStyle = "#c0392b"; g.beginPath(); g.arc(mx(20), my(990), 7, 0, 7); g.fill(); g.fillStyle = "#14202c"; g.font = "bold 12px Helvetica"; g.fillText("YOU ARE HERE · VILLAGE", mx(20) + 12, my(990) + 4);
  return c;
}
const LABELS = ["Soup & Chili", "Wood-Fired Pizza", "Grill · Burgers", "Grab & Go", "Cashier", "Condiments · Napkins · Utensils", "Hot Cocoa · Coffee · Espresso", "Gear Cubbies", "Ski & Board", "Bäckerei", "Café", "Fondue Stube", "Gallery", "Outfitters", "Chocolatier", "Rentals", "Apotheke", "Books", "Wine Bar", "Fudge Co.", "Pharmacy", "Boutique", "Pizzeria", "Gelato", "Tavern", "Kitchen", "Jeweler", "Toy Shop", "Coffee", "Spa", "Deli", "Optics",
  "Village Plaza", "Grand Hotel", "Parking", "Lifts", "Creekside Walk", "Bridge Street", "Gore Creek Dr", "Clock Tower", "Shuttle Stop", "Trail Map", "Reception", "Ski Valet", "Après Bar", "Lounge", "Dining", "Boot Room", "The Grand Hotel", "Mountain Lodge", "Ski Beach", "Umbrella Bar", "Snowli Valley Lodge", "Snowli Valley Base Plaza", "201", "202", "301", "302", "Matterhorn Fondue & Alpine Steakhouse", "Wasatch Powder Works", "Tuning Lab", "Boot Fitting", "Fireside Lounge", "Ski & Boot", "Snowli Valley Gondola", "Eagle Express", "Summit Express", "Load Here", "Unload Here", "Lift Ops", "11,500 FT", "Ski Patrol", "Summit Hut", "Servery", "Restrooms", "Soup & Chili", "Avalanche Danger", "Area Boundary", "Hot Cocoa", "Espresso", "203", "204", "205", "206", "303", "304", "Penthouse 400", "Skyview Lounge", "Finnish Sauna", "Steam Room", "Swim-Through Pool", "Wine Cellar"];
function genLabelAtlas() {
  const rowH = 48, c = makeCanvas(512, rowH * LABELS.length), g = c.getContext("2d");
  LABELS.forEach((t, i) => {
    const y = i * rowH;
    const gr = g.createLinearGradient(0, y, 0, y + rowH); gr.addColorStop(0, "#3d2614"); gr.addColorStop(1, "#2a190c");
    g.fillStyle = gr; g.fillRect(0, y, 512, rowH);
    g.strokeStyle = "#c9a052"; g.lineWidth = 3; g.strokeRect(6, y + 5, 500, rowH - 10);
    g.fillStyle = "#e8c878"; let fs = 30; g.font = `bold ${fs}px Georgia, 'Times New Roman', serif`; g.textAlign = "center"; g.textBaseline = "middle"; while (g.measureText(t).width > 460 && fs > 12) { fs--; g.font = `bold ${fs}px Georgia, 'Times New Roman', serif`; } g.fillText(t, 256, y + rowH / 2 + 2);
  });
  return { canvas: c, labels: LABELS };
}
function genTiles() { // polished limestone floor tiles
  return genSet(256, (x, y, u, v) => {
    const tu = u * 2, tv = v * 2, iu = Math.floor(tu), iv = Math.floor(tv), fu = tu - iu, fv = tv - iv;
    const grout = Math.min(fu, 1 - fu, fv, 1 - fv) < 0.012 ? 1 : 0, id = hash2(iu % 2, iv % 2, 171), n = tfbm(u, v, 8, 4, 173);
    const g = 0.72 + 0.08 * id + 0.06 * n;
    return { a: grout ? [0.45, 0.43, 0.4] : [g, g * 0.96, g * 0.9], h: grout ? 0.3 : 0.6, r: grout ? 0.9 : 0.18 + 0.1 * n };
  });
}
function genPlanks() { // wide oak floorboards
  return genSet(512, (x, y, u, v) => {
    const rows = 6, rv = v * rows, ri = Math.floor(rv), fv = rv - ri, off = hash2(ri, 1, 181), lu = (u + off) * 2, li = Math.floor(lu), fu = lu - li;
    const seam = fv < 0.03 || fu < 0.006 ? 1 : 0, tint = 0.8 + 0.35 * hash2(ri, li, 183);
    const grain = 0.5 + 0.5 * Math.sin(Math.PI * 2 * (v * 60 + 2.5 * tfbm(u, v, 4, 3, 185)));
    const k = tint * (0.82 + 0.12 * grain) * (seam ? 0.55 : 1);
    return { a: [0.5 * k, 0.33 * k, 0.19 * k], h: seam ? 0.2 : 0.55 + 0.1 * grain, r: 0.45 + 0.2 * grain };
  });
}
function genPanels() { // raised wood paneling
  return genSet(256, (x, y, u, v) => {
    const pu = (u * 2) % 1, pv = (v * 2) % 1, edge = Math.min(pu, 1 - pu, pv, 1 - pv);
    const bevel = smoothstep(0.04, 0.1, edge), grain = 0.5 + 0.5 * Math.sin(Math.PI * 2 * (u * 40 + 2 * tfbm(u, v, 4, 3, 191)));
    const k = (0.75 + 0.1 * grain) * (0.75 + 0.25 * bevel);
    return { a: [0.42 * k, 0.25 * k, 0.13 * k], h: 0.3 + 0.5 * bevel, r: 0.5 };
  });
}
function genRug(seed) { // hand-woven kilim
  const c = makeCanvas(256, 320), g = c.getContext("2d");
  const pals = [["#7a1e22", "#d8b46a", "#1e2f4a", "#efe6d2"], ["#2a3a5a", "#c8573a", "#e8d8b0", "#3a5a3a"], ["#5a2a1a", "#e0b070", "#2a4a4a", "#f0e8d8"]][seed % 3];
  g.fillStyle = pals[0]; g.fillRect(0, 0, 256, 320);
  g.fillStyle = pals[3]; g.fillRect(14, 14, 228, 292);
  g.fillStyle = pals[0]; g.fillRect(24, 24, 208, 272);
  for (let i = 0; i < 6; i++) { const y = 46 + i * 44; g.fillStyle = pals[1 + (i % 2)]; g.beginPath(); g.moveTo(128, y - 18); g.lineTo(196, y + 4); g.lineTo(128, y + 26); g.lineTo(60, y + 4); g.fill(); g.fillStyle = pals[3]; g.beginPath(); g.moveTo(128, y - 6); g.lineTo(160, y + 4); g.lineTo(128, y + 14); g.lineTo(96, y + 4); g.fill(); }
  g.strokeStyle = pals[1]; g.lineWidth = 4; for (let y = 30; y < 300; y += 12) { g.beginPath(); g.moveTo(30, y); g.lineTo(38, y + 6); g.lineTo(30, y + 12); g.stroke(); g.beginPath(); g.moveTo(226, y); g.lineTo(218, y + 6); g.lineTo(226, y + 12); g.stroke(); }
  const d = g.getImageData(0, 0, 256, 320); for (let i = 0; i < d.data.length; i += 4) { const n = (Math.random() - 0.5) * 22; d.data[i] += n; d.data[i + 1] += n; d.data[i + 2] += n; } g.putImageData(d, 0, 0);
  return c;
}
function genPoster(i) { // vintage-style ski posters (original art)
  const c = makeCanvas(256, 360), g = c.getContext("2d");
  const pal = [["#f2c14e", "#2b4c7e", "#e8ecef", "#c0392b"], ["#e86f51", "#1d3557", "#f1faee", "#2a9d8f"], ["#7fb7be", "#3d405b", "#f4f1de", "#e07a5f"], ["#f4a261", "#264653", "#fefae0", "#e76f51"], ["#a8dadc", "#1d3557", "#f1faee", "#e63946"], ["#e9c46a", "#2a2a2a", "#fdf6e3", "#287271"]][i % 6];
  const sky = g.createLinearGradient(0, 0, 0, 260); sky.addColorStop(0, pal[0]); sky.addColorStop(1, pal[2]);
  g.fillStyle = sky; g.fillRect(0, 0, 256, 360);
  g.fillStyle = pal[1]; g.beginPath(); g.moveTo(0, 230); g.lineTo(70 + i * 7, 90); g.lineTo(120, 150); g.lineTo(180 - i * 5, 70); g.lineTo(256, 200); g.lineTo(256, 360); g.lineTo(0, 360); g.fill();
  g.fillStyle = pal[2]; g.beginPath(); g.moveTo(70 + i * 7, 90); g.lineTo(95 + i * 7, 135); g.lineTo(55 + i * 7, 120); g.fill(); g.beginPath(); g.moveTo(180 - i * 5, 70); g.lineTo(210 - i * 5, 125); g.lineTo(160 - i * 5, 110); g.fill();
  g.fillStyle = pal[3]; g.beginPath(); g.arc(200, 60, 22, 0, 7); g.fill();
  g.save(); g.translate(128, 235); g.rotate(-0.35); g.fillStyle = "#111"; // stylized skier silhouette
  g.beginPath(); g.ellipse(0, -30, 9, 18, 0.3, 0, 7); g.fill(); g.beginPath(); g.arc(6, -54, 8, 0, 7); g.fill();
  g.fillRect(-14, -14, 8, 30); g.fillRect(4, -14, 8, 30); g.fillRect(-46, 16, 92, 4); g.restore();
  g.fillStyle = pal[2]; g.fillRect(0, 290, 256, 70);
  g.fillStyle = pal[1]; g.font = "bold 28px Georgia, serif"; g.textAlign = "center"; g.fillText(["SNOWLI VALLEY", "POWDER DAYS", "SKI THE PEAKS", "WINTER 1938", "HIGH COUNTRY", "SNOW & SUN"][i % 6], 128, 330);
  g.font = "13px Georgia, serif"; g.fillText("SNOWLI VALLEY SKI RESORT", 128, 350);
  return c;
}
function genViewTex() { // daylight view through the windows
  const c = makeCanvas(512, 384), g = c.getContext("2d");
  const sky = g.createLinearGradient(0, 0, 0, 260); sky.addColorStop(0, "#5f95c9"); sky.addColorStop(1, "#d8e6f2");
  g.fillStyle = sky; g.fillRect(0, 0, 512, 384);
  g.fillStyle = "#eef3f8"; g.beginPath(); g.moveTo(0, 250); g.lineTo(110, 110); g.lineTo(180, 170); g.lineTo(290, 60); g.lineTo(380, 150); g.lineTo(512, 90); g.lineTo(512, 384); g.lineTo(0, 384); g.fill();
  g.fillStyle = "#b8c8d8"; g.beginPath(); g.moveTo(290, 60); g.lineTo(330, 170); g.lineTo(270, 220); g.fill();
  g.fillStyle = "#ffffff"; g.fillRect(0, 300, 512, 84);
  for (let i = 0; i < 40; i++) { const x = Math.random() * 512, y = 240 + Math.random() * 80, s = 10 + Math.random() * 22; g.fillStyle = "#24402e"; g.beginPath(); g.moveTo(x, y - s * 2); g.lineTo(x + s * 0.6, y); g.lineTo(x - s * 0.6, y); g.fill(); g.fillStyle = "#f4f8fb"; g.beginPath(); g.moveTo(x, y - s * 2); g.lineTo(x + s * 0.25, y - s * 1.2); g.lineTo(x - s * 0.25, y - s * 1.2); g.fill(); }
  return c;
}


/* ============================== HUD pieces: glass styles, trail map ============================== */
const GOLD = "#e8c06a";
const glass = { background: "linear-gradient(160deg, rgba(22,28,38,0.72), rgba(12,16,24,0.78))", border: "1px solid rgba(232,192,106,0.45)", backdropFilter: "blur(12px)", WebkitBackdropFilter: "blur(12px)", boxShadow: "0 8px 30px rgba(0,0,0,0.35)", color: "#f4efe4" };
const DIFF = { green: { c: "#2e9e4f", n: "Green Circle" }, blue: { c: "#3b82f6", n: "Blue Square" }, black: { c: "#e8e8e8", n: "Black Diamond" }, dbl: { c: "#ff4d4d", n: "Double Black" } };
function drawDiffIcon(g, diff, x, y, r) {
  g.save(); g.translate(x, y); g.lineWidth = Math.max(1.5, r * 0.18);
  const dia = (ox) => { g.beginPath(); g.moveTo(ox, -r); g.lineTo(ox + r, 0); g.lineTo(ox, r); g.lineTo(ox - r, 0); g.closePath(); g.fillStyle = "#15181f"; g.fill(); g.strokeStyle = "#fff"; g.stroke(); };
  if (diff === "green") { g.beginPath(); g.arc(0, 0, r, 0, 7); g.fillStyle = "#2e9e4f"; g.fill(); g.strokeStyle = "#fff"; g.stroke(); }
  else if (diff === "blue") { g.fillStyle = "#2f6fd8"; g.fillRect(-r * 0.85, -r * 0.85, r * 1.7, r * 1.7); g.strokeStyle = "#fff"; g.strokeRect(-r * 0.85, -r * 0.85, r * 1.7, r * 1.7); }
  else if (diff === "black") dia(0);
  else { dia(-r * 0.62); dia(r * 0.62); }
  g.restore();
}
const MAP_W = 620, MAP_H = 940;
function TrailMapOverlay({ api, onClose }) {
  const cvRef = useRef(null), hover = useRef(null);
  const [tip, setTip] = useState(null);
  const data = useRef(null);
  useEffect(() => {
    const md = api.current.mapData(); if (!md) return;
    const S = 2, XA = -800, XB = 840, ZA = -1200, ZB = 1200, FR = 12;
    const L = md.lodges;
    const lm = [
      { id: "summit", n: "Summit Station", ft: 11500, x: L[0].x, z: L[0].z, ic: "▲" },
      { id: "chutes", n: "Peruvian Cirque Chutes", ft: 11200, x: 352, z: -1150, ic: "◆" },
      { id: "bowl", n: "Mineral Basin Bowl", ft: 10800, x: 0, z: 0, ic: "❄" },
      { id: "mid", n: "Mid-Mountain Lodge", ft: 9200, x: L[1].x, z: L[1].z, ic: "⌂" },
      { id: "patrol", n: "Ski Patrol Outpost", ft: 8900, x: md.patrol.x, z: md.patrol.z, ic: "✚" },
      { id: "bunny", n: "Bunny Hill Meadow", ft: 8100, x: -192, z: 886, ic: "☺" },
      { id: "base", n: "Base Plaza", ft: 7850, x: -20, z: 949, ic: "●" },
      { id: "hotel", n: "Luxury Hotel Lobby", ft: null, x: -23, z: 972, ic: "★" },
      { id: "shop", n: "Wasatch Powder Works", ft: null, x: md.shopPos ? md.shopPos.x : 20, z: md.shopPos ? md.shopPos.z : 1014, ic: "⛷" },
      { id: "court", n: "Grand Hotel Courtyard", ft: null, x: -100, z: 1070, ic: "✦" },
      { id: "skyview", n: "Skyview Lounge", ft: null, x: -88, z: 1050, ic: "☆" },
      { id: "spa", n: "Spa & Swim-Through Pool", ft: null, x: -106, z: 1090, ic: "≋" },
      { id: "penthouse", n: "Penthouse 400", ft: null, x: -96, z: 1090, ic: "♛" },
      { id: "steak", n: "Matterhorn Fondue & Alpine Steakhouse", ft: null, x: md.restPos ? md.restPos.x : 78, z: md.restPos ? md.restPos.z : 990, ic: "♨" },
      { id: "piano", n: "Main Lodge · Clavinova Piano", ft: null, x: md.pianoPos ? md.pianoPos.x : 30, z: md.pianoPos ? md.pianoPos.z : 1010, ic: "♪" },
    ];
    const bowl = RUNS.find((r) => r.name === "Mineral Basin Bowl"); if (bowl) { lm[2].x = bowl.pts[1][0]; lm[2].z = bowl.pts[1][1]; }
    /* ---- painted oblique panorama: terrain is drawn far-to-near as shaded quads, forest as hand-stamped conifers, trails as cleared snow ---- */
    const GW = 210, GH = 300, cx = (XB - XA) / GW, cz = (ZB - ZA) / GH;
    const hv = new Float32Array((GW + 1) * (GH + 1));
    for (let j = 0; j <= GH; j++) for (let i = 0; i <= GW; i++) hv[j * (GW + 1) + i] = md.sampleHeight(XA + i * cx, ZA + j * cz);
    let hmin = 1e9, hmax = -1e9; for (const v of hv) { if (v < hmin) hmin = v; if (v > hmax) hmax = v; }
    const sc = (MAP_W - FR * 2) / (XB - XA), KY = 0.5, KH = 1.05;
    const raw = (x, z, h) => [(x - XA) * sc, (z - ZA) * sc * KY - (h - hmin) * sc * KH];
    let sMin = 1e9, sMax = -1e9;
    const vx = new Float32Array(hv.length), vy = new Float32Array(hv.length);
    for (let j = 0; j <= GH; j++) for (let i = 0; i <= GW; i++) { const k = j * (GW + 1) + i, p = raw(XA + i * cx, ZA + j * cz, hv[k]); vx[k] = p[0]; vy[k] = p[1]; if (p[1] < sMin) sMin = p[1]; if (p[1] > sMax) sMax = p[1]; }
    const TOP = 96, BOT = MAP_H - FR - 2, fit = (BOT - TOP) / (sMax - sMin);
    for (let k = 0; k < vx.length; k++) { vx[k] += FR; vy[k] = TOP + (vy[k] - sMin) * fit; }
    const P = (x, z, h) => { if (h === undefined) h = md.sampleHeight(x, z); const p = raw(x, z, h); return [p[0] + FR, TOP + (p[1] - sMin) * fit]; };
    // trail / open-slope mask on the terrain grid (1 = cleared snow, trees removed)
    const mask = new Float32Array(GW * GH), gl = new Float32Array(GW * GH);
    const stamp = (x, z, R, glade) => {
      const i0 = Math.max(0, Math.floor((x - R - XA) / cx)), i1 = Math.min(GW - 1, Math.ceil((x + R - XA) / cx)), j0 = Math.max(0, Math.floor((z - R - ZA) / cz)), j1 = Math.min(GH - 1, Math.ceil((z + R - ZA) / cz));
      for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
        const d = Math.hypot(XA + (i + 0.5) * cx - x, ZA + (j + 0.5) * cz - z), v = (1 - smoothstep(R * 0.72, R * 1.08, d)) * (glade ? 0.55 : 1);
        if (v > mask[j * GW + i]) mask[j * GW + i] = v;
      }
    };
    const dense = new Map();
    for (const r of RUNS) {
      const pts = [];
      for (let q = 0; q < r.pts.length - 1; q++) {
        const a = r.pts[q], b = r.pts[q + 1], n = Math.max(1, Math.ceil(Math.hypot(b[0] - a[0], b[1] - a[1]) / 8));
        for (let u = 0; u < n; u++) pts.push([lerp(a[0], b[0], u / n), lerp(a[1], b[1], u / n)]);
      }
      pts.push(r.pts[r.pts.length - 1]); dense.set(r, pts);
      for (const p of pts) stamp(p[0], p[1], Math.max(r.hw * 1.05, 9), r.kind === "glade");
    }
    for (const o of OPEN_RUNS) for (let a = 0; a < 40; a++) stamp(o.x + Math.cos(a) * o.r * 0.5 * (a / 40), o.z + Math.sin(a) * o.r * 0.5 * (a / 40), o.r * 0.5, false);
    // palette helpers
    const mix3 = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
    const ramp = (s, c0, c1, c2) => (s < 0.5 ? mix3(c0, c1, s * 2) : mix3(c1, c2, (s - 0.5) * 2));
    const SNOW = [[104, 128, 180], [214, 226, 242], [255, 249, 235]], ROCK = [[58, 54, 70], [126, 108, 94], [212, 186, 150]], FOR = [[8, 32, 26], [24, 66, 40], [72, 120, 56]];
    const css = (c, a) => `rgb(${c[0] | 0},${c[1] | 0},${c[2] | 0})`;
    const rng = mulberry32(4242);
    const Lx = -0.55, Ly = 0.6, Lz = 0.58, Ll = Math.hypot(Lx, Ly, Lz);
    // offscreen painting surface
    const off = document.createElement("canvas"); off.width = MAP_W * S; off.height = MAP_H * S;
    const g = off.getContext("2d"); g.scale(S, S);
    const sk = g.createLinearGradient(0, 0, 0, 330); sk.addColorStop(0, "#2c63b2"); sk.addColorStop(0.55, "#7fb0dc"); sk.addColorStop(1, "#dcebf4");
    g.fillStyle = sk; g.fillRect(0, 0, MAP_W, MAP_H);
    const cloud = (x, y, w) => { for (let q = 0; q < 6; q++) { const ex = x + (q - 2.5) * w * 0.2, ey = y - Math.sin(q * 1.7) * w * 0.05, rw = w * (0.18 + 0.08 * Math.sin(q * 2.3 + x)); g.fillStyle = "rgba(240,246,252,0.9)"; g.beginPath(); g.ellipse(ex, ey, rw, rw * 0.42, 0, 0, 7); g.fill(); g.fillStyle = "rgba(150,176,212,0.35)"; g.beginPath(); g.ellipse(ex, ey + rw * 0.2, rw * 0.9, rw * 0.2, 0, 0, 7); g.fill(); } };
    cloud(120, 150, 150); cloud(480, 120, 170); cloud(330, 190, 120); cloud(560, 210, 100); cloud(40, 230, 110);
    // sprites that must be hidden by nearer ridges: run centre-lines and village houses, bucketed by terrain row
    const rows = Array.from({ length: GH }, () => []);
    const rowOf = (z) => clamp(Math.floor((z - ZA) / cz), 0, GH - 1);
    const rsp = new Map();
    for (const r of RUNS) {
      const dp = dense.get(r), sp = dp.map((p) => P(p[0], p[1])); rsp.set(r, sp);
      const col = r.diff === "black" ? "#20242c" : r.diff === "dbl" ? "#b01818" : DIFF[r.diff].c;
      for (let q = 0; q < dp.length - 1; q += 1) {
        if (!r.groomed && (q % 4) > 1) continue;
        rows[rowOf((dp[q][1] + dp[q + 1][1]) / 2)].push(() => { g.beginPath(); g.moveTo(sp[q][0], sp[q][1]); g.lineTo(sp[q + 1][0], sp[q + 1][1]); g.strokeStyle = "rgba(255,255,255,0.55)"; g.lineWidth = 3.4; g.lineCap = "round"; g.stroke(); g.strokeStyle = col; g.globalAlpha = 0.85; g.lineWidth = r.groomed ? 1.7 : 1.3; g.stroke(); g.globalAlpha = 1; });
      }
    }
    // little alpine village around the base plaza
    for (let n = 0, tries = 0; n < 58 && tries < 600; tries++) {
      const x = -150 + rng() * 260, z = 972 + rng() * 170;
      if (x > -58 && x < -2 && z < 992) continue;
      const hh = md.sampleHeight(x, z), p = P(x, z, hh), w = 7 + rng() * 5, ht = 5 + rng() * 4, wall = [[232, 214, 176], [206, 170, 120], [236, 230, 214], [190, 120, 86]][(rng() * 4) | 0], roof = [[122, 44, 38], [86, 58, 44], [56, 66, 82]][(rng() * 3) | 0]; n++;
      rows[rowOf(z)].push(() => {
        g.fillStyle = css(wall); g.fillRect(p[0] - w / 2, p[1] - ht, w, ht); g.fillStyle = "rgba(40,30,30,0.28)"; g.fillRect(p[0] + w * 0.15, p[1] - ht, w * 0.35, ht);
        g.fillStyle = css(roof); g.beginPath(); g.moveTo(p[0] - w / 2 - 1.2, p[1] - ht); g.lineTo(p[0] + w / 2 + 1.2, p[1] - ht); g.lineTo(p[0], p[1] - ht - 4.6); g.closePath(); g.fill();
        g.fillStyle = "rgba(255,255,255,0.8)"; g.beginPath(); g.moveTo(p[0] - w * 0.2, p[1] - ht - 2.7); g.lineTo(p[0] + w * 0.2, p[1] - ht - 2.7); g.lineTo(p[0], p[1] - ht - 4.4); g.closePath(); g.fill();
      });
    }
    for (let j = 0; j < GH; j++) {
      const trees = [];
      for (let i = 0; i < GW; i++) {
        const k00 = j * (GW + 1) + i, k10 = k00 + 1, k01 = k00 + GW + 1, k11 = k01 + 1;
        const h = (hv[k00] + hv[k10] + hv[k01] + hv[k11]) / 4;
        const hx = (hv[k10] + hv[k11] - hv[k00] - hv[k01]) / (2 * cx), hz = (hv[k01] + hv[k11] - hv[k00] - hv[k10]) / (2 * cz);
        const nl = Math.hypot(hx, 1, hz), ny = 1 / nl, lam = (-hx * Lx + Ly - hz * Lz) / nl / Ll;
        const nz = ((Math.sin(i * 12.9898 + j * 78.233) * 43758.5453) % 1 + 1) % 1;
        const s = clamp((lam - 0.05) / 0.8 + (nz - 0.5) * 0.10, 0, 1);
        const m = mask[j * GW + i], ft = md.elevFt(h);
        const wx = XA + (i + 0.5) * cx, wz = ZA + (j + 0.5) * cz;
        let col = ramp(s, SNOW[0], SNOW[1], SNOW[2]);
        const rockK = smoothstep(0.80, 0.64, ny) * (1 - m * 0.88) * (0.82 + 0.18 * nz);
        if (rockK > 0.01) col = mix3(col, ramp(clamp(s + (nz - 0.5) * 0.25, 0, 1), ROCK[0], ROCK[1], ROCK[2]), rockK);
        const dens = smoothstep(10600, 9650, ft) * smoothstep(0.80, 0.90, ny) * (1 - m);
        if (dens > 0.02) col = mix3(col, ramp(s, FOR[0], FOR[1], FOR[2]), clamp(dens * 1.05, 0, 1));
        else if (m > 0.6 && ft < 10000) col = mix3(col, [255, 252, 244], 0.25);
        g.fillStyle = g.strokeStyle = css(col); g.lineWidth = 0.8;
        g.beginPath(); g.moveTo(vx[k00], vy[k00]); g.lineTo(vx[k10], vy[k10]); g.lineTo(vx[k11], vy[k11]); g.lineTo(vx[k01], vy[k01]); g.closePath(); g.fill(); g.stroke();
        if (dens > 0.25 && rng() < dens * 0.95) {
          const u = rng(), v = rng(), bx = (vx[k00] * (1 - u) + vx[k10] * u) * (1 - v) + (vx[k01] * (1 - u) + vx[k11] * u) * v, by = (vy[k00] * (1 - u) + vy[k10] * u) * (1 - v) + (vy[k01] * (1 - u) + vy[k11] * u) * v;
          trees.push([bx, by, 3.2 + rng() * 1.8, 6.2 + rng() * 3.6, s, ft]);
        }
      }
      for (const t of trees) {
        const [bx, by, tw, th, s, ft] = t, k = 0.78 + 0.42 * (j / GH);
        const w = tw * k, hgt = th * k, sh = 0.35 + 0.65 * s;
        g.fillStyle = css([18 + 36 * sh, 58 + 62 * sh, 36 + 30 * sh]); g.beginPath(); g.moveTo(bx - w / 2, by); g.lineTo(bx, by); g.lineTo(bx, by - hgt); g.closePath(); g.fill();
        g.fillStyle = css([8 + 16 * sh, 34 + 34 * sh, 24 + 16 * sh]); g.beginPath(); g.moveTo(bx, by); g.lineTo(bx + w / 2, by); g.lineTo(bx, by - hgt); g.closePath(); g.fill();
        if (ft > 9300) { g.fillStyle = "rgba(255,255,255,0.75)"; g.beginPath(); g.moveTo(bx - w * 0.2, by - hgt * 0.74); g.lineTo(bx + w * 0.2, by - hgt * 0.74); g.lineTo(bx, by - hgt); g.closePath(); g.fill(); }
      }
      for (const f of rows[j]) f();
    }
    // paper grain
    for (let n = 0; n < 14000; n++) { g.fillStyle = n % 2 ? "rgba(255,255,255,0.05)" : "rgba(30,30,60,0.04)"; g.fillRect(rng() * MAP_W, rng() * MAP_H, 1.4, 1.4); }
    // lifts: black cable, towers, terminals, name plaques
    const lpos = [];
    for (const l of LIFTS) {
      const A = P(l.a[0], l.a[1]), B = P(l.b[0], l.b[1]);
      g.lineCap = "round"; g.beginPath(); g.moveTo(A[0], A[1]); g.lineTo(B[0], B[1]); g.strokeStyle = "rgba(255,255,255,0.8)"; g.lineWidth = 4.2; g.stroke();
      g.strokeStyle = "#14161c"; g.lineWidth = 1.6; g.stroke();
      const len = Math.hypot(B[0] - A[0], B[1] - A[1]), nT = Math.floor(len / 22), ux = (B[0] - A[0]) / len, uy = (B[1] - A[1]) / len;
      for (let q = 1; q < nT; q++) { const tx = A[0] + ux * len * q / nT, ty = A[1] + uy * len * q / nT; g.beginPath(); g.moveTo(tx - uy * 2.6, ty + ux * 2.6); g.lineTo(tx + uy * 2.6, ty - ux * 2.6); g.lineWidth = 1.3; g.stroke(); }
      for (const e of [A, B]) { g.fillStyle = "#fff"; g.fillRect(e[0] - 3.8, e[1] - 3.8, 7.6, 7.6); g.fillStyle = l.kind === "gondola" ? "#e6a317" : "#14161c"; g.fillRect(e[0] - 2.6, e[1] - 2.6, 5.2, 5.2); }
      const ya = md.sampleHeight(l.a[0], l.a[1]), yb = md.sampleHeight(l.b[0], l.b[1]), vert = Math.round((md.elevFt(yb) - md.elevFt(ya)) / 10) * 10;
      lpos.push({ l, mx: (A[0] + B[0]) / 2, my: (A[1] + B[1]) / 2, t: l.name.toUpperCase(), t2: vert.toLocaleString() + " FT VERT" });
    }
    for (const m of lm) { const p = P(m.x, m.z); m.sx = p[0]; m.sy = p[1]; }
    const byY = lm.slice().sort((a, b) => a.sy - b.sy);
    for (let pass = 0; pass < 3; pass++) for (let a = 0; a < byY.length; a++) for (let b = a + 1; b < byY.length; b++) if (Math.hypot(byY[a].sx - byY[b].sx, byY[a].sy - byY[b].sy) < 19) byY[b].sy = byY[a].sy + 19 * (byY[b].sy >= byY[a].sy ? 1 : 1);
    g.font = "italic 700 10.5px Georgia, serif";
    const rects = lm.map((m) => { const w = g.measureText(m.n + (m.ft ? " · " + m.ft.toLocaleString() + " ft" : "")).width + 14, right = m.sx < MAP_W * 0.58; return [right ? m.sx - 10 : m.sx - w - 10, m.sy - 12, w + 20, 24]; });
    const hit = (a, b) => a[0] < b[0] + b[2] && a[0] + a[2] > b[0] && a[1] < b[1] + b[3] && a[1] + a[3] > b[1];
    for (const q of lpos) {
      g.font = "700 9.5px Georgia, 'Times New Roman', serif"; const w = Math.max(g.measureText(q.t).width, 60) + 10;
      let x = q.mx + 7, y = q.my - 12;
      for (const [ox2, oy2] of [[7, -12], [-w - 7, -12], [7, 6], [-w - 7, 6], [7, -30], [-w - 7, -30], [7, 24], [-w - 7, 24]]) { const r2 = [q.mx + ox2, q.my + oy2, w, 23]; if (r2[0] > FR + 2 && r2[0] + w < MAP_W - FR - 2 && !rects.some((o) => hit(r2, o))) { x = r2[0]; y = r2[1]; rects.push(r2); break; } }
      g.fillStyle = "rgba(250,244,228,0.95)"; g.strokeStyle = "#14161c"; g.lineWidth = 1; g.beginPath(); g.roundRect(x, y, w, 23, 3); g.fill(); g.stroke();
      g.fillStyle = "#8a1818"; g.textAlign = "left"; g.fillText(q.t, x + 5, y + 10); g.fillStyle = "#333"; g.font = "600 8px Georgia, serif"; g.fillText(q.t2, x + 5, y + 19.5);
    }
    // run names, set along the trail, and difficulty marks
    const along = (r, t) => { const dp = dense.get(r); let tot = 0; const ls = []; for (let q = 0; q < dp.length - 1; q++) { const d = Math.hypot(dp[q + 1][0] - dp[q][0], dp[q + 1][1] - dp[q][1]); ls.push(d); tot += d; } let a = t * tot, q = 0; while (q < ls.length - 1 && a > ls[q]) { a -= ls[q]; q++; } return { i: q, len: tot }; };
    const placed = lpos.map((q) => [q.mx + 40, q.my]);
    const order = RUNS.slice().sort((a, b) => along(b, 0).len - along(a, 0).len);
    for (const r of order) {
      const sp = rsp.get(r), L0 = along(r, 0).len; if (L0 < 240) continue;
      for (const t of [0.5, 0.35, 0.65, 0.25, 0.75]) {
        const q = along(r, t).i, a = sp[Math.max(0, q - 1)], b = sp[Math.min(sp.length - 1, q + 2)], mx = (a[0] + b[0]) / 2, my = (a[1] + b[1]) / 2;
        if (placed.some((p) => Math.hypot(p[0] - mx, p[1] - my) < 44)) continue;
        let ang = Math.atan2(b[1] - a[1], b[0] - a[0]); if (ang > Math.PI / 2) ang -= Math.PI; if (ang < -Math.PI / 2) ang += Math.PI; ang = clamp(ang, -0.9, 0.9);
        g.save(); g.translate(mx, my); g.rotate(ang); g.font = "italic 700 8.5px Georgia, serif"; g.textAlign = "center"; g.lineWidth = 3; g.strokeStyle = "rgba(255,255,255,0.9)"; g.strokeText(r.name, 0, -3); g.fillStyle = "#1c2233"; g.fillText(r.name, 0, -3); g.restore();
        placed.push([mx, my]); break;
      }
    }
    for (const r of RUNS) { const sp = rsp.get(r), q = Math.min(sp.length - 1, Math.floor(sp.length * 0.2)); drawDiffIcon(g, r.diff, sp[q][0], sp[q][1], 4.6); }
    // landmarks (de-overlapped), then title cartouche and frame
    for (const m of lm) {
      const x = m.sx, z = m.sy;
      g.beginPath(); g.arc(x, z, 9, 0, 7); g.fillStyle = "#1a2230"; g.fill(); g.lineWidth = 2; g.strokeStyle = GOLD; g.stroke();
      g.fillStyle = GOLD; g.font = "700 10.5px Arial, sans-serif"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(m.ic, x, z + 0.5);
      g.textBaseline = "alphabetic"; g.font = "italic 700 10.5px Georgia, serif";
      const lab = m.n + (m.ft ? " · " + m.ft.toLocaleString() + " ft" : ""), right = x < MAP_W * 0.58, tx = right ? x + 13 : x - 13; g.textAlign = right ? "left" : "right";
      g.lineWidth = 3.4; g.strokeStyle = "rgba(255,255,255,0.95)"; g.strokeText(lab, tx, z + 3.5); g.fillStyle = "#1a2230"; g.fillText(lab, tx, z + 3.5);
    }
    g.fillStyle = "rgba(14,22,40,0.92)"; g.beginPath(); g.roundRect(20, 16, 250, 56, 4); g.fill(); g.strokeStyle = GOLD; g.lineWidth = 1.4; g.stroke();
    g.fillStyle = "#f4e6bd"; g.textAlign = "left"; g.font = "700 25px Georgia, serif"; g.fillText("SNOWLI VALLEY", 32, 45);
    g.fillStyle = GOLD; g.font = "italic 600 11px Georgia, serif"; g.fillText("Ski Area Trail Map  ·  Wasatch Backcountry Edition", 32, 62);
    g.save(); g.translate(MAP_W - 54, 46); g.fillStyle = "rgba(14,22,40,0.88)"; g.beginPath(); g.arc(0, 0, 24, 0, 7); g.fill(); g.strokeStyle = GOLD; g.lineWidth = 1.2; g.stroke(); g.fillStyle = "#f4e6bd"; g.beginPath(); g.moveTo(0, -18); g.lineTo(5, 3); g.lineTo(0, 0); g.lineTo(-5, 3); g.closePath(); g.fill(); g.font = "700 10px Georgia, serif"; g.textAlign = "center"; g.fillText("N", 0, 17); g.restore();
    g.strokeStyle = "#101828"; g.lineWidth = FR; g.strokeRect(FR / 2, FR / 2, MAP_W - FR, MAP_H - FR); g.strokeStyle = GOLD; g.lineWidth = 1; g.strokeRect(FR + 1.5, FR + 1.5, MAP_W - FR * 2 - 3, MAP_H - FR * 2 - 3);
    const runPaths = RUNS.map((r) => ({ ref: r, sp: rsp.get(r) }));
    data.current = { off, P, lm, runPaths };
    const px = (x) => P(x, 0)[0], pzz = (x, z) => P(x, z);
    let raf = 0, t0 = performance.now();
    const cv = cvRef.current, c = cv.getContext("2d");
    const frame = () => {
      raf = requestAnimationFrame(frame);
      const d = api.current.mapData(), t = (performance.now() - t0) / 1000;
      c.setTransform(S, 0, 0, S, 0, 0); c.drawImage(off, 0, 0, MAP_W, MAP_H);
      const h = hover.current;
      if (h && h.kind === "run") { const sp = rsp.get(h.ref); c.beginPath(); sp.forEach((p, i) => (i ? c.lineTo(p[0], p[1]) : c.moveTo(p[0], p[1]))); c.strokeStyle = "rgba(20,24,40,0.55)"; c.lineWidth = 7; c.lineCap = "round"; c.lineJoin = "round"; c.stroke(); c.strokeStyle = GOLD; c.lineWidth = 4; c.stroke(); }
      if (h && h.kind === "lm") { c.beginPath(); c.arc(h.ref.sx, h.ref.sy, 14, 0, 7); c.strokeStyle = "#fff"; c.lineWidth = 3; c.stroke(); }
      const gp = P(d.pos.x, d.pos.z), x = gp[0], z = gp[1], pul = (t * 1.2) % 1;
      c.beginPath(); c.arc(x, z, 7 + pul * 20, 0, 7); c.fillStyle = `rgba(232,192,106,${0.45 * (1 - pul)})`; c.fill();
      c.save(); c.translate(x, z); c.rotate(-d.yaw + Math.PI);
      c.beginPath(); c.moveTo(0, -17); c.lineTo(7, -3); c.lineTo(-7, -3); c.closePath(); c.fillStyle = "rgba(255,216,120,0.95)"; c.fill(); c.restore();
      c.beginPath(); c.arc(x, z, 6.5, 0, 7); c.fillStyle = GOLD; c.fill(); c.lineWidth = 2.5; c.strokeStyle = "#1a2230"; c.stroke();
    };
    frame();
    return () => cancelAnimationFrame(raf);
  }, []);
  const pick = (e) => {
    const D = data.current; if (!D) return null;
    const r = cvRef.current.getBoundingClientRect(), x = (e.clientX - r.left) * MAP_W / r.width, z = (e.clientY - r.top) * MAP_H / r.height;
    for (const m of D.lm) if (Math.hypot(m.sx - x, m.sy - z) < 14) return { kind: "lm", ref: m, x, z };
    let best = null, bd = 8;
    for (const ru of D.runPaths) for (let i = 0; i < ru.sp.length - 1; i++) {
      const ax = ru.sp[i][0], az = ru.sp[i][1], bx = ru.sp[i + 1][0], bz = ru.sp[i + 1][1];
      const dx = bx - ax, dz = bz - az, q = clamp(((x - ax) * dx + (z - az) * dz) / (dx * dx + dz * dz || 1), 0, 1), d = Math.hypot(ax + dx * q - x, az + dz * q - z);
      if (d < bd) { bd = d; best = { kind: "run", ref: ru.ref, x, z }; }
    }
    return best;
  };
  const go = (h) => { if (!h) return; if (h.kind === "lm") api.current.teleport(h.ref.id); else api.current.teleportRun(h.ref.name); onClose(); };
  return (
    <div onMouseDown={(e) => e.stopPropagation()} style={{ position: "absolute", inset: 0, zIndex: 30, display: "flex", alignItems: "center", justifyContent: "center", background: "rgba(8,12,18,0.62)", backdropFilter: "blur(4px)" }} onClick={onClose}>
      <div onClick={(e) => e.stopPropagation()} style={{ ...glass, borderRadius: 16, padding: 14, display: "flex", gap: 14, maxHeight: "94vh", maxWidth: "96vw" }}>
        <div style={{ position: "relative", height: "min(88vh, 940px)", aspectRatio: MAP_W + "/" + MAP_H }}>
          <canvas ref={cvRef} width={MAP_W * 2} height={MAP_H * 2} style={{ width: "100%", height: "100%", borderRadius: 10, cursor: tip ? "pointer" : "default", display: "block" }}
            onMouseMove={(e) => { const h = pick(e); hover.current = h; setTip(h ? { text: h.kind === "lm" ? h.ref.n : h.ref.name, sub: h.kind === "lm" ? "Click to teleport" : DIFF[h.ref.diff].n + " · " + (h.ref.groomed ? "Groomed" : "Natural Terrain") + " · click to drop in", x: e.clientX, y: e.clientY } : null); }}
            onMouseLeave={() => { hover.current = null; setTip(null); }}
            onClick={(e) => go(pick(e))} />
        </div>
        <div style={{ width: 250, display: "flex", flexDirection: "column", gap: 10, fontSize: 12.5, overflow: "auto" }}>
          <div style={{ fontSize: 17, fontWeight: 800, letterSpacing: 0.6, color: GOLD }}>TRAIL MAP</div>
          <div style={{ opacity: 0.75, lineHeight: 1.4 }}>Click a landmark or any run to teleport. Gold dot is you. <b>M</b> or <b>Esc</b> closes.</div>
          <div style={{ display: "grid", gap: 6 }}>
            {Object.entries(DIFF).map(([k, v]) => <div key={k} style={{ display: "flex", alignItems: "center", gap: 8 }}><LegendIcon diff={k} />{v.n}</div>)}
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}><span style={{ width: 22, borderTop: "3px solid #ddd" }} />Groomed (solid)</div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}><span style={{ width: 22, borderTop: "3px dashed #ddd" }} />Natural Terrain (dashed)</div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}><span style={{ width: 22, borderTop: "3px solid #d12b2b" }} />Chairlift <span style={{ width: 22, borderTop: "3px solid #f2b632", marginLeft: 4 }} />Gondola</div>
          </div>
          <div style={{ borderTop: "1px solid rgba(232,192,106,0.35)", paddingTop: 8, display: "grid", gap: 2 }}>
            {RUNS.slice().sort((a, b) => ["green", "blue", "black", "dbl"].indexOf(a.diff) - ["green", "blue", "black", "dbl"].indexOf(b.diff)).map((r) => (
              <div key={r.name} onClick={() => go({ kind: "run", ref: r })} onMouseEnter={() => (hover.current = { kind: "run", ref: r })} onMouseLeave={() => (hover.current = null)}
                style={{ display: "flex", alignItems: "center", gap: 7, padding: "3px 6px", borderRadius: 6, cursor: "pointer", fontSize: 12 }}>
                <LegendIcon diff={r.diff} small /><span style={{ flex: 1 }}>{r.name}</span><span style={{ opacity: 0.55, fontSize: 10.5 }}>{r.groomed ? "groomed" : "natural"}</span>
              </div>
            ))}
          </div>
        </div>
        {tip && <div style={{ position: "fixed", left: tip.x + 14, top: tip.y + 14, ...glass, padding: "6px 10px", borderRadius: 8, fontSize: 12, pointerEvents: "none", zIndex: 40 }}><b>{tip.text}</b><div style={{ opacity: 0.7, fontSize: 11 }}>{tip.sub}</div></div>}
      </div>
    </div>
  );
}
const navBtn = { display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, padding: "9px 12px", borderRadius: 9, border: "1px solid rgba(232,192,106,0.28)", background: "rgba(255,255,255,0.05)", color: "#f4efe4", fontFamily: "'Inter', Arial, sans-serif", fontSize: 13, fontWeight: 600, cursor: "pointer", textAlign: "left" };
const SecTitle = ({ children }) => <div style={{ fontSize: 11, fontWeight: 800, letterSpacing: 2, color: GOLD, margin: "2px 0 8px", borderBottom: "1px solid rgba(232,192,106,0.3)", paddingBottom: 4 }}>{children}</div>;
const Chip = ({ on, onClick, children }) => <button onClick={(e) => { onClick(); e.currentTarget.blur(); }} style={{ ...navBtn, justifyContent: "center", padding: "7px 4px", fontSize: 12, background: on ? "rgba(232,192,106,0.28)" : "rgba(255,255,255,0.05)", borderColor: on ? GOLD : "rgba(232,192,106,0.28)", color: on ? "#fff" : "#d9d3c4" }}>{children}</button>;
const Toggle = ({ on, label, k, onClick }) => <button onClick={(e) => { onClick(); e.currentTarget.blur(); }} style={navBtn}><span>{label} {k && <span style={{ color: GOLD, fontSize: 11 }}>[{k}]</span>}</span><span style={{ width: 34, height: 18, borderRadius: 9, background: on ? GOLD : "rgba(255,255,255,0.18)", position: "relative", flex: "none" }}><span style={{ position: "absolute", top: 2, left: on ? 18 : 2, width: 14, height: 14, borderRadius: 7, background: on ? "#1a2230" : "#fff", transition: "left .15s" }} /></span></button>;
function LegendIcon({ diff, small }) {
  const r = useRef(null);
  useEffect(() => { const g = r.current.getContext("2d"); g.clearRect(0, 0, 28, 20); drawDiffIcon(g, diff, 14, 10, small ? 5.5 : 7); }, [diff]);
  return <canvas ref={r} width={28} height={20} style={{ width: 28, height: 20 }} />;
}

/* ============================== component ============================== */
export default function SkiSimulator() {
  const mountRef = useRef(null);
  const speedRef = useRef(null), elevRef = useRef(null), zoneRef = useRef(null), fpsRef = useRef(null), gfxRef = useRef(null), uiRef = useRef({});
  const vertRef = useRef(null);
  const apiRef = useRef({ reset: () => {}, start: () => {} });
  const [started, setStarted] = useState(false);
  const [sideOpen, setSideOpen] = useState(false), [setOpen, setSetOpen] = useState(false), [mapOpen, setMapOpen] = useState(false);
  const [quality, setQualityS] = useState("high"), [adapt, setAdaptS] = useState(true), [fpsCap, setFpsCapS] = useState(0), [tod, setTodS] = useState(0), [weather, setWeatherS] = useState(0.0);
  const [gear, setGear] = useState({ bind: true, skins: false, mute: false });
  const [goggles, setGoggles] = useState(true), [spdMode, setSpdMode] = useState("real"), [freeCam, setFreeCam] = useState(false);
  const liftBtnRef = useRef(null);
  const [glError, setGlError] = useState(null);
  const [ready, setReady] = useState(false);
  const trickRef = useRef(null);
  const liveRef = useRef(null);
  const scoreRef = useRef(null);
  const modeRef = useRef(null);
  const promptRef = useRef(null);
  const pianoUiRef = useRef(null), midiRef = useRef(null), muteRef = useRef(null), vizRef = useRef(null), chordRef = useRef(null);

  useEffect(() => {
    uiRef.current.toggleSide = () => setSideOpen((v) => !v);
    uiRef.current.toggleGoggles = () => setGoggles((v) => !v);
    uiRef.current.setFree = (v) => setFreeCam(v);
    uiRef.current.toggleMap = () => { if (document.pointerLockElement) document.exitPointerLock(); setMapOpen((v) => !v); };
    uiRef.current.closeMap = () => setMapOpen(false);
    const onEsc = (e) => { if (e.code === "Escape") { setMapOpen(false); setSetOpen(false); } };
    window.addEventListener("keydown", onEsc);
    return () => window.removeEventListener("keydown", onEsc);
  }, []);
  useEffect(() => {
    const mount = mountRef.current;
    let disposed = false;

    /* ---------- renderer / scene / camera ---------- */
    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, logarithmicDepthBuffer: true, powerPreference: "high-performance" });
    } catch (err) {
      // No WebGL (disabled, blocklisted GPU, sandboxed preview): show a message instead of crashing React
      setGlError("WebGL isn't available in this browser or preview, so the 3D mountain can't be drawn. Try a desktop browser with hardware acceleration turned on.");
      return undefined;
    }
    const onContextLost = (e) => { e.preventDefault(); setGlError("The graphics context was lost (GPU reset or too many 3D tabs). Reload the page to continue."); };
    renderer.domElement.addEventListener("webglcontextlost", onContextLost);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.setSize(mount.clientWidth, mount.clientHeight);
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 0.5;
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.autoUpdate = false; // the sun's shadow map is refreshed on a schedule (every 3rd frame / on travel / when the sun moves), not every frame
    // three r180+ folded soft filtering into PCFShadowMap (PCFSoftShadowMap now only logs a warning)
    renderer.shadowMap.type = parseInt(THREE.REVISION, 10) >= 180 ? THREE.PCFShadowMap : THREE.PCFSoftShadowMap;
    mount.appendChild(renderer.domElement);
    const maxAniso = renderer.capabilities.getMaxAnisotropy();

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2(0xc4d3e4, 0.00024);
    const camera = new THREE.PerspectiveCamera(70, mount.clientWidth / mount.clientHeight, 0.35, 4200);
    camera.rotation.order = "YXZ";
    scene.add(camera);

    /* ---------- sky + PMREM environment ---------- */
    const SUN_DIR = new THREE.Vector3().setFromSphericalCoords(1, THREE.MathUtils.degToRad(90 - 26), THREE.MathUtils.degToRad(-75));
    const makeSky = () => {
      const s = new Sky();
      s.scale.setScalar(4800); // follows the camera each frame; its far corner (4157 m) stays inside far = 4200
      const u = s.material.uniforms;
      u.turbidity.value = 1.6;
      u.rayleigh.value = 2.2;
      u.mieCoefficient.value = 0.003;
      u.mieDirectionalG.value = 0.86;
      u.sunPosition.value.copy(SUN_DIR);
      return s;
    };
    const sky = makeSky();
    scene.add(sky);
    const pmrem = new THREE.PMREMGenerator(renderer);
    const envScene = new THREE.Scene();
    const envSky = makeSky();
    envScene.add(envSky);
    let envRT = pmrem.fromScene(envScene, 0, 1, 20000);
    scene.environment = envRT.texture;
    scene.environmentIntensity = 0.55;

    const sun = new THREE.DirectionalLight(0xfff1dc, 2.6);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    const sc = sun.shadow.camera;
    const SH_HALF = 75; sc.left = -SH_HALF; sc.right = SH_HALF; sc.top = SH_HALF; sc.bottom = -SH_HALF; sc.near = 10; sc.far = 900; // +/-75 m around the player: sharper texels at a smaller map
    sun.shadow.bias = -0.0003;
    sun.shadow.normalBias = 0.5;
    sun.shadow.radius = 3;
    scene.add(sun, sun.target);
    const SH = { f: 0, force: true, a: new THREE.Vector3(1e9, 0, 0), d: new THREE.Vector3(), fw: new THREE.Vector3(), r: new THREE.Vector3(), u: new THREE.Vector3(), t: new THREE.Vector3(), up: new THREE.Vector3(0, 1, 0) };
    const hemi = new THREE.HemisphereLight(0x8ab4f8, 0xdbeafe, 0.3); // cobalt Wasatch sky above, bright snow bounce below
    scene.add(hemi);

    /* ---------- time of day + weather: one controller drives sun, sky, ambient, fog, lamps ---------- */
    const _c1 = new THREE.Color(), _c2 = new THREE.Color();
    // keyframes along the slider: morning bluebird → midday → golden hour → dusk → moonlit night
    const TOD_KEYS = [
      { t: 0.00, el: 26, az: -75, sun: 0xfff1dc, sI: 2.6, env: 0.55, hemi: 0.15, expo: 0.5, fog: 0xc4d3e4, fd: 0.00024, turb: 1.6, ray: 2.2, night: 0 },
      { t: 0.30, el: 48, az: -45, sun: 0xfff6ea, sI: 2.8, env: 0.6, hemi: 0.17, expo: 0.48, fog: 0xc8d8ea, fd: 0.00022, turb: 1.5, ray: 2.0, night: 0 },
      { t: 0.62, el: 9, az: 62, sun: 0xffa458, sI: 2.3, env: 0.38, hemi: 0.12, expo: 0.56, fog: 0xe6bd9a, fd: 0.00030, turb: 3.2, ray: 2.6, night: 0.05 },
      { t: 0.80, el: -3, az: 78, sun: 0xff7448, sI: 0.5, env: 0.24, hemi: 0.14, expo: 0.82, fog: 0x4a4260, fd: 0.00030, turb: 4.0, ray: 2.2, night: 0.6 },
      { t: 1.00, el: -24, az: 95, sun: 0x93adff, sI: 0.0, env: 0.32, hemi: 0.22, expo: 1.25, fog: 0x0b1426, fd: 0.00026, turb: 2.0, ray: 1.0, night: 1 },
    ];
    const ENV = { sunI: 2.6, hemi: 0.15, env: 0.55, expo: 0.5, fogDen: 0.00024, night: 0, day: 1, snowA: 0, wind: 1, tod: 0, wx: 0 };
    const MOON_DIR = new THREE.Vector3(0.35, 0.62, 0.7).normalize();
    const LIGHT_DIR = new THREE.Vector3().copy(SUN_DIR);
    let envDirty = 0, envStamp = 0;
    const applyEnv = (tod, wx) => {
      ENV.tod = tod; ENV.wx = wx;
      let a = TOD_KEYS[0], b = TOD_KEYS[0];
      for (let i = 0; i < TOD_KEYS.length - 1; i++) if (tod >= TOD_KEYS[i].t && tod <= TOD_KEYS[i + 1].t) { a = TOD_KEYS[i]; b = TOD_KEYS[i + 1]; break; }
      const k = a === b ? 0 : smoothstep(a.t, b.t, tod), L = (p) => lerp(a[p], b[p], k);
      const el = L("el"), az = L("az");
      SUN_DIR.setFromSphericalCoords(1, THREE.MathUtils.degToRad(90 - el), THREE.MathUtils.degToRad(az));
      sky.material.uniforms.sunPosition.value.copy(SUN_DIR); envSky.material.uniforms.sunPosition.value.copy(SUN_DIR);
      const turb = L("turb"), ray = L("ray");
      for (const sk of [sky, envSky]) { const u = sk.material.uniforms; u.turbidity.value = turb; u.rayleigh.value = ray; u.mieCoefficient.value = 0.003; }
      const nightK = L("night"), dayK = smoothstep(-6, 12, el); // 0 under the horizon, 1 in daylight
      // below the horizon the shadow-casting light becomes cool moonlight from a fixed high angle
      const moonK = 1 - dayK; LIGHT_DIR.copy(SUN_DIR).lerp(MOON_DIR, moonK).normalize();
      _c1.set(a.sun).lerp(_c2.set(b.sun), k); sun.color.copy(_c1);
      const cloud = 1 - 0.62 * wx;
      ENV.sunI = (L("sI") * dayK + 0.42 * moonK * (1 - dayK * 0)) * cloud; if (dayK > 0.5) ENV.sunI = L("sI") * cloud; else ENV.sunI = lerp(0.85 * cloud, L("sI") * cloud, dayK);
      ENV.hemi = L("hemi") * (1 + 0.4 * wx); ENV.env = L("env") * (1 + 0.15 * wx); ENV.expo = L("expo") * (1 + 0.08 * wx);
      ENV.night = Math.max(nightK, 1 - dayK); ENV.day = dayK;
      _c1.set(a.fog).lerp(_c2.set(b.fog), k);
      // overcast: neutral grey-blue, dimmed with the daylight so storms at dusk stay dark rather than glowing
      const cl = smoothstep(0.03, 0.5, wx); _c2.set(0xc3ccd6).multiplyScalar(0.12 + 0.88 * dayK * (1 - 0.18 * wx));
      cloudMat.color.copy(_c2); cloudMat.opacity = cl * 0.93; cloudDome.visible = cl > 0.01;
      _c1.lerp(_c2, cl * 0.8);
      scene.fog.color.copy(_c1);
      ENV.fogDen = L("fd") * (1 + wx * wx * 34);
      ENV.snowA = smoothstep(0.04, 0.35, wx); ENV.wind = 1 + 2.4 * wx * wx + wx;
      ENV.snowAmt = wx;
      // lamps, windows, string lights glow as dusk falls
      const lampK = smoothstep(0.15, 0.7, ENV.night);
      paneWarm.emissiveIntensity = lerp(0.25, 2.4, lampK); bulbMat.emissiveIntensity = lerp(0.3, 5, lampK);
      ENV.lamp = lampK; rayMat.opacity = dayK * (1 - wx * 0.8);
      if (!P_inside()) { sun.intensity = ENV.sunI; scene.fog.density = ENV.fogDen; }
      if (performance.now() - envStamp > 450) { envStamp = performance.now(); rebuildEnv(); } else envDirty = 1;
    };
    const rebuildEnv = () => {
      envDirty = 0;
      const old = envRT; envRT = pmrem.fromScene(envScene, 0, 1, 20000); scene.environment = envRT.texture; old.dispose();
    };
    let P_inside = () => false;
    // overcast layer: a soft grey dome fades in over the clear sky as snow starts (no sky-shader tinting, so no odd purple/pink cast)
    const cloudMat = new THREE.MeshBasicMaterial({ color: 0xb9c2cc, side: THREE.BackSide, transparent: true, opacity: 0, depthWrite: false, fog: false });
    const cloudDome = new THREE.Mesh(new THREE.SphereGeometry(4000, 32, 16, 0, Math.PI * 2, 0, Math.PI * 0.56), cloudMat); cloudDome.renderOrder = -1; cloudDome.visible = false; scene.add(cloudDome);
    const racks = []; // base-plaza ski racks: NPC skiers hang their skis here
    const PHOTO = { on: false, key: null }; // photo mode (P): set up after the world is built
    const NETHOOK = { door: null, piano: null }; // multiplayer taps (set by the net layer): local door toggles + local piano notes are broadcast to the room
    const doorList = []; // every working door: hinged leaves or sliding glass, with a collider that opens and closes
    const beamWins = []; // sun-facing windows registered by sWall: they get live light shafts
    const lightSpots = []; // warm interior + street-lamp point-light positions; the 4 rig lights follow the nearest ones

    /* ---------- procedural PBR textures ---------- */
    const tex = (canvas, srgb) => {
      const t = new THREE.CanvasTexture(canvas);
      if (srgb) t.colorSpace = THREE.SRGBColorSpace;
      t.wrapS = t.wrapT = THREE.RepeatWrapping;
      t.anisotropy = maxAniso;
      t.needsUpdate = true;
      return t;
    };
    const powderC = genPowder(), cordC = genCorduroy(), rockC = genRock();
    const powder = { map: tex(powderC.albedo, true), bump: tex(powderC.bump), rough: tex(powderC.rough) };
    const cord = { map: tex(cordC.albedo, true), bump: tex(cordC.bump), rough: tex(cordC.rough) };
    const rockT = { map: tex(rockC.albedo, true), bump: tex(rockC.bump), rough: tex(rockC.rough) };

    const snowMat = new THREE.MeshStandardMaterial({
      map: powder.map, bumpMap: powder.bump, bumpScale: 0.9, roughnessMap: powder.rough,
      roughness: 1, metalness: 0, vertexColors: true, envMapIntensity: 0.9,
    });
    const cordMat = new THREE.MeshStandardMaterial({
      map: cord.map, bumpMap: cord.bump, bumpScale: 1.1, roughnessMap: cord.rough,
      roughness: 1, metalness: 0, envMapIntensity: 0.9,
      polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
    });
    const SNOW_SPARKLE = `
#if NUM_DIR_LIGHTS > 0
{
  vec3 sl = directionalLights[0].direction, sc = directionalLights[0].color;
  float sunL = dot(reflectedLight.directDiffuse, vec3(0.333));
  float gate = smoothstep(0.03, 0.3, sunL);
  float fr = pow(1.0 - saturate(dot(geometryNormal, geometryViewDir)), 3.0);
  float facing = saturate(dot(geometryNormal, sl) + 0.35);
  reflectedLight.directSpecular += sc * vec3(1.0, 0.86, 0.62) * fr * facing * 0.085 * gate;   // sunlit ridge / mogul-crest glow
  reflectedLight.indirectSpecular += vec3(0.42, 0.62, 1.0) * fr * (1.0 - facing) * 0.07;        // cool sky sheen in the shade
  float dist = length(vViewPosition), fade = 1.0 - smoothstep(6.0, 28.0, dist);
  if (fade > 0.0 && gate > 0.0) {
    vec3 cell = floor(vSparkP * 5.0);
    vec3 rnd = vec3(fract(sin(dot(cell, vec3(12.9898, 78.233, 37.719))) * 43758.5453), fract(sin(dot(cell, vec3(39.346, 11.135, 83.155))) * 24634.6345), fract(sin(dot(cell, vec3(73.156, 52.235, 9.151))) * 12741.1387));
    vec3 n2 = normalize(geometryNormal + (rnd - 0.5) * 1.9);
    float g = smoothstep(0.9985, 0.99995, dot(reflect(-geometryViewDir, n2), sl));
    if (g == g) reflectedLight.directSpecular += sc * g * fade * gate * 0.9;
  }
}
#endif`;
    const addSparkle = (mat, withP) => {
      const prev = mat.onBeforeCompile;
      mat.onBeforeCompile = (sh, r) => {
        if (prev) prev(sh, r);
        if (!sh.vertexShader.includes("vSparkP")) sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vSparkP;").replace("#include <begin_vertex>", "#include <begin_vertex>\nvSparkP = (modelMatrix * vec4(position, 1.0)).xyz;");
        sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec3 vSparkP;").replace("#include <lights_fragment_end>", "#include <lights_fragment_end>\n" + SNOW_SPARKLE);
      };
      mat.needsUpdate = true;
    };
    // slope-angle rock: past ~46 degrees the snow blends into striated, fractured granite/limestone, with snow clinging to the ledges
    snowMat.onBeforeCompile = (sh) => {
      sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nattribute float trailm;\nvarying vec3 vWP; varying vec3 vWN; varying float vTr;")
        .replace("#include <begin_vertex>", "#include <begin_vertex>\nvWP = (modelMatrix * vec4(position, 1.0)).xyz; vWN = normalize(mat3(modelMatrix) * objectNormal); vTr = trailm;");
      sh.fragmentShader = sh.fragmentShader.replace("#include <common>", `#include <common>
varying vec3 vWP; varying vec3 vWN; varying float vTr;
float h31(vec3 p){ p = fract(p * 0.3183099 + 0.1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float vn3(vec3 x){ vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(h31(i), h31(i + vec3(1,0,0)), f.x), mix(h31(i + vec3(0,1,0)), h31(i + vec3(1,1,0)), f.x), f.y),
             mix(mix(h31(i + vec3(0,0,1)), h31(i + vec3(1,0,1)), f.x), mix(h31(i + vec3(0,1,1)), h31(i + vec3(1,1,1)), f.x), f.y), f.z); }`)
        .replace("#include <color_fragment>", `#include <color_fragment>
{
  vec3 nn = normalize(vWN);
  float ny = clamp(nn.y, 0.0, 1.0);
  // rock exposure: the steepness threshold is perturbed by noise, so the snow/rock edge is a ragged feathered gradient, never a contour line
  float thr = 0.62 + (vn3(vWP * 0.11) - 0.5) * 0.10 + (vn3(vWP * 0.7) - 0.5) * 0.05;
  float rk = (1.0 - smoothstep(thr - 0.09, thr + 0.05, ny)) * (1.0 - vTr);
  if (rk > 0.002) {
    float grain = vn3(vWP * 0.5) * 0.6 + vn3(vWP * 1.7) * 0.4;
    vec3 gran = mix(vec3(0.80, 0.81, 0.84), vec3(0.64, 0.64, 0.66), smoothstep(0.3, 0.8, grain)); // pale frosted granite: no banding, no crack lines
    float cover = smoothstep(0.45, 0.78, ny + (grain - 0.5) * 0.25);
    diffuseColor.rgb = mix(diffuseColor.rgb, mix(gran, vec3(0.97, 0.98, 1.0), cover), rk);
  }
}`);
    };
    addSparkle(snowMat); addSparkle(cordMat);
    const rockMat = new THREE.MeshStandardMaterial({
      map: rockT.map, bumpMap: rockT.bump, bumpScale: 3, roughnessMap: rockT.rough,
      roughness: 1, vertexColors: true, flatShading: false,
    });

    /* ---------- heightmap terrain ---------- */
    const H = new Float32Array(N1 * N1);
    for (let j = 0; j < N1; j++)
      for (let i = 0; i < N1; i++) H[j * N1 + i] = computeHeight(-HALF + i * CELL, -HALF + j * CELL);

    { // light binomial smoothing on steep walls and the cirque so ribs, ridgelines and gullies flow instead of sawtoothing (resort ground is left exact)
      for (let pass = 0; pass < 8; pass++) {
        const src = H.slice();
        for (let j = 1; j < N1 - 1; j++)
          for (let i = 1; i < N1 - 1; i++) {
            const k = j * N1 + i, x = -HALF + i * CELL, z = -HALF + j * CELL;
            const sl = Math.hypot((src[k + 1] - src[k - 1]) / (2 * CELL), (src[k + N1] - src[k - N1]) / (2 * CELL));
            let w = pass < 3 ? smoothstep(0.5, 1.0, sl) * 0.85 : 0;
            if (pass < 3 && inCirque(x, z, 60)) w = Math.max(w, 0.55);
            if (Math.abs(x) > 620) w = Math.max(w, 0.8); // flank ridges: extra passes round off the faceted sawtooth crests
            if (w < 0.02) continue;
            if (x > VGRID.x0 - 40 && x < VGRID.x1 + 40 && z > VGRID.z0 - 40 && z < VGRID.z1 + 40) continue;
            if (inResort(x, z, 25) || nearLift(x, z, 30) || PADS.some((p) => Math.hypot(x - p.x, z - p.z) < p.r + p.blend + 8)) continue;
            const bl = (4 * src[k] + 2 * (src[k - 1] + src[k + 1] + src[k - N1] + src[k + N1]) + src[k - N1 - 1] + src[k - N1 + 1] + src[k + N1 - 1] + src[k + N1 + 1]) / 16;
            H[k] = lerp(src[k], bl, w);
          }
      }
    }
    const tPos = new Float32Array(N1 * N1 * 3), tUv = new Float32Array(N1 * N1 * 2), tCol = new Float32Array(N1 * N1 * 3);
    for (let j = 0; j < N1; j++)
      for (let i = 0; i < N1; i++) {
        const k = j * N1 + i, x = -HALF + i * CELL, z = -HALF + j * CELL;
        tPos[k * 3] = x; tPos[k * 3 + 1] = H[k]; tPos[k * 3 + 2] = z;
        tUv[k * 2] = x / 6; tUv[k * 2 + 1] = z / 6;
      }
    const tIdx = new Uint32Array(SEG * SEG * 6);
    let ti = 0;
    for (let j = 0; j < SEG; j++)
      for (let i = 0; i < SEG; i++) {
        const v00 = j * N1 + i, v10 = v00 + 1, v01 = v00 + N1, v11 = v01 + 1;
        tIdx[ti++] = v00; tIdx[ti++] = v01; tIdx[ti++] = v10;
        tIdx[ti++] = v10; tIdx[ti++] = v01; tIdx[ti++] = v11;
      }
    const terrainGeo = new THREE.BufferGeometry();
    terrainGeo.setAttribute("position", new THREE.BufferAttribute(tPos, 3));
    terrainGeo.setAttribute("uv", new THREE.BufferAttribute(tUv, 2));
    terrainGeo.setIndex(new THREE.BufferAttribute(tIdx, 1));
    terrainGeo.computeVertexNormals();
    const NRM = terrainGeo.attributes.normal.array;
    const trailAttr = new Float32Array(N1 * N1);
    for (let k = 0; k < N1 * N1; k++) {
      const x = tPos[k * 3], z = tPos[k * 3 + 2], ny = NRM[k * 3 + 1];
      const tm = trailMaskAt(x, z);
      trailAttr[k] = tm;
      const sn = 0.94 + 0.06 * fbm(x * 0.01, z * 0.01, 2, 61); // smooth snow tint only: all rock colour comes from the slope/noise shader (no vertex-colour stripes)
      tCol[k * 3] = sn * 0.97;
      tCol[k * 3 + 1] = sn * 0.985;
      tCol[k * 3 + 2] = sn;
      { const ag = altGate(H[k]); if (ag > 0 && tm < 0.3) { // steep scoured faces above 9,800 ft: subtle dark-blue glacial ice / wind crust
          const ice = ag * smoothstep(0.84, 0.6, ny) * (0.5 + 0.5 * vnoise(x * 0.06, z * 0.06, 33)) * 0.55;
          tCol[k * 3] = lerp(tCol[k * 3], 0.66, ice); tCol[k * 3 + 1] = lerp(tCol[k * 3 + 1], 0.76, ice); tCol[k * 3 + 2] = lerp(tCol[k * 3 + 2], 0.95, ice); } }
    }
    terrainGeo.setAttribute("color", new THREE.BufferAttribute(tCol, 3));
    terrainGeo.setAttribute("trailm", new THREE.BufferAttribute(trailAttr, 1));
    // the base village gets its own 1 m heightfield; sink the coarse mesh strictly inside it
    const VX = Math.round((VGRID.x1 - VGRID.x0) / VGRID.res) + 1, VZ = Math.round((VGRID.z1 - VGRID.z0) / VGRID.res) + 1;
    const HV = new Float32Array(VX * VZ);
    for (let j = 0; j < VZ; j++) for (let i = 0; i < VX; i++) HV[j * VX + i] = computeHeight(VGRID.x0 + i * VGRID.res, VGRID.z0 + j * VGRID.res);
    for (let k = 0; k < N1 * N1; k++) {
      const x = tPos[k * 3], z = tPos[k * 3 + 2];
      if (x > VGRID.x0 + 0.1 && x < VGRID.x1 - 0.1 && z > VGRID.z0 + 0.1 && z < VGRID.z1 - 0.1) tPos[k * 3 + 1] = H[k] - 4;
    }
    const terrain = new THREE.Mesh(terrainGeo, snowMat);
    terrain.receiveShadow = true;
    terrain.castShadow = true;
    scene.add(terrain);

    const inV = (x, z) => x >= VGRID.x0 && x <= VGRID.x1 && z >= VGRID.z0 && z <= VGRID.z1;
    const vHeight = (x, z) => {
      const fx = clamp((x - VGRID.x0) / VGRID.res, 0, VX - 1 - 1e-4), fz = clamp((z - VGRID.z0) / VGRID.res, 0, VZ - 1 - 1e-4);
      const i = Math.floor(fx), j = Math.floor(fz), u = fx - i, v = fz - j, b = j * VX + i;
      const h00 = HV[b], h10 = HV[b + 1], h01 = HV[b + VX], h11 = HV[b + VX + 1];
      return u + v <= 1 ? h00 + (h10 - h00) * u + (h01 - h00) * v : h11 + (h01 - h11) * (1 - u) + (h10 - h11) * (1 - v);
    };
    // exact triangle height of the base mesh + smooth interpolated normal
    const baseHeight = (x, z) => {
      if (inV(x, z)) return vHeight(x, z);
      const fx = clamp((x + HALF) / CELL, 0, SEG - 1e-4), fz = clamp((z + HALF) / CELL, 0, SEG - 1e-4);
      const i = Math.floor(fx), j = Math.floor(fz), u = fx - i, v = fz - j;
      const b = j * N1 + i;
      const h00 = H[b], h10 = H[b + 1], h01 = H[b + N1], h11 = H[b + N1 + 1];
      return u + v <= 1 ? h00 + (h10 - h00) * u + (h01 - h00) * v : h11 + (h01 - h11) * (1 - u) + (h10 - h11) * (1 - v);
    };
    const baseNormal = (x, z, out) => {
      if (inV(x, z)) return out.set(vHeight(x - 0.5, z) - vHeight(x + 0.5, z), 1, vHeight(x, z - 0.5) - vHeight(x, z + 0.5)).normalize();
      const fx = clamp((x + HALF) / CELL, 0, SEG - 1e-4), fz = clamp((z + HALF) / CELL, 0, SEG - 1e-4);
      const i = Math.floor(fx), j = Math.floor(fz), u = fx - i, v = fz - j;
      const b = j * N1 + i;
      const w00 = (1 - u) * (1 - v), w10 = u * (1 - v), w01 = (1 - u) * v, w11 = u * v;
      const o00 = b * 3, o10 = (b + 1) * 3, o01 = (b + N1) * 3, o11 = (b + N1 + 1) * 3;
      out.set(
        NRM[o00] * w00 + NRM[o10] * w10 + NRM[o01] * w01 + NRM[o11] * w11,
        NRM[o00 + 1] * w00 + NRM[o10 + 1] * w10 + NRM[o01 + 1] * w01 + NRM[o11 + 1] * w11,
        NRM[o00 + 2] * w00 + NRM[o10 + 2] * w10 + NRM[o01 + 2] * w01 + NRM[o11 + 2] * w11
      );
      return out.normalize();
    };

    { // fine village ground mesh
      const pos = new Float32Array(VX * VZ * 3), uv = new Float32Array(VX * VZ * 2), col = new Float32Array(VX * VZ * 3);
      for (let j = 0; j < VZ; j++)
        for (let i = 0; i < VX; i++) {
          const k = j * VX + i, x = VGRID.x0 + i * VGRID.res, z = VGRID.z0 + j * VGRID.res;
          pos[k * 3] = x; pos[k * 3 + 1] = HV[k]; pos[k * 3 + 2] = z;
          uv[k * 2] = x / 6; uv[k * 2 + 1] = z / 6;
        }
      const idx = new Uint32Array((VX - 1) * (VZ - 1) * 6);
      let q = 0;
      for (let j = 0; j < VZ - 1; j++)
        for (let i = 0; i < VX - 1; i++) {
          const v00 = j * VX + i, v10 = v00 + 1, v01 = v00 + VX, v11 = v01 + 1;
          idx[q++] = v00; idx[q++] = v01; idx[q++] = v10; idx[q++] = v10; idx[q++] = v01; idx[q++] = v11;
        }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
      g.setIndex(new THREE.BufferAttribute(idx, 1));
      g.computeVertexNormals();
      const nn = g.attributes.normal.array;
      for (let k = 0; k < VX * VZ; k++) {
        const sn = 0.95 + 0.05 * vnoise(pos[k * 3] * 0.05, pos[k * 3 + 2] * 0.05, 4), dirt = (1 - smoothstep(0.55, 0.85, nn[k * 3 + 1])) * 0.35;
        col[k * 3] = sn * 0.97 - dirt; col[k * 3 + 1] = sn * 0.985 - dirt; col[k * 3 + 2] = sn - dirt * 0.9;
      }
      g.setAttribute("color", new THREE.BufferAttribute(col, 3));
      const vm = new THREE.Mesh(g, snowMat);
      vm.receiveShadow = true;
      scene.add(vm);
    }

    /* ---------- terrain features: moguls, park jumps, natural lips ----------
       Each feature is an additive height field (always >= 0) in its own frame:
       v runs down its axis (fall line or trail), u runs across it. Physics reads the
       same analytic function; a fine-resolution patch mesh draws it over the base. */
    const features = [];
    const FCELL = 40, featGrid = new Map();
    const fkey = (gx, gz) => (gx + 1000) * 4096 + (gz + 1000);
    // moguls only exist on 24-38 degree pitches: a per-field slope gate (sampled once on a 6 m grid) fades them out on gentler and steeper ground
    const gateAt = (f, x, z) => {
      const fx = clamp((x - f.x0) / f.gs, 0, f.gnx - 1.001), fz = clamp((z - f.z0) / f.gs, 0, f.gnz - 1.001), i = Math.floor(fx), j = Math.floor(fz), u = fx - i, v = fz - j, G = f.gate, b = j * f.gnx + i;
      return (G[b] * (1 - u) + G[b + 1] * u) * (1 - v) + (G[b + f.gnx] * (1 - u) + G[b + f.gnx + 1] * u) * v;
    };
    const shapeH = (f, u, v, x, z) => {
      if (f.type === "bridge") { // stone bridge deck: rides over the creek channel
        if (Math.abs(u) > f.hu || Math.abs(v) > f.hl) return 0;
        const top = f.deckY - 0.3 * smoothstep(f.hl - 1.6, f.hl, Math.abs(v));
        return Math.max(0, top - baseHeight(x, z));
      }
      if (f.type === "moguls") {
        const e = (1 - smoothstep(f.hu - 8, f.hu, Math.abs(u))) * smoothstep(f.vMin, f.vMin + 8, v) * (1 - smoothstep(f.vMax - 8, f.vMax, v));
        if (e <= 0) return 0;
        const S = f.S, Sv = S * 0.85, row = Math.round(v / Sv);
        let h = 0;
        for (let r = row - 1; r <= row + 1; r++) {
          const off = (r & 1) * S * 0.5, col = Math.round((u - off) / S);
          for (let c = col - 1; c <= col + 1; c++) {
            const hs = hash2(r, c, f.seed);
            const cu = c * S + off + (hs - 0.5) * S * 0.35;
            const cv = r * Sv + (hash2(c, r, f.seed + 1) - 0.5) * S * 0.3;
            const du = (u - cu) / (S * 0.56), dvr = v - cv, dv = dvr / (S * (dvr < 0 ? 0.62 : 0.34)), d2 = du * du + dv * dv; // long gentle uphill face, short steep downhill face
            if (d2 < 1) { const b = 1 - d2, hh = f.A * (0.7 + 0.6 * hs) * b * b; if (hh > h) h = hh; }
          }
        }
        return h * e * gateAt(f, x, z);
      }
      if (f.type === "lip") { // natural wind lip / roller / ledge
        const endFade = 1 - smoothstep(f.hl * 0.55, f.hl, Math.abs(u));
        if (endFade <= 0) return 0;
        const vc = v - f.wig * Math.sin(u * 0.17 + f.seed);
        if (vc < -f.run || vc > f.drop) return 0;
        const h = vc < 0 ? f.H * Math.pow((vc + f.run) / f.run, 1.8) : f.H * (1 - smoothstep(0, f.drop, vc));
        return h * endFade;
      }
      const side = 1 - smoothstep(f.hw - 1.2, f.hw + 1.6, Math.abs(u));
      if (side <= 0 || v < 0) return 0;
      if (f.type === "kicker") {
        if (v > f.L + 3) return 0;
        return side * (v <= f.L ? f.H * Math.pow(v / f.L, 1.7) : f.H * (1 - smoothstep(f.L, f.L + 3, v)));
      }
      if (f.type === "table") {
        const { L, D, K } = f;
        if (v > L + D + K) return 0;
        const h = v <= L ? f.H * Math.pow(v / L, 1.7) : v <= L + D ? f.H : f.H * (1 - smoothstep(L + D, L + D + K, v));
        return side * h;
      }
      return 0;
    };
    const addFeature = (f) => {
      f.ax = -f.dz; f.az = f.dx;
      const cs = [[-f.hu, f.vMin], [f.hu, f.vMin], [-f.hu, f.vMax], [f.hu, f.vMax]].map(([u, v]) => [f.cx + f.ax * u + f.dx * v, f.cz + f.az * u + f.dz * v]);
      f.x0 = Math.min(...cs.map((c) => c[0])); f.x1 = Math.max(...cs.map((c) => c[0]));
      f.z0 = Math.min(...cs.map((c) => c[1])); f.z1 = Math.max(...cs.map((c) => c[1]));
      f.mx = (f.x0 + f.x1) / 2; f.mz = (f.z0 + f.z1) / 2; f.rad = Math.hypot(f.x1 - f.x0, f.z1 - f.z0) / 2;
      if (f.type === "moguls") {
        f.gs = 6; f.gnx = Math.ceil((f.x1 - f.x0) / 6) + 3; f.gnz = Math.ceil((f.z1 - f.z0) / 6) + 3; f.gate = new Float32Array(f.gnx * f.gnz);
        const tn2 = new THREE.Vector3();
        for (let j = 0; j < f.gnz; j++) for (let i = 0; i < f.gnx; i++) { baseNormal(f.x0 + i * 6, f.z0 + j * 6, tn2); f.gate[j * f.gnx + i] = smoothstep(0.925, 0.905, tn2.y) * smoothstep(0.76, 0.80, tn2.y); }
      }
      features.push(f);
      for (let gx = Math.floor(f.x0 / FCELL); gx <= Math.floor(f.x1 / FCELL); gx++)
        for (let gz = Math.floor(f.z0 / FCELL); gz <= Math.floor(f.z1 / FCELL); gz++) {
          const k = fkey(gx, gz);
          if (!featGrid.has(k)) featGrid.set(k, []);
          featGrid.get(k).push(f);
        }
    };
    const featureH = (x, z) => {
      const arr = featGrid.get(fkey(Math.floor(x / FCELL), Math.floor(z / FCELL)));
      if (!arr) return 0;
      let h = 0, calm = -1;
      for (const f of arr) {
        if (x < f.x0 || x > f.x1 || z < f.z0 || z > f.z1) continue;
        const ex = x - f.cx, ez = z - f.cz;
        let k = 1;
        if (!f.park && f.type !== "bridge") { if (calm < 0) calm = 1 - trailMaskAt(x, z); k = calm; } // groomed runs stay smooth, continuous corduroy
        if (k > 0.001) h += k * shapeH(f, ex * f.ax + ez * f.az, ex * f.dx + ez * f.dz, x, z);
      }
      return h;
    };
    const sampleHeight = (x, z) => baseHeight(x, z) + featureH(x, z);
    const sampleNormal = (x, z, out) => {
      baseNormal(x, z, out);
      if (!featGrid.has(fkey(Math.floor(x / FCELL), Math.floor(z / FCELL)))) return out;
      const e = 0.2;
      const fx = (featureH(x + e, z) - featureH(x - e, z)) / (2 * e);
      const fz = (featureH(x, z + e) - featureH(x, z - e)) / (2 * e);
      if (fx === 0 && fz === 0) return out;
      return out.set(out.x / out.y - fx, 1, out.z / out.y - fz).normalize();
    };
    const nearFeature = (x, z, pad) => features.some((f) => x > f.x0 - pad && x < f.x1 + pad && z > f.z0 - pad && z < f.z1 + pad);

    // obstacles you can crash into (trees + rocks), hashed on a 20 m grid
    const obsGrid = new Map();
    const OBS_CELL = 20;
    const addObstacle = (o) => {
      const k = (Math.floor(o.x / OBS_CELL) + 1000) * 4096 + (Math.floor(o.z / OBS_CELL) + 1000);
      if (!obsGrid.has(k)) obsGrid.set(k, []);
      obsGrid.get(k).push(o);
    };
    const driftList = []; // wind-drift mounds {x,z,a,b,c}: lee-side snow behind boulders and trunks
    const extraRocks = []; // [x, z, size, sink] from ledges and boulder fields

    {
      const rng = mulberry32(777);
      const tn = new THREE.Vector3();
      const fall = (x, z) => { baseNormal(x, z, tn); const l = Math.hypot(tn.x, tn.z) || 1; return [tn.x / l, tn.z / l, tn.y]; };
      const offTrail = (x, z, m) => TRAILS.every((t) => z < t.z0 - 40 || z > (t.z1 ?? 1e9) + 40 || Math.abs(x - t.x(z)) > t.hw + m) && natNearest(x, z, ["bowl", "chute", "steep", "bumps", "gully"])[0] > m - 6;
      const nearCliff = (x, z) => { const c = cliffParams(x); return c.active > 0.1 && Math.abs(z - c.cz) < 70; };
      const free = (x, z, r) => features.every((f) => Math.hypot(x - f.mx, z - f.mz) > r + f.rad + 6) && Math.hypot(x - SPAWN.x, z - SPAWN.z) > 70 && !inResort(x, z, r + 10) && !nearLift(x, z, r + 12) && !PADS.some((p) => Math.hypot(x - p.x, z - p.z) < p.r + p.blend + r);

      // mogul fields, mostly lining the groomers like classic bump runs
      for (let a = 0, n = 0; a < 0 && n < 8; a++) {
        let x, z;
        const hu = 16 + rng() * 14, vl = 60 + rng() * 60;
        if (rng() < 0.65) {
          const t = TRAILS[Math.floor(rng() * TRAILS0_N)];
          z = lerp(t.z0 + 80, 950, rng());
          x = t.x(z) + (rng() < 0.5 ? -1 : 1) * (t.hw + hu + 5);
        } else { x = (rng() * 2 - 1) * 950; z = lerp(-470, 950, rng()); }
        const [dx, dz, ny] = fall(x, z);
        if (ny < 0.82 || ny > 0.975 || !free(x, z, Math.hypot(hu, vl / 2))) continue;
        let ok = true;
        for (const su of [-1, 0, 1]) for (const sv of [-1, 0, 1]) {
          const px = x - dz * su * hu + dx * sv * vl / 2, pz = z + dx * su * hu + dz * sv * vl / 2;
          if (!offTrail(px, pz, 3) || nearCliff(px, pz) || Math.abs(px) > 1050) ok = false;
        }
        if (!ok) continue;
        addFeature({ type: "moguls", cx: x, cz: z, dx, dz, hu, vMin: -vl / 2, vMax: vl / 2, S: 4.2 + rng() * 1.2, A: 0.9 + rng() * 0.5, seed: 100 + a });
        n++;
      }

      // soft bump strips along the edges of the blue cruisers (groomed corduroy stays in the middle)
      for (const t of TRAILS) if (t.name === "Collins Face") for (let z = t.z0 + 60, n2 = 0; z < Math.min(900, (t.z1 ?? 900) - 40) && n2 < 14; z += 55) for (const sd of [-1, 1]) {
        if (rng() < 0.35) continue;
        const hu = 10 + rng() * 3, vl = 60 + rng() * 30, x = t.x(z) + sd * (t.hw + 2);
        const [dx, dz, ny] = fall(x, z);
        if (ny < 0.76 || ny > 0.94 || nearCliff(x, z) || !free(x, z, Math.hypot(hu, vl / 2) * 0.6)) continue;
        addFeature({ type: "moguls", cx: x, cz: z, dx, dz, hu, vMin: -vl / 2, vMax: vl / 2, S: 5.2 + rng() * 1.0, A: 0.3 + rng() * 0.06, seed: 300 + Math.floor(z) + sd, edge: true });
        n2++;
      }
      // deep, tight bump fields on the steep black pitches: chute aprons and the bowl flanks
      for (const c of CHUTES) { macroHeight(c.tx, c.tz); const sc = c.L * 0.72, len = c.L * 0.5; addFeature({ type: "moguls", cx: c.tx + c.dx * sc, cz: c.tz + c.dz * sc, dx: c.dx, dz: c.dz, hu: c.wa - 4, vMin: -len / 2, vMax: len / 2, S: 4.4, A: 0.34, seed: 500 + c.gr * 100 }); }
      for (const [bx, bz, bs] of [[245, -880, 701], [458, -870, 702], [350, -790, 703]]) { const [dx, dz] = fall(bx, bz); addFeature({ type: "moguls", cx: bx, cz: bz, dx, dz, hu: 20, vMin: -50, vMax: 50, S: 4.6, A: 0.33, seed: bs }); }

      // natural bump runs: moguls laid down the centreline
      for (const n of NATURAL) if (n.kind === "bumps" || n.name === "Gad Valley Trees" || n.name === "Silver Fox") {
        for (let i = 0; i < n.pts.length - 1; i++) {
          const [ax, az] = n.pts[i], [bx, bz] = n.pts[i + 1], len = Math.hypot(bx - ax, bz - az);
          for (let u = 0.15; u < 0.9; u += 0.4) {
            const x = lerp(ax, bx, u), z = lerp(az, bz, u), [dx, dz, ny] = fall(x, z), vl = Math.min(70, len * 0.45);
            if (ny < 0.74 || ny > 0.95 || nearCliff(x, z)) continue;
            addFeature({ type: "moguls", cx: x, cz: z, dx, dz, hu: n.hw * 0.8, vMin: -vl / 2, vMax: vl / 2, S: 4.6, A: n.kind === "bumps" ? 0.35 : 0.31, seed: 900 + i * 7 + Math.floor(u * 10) });
          }
        }
      }
      // man-made park jumps: a line of tables and kickers down Aspen Glade, plus strays
      const parkOn = (t, z, kind, uOff = 0) => {
        const dxdz = t.x(z + 1) - t.x(z), l = Math.hypot(dxdz, 1), dx = dxdz / l, dz = 1 / l;
        const cx = t.x(z) - dz * uOff, cz = z + dx * uOff;
        const f = kind === "table"
          ? { type: "table", L: 7.5 + rng() * 1.5, H: 2.1 + rng() * 0.7, D: 5 + rng() * 2.5, K: 13 + rng() * 4, hw: 4.5 }
          : { type: "kicker", L: 5.5 + rng() * 2.5, H: 1.5 + rng() * 0.9, hw: 3.4 };
        Object.assign(f, { cx, cz, dx, dz, park: true, hu: f.hw + 2, vMin: -1, vMax: (f.type === "table" ? f.L + f.D + f.K : f.L + 3) + 1 });
        addFeature(f);
      };
      const park = TRAILS[1];
      ["kicker", "table", "table", "kicker", "table", "table", "kicker"].forEach((k, i) => parkOn(park, 260 + i * 95, k, i % 2 ? 6 : -6));

      // natural features: wind lips and rollers in the bowls, ledges with rock drops in the glades
      for (let a = 0, n = 0; a < 900 && n < 30; a++) {
        const x = (rng() * 2 - 1) * 1000, z = rng() < 0.45 ? lerp(-1060, -360, rng()) : lerp(-350, 1000, rng());
        const [dx, dz, ny] = fall(x, z);
        const hl = 10 + rng() * 12, run = 7 + rng() * 5;
        const kind = rng();
        const drop = kind < 0.55 ? 2 + rng() * 1.5 : 6 + rng() * 3; // sharp lip vs gentle roller
        if (ny < 0.78 || ny > 0.975 || !offTrail(x, z, 10) || nearCliff(x, z) || !free(x, z, hl)) continue;
        const f = { type: "lip", cx: x, cz: z, dx, dz, hl, run, drop, H: 1.2 + rng() * 1.4, wig: 1.5, seed: rng() * 6, hu: hl, vMin: -run - 2, vMax: drop + 2 };
        addFeature(f);
        n++;
        if (kind < 0.55 && rng() < 0.45) { // ledge: rocks poking out under the lip
          const cnt = 4 + Math.floor(rng() * 5);
          for (let k = 0; k < cnt; k++) {
            const u = (rng() * 2 - 1) * hl * 0.5;
            const vv = f.drop * (0.55 + rng() * 0.4) + f.wig * Math.sin(u * 0.17 + f.seed);
            extraRocks.push([x + f.ax * u + dx * vv, z + f.az * u + dz * vv, 1.1 + rng() * 1.4, 0.45]);
          }
        }
      }

      // boulder fields poking through the powder
      for (let a = 0, n = 0; a < 800 && n < 32; a++) {
        const x = (rng() * 2 - 1) * 1050, z = lerp(-1050, 1000, rng());
        if (!offTrail(x, z, 18) || nearFeature(x, z, 15) || inResort(x, z, 40) || Math.hypot(x - SPAWN.x, z - SPAWN.z) < 90) continue;
        const cnt = 6 + Math.floor(rng() * 9);
        for (let k = 0; k < cnt; k++) {
          const ang = rng() * Math.PI * 2, rr = Math.sqrt(rng()) * 22;
          const bx = x + Math.cos(ang) * rr, bz = z + Math.sin(ang) * rr;
          if (offTrail(bx, bz, 6)) extraRocks.push([bx, bz, 0.5 + rng() * rng() * 2.2, 0.4]);
        }
        n++;
      }
    }

    // fine-resolution patch meshes for every feature
    const parkMat = cordMat.clone();
    parkMat.polygonOffset = false;
    const markerMat = new THREE.MeshStandardMaterial({ color: 0xff6a13, roughness: 0.5 });
    const dyeMat = new THREE.MeshStandardMaterial({ color: 0x1f6fd1, roughness: 0.8 });
    const markers = [];
    for (const f of features) {
      const res = f.type === "moguls" ? 0.7 : f.type === "lip" ? 0.6 : 0.4;
      const nx = Math.ceil((f.x1 - f.x0) / res) + 1, nz = Math.ceil((f.z1 - f.z0) / res) + 1;
      const pos = new Float32Array(nx * nz * 3), uv = new Float32Array(nx * nz * 2), col = new Float32Array(nx * nz * 3);
      const hs = new Float32Array(nx * nz), inRect = new Uint8Array(nx * nz);
      for (let j = 0; j < nz; j++)
        for (let i = 0; i < nx; i++) {
          const k = j * nx + i, x = f.x0 + i * res, z = f.z0 + j * res;
          const ex = x - f.cx, ez = z - f.cz, u = ex * f.ax + ez * f.az, v = ex * f.dx + ez * f.dz;
          const h = featureH(x, z);
          hs[k] = h;
          inRect[k] = Math.abs(u) <= f.hu && v >= f.vMin && v <= f.vMax ? 1 : 0;
          const off = f.park ? 0.12 * smoothstep(0, 0.25, h) : f.type === "moguls" ? 0.03 * smoothstep(0, 0.12, h) : 0.03;
          pos[k * 3] = x; pos[k * 3 + 1] = baseHeight(x, z) + h + off; pos[k * 3 + 2] = z;
          if (f.park) { uv[k * 2] = u / 4; uv[k * 2 + 1] = v / 4; } else { uv[k * 2] = x / 6; uv[k * 2 + 1] = z / 6; }
          const shade = f.type === "moguls" ? lerp(0.955, 1, clamp(h / f.A, 0, 1)) : 0.98; // faint trough shading only
          col[k * 3] = shade * 0.97; col[k * 3 + 1] = shade * 0.985; col[k * 3 + 2] = Math.min(1, shade * 1.01);
        }
      const idx = [];
      const keep = (a) => (f.type === "moguls" ? inRect[a] && hs[a] > 0.012 : hs[a] > 0.003);
      for (let j = 0; j < nz - 1; j++)
        for (let i = 0; i < nx - 1; i++) {
          const v00 = j * nx + i, v10 = v00 + 1, v01 = v00 + nx, v11 = v01 + 1;
          if (keep(v00) || keep(v10) || keep(v01) || keep(v11)) idx.push(v00, v01, v10, v10, v01, v11);
        }
      if (!idx.length) continue;
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
      g.setAttribute("color", new THREE.BufferAttribute(col, 3));
      g.setIndex(idx);
      g.computeVertexNormals();
      const mesh = new THREE.Mesh(g, f.park ? parkMat : snowMat);
      mesh.receiveShadow = mesh.castShadow = true;
      scene.add(mesh);

      if (f.park) { // orange lip poles + blue dye line across each lip and knuckle
        const at = (u, v) => { const x = f.cx + f.ax * u + f.dx * v, z = f.cz + f.az * u + f.dz * v; return [x, z, sampleHeight(x, z) + 0.12]; };
        const lines = f.type === "table" ? [f.L, f.L + f.D] : [f.L];
        lines.forEach((v, li) => {
          for (const s of [-1, 1]) markers.push(at(s * (f.hw + 0.4), v - 0.3));
          const [x, z, y] = at(0, v - 0.2);
          const strip = new THREE.Mesh(new THREE.BoxGeometry(f.hw * 2 - 0.6, 0.03, 0.28), li === 0 ? dyeMat : markerMat);
          strip.position.set(x, y + 0.01, z);
          strip.rotation.y = Math.atan2(-f.az, f.ax);
          scene.add(strip);
        });
      }
    }
    if (markers.length) {
      const poles = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.035, 0.035, 1.3, 6).translate(0, 0.65, 0), markerMat, markers.length);
      const m = new THREE.Matrix4();
      markers.forEach(([x, z, y], i) => poles.setMatrixAt(i, m.makeTranslation(x, y - 0.1, z)));
      poles.castShadow = true;
      poles.computeBoundingSphere();
      scene.add(poles);
    }

    /* ---------- groomed corduroy ribbons ---------- */
    for (let ti2 = 0; ti2 < TRAILS.length; ti2++) {
      const t = TRAILS[ti2];
      const ACR = 12, step = 3;
      const zs = [];
      for (let z = t.z0 + 15; z <= Math.min(HALF - 3, t.z1 ?? 1e9); z += step) { if (inResort(t.x(z), z, 8)) break; zs.push(z); }
      const pos = [], uv = [], idx = [];
      let dist = 0, px0 = t.x(zs[0]);
      zs.forEach((z, k) => {
        const cx = t.x(z);
        if (k > 0) dist += Math.hypot(cx - px0, step);
        px0 = cx;
        const dxdz = t.x(z + 0.5) - t.x(z - 0.5);
        const len = Math.hypot(1, dxdz), qx = 1 / len, qz = -dxdz / len;
        const hwL = t.hw - 1.5 + 2.5 * vnoise(z * 0.06, ti2 * 7 + 1);
        const hwR = t.hw - 1.5 + 2.5 * vnoise(z * 0.06, ti2 * 7 + 4);
        for (let a = 0; a <= ACR; a++) {
          const s = (a / ACR) * 2 - 1;
          const w = s < 0 ? hwL : hwR;
          const x = cx + qx * s * w, zz = z + qz * s * w;
          pos.push(x, baseHeight(x, zz) + 0.1, zz);
          uv.push((s * w) / 4, dist / 4);
        }
      });
      const R = ACR + 1;
      for (let k = 0; k < zs.length - 1; k++)
        for (let a = 0; a < ACR; a++) {
          const v00 = k * R + a, v10 = v00 + 1, v01 = v00 + R, v11 = v01 + 1;
          idx.push(v00, v01, v10, v10, v01, v11);
        }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
      g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
      g.setIndex(idx);
      g.computeVertexNormals();
      const m = new THREE.Mesh(g, cordMat);
      m.receiveShadow = true;
      scene.add(m);
    }

    /* ---------- distant alpine ring ---------- */
    {
      const AS = 320, RS = 48, R0 = 1050, R1 = 9500;
      const pos = new Float32Array((AS + 1) * (RS + 1) * 3), uv = new Float32Array((AS + 1) * (RS + 1) * 2);
      const idx = [];
      const id = (a, k) => k * (AS + 1) + a;
      for (let k = 0; k <= RS; k++) {
        const r = R0 * Math.pow(R1 / R0, k / RS);
        for (let a = 0; a <= AS; a++) {
          const th = ((a % AS) / AS) * Math.PI * 2;
          const x = Math.cos(th) * r, z = Math.sin(th) * r;
          const dOut = Math.max(Math.abs(x), Math.abs(z)) - HALF;
          let h;
          if (dOut < 0) h = computeHeight(x, z) - 1.5 - 14 * smoothstep(0, 60, -dOut);
          else {
            const edge = computeHeight(clamp(x, -HALF, HALF), clamp(z, -HALF, HALF));
            const peaks = Math.pow(ridged(x * 0.00045, z * 0.00045, 5, 77), 1.6) * 1900 * smoothstep(300, 2600, dOut);
            h = edge * (1 - smoothstep(0, 1100, dOut)) + peaks + fbm(x * 0.003, z * 0.003, 3, 8) * 25 * smoothstep(0, 200, dOut) - 1.5 * (1 - smoothstep(0, 150, dOut));
          }
          const o = id(a, k);
          pos[o * 3] = x; pos[o * 3 + 1] = h; pos[o * 3 + 2] = z;
          uv[o * 2] = x / 40; uv[o * 2 + 1] = z / 40;
        }
      }
      for (let k = 0; k < RS; k++)
        for (let a = 0; a < AS; a++) {
          const v00 = id(a, k), vX = id(a, k + 1), vZ = id(a + 1, k), v11 = id(a + 1, k + 1);
          idx.push(v00, vZ, vX, vX, vZ, v11);
        }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
      g.setIndex(idx);
      g.computeVertexNormals();
      const n = g.attributes.normal.array, col = new Float32Array(pos.length);
      for (let i = 0; i < pos.length / 3; i++) {
        const rock = (1 - smoothstep(0.55, 0.78, n[i * 3 + 1] + 0.12 * vnoise(pos[i * 3] * 0.01, pos[i * 3 + 2] * 0.01, 3)));
        col[i * 3] = lerp(0.95, 0.12, rock); col[i * 3 + 1] = lerp(0.96, 0.115, rock); col[i * 3 + 2] = lerp(1, 0.11, rock);
      }
      g.setAttribute("color", new THREE.BufferAttribute(col, 3));
      const ringMat = new THREE.MeshStandardMaterial({ map: powder.map, roughness: 0.9, vertexColors: true });
      scene.add(new THREE.Mesh(g, ringMat));
    }

    /* ---------- snow-dusted pines (instanced) ---------- */
    const treeGeo = (() => {
      const parts = [];
      const rnd = mulberry32(99);
      const green = new THREE.Color(0.03, 0.08, 0.045), snowC = new THREE.Color(0.86, 0.89, 0.93);
      for (let k = 0; k < 5; k++) {
        const t = k / 4;
        const radius = lerp(2.3, 0.7, t), height = lerp(3.4, 2.4, t), y = 1.5 + k * 1.75;
        const g = new THREE.ConeGeometry(radius, height, 8, 2);
        const p = g.attributes.position;
        for (let i = 0; i < p.count; i++) {
          let px = p.getX(i), py = p.getY(i), pz = p.getZ(i);
          if (py < -height / 2 + 0.01) { const j = 1 + (rnd() - 0.5) * 0.3; px *= j; pz *= j; py -= 0.35 * rnd(); }
          p.setXYZ(i, px, py + y + height / 2, pz);
        }
        g.computeVertexNormals();
        const nn = g.attributes.normal, cols = new Float32Array(p.count * 3), c = new THREE.Color();
        for (let i = 0; i < p.count; i++) {
          const s = clamp(smoothstep(0.25, 0.6, nn.getY(i)) * (0.35 + 0.8 * rnd()), 0, 1);
          c.copy(green).lerp(snowC, s);
          cols[i * 3] = c.r; cols[i * 3 + 1] = c.g; cols[i * 3 + 2] = c.b;
        }
        g.setAttribute("color", new THREE.BufferAttribute(cols, 3));
        parts.push(g);
      }
      return mergeGeometries(parts);
    })();
    const trunkGeo = new THREE.CylinderGeometry(0.16, 0.3, 2.4, 6).translate(0, 1.2, 0);
    const foliageMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.88 });
    const trunkMat = new THREE.MeshStandardMaterial({ color: 0x3b2a1e, roughness: 0.95 });

    /* ---------- Little Cottonwood forests: Douglas fir, subalpine fir, Engelmann spruce, aspen, krummholz (chunked instancing) ---------- */
    const CASTCHUNK = []; // shadow-casting chunks only cast while they are near the player (the shadow frustum is +/-75 m), so distant chunks add nothing to the shadow pass
    const MESHCULL = [], _mcV = new THREE.Vector3(); // small single meshes (props, fixtures, building details) get the same size-based draw distance
    const FARCULL = []; // small ground clutter that is switched off beyond `far` metres (re-evaluated whenever the camera has moved 40 m)
    const chunkedIM = (geo, mat, items, place, { cast = false, cell = 400, color = null, far = 0 } = {}) => {
      const cells = new Map(), m = new THREE.Matrix4(), out = [];
      for (const it of items) { const k = Math.floor((it.x + 1300) / cell) * 64 + Math.floor((it.z + 1300) / cell); if (!cells.has(k)) cells.set(k, []); cells.get(k).push(it); }
      for (const arr of cells.values()) {
        const im = new THREE.InstancedMesh(geo, mat, arr.length);
        arr.forEach((it, i) => { place(it, m); im.setMatrixAt(i, m); if (color) im.setColorAt(i, color(it)); });
        im.castShadow = cast; im.receiveShadow = true; im.computeBoundingSphere(); scene.add(im); out.push(im);
        if (far) FARCULL.push({ im, far, c: im.boundingSphere.center, r: im.boundingSphere.radius, ver: im.instanceMatrix.version });
        if (cast) { let x0 = 1e9, x1 = -1e9, z0 = 1e9, z1 = -1e9; for (const it of arr) { if (it.x < x0) x0 = it.x; if (it.x > x1) x1 = it.x; if (it.z < z0) z0 = it.z; if (it.z > z1) z1 = it.z; } CASTCHUNK.push({ im, x0: x0 - 8, x1: x1 + 8, z0: z0 - 8, z1: z1 + 8 }); }
      }
      return out;
    };
    /* ---------- distance LOD for the big forests: each 400 m cell holds up to four InstancedMeshes (shadow-casting full detail < 140 m, full detail < 420 m, 3-cone stand-ins < 1000 m, 2-cone beyond);
       instances are re-sorted between them (a few cells per frame, only after the camera has moved 40 m), so near trees are untouched and far slopes cost ~1/6 of the triangles ---------- */
    const TLOD = { cells: [], R: [140, 420, 1000], last: new THREE.Vector3(1e9, 0, 1e9), pending: false, i: 0, stats: [0, 0, 0, 0] };
    const lodChunkedIM = (geos, mat, items, place, { cast = false, cell = 400, color = null } = {}) => {
      const cells = new Map(), m = new THREE.Matrix4(), cc0 = new THREE.Color();
      for (const it of items) { const k = Math.floor((it.x + 1300) / cell) * 64 + Math.floor((it.z + 1300) / cell); if (!cells.has(k)) cells.set(k, []); cells.get(k).push(it); }
      const levelGeo = [geos[0], geos[0], geos[1], geos[2]];
      for (const arr of cells.values()) {
        const n = arr.length, mats = new Float32Array(n * 16), cols = color ? new Float32Array(n * 3) : null;
        let x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9, z0 = 1e9, z1 = -1e9;
        arr.forEach((it, i) => {
          place(it, m); m.toArray(mats, i * 16); const e = m.elements;
          if (e[12] < x0) x0 = e[12]; if (e[12] > x1) x1 = e[12]; if (e[13] < y0) y0 = e[13]; if (e[13] > y1) y1 = e[13]; if (e[14] < z0) z0 = e[14]; if (e[14] > z1) z1 = e[14];
          if (cols) { const c = color(it); cols[i * 3] = c.r; cols[i * 3 + 1] = c.g; cols[i * 3 + 2] = c.b; }
        });
        const ims = levelGeo.map((g, L) => {
          const im = new THREE.InstancedMesh(g, mat, n); im.castShadow = cast && L === 0; im.receiveShadow = true;
          if (cols) im.setColorAt(0, cc0.setRGB(1, 1, 1));
          im.boundingSphere = new THREE.Sphere(new THREE.Vector3((x0 + x1) / 2, (y0 + y1) / 2 + 8, (z0 + z1) / 2), Math.hypot(x1 - x0, y1 - y0 + 16, z1 - z0) / 2 + 6); // whole-cell sphere: frustum culling stays per cell
          im.frustumCulled = true; scene.add(im); return im;
        });
        const c = { ims, mats, cols, n, x0: x0 - 6, x1: x1 + 6, y0: y0 - 2, y1: y1 + 20, z0: z0 - 6, z1: z1 + 6, mode: -2, idx: [0, 0, 0, 0] };
        TLOD.cells.push(c); lodFill(c, 0); // starts as the original full-detail layout
      }
    };
    const lodFill = (c, L) => { // every instance of the cell in one level
      const im = c.ims[L]; im.instanceMatrix.array.set(c.mats); im.instanceMatrix.needsUpdate = true;
      if (c.cols) { im.instanceColor.array.set(c.cols); im.instanceColor.needsUpdate = true; }
      for (let k = 0; k < 4; k++) { const cnt = k === L ? c.n : 0; if (c.ims[k].count !== cnt) c.ims[k].count = cnt; c.ims[k].visible = cnt > 0; }
      c.mode = L;
    };
    const lodApply = (c, cx, cy, cz) => {
      const R = TLOD.R, dxn = Math.max(c.x0 - cx, 0, cx - c.x1), dyn = Math.max(c.y0 - cy, 0, cy - c.y1), dzn = Math.max(c.z0 - cz, 0, cz - c.z1);
      const dxf = Math.max(Math.abs(cx - c.x0), Math.abs(cx - c.x1)), dyf = Math.max(Math.abs(cy - c.y0), Math.abs(cy - c.y1)), dzf = Math.max(Math.abs(cz - c.z0), Math.abs(cz - c.z1));
      const dn = Math.sqrt(dxn * dxn + dyn * dyn + dzn * dzn), df = Math.sqrt(dxf * dxf + dyf * dyf + dzf * dzf);
      let L = -1; // whole cell in one level?
      if (df < R[0]) L = 0; else if (dn >= R[0] && df < R[1]) L = 1; else if (dn >= R[1] && df < R[2]) L = 2; else if (dn >= R[2]) L = 3;
      if (L >= 0) { if (c.mode !== L) lodFill(c, L); return; }
      const idx = c.idx; idx[0] = idx[1] = idx[2] = idx[3] = 0; const M = c.mats, r0 = R[0] * R[0], r1 = R[1] * R[1], r2 = R[2] * R[2];
      for (let i = 0; i < c.n; i++) {
        const dx = M[i * 16 + 12] - cx, dy = M[i * 16 + 13] - cy, dz = M[i * 16 + 14] - cz, d2 = dx * dx + dy * dy + dz * dz, l = d2 < r0 ? 0 : d2 < r1 ? 1 : d2 < r2 ? 2 : 3, im = c.ims[l], j = idx[l]++;
        im.instanceMatrix.array.set(M.subarray(i * 16, i * 16 + 16), j * 16); if (c.cols) im.instanceColor.array.set(c.cols.subarray(i * 3, i * 3 + 3), j * 3);
      }
      for (let k = 0; k < 4; k++) { const im = c.ims[k]; im.count = idx[k]; im.visible = idx[k] > 0; if (idx[k]) { im.instanceMatrix.needsUpdate = true; if (c.cols) im.instanceColor.needsUpdate = true; } }
      c.mode = 4;
    };
    const lodTick = (pos) => { // 10 cells per frame; a new sweep starts when the camera is 40 m from where the last one began
      if (!TLOD.pending) { if (pos.distanceToSquared(TLOD.last) < 1600) return; TLOD.jump = pos.distanceToSquared(TLOD.last) > 90000; TLOD.last.copy(pos); TLOD.pending = true; TLOD.i = 0; for (const f of FARCULL) { if (f.dead) continue; if (f.im.instanceMatrix.version !== f.ver) { f.dead = true; f.im.layers.set(0); f.im.frustumCulled = false; continue; } f.im.layers.set(f.c.distanceTo(pos) - f.r < f.far ? 0 : 5); } // (layer 5 is never rendered; someone re-writing a mesh's matrices un-registers it)
        for (const f of MESHCULL) { _mcV.copy(f.bs).applyMatrix4(f.o.matrixWorld); f.o.layers.set(_mcV.distanceTo(pos) - f.R < f.far ? 0 : 5); }
        for (const f of CASTCHUNK) { const dx = Math.max(f.x0 - P.pos.x, 0, P.pos.x - f.x1), dz = Math.max(f.z0 - P.pos.z, 0, P.pos.z - f.z1); f.im.castShadow = dx * dx + dz * dz < 12100; } SH.force = true; }
      const per = TLOD.jump ? 1e9 : 24; // a teleport / long jump re-sorts everything at once
      for (let k = 0; k < per && TLOD.i < TLOD.cells.length; k++, TLOD.i++) lodApply(TLOD.cells[TLOD.i], TLOD.last.x, TLOD.last.y, TLOD.last.z);
      if (TLOD.i >= TLOD.cells.length) TLOD.pending = false;
    };
    const SNOWV = new THREE.Color(0.86, 0.89, 0.93);
    const colorize = (g, base, snowK, rnd) => { // per-vertex frost: more snow on upward-facing surfaces
      const nn = g.attributes.normal, n = g.attributes.position.count, cols = new Float32Array(n * 3), c = new THREE.Color();
      for (let i = 0; i < n; i++) {
        const sn = clamp(smoothstep(0.2, 0.6, nn.getY(i)) * snowK * (0.35 + 0.8 * rnd()), 0, 1);
        c.copy(base).lerp(SNOWV, sn); const v = 0.88 + 0.24 * rnd();
        cols[i * 3] = c.r * v; cols[i * 3 + 1] = c.g * v; cols[i * 3 + 2] = c.b * v;
      }
      g.setAttribute("color", new THREE.BufferAttribute(cols, 3));
      return g;
    };
    const mkRockGeo = (detail, amp, seed) => { // weathered smooth-shaded boulder: merged verts, low-frequency displacement, snow on top
      let g = new THREE.IcosahedronGeometry(1, detail);
      g.deleteAttribute("normal"); g.deleteAttribute("uv");
      g = mergeVertices(g, 1e-3);
      const p = g.attributes.position, uv = new Float32Array(p.count * 2);
      for (let i = 0; i < p.count; i++) {
        const x = p.getX(i), y = p.getY(i), z = p.getZ(i);
        const n = Math.sin(x * 3.1 + seed) * Math.sin(y * 2.7 + seed * 1.3) * Math.sin(z * 3.5 + seed * 0.7) + 0.5 * Math.sin(x * 7.3 + y * 5.1 + seed) * Math.sin(z * 6.7 - y * 4.3);
        const k = 1 + amp * n;
        p.setXYZ(i, x * k, y * k * 0.78, z * k);
        uv[i * 2] = Math.atan2(z, x) / Math.PI * 1.2; uv[i * 2 + 1] = y * 0.9;
      }
      g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
      g.computeVertexNormals();
      const nn = g.attributes.normal, cols = new Float32Array(p.count * 3);
      for (let i = 0; i < p.count; i++) { const sn = smoothstep(0.45, 0.8, nn.getY(i)); cols[i * 3] = lerp(0.62, 1, sn); cols[i * 3 + 1] = lerp(0.6, 1, sn); cols[i * 3 + 2] = lerp(0.57, 1.02, sn); }
      g.setAttribute("color", new THREE.BufferAttribute(cols, 3));
      return g;
    };
    const SPECIES = (() => {
      const bark = new THREE.Color(0.1, 0.065, 0.045);
      const conifer = (o, seed, lod = 0) => { // lod 0 = the full-detail tree; 1 / 2 = distant stand-ins with the same silhouette, palette and frost (3 / 2 stacked cones)
        const rnd = mulberry32(seed), parts = [], base = new THREE.Color(...o.col);
        const T = lod === 0 ? o.tiers : lod === 1 ? 3 : 2, seg = lod === 0 ? 7 : lod === 1 ? 5 : 4, kf = o.tiers / T;
        if (lod < 2) { const g = new THREE.CylinderGeometry(o.tr * 0.7, o.tr, o.h * 0.85, lod === 0 ? 6 : 4, 1, true).translate(0, o.h * 0.425, 0); parts.push(colorize(g, bark, 0.0, rnd)); }
        for (let k = 0; k < T; k++) {
          const t = k / (T - 1), radius = lerp(o.r0, o.r1, Math.pow(t, 0.85)) * (lod ? 1.12 : 1), height = lerp(o.th0, o.th1, t) * (lod ? kf * 0.92 : 1), y = o.y0 + k * o.step * (lod ? kf : 1);
          const g = new THREE.ConeGeometry(radius, height, seg, 1, true), p = g.attributes.position;
          for (let i = 0; i < p.count; i++) {
            let px = p.getX(i), py = p.getY(i), pz = p.getZ(i);
            const low = 1 - smoothstep(-height / 2, height / 2, py), j = 1 + (rnd() - 0.5) * 0.28 * low;
            px *= j; pz *= j; py -= o.droop * radius * low * (0.4 + rnd() * 0.6);
            p.setXYZ(i, px, py + y + height / 2, pz);
          }
          g.computeVertexNormals();
          parts.push(colorize(g, base, o.snow, rnd));
        }
        return mergeGeometries(parts);
      };
      const coni = (o, seed) => ({ geo: conifer(o, seed), lod: [conifer(o, seed, 1), conifer(o, seed, 2)] });
      const aspen = (seed, lod = 0) => {
        const rnd = mulberry32(seed), parts = [], white = new THREE.Color(0.7, 0.7, 0.66), twig = new THREE.Color(0.38, 0.33, 0.28);
        parts.push(colorize(new THREE.CylinderGeometry(0.1, 0.17, 9.5, lod === 0 ? 6 : 4, 1, true).translate(0, 4.75, 0), white, 0.25, rnd));
        for (let k = 0; k < (lod === 0 ? 11 : lod === 1 ? 5 : 2); k++) {
          const y = 3 + rnd() * 6, len = 1.2 + rnd() * 2.0 * (1.1 - (y - 3) / 12), tilt = 0.45 + rnd() * 0.5, yaw = rnd() * Math.PI * 2;
          const g = new THREE.CylinderGeometry(0.018, 0.05, len * (lod ? 1.3 : 1), lod ? 3 : 4).translate(0, len * (lod ? 1.3 : 1) / 2, 0).rotateZ(tilt).rotateY(yaw).translate(0, y, 0);
          parts.push(colorize(g, rnd() < 0.5 ? white : twig, 0.7, rnd));
        }
        return mergeGeometries(parts);
      };
      const krum = (seed) => { // wind-bent subalpine fir: low, sheared downwind (+x), heavily frosted
        const rnd = mulberry32(seed), parts = [], base = new THREE.Color(0.035, 0.075, 0.055);
        for (let k = 0; k < 6; k++) {
          const ox = (rnd() - 0.2) * 1.8, oz = (rnd() - 0.5) * 1.6, radius = 0.9 + rnd() * 0.9, height = 1.0 + rnd() * 0.9, y = rnd() * 0.5;
          const g = new THREE.ConeGeometry(radius, height, 6, 1, true), p = g.attributes.position;
          for (let i = 0; i < p.count; i++) { const py = p.getY(i) + height / 2 + y; p.setXYZ(i, p.getX(i) + ox + py * 0.55, py, p.getZ(i) + oz); }
          g.computeVertexNormals(); parts.push(colorize(g, base, 1.7, rnd));
        }
        return mergeGeometries(parts);
      };
      const whitebark = (seed) => { // gnarled flag-tree: bent, twisted trunk with branches and snow-laden foliage streaming only to the lee (+x = prevailing wind)
        const rnd = mulberry32(seed), parts = [], bk = new THREE.Color(0.2, 0.17, 0.14), base = new THREE.Color(0.04, 0.085, 0.06);
        const cp = [[0, 0, 0], [0.18, 0.9, 0.1], [0.42, 1.7, -0.12], [0.85, 2.45, 0.08], [1.5, 3.0, 0]].map((a) => new THREE.Vector3(...a));
        { const g = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(cp), 12, 0.15, 5, false); const p = g.attributes.position; for (let i = 0; i < p.count; i++) { const py = p.getY(i), k = 1 - py / 3.2; p.setX(i, p.getX(i) + (p.getX(i) - cp[0].x) * 0 + Math.sin(py * 5) * 0.03); p.setZ(i, p.getZ(i) * (0.7 + 0.5 * k)); } g.computeVertexNormals(); parts.push(colorize(g, bk, 0.25, rnd)); }
        for (let k = 0; k < 9; k++) {
          const t = 0.2 + 0.8 * (k / 8), c = new THREE.CatmullRomCurve3(cp).getPoint(Math.min(1, t)), radius = (0.85 - 0.4 * t) * (0.8 + rnd() * 0.5), height = 0.7 + rnd() * 0.5;
          const g = new THREE.ConeGeometry(radius, height, 6, 1, true), p = g.attributes.position, lee = 0.5 + rnd() * 1.0;
          for (let i = 0; i < p.count; i++) { const py = p.getY(i) + height / 2; p.setXYZ(i, p.getX(i) * (1.0 + 0.5 * py) + c.x + lee * (0.4 + py * 0.5), py * 0.8 + c.y - 0.1, p.getZ(i) * 0.75 + c.z + (rnd() - 0.5) * 0.4); }
          g.computeVertexNormals(); parts.push(colorize(g, base, 0.7, rnd)); // rime on the upper surfaces
        }
        return mergeGeometries(parts);
      };
      const matKrum = (seed) => { // low gnarled mat krummholz: rounded, wind-sheared dark clumps with a light rime on top (no spikes)
        const rnd = mulberry32(seed), parts = [], base = new THREE.Color(0.035, 0.07, 0.05);
        for (let k = 0; k < 8; k++) {
          const ox = (rnd() - 0.3) * 2.2, oz = (rnd() - 0.5) * 1.9, rad = 0.55 + rnd() * 0.55, hh = 0.45 + rnd() * 0.45, y = 0.2 + rnd() * 0.5;
          const g0 = new THREE.IcosahedronGeometry(1, 1); g0.deleteAttribute("uv"); const g = mergeVertices(g0.deleteAttribute("normal") || g0, 1e-3), p = g.attributes.position, uv = new Float32Array(p.count * 2);
          for (let i = 0; i < p.count; i++) { const px = p.getX(i) * rad, py = Math.max(p.getY(i), -0.2) * hh + y, pz = p.getZ(i) * rad * 0.85, n = 1 + 0.18 * Math.sin(px * 7 + py * 5 + seed); p.setXYZ(i, px * n + ox + py * 0.5, py * n, pz * n + oz); uv[i * 2] = px; uv[i * 2 + 1] = py; }
          g.setAttribute("uv", new THREE.BufferAttribute(uv, 2)); g.computeVertexNormals(); parts.push(colorize(g, base, 0.5, rnd));
        }
        return mergeGeometries(parts);
      };
      return [
        { ...coni({ h: 13, tr: 0.32, tiers: 7, r0: 2.5, r1: 0.5, th0: 3.4, th1: 2.2, step: 1.55, y0: 1.6, droop: 0.18, snow: 0.7, col: [0.035, 0.085, 0.045] }, 11), H: 13, R: 0.38, cast: true },   // Douglas fir
        { ...coni({ h: 12, tr: 0.26, tiers: 8, r0: 1.35, r1: 0.25, th0: 3.0, th1: 2.0, step: 1.3, y0: 1.4, droop: 0.06, snow: 0.8, col: [0.03, 0.078, 0.062] }, 22), H: 12, R: 0.3, cast: true }, // subalpine fir
        { ...coni({ h: 11, tr: 0.3, tiers: 6, r0: 2.0, r1: 0.5, th0: 3.2, th1: 2.2, step: 1.6, y0: 1.5, droop: 0.3, snow: 0.65, col: [0.04, 0.092, 0.082] }, 33), H: 11, R: 0.34, cast: true },  // Engelmann spruce
        { geo: aspen(44), lod: [aspen(44, 1), aspen(44, 2)], H: 9.5, R: 0.2, cast: true },                                                                                                                                      // aspen
        { geo: krum(55), H: 2.4, R: 0.55, cast: false },                                                                                                                                     // krummholz
        { geo: whitebark(66), H: 3.4, R: 0.5, cast: false },
        { geo: matKrum(77), H: 1.5, R: 0.8, cast: false },                                                                                                                                   // low mat krummholz                                                                                                                                 // whitebark / subalpine wind flag-tree
      ];
    })();
    const ELEV0 = [[sampleHeight(-20, 949), 7850], [sampleHeight(LODGES[1].x, LODGES[1].z), 9200], [sampleHeight(SPAWN.x, SPAWN.z), 11500]];
    const eFt = (y) => (y <= ELEV0[1][0] ? lerp(7850, 9200, clamp((y - ELEV0[0][0]) / (ELEV0[1][0] - ELEV0[0][0]), -0.3, 1)) : lerp(9200, 11500, clamp((y - ELEV0[1][0]) / (ELEV0[2][0] - ELEV0[1][0]), 0, 1.1)));
    const TREELINE_FT = 10850; // the real forest now thins gradually all the way up to 10,850 ft (was a hard stop at 10,200 ft)
    // ski avenues: every non-glade run keeps a crisp cleared corridor (about 18-28 m wide) through the timber
    const avRuns = RUNS.filter((r) => r.kind !== "glade").map((r) => { let x0 = 1e9, x1 = -1e9, z0 = 1e9, z1 = -1e9; for (const p of r.pts) { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); z0 = Math.min(z0, p[1]); z1 = Math.max(z1, p[1]); } return { r, clear: clamp(r.hw, 9, 14) + 2.5, x0, x1, z0, z1 }; });
    const inAvenue = (x, z) => { for (const a of avRuns) { const c = a.clear + 2; if (x < a.x0 - c || x > a.x1 + c || z < a.z0 - c || z > a.z1 + c) continue; if (polyDist(x, z, a.r.pts) < Math.max(a.clear, a.r.hw + 1.5)) return true; } return false; };
    const treeAll = [];
    {
      const rng = mulberry32(1337);
      const tmpN = new THREE.Vector3(), occ = new Map();
      const okSpace = (x, z, r) => {
        const cx = Math.floor(x / 3), cz = Math.floor(z / 3);
        for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) { const arr = occ.get((cx + a + 500) * 2048 + (cz + b + 500)); if (arr) for (const o of arr) if (Math.hypot(o[0] - x, o[1] - z) < r + o[2]) return false; }
        const k = (cx + 500) * 2048 + (cz + 500); if (!occ.has(k)) occ.set(k, []); occ.get(k).push([x, z, r]); return true;
      };
      let nLow = 0, nHigh = 0; // lower forest keeps its original 21,000-tree budget (same look as before); the new high band has its own budget
      for (let a = 0; a < 1300000 && (nLow < 21000 || nHigh < 5200); a++) {
        const x = (rng() * 2 - 1) * 1150, z = lerp(-905, HALF - 20, rng());
        const y = sampleHeight(x, z), ft = eFt(y);
        if (ft > TREELINE_FT || (ft > 10200 ? nHigh >= 5200 : nLow >= 21000)) continue; // timber stops at 10,850 ft, feathered out well before that
        const alt = smoothstep(10850, 8700, ft), fth = 1 - 0.8 * smoothstep(10300, 10850, ft); // alt: 1 in the lower canyon, 0 at the treeline; fth: feathered thinning of the last 550 ft
        const z3 = smoothstep(9150, 8850, ft), z2 = 1 - z3;
        let dens = fbm(x * 0.006, z * 0.006, 3, 99) * 0.5 + 0.5; dens = dens * dens * 1.9 * 1.6;
        const glade = smoothstep(0.22, 0.34, fbm(x * 0.011 + 7, z * 0.011 - 3, 2, 41)); // gladed tree-skiing pockets
        dens *= lerp(1, 0.22, glade) * (0.45 + 0.55 * alt) * fth;
        dens *= z3 * 1.55 + z2 * (0.5 * (1 - 0.85 * smoothstep(0.02, 0.24, fbm(x * 0.013 + 11, z * 0.013 + 5, 2, 77)))); // dense lower timber; sunlit meadow pockets higher up
        for (const o of OPEN_RUNS) { const dd = Math.hypot(x - o.x, z - o.z) - o.r; if (dd > 0 && dd < 70) dens *= 1.5; } // dense wall of forest framing each open run
        if (rng() > Math.min(1, dens)) continue;
        let near = false;
        for (const t of TRAILS) if (z > t.z0 - 40 && z < (t.z1 ?? 1e9) + 40 && Math.abs(x - t.x(z)) < t.hw + 7) { near = true; break; }
        if (near) continue;
        if (inAvenue(x, z)) continue;
        if (z < -905 || inCirque(x, z, 90) || inBowlZone(x, z, 6)) continue; // pristine high-alpine bowls and natural runs: no trees at all
        const inGl = inGladeZone(x, z);
        if (inGl && rng() > 0.5) continue; // gladed tree pockets: a loose, skiable canopy
        sampleNormal(x, z, tmpN);
        if (tmpN.y < (z < -520 ? 0.72 : 0.8)) continue;
        if (Math.hypot(x - SPAWN.x, z - SPAWN.z) < 80) continue;
        if (inOpenRun(x, z, 6) || nearFeature(x, z, 6) || inCirque(x, z, 25) || inResort(x, z, 14) || nearLift(x, z, 9) || PADS.some((p) => Math.hypot(x - p.x, z - p.z) < p.r + (p.blend || 0) + 8)) continue;
        const cv = (sampleHeight(x + 9, z) + sampleHeight(x - 9, z) + sampleHeight(x, z + 9) + sampleHeight(x, z - 9)) / 4 - y; // >0 = gully, <0 = ridge
        const gully = clamp(cv / 1.5, 0, 1), ridge = clamp(-cv / 1.5, 0, 1);
        if (rng() > Math.min(1, 0.4 + 0.9 * gully + 0.55 * ridge)) continue; // cluster along gullies and ridgelines
        // species by elevation, moisture and grove noise
        const low = smoothstep(9300, 8000, ft), grove = fbm(x * 0.02 + 3, z * 0.02 + 9, 2, 13);
        let sp;
        if (ft > 9300 && rng() < smoothstep(10000, 10850, ft) * 0.4 * (0.3 + 0.7 * Math.max(ridge, 1 - smoothstep(0.82, 0.93, tmpN.y)))) sp = 4;
        else if (rng() < (1 - smoothstep(9300, 9900, ft)) * clamp(0.08 + 0.35 * gully + (grove > -0.05 ? 0.5 : 0.1) * (1 - z3 * 0.85) * smoothstep(8600, 9300, ft) + (grove > 0.15 ? 0.3 : 0) * z2 + glade * 0.3 + 0.1 * low, 0, 0.88)) sp = 3;
        else { const wD = 0.12 + 0.5 * low, wS = 0.55 * (1 - low) + 0.1, wP = 0.35, q = rng() * (wD + wS + wP); sp = q < wD ? 0 : q < wD + wS ? 1 : 2; }
        const sc = sp === 4 ? 0.7 + rng() * 0.7 : sp === 3 ? 0.8 + rng() * 0.5 : (0.65 + rng() * 0.5) * lerp(0.6, 1.25, alt);
        const S = SPECIES[sp];
        if (!okSpace(x, z, inGl ? 3.3 : sp === 3 ? 1.4 : sp === 4 ? 1.8 : 2.0 * sc)) continue;
        const t = { x, z, y: y - 0.3, sp, s: sc, sy: sc * (0.92 + rng() * 0.25), rot: sp === 4 ? Math.atan2(-WIND.z, WIND.x) + (rng() - 0.5) * 0.4 : rng() * Math.PI * 2, tint: 0.85 + rng() * 0.25 };
        treeAll.push(t); t.ft = ft; if (ft > 10200) nHigh++; else nLow++;
        addObstacle({ x, z, y: t.y, h: S.H * t.sy, r: S.R * sc });
        if (rng() < (sp === 4 ? 0.7 : 0.35) && sc > 0.7) driftList.push({ x: x + WIND.x * S.R * sc * 2.4, z: z + WIND.z * S.R * sc * 2.4, a: 0.9 + sc * 1.2, b: 0.2 + sc * 0.12, c: 0.45 + sc * 0.45 });
      }
      ALP.trees = treeAll.length; ALP.hi = treeAll.filter((t) => t.ft > 10200).length; ALP.hp = treeAll.filter((t) => t.ft > 10500).filter((t, i) => i % 60 === 0).map((t) => [Math.round(t.x), Math.round(t.z), Math.round(t.ft)]);
      const q = new THREE.Quaternion(), e = new THREE.Euler(), c = new THREE.Color(), pv = new THREE.Vector3(), sv = new THREE.Vector3();
      for (let sp = 0; sp < 5; sp++) {
        const S9 = SPECIES[sp], list = treeAll.filter((t) => t.sp === sp), plc = (t, m) => { q.setFromEuler(e.set(0, t.rot, 0)); m.compose(pv.set(t.x, t.y, t.z), q, sv.set(t.s, t.sy, t.s)); }, col = (t) => c.setRGB(t.tint, t.tint, t.tint);
        if (S9.lod) lodChunkedIM([S9.geo, S9.lod[0], S9.lod[1]], foliageMat, list, plc, { cast: S9.cast, color: col });
        else chunkedIM(S9.geo, foliageMat, list, plc, { cast: S9.cast, color: col });
      }
    }

    /* ---------- weathered granite outcrops & cliff bands (smooth-shaded, chunked, solid) ---------- */
    {
      const rockGeos = [mkRockGeo(2, 0.3, 3.1), mkRockGeo(2, 0.38, 7.7), mkRockGeo(2, 0.26, 12.3)];
      const rng = mulberry32(4242);
      const rocks = [];
      const tmpN = new THREE.Vector3();
      for (let x = -1150; x <= 1150; x += 6) {
        const c = cliffParams(x);
        if (c.active < 0.3) continue;
        const n = 1 + Math.floor(rng() * 2);
        for (let k = 0; k < n; k++) {
          const xx = x + (rng() - 0.5) * 6, z = c.cz - c.jag + (rng() - 0.3) * 8;
          if (trailMaskAt(xx, z) > 0.1) continue;
          rocks.push([xx, z, 3 + rng() * 6, 0.25]);
        }
      }
      for (let a = 0; a < 12000 && rocks.length < 1500; a++) {
        const x = (rng() * 2 - 1) * (HALF - 10), z = (rng() * 2 - 1) * (HALF - 10);
        if (sampleNormal(x, z, tmpN).y > 0.72 || trailMaskAt(x, z) > 0.1 || nearFeature(x, z, 3) || inResort(x, z, 10) || nearLift(x, z, 5) || PADS.some((p) => Math.hypot(x - p.x, z - p.z) < p.r + (p.blend || 0) + 6)) continue;
        if (eFt(sampleHeight(x, z)) > 9800) continue; // no uniform / random boulders on the open upper mountain: rock there only appears as stratified buttresses + talus aprons
        rocks.push([x, z, 2 + rng() * 6, 0.25]);
      }
      // Zone 1: fractured granite ribs standing out of the windswept snowfields (never inside the bowl floors or chutes)
      for (let a = 0, ribs = 0; a < 90000 && ribs < 120; a++) {
        const x = (rng() * 2 - 1) * 1080, z = lerp(-1160, -330, rng());
        if (eFt(sampleHeight(x, z)) < 9900 || sampleNormal(x, z, tmpN).y > 0.86 || tmpN.y < 0.5 || trailMaskAt(x, z) > 0.1 || inBowlZone(x, z, 4) || nearFeature(x, z, 3) || inResort(x, z, 12) || nearLift(x, z, 14)) continue;
        const tl = Math.hypot(tmpN.x, tmpN.z) || 1, tx = -tmpN.z / tl, tz = tmpN.x / tl, n = 5 + Math.floor(rng() * 6); ribs++;
        for (let k = 0; k < n; k++) { const u = (k - n / 2) * 4.5 + (rng() - 0.5) * 2, rx = x + tx * u + (rng() - 0.5) * 3, rz = z + tz * u + (rng() - 0.5) * 3; if (trailMaskAt(rx, rz) > 0.1 || inBowlZone(rx, rz, 2)) continue; rocks.push([rx, rz, 2.2 + rng() * 3.6, 0.2]); }
      }
      const Q9 = new THREE.Quaternion(), E9 = new THREE.Euler(), P9 = new THREE.Vector3(), S9 = new THREE.Vector3(), C9 = new THREE.Color();
      // ===== Wasatch quartz-monzonite cliff buttresses (kitbashed, merged per variant) + talus aprons + cornices + krummholz =====
      const mkButtress = (seed) => { // stacked, stepped-back slabs: horizontal bedding seams, vertical fissures, snow-dusted ledges; the base is built to be sunk into the slope
        const r = mulberry32(seed), parts = [], W = 12, nst = 3 + (r() < 0.5 ? 1 : 0);
        let y = 0;
        for (let i = 0; i < nst; i++) {
          const w = W * (1 - 0.11 * i + (r() - 0.5) * 0.12), h = 1.6 + r() * 1.7 + (i === 0 ? 1.4 : 0), d = 4.8 - 0.95 * i + r() * 0.6, zc = -i * 1.0 - 0.2;
          const g = new THREE.BoxGeometry(w, h, d, Math.ceil(w / 1.2), Math.ceil(h / 0.55), Math.ceil(d / 1.2)), pp = g.attributes.position, cols = new Float32Array(pp.count * 3), yaw = (r() - 0.5) * 0.18, cy = Math.cos(yaw), sy = Math.sin(yaw), ox = (r() - 0.5) * 1.4;
          for (let v = 0; v < pp.count; v++) {
            let x = pp.getX(v), yy = pp.getY(v), z = pp.getZ(v);
            const edge = Math.abs(x) > w / 2 - 0.01 || Math.abs(z) > d / 2 - 0.01 || Math.abs(yy) > h / 2 - 0.01;
            const nz = vnoise(x * 0.9 + seed, z * 0.9 + yy * 0.7, 3) - 0.5, ex = edge ? 1 : 0;
            x += nz * 0.5 * ex + (z > 0 ? vnoise(yy * 0.8 + seed, x * 0.4, 8) - 0.5 : 0) * 0.35; z += nz * 0.6 * ex + (yy > 0 ? 0.25 * (r() - 0.5) * 0 : 0); yy += (yy > 0 ? (vnoise(x * 0.6, z * 0.6, 5) - 0.5) * 0.5 : 0);
            const wx = x * cy + z * sy + ox, wz = -x * sy + z * cy + zc; pp.setXYZ(v, wx, yy + y + h / 2, wz);
            const bed = ((yy + y + h / 2) / 0.62) % 1, seam = bed < 0.11 ? 0.55 : 1, fis = Math.abs(Math.sin(wx * 2.1 + seed * 1.7 + 1.8 * Math.sin((yy + y) * 0.9))) > 0.965 ? 0.45 : 1, shade = (0.78 + 0.3 * vnoise(wx * 0.5, (yy + y) * 0.9, seed)) * seam * fis;
            cols[v * 3] = 0.6 * shade; cols[v * 3 + 1] = 0.66 * shade; cols[v * 3 + 2] = 0.76 * shade; // cool grey-pink quartz monzonite
          }
          g.setAttribute("color", new THREE.BufferAttribute(cols, 3)); g.computeVertexNormals();
          const nn = g.attributes.normal; for (let v = 0; v < pp.count; v++) { const sn = smoothstep(0.35, 0.75, nn.getY(v)); for (let c = 0; c < 3; c++) cols[v * 3 + c] = lerp(cols[v * 3 + c], [0.94, 0.96, 1.0][c], sn * 0.92); } // snow dusting on every upward-facing ledge
          parts.push(g); y += h * 0.82; // slabs interlock: each course overlaps the one below
        }
        return mergeGeometries(parts);
      };
      const buttGeos = [mkButtress(101), mkButtress(202), mkButtress(303), mkButtress(404)];
      const buttItems = [[], [], [], []], buttSites = [], bOcc = new Map(), occKey = (x, z) => Math.floor(x / 16) * 4096 + Math.floor(z / 16);
      const nbFree = (x, z, r) => { for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) { const arr = bOcc.get(occKey(x + a * 16, z + b * 16)); if (arr) for (const o of arr) if (Math.hypot(o[0] - x, o[1] - z) < r + o[2]) return false; } return true; };
      const bAdd = (x, z, r) => { const k = occKey(x, z); if (!bOcc.has(k)) bOcc.set(k, []); bOcc.get(k).push([x, z, r]); };
      for (let a = 0; a < 90000 && buttSites.length < 230; a++) {
        const x = (rng() * 2 - 1) * 1080, z = lerp(-1170, -300, rng()), y0 = sampleHeight(x, z);
        if (eFt(y0) < 9800) continue;
        sampleNormal(x, z, tmpN); if (tmpN.y > 0.866 || tmpN.y < 0.3) continue; // steeper than 30 degrees: cliff-forming terrain
        if (trailMaskAt(x, z) > 0.05 || inBowlZone(x, z, 3) || nearFeature(x, z, 6) || inResort(x, z, 14) || nearLift(x, z, 18) || PADS.some((p2) => Math.hypot(x - p2.x, z - p2.z) < p2.r + (p2.blend || 0) + 8)) continue;
        const sc = 0.75 + rng() * 0.65; if (!nbFree(x, z, 7 * sc)) continue;
        const dl = Math.hypot(tmpN.x, tmpN.z) || 1, dx = tmpN.x / dl, dz = tmpN.z / dl, th = Math.atan2(dx, dz), lx = Math.cos(th), lz2 = -Math.sin(th);
        let minH = 1e9; for (const u of [-0.5, 0, 0.5]) for (const v of [-2.2, 0, 2.8]) minH = Math.min(minH, sampleHeight(x + lx * u * 12 * sc + dx * v * sc, z + lz2 * u * 12 * sc + dz * v * sc));
        const o = { x, z, y: minH - 0.6, th, sc, tilt: (rng() - 0.5) * 0.06 }; // Box3-snapped: lowest footprint sample minus 0.6 m, so no edge floats
        buttItems[Math.floor(rng() * 4)].push(o); buttSites.push({ ...o, dx, dz, lx, lz: lz2, minH }); bAdd(x, z, 7 * sc); ALP.butt++;
        for (const u of [-0.34, 0, 0.34]) addObstacle({ x: x + lx * u * 12 * sc, z: z + lz2 * u * 12 * sc, y: minH, h: 6.5 * sc, r: 3.4 * sc, rock: true });
        // talus & scree apron: dense angular rock hugging the base of the face, thinning into the open snowfield (never onto trails / bowl floors)
        const nT = 12 + Math.floor(rng() * 8);
        for (let k = 0; k < nT; k++) {
          const t = Math.pow(rng(), 1.7), dist = (2.4 + t * 11) * sc, lat = (rng() - 0.5) * 13 * sc * (1 - 0.25 * t), tx = x + dx * dist + lx * lat, tz = z + dz * dist + lz2 * lat;
          if (trailMaskAt(tx, tz) > 0.05 || inBowlZone(tx, tz, 0) || nearLift(tx, tz, 8)) continue;
          rocks.push([tx, tz, (0.4 + rng() * 0.9) * (1.2 - 0.6 * t), 0.35]); ALP.talus++;
        }
      }
      ALP.sites = buttSites.slice(0, 40).map((b) => [Math.round(b.x), Math.round(b.z), +b.dx.toFixed(2), +b.dz.toFixed(2)]);
      { const q2 = new THREE.Quaternion(), e2 = new THREE.Euler(), sv2 = new THREE.Vector3(), pv2 = new THREE.Vector3();
        buttGeos.forEach((g, gi) => chunkedIM(g, rockMat, buttItems[gi], (o, m) => { q2.setFromEuler(e2.set(o.tilt, o.th, 0, "YXZ")); m.compose(pv2.set(o.x, o.y, o.z), q2, sv2.set(o.sc, o.sc, o.sc)); }, { cast: true, cell: 300 })); }
      // ---- overhanging wind-lip cornices along windward summit ridges and chute drop-ins (snow with a dark-blue underside) ----
      { const cg = new THREE.SphereGeometry(1, 12, 7), cp2 = cg.attributes.position, cc = new Float32Array(cp2.count * 3);
        for (let v = 0; v < cp2.count; v++) { const yy = cp2.getY(v), x = cp2.getX(v), z = cp2.getZ(v), n = vnoise(x * 2 + 3, z * 2, 6) - 0.5; cp2.setXYZ(v, x * (1 + 0.15 * n), yy * (yy < 0 ? 0.55 : 1), z * (1 + 0.15 * n)); const lo = smoothstep(0.05, -0.5, yy); cc[v * 3] = lerp(0.95, 0.5, lo); cc[v * 3 + 1] = lerp(0.97, 0.66, lo); cc[v * 3 + 2] = lerp(1.0, 0.9, lo); }
        cg.setAttribute("color", new THREE.BufferAttribute(cc, 3)); cg.computeVertexNormals();
        const cMat = new THREE.MeshStandardMaterial({ map: powder.map, bumpMap: powder.bump, bumpScale: 0.8, color: 0xf1f6ff, roughness: 0.82, vertexColors: true });
        const cor = [], cOcc = [];
        for (let a = 0; a < 60000 && cor.length < 140; a++) {
          const x = (rng() * 2 - 1) * 1080, z = lerp(-1170, -330, rng()), y0 = sampleHeight(x, z);
          if (eFt(y0) < 10300 || trailMaskAt(x, z) > 0.05 || inBowlZone(x, z, 3) || nearLift(x, z, 14) || inResort(x, z, 12)) continue;
          const cv = (sampleHeight(x + 8, z) + sampleHeight(x - 8, z) + sampleHeight(x, z + 8) + sampleHeight(x, z - 8)) / 4 - y0; if (cv > -1.3) continue; // a true crest
          const leeH = sampleHeight(x + WIND.x * 9, z + WIND.z * 9), windH = sampleHeight(x - WIND.x * 9, z - WIND.z * 9); if (leeH > y0 - 3 || windH < y0 - 6) continue; // drops away on the lee side
          if (cOcc.some((o) => Math.hypot(o[0] - x, o[1] - z) < 10)) continue; cOcc.push([x, z]);
          const w = 4 + rng() * 5; cor.push({ x: x + WIND.x * 1.2, z: z + WIND.z * 1.2, y: y0 - 0.1, yaw: Math.atan2(-WIND.x, WIND.z) + (rng() - 0.5) * 0.4, sx: w, sy: 0.9 + rng() * 0.8, sz: 1.6 + rng() * 1.3 }); ALP.cornice++;
        }
        chunkedIM(cg, cMat, cor, (o, m) => { Q9.setFromEuler(E9.set(0, o.yaw, 0)); m.compose(P9.set(o.x, o.y, o.z), Q9, S9.set(o.sx, o.sy, o.sz)); }, { cast: false, cell: 300 });
      }
      // ---- feathered treeline: gnarled krummholz + whitebark flag-trees up to 10,850 ft, tucked into lee pockets (behind buttresses, along chute margins, gullies, knolls) ----
      const KRUM_EXTRA = false;
      { const kt = [], kOcc = new Map(), kKey = (x, z) => Math.floor(x / 3) * 4096 + Math.floor(z / 3);
        for (const t0 of treeAll) if (t0.ft > 9600) { const k0 = kKey(t0.x, t0.z); if (!kOcc.has(k0)) kOcc.set(k0, []); kOcc.get(k0).push([t0.x, t0.z, 1.6 * t0.s]); } // keep the new wind-trees clear of the main forest
        const kFree = (x, z, r2) => { for (let a2 = -1; a2 <= 1; a2++) for (let b2 = -1; b2 <= 1; b2++) { const arr = kOcc.get(kKey(x + a2 * 3, z + b2 * 3)); if (arr) for (const o of arr) if (Math.hypot(o[0] - x, o[1] - z) < r2 + o[2]) return false; } return true; };
        const kPut = (x, z, bias) => {
          if (!KRUM_EXTRA) return; // the main conifer forest now carries the treeline; the extra wind-trees are optional
          const y0 = sampleHeight(x, z), ft = eFt(y0); if (ft < 9700 || ft > 10850) return;
          if (rng() > 1 - smoothstep(10150, 10850, ft)) return; // thins out with altitude instead of a hard cutoff
          if (sampleNormal(x, z, tmpN).y < 0.62 || trailMaskAt(x, z) > 0.05 || inBowlZone(x, z, 5) || inOpenRun(x, z, 4) || inAvenue(x, z) || nearFeature(x, z, 6) || inResort(x, z, 14) || nearLift(x, z, 12) || PADS.some((p2) => Math.hypot(x - p2.x, z - p2.z) < p2.r + (p2.blend || 0) + 8) || Math.hypot(x - SPAWN.x, z - SPAWN.z) < 60) return;
          const hF = smoothstep(10850, 10100, ft), flag = rng() < 0.55, sc = flag ? (0.5 + 1.0 * rng()) * (0.55 + 0.45 * hF) : (0.7 + rng() * 0.9) * (0.6 + 0.4 * hF), sp = flag ? 5 : 6, S = SPECIES[sp];
          if (!kFree(x, z, 1.1 * sc)) return; { const k = kKey(x, z); if (!kOcc.has(k)) kOcc.set(k, []); kOcc.get(k).push([x, z, 1.1 * sc]); }
          const t = { x, z, y: y0 - 0.25, sp, s: sc, sy: sc * (0.9 + rng() * 0.25), rot: Math.atan2(-WIND.z, WIND.x) + (rng() - 0.5) * 0.3, tint: 0.8 + rng() * 0.3 }; kt.push(t); ALP[flag ? "flag" : "krum"]++;
          addObstacle({ x, z, y: t.y, h: S.H * t.sy, r: S.R * sc });
          if (rng() < 0.6) driftList.push({ x: x + WIND.x * S.R * sc * 2.4, z: z + WIND.z * S.R * sc * 2.4, a: 0.9 + sc * 1.1, b: 0.2 + sc * 0.1, c: 0.4 + sc * 0.4 });
        };
        for (const b of buttSites) for (let k = 0; k < 7; k++) kPut(b.x + WIND.x * (3 + rng() * 7) + (rng() - 0.5) * 7, b.z + WIND.z * (3 + rng() * 7) + (rng() - 0.5) * 7); // lee-side of every cliff band
        for (const r0 of rocks) if (r0[2] > 2.4 && kt.length < 3200) for (let k = 0; k < 2; k++) kPut(r0[0] + WIND.x * (2 + rng() * 4) + (rng() - 0.5) * 4, r0[1] + WIND.z * (2 + rng() * 4) + (rng() - 0.5) * 4); // boulder lee-sides
        for (let a = 0; a < 60000 && kt.length < 3200; a++) { // sheltered gullies, ridge ribs and rocky knolls in clusters
          const x = (rng() * 2 - 1) * 1080, z = lerp(-1170, -330, rng()), y0 = sampleHeight(x, z); if (eFt(y0) < 9700 || eFt(y0) > 10850) continue;
          const cv = (sampleHeight(x + 9, z) + sampleHeight(x - 9, z) + sampleHeight(x, z + 9) + sampleHeight(x, z - 9)) / 4 - y0;
          if (rng() > clamp(0.12 + cv / 1.6 + (-cv > 1 ? 0.3 : 0), 0, 0.9) || fbm(x * 0.03 + 5, z * 0.03, 2, 19) < -0.05) continue;
          const n = 2 + Math.floor(rng() * 4); for (let k = 0; k < n; k++) kPut(x + (rng() - 0.5) * 9, z + (rng() - 0.5) * 9);
        }
        ALP.kp = kt.filter((t) => t.sp === 5).slice(0, 400).filter((t, i) => i % 40 === 0).map((t) => [Math.round(t.x), Math.round(t.z), Math.round(eFt(t.y))]);
        for (const sp of [5, 6]) chunkedIM(SPECIES[sp].geo, foliageMat, kt.filter((t) => t.sp === sp), (t, m) => { Q9.setFromEuler(E9.set(0, t.rot, 0)); m.compose(P9.set(t.x, t.y, t.z), Q9, S9.set(t.s, t.sy, t.s)); }, { cast: false, color: (t) => C9.setRGB(t.tint, t.tint, t.tint) });
      }
      rocks.push(...extraRocks);
      for (let i = rocks.length - 1; i >= 0; i--) { const [rx0, rz0] = rocks[i]; if (nearLift(rx0, rz0, 8) || PADS.some((p) => Math.hypot(rx0 - p.x, rz0 - p.z) < p.r + (p.blend || 0) + 6)) rocks.splice(i, 1); } // keep boulders off regraded station pads
      const q = new THREE.Quaternion(), e = new THREE.Euler(), sv = new THREE.Vector3(), pv = new THREE.Vector3();
      const items = rocks.map(([x, z, s0, sink], i) => {
        const o = { x, z, i: i % 3, rx: rng() * 0.6, ry: rng() * Math.PI * 2, rz: rng() * 0.6, sx: s0 * (0.8 + rng() * 0.6), sy: s0 * (0.6 + rng() * 0.7), sz: s0 * (0.8 + rng() * 0.6) };
        o.y = sampleHeight(x, z) - s0 * sink;
        addObstacle({ x, z, y: o.y, h: o.sy * 0.6, r: Math.max(o.sx, o.sz) * 0.8, rock: true });
        if (s0 > 1.6 && rng() < 0.7) driftList.push({ x: x + WIND.x * Math.max(o.sx, o.sz) * 0.8, z: z + WIND.z * Math.max(o.sx, o.sz) * 0.8, a: s0 * 1.5, b: s0 * 0.3, c: s0 * 0.85 });
        return o;
      });
      for (let gi = 0; gi < 3; gi++)
        chunkedIM(rockGeos[gi], rockMat, items.filter((o) => o.i === gi), (o, m) => { q.setFromEuler(e.set(o.rx, o.ry, o.rz)); m.compose(pv.set(o.x, o.y, o.z), q, sv.set(o.sx, o.sy, o.sz)); }, { cast: true, cell: 300, far: 1100 });
    }

    /* ======================= resort architecture (kitbashed) =======================
       Static parts are merged into one mesh per material; repeated parts are instanced. */
    const V2 = THREE.Vector2;
    const _q = new THREE.Quaternion(), _e = new THREE.Euler(0, 0, 0, "YXZ"), _s = new THREE.Vector3(), _p = new THREE.Vector3();
    const M4 = (x, y, z, ry = 0, rx = 0, rz = 0, sx = 1, sy = 1, sz = 1) =>
      new THREE.Matrix4().compose(_p.set(x, y, z), _q.setFromEuler(_e.set(rx, ry, rz, "YXZ")), _s.set(sx, sy, sz));

    // materials
    const pbr = (set, opts, tile) => {
      const m = new THREE.MeshStandardMaterial({ map: tex(set.albedo, true), bumpMap: tex(set.bump), roughnessMap: tex(set.rough), roughness: 1, ...opts });
      m.userData.tile = tile;
      return m;
    };
    const timberMat = pbr(genTimber(), { bumpScale: 2, vertexColors: true }, 2.4);
    const stoneMat = pbr(genStone(), { bumpScale: 3, vertexColors: true }, 3);
    const slateMat = pbr(genSlate(), { bumpScale: 2, metalness: 0.1, vertexColors: true }, 2);
    const stuccoMat = pbr(genStucco(), { bumpScale: 1.2, vertexColors: true }, 3);
    const flagMat = pbr(genFlagstone(), { bumpScale: 2, envMapIntensity: 1.3, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }, 3);
    const asphaltMat = pbr(genAsphalt(), { bumpScale: 1, envMapIntensity: 1.3, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 }, 6);
    const cobbleMat = pbr(genCobble(), { bumpScale: 2.5, polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3 }, 2.4);
    const roofSnowMat = new THREE.MeshStandardMaterial({ map: powder.map, bumpMap: powder.bump, bumpScale: 1, roughnessMap: powder.rough, roughness: 1 });
    roofSnowMat.userData.tile = 6;
    const plain = (color, roughness = 0.7, metalness = 0, extra = {}) => new THREE.MeshStandardMaterial({ color, roughness, metalness, ...extra });
    const darkWoodMat = plain(0x2b1a10, 0.72);
    const winGlassMat = plain(0xd6e6ee, 0.02, 0.15, { transparent: true, opacity: 0.13, envMapIntensity: 2.0, depthWrite: false });
    const woodMat = plain(0x5a3a22, 0.8);
    const ironMat = plain(0x1d1f22, 0.45, 0.8);
    const metalMat = plain(0x8a9097, 0.32, 1);
    const tireMat = plain(0x121212, 0.92);
    const paintMat = plain(0xffffff, 0.3, 0.55);
    const carGlassMat = plain(0x0c1218, 0.05, 0.85);
    const fabricMat = plain(0xffffff, 0.85);
    const lineMat = plain(0xeeeee4, 0.6, 0, { polygonOffset: true, polygonOffsetFactor: -4, polygonOffsetUnits: -4 });
    const bronzeMat = plain(0xa8783a, 0.35, 1);
    const goldMat = plain(0xd8b048, 0.25, 1);
    const plowOrange = plain(0xff6a00, 0.45, 0.3), plowYellow = plain(0xffc000, 0.4, 0.4);
    const iceMat = plain(0xd4ecff, 0.06, 0, { transparent: true, opacity: 0.78, depthWrite: false, envMapIntensity: 1.6 });
    const glow = (hex, i) => ({ emissive: new THREE.Color(hex), emissiveIntensity: i });
    const headMat = plain(0x222222, 0.3, 0, glow(0xfff4e0, 3));
    const tailMat = plain(0x220000, 0.3, 0, glow(0xff2010, 2));
    const lanternMat = plain(0x221a10, 0.4, 0, glow(0xffc070, 3));
    const downMat = plain(0x221a10, 0.4, 0, glow(0xffd8a0, 2.4));
    const beaconA = plain(0x331a00, 0.3, 0, glow(0xffa000, 3)), beaconB = plain(0x331a00, 0.3, 0, glow(0xffa000, 0.2));
    const fireMat = new THREE.MeshStandardMaterial({ color: 0x000000, emissive: 0xff7a1e, emissiveIntensity: 4, transparent: true, opacity: 0.9, depthWrite: false });
    const winLit = tex(genWindowTex(true), true), winDark = tex(genWindowTex(false), true);
    const paneWarm = new THREE.MeshStandardMaterial({ map: winLit, emissiveMap: winLit, emissive: 0xffb060, emissiveIntensity: 1.6, roughness: 0.2 });
    const paneDim = new THREE.MeshStandardMaterial({ map: winLit, emissiveMap: winLit, emissive: 0xffa050, emissiveIntensity: 0.55, roughness: 0.2 });
    const paneDark = new THREE.MeshStandardMaterial({ map: winDark, roughness: 0.08, metalness: 0.6, envMapIntensity: 1.4 });
    const glassTexC = tex(genGlassWallTex(), true);
    const glassWallMat = new THREE.MeshStandardMaterial({ map: glassTexC, emissiveMap: glassTexC, emissive: 0xffb070, emissiveIntensity: 0.9, roughness: 0.07, metalness: 0.35, envMapIntensity: 1.5 });
    const clockTexC = tex(genClockTex(), true);
    const clockMat = new THREE.MeshStandardMaterial({ map: clockTexC, emissiveMap: clockTexC, emissive: 0xfff2d0, emissiveIntensity: 0.3, roughness: 0.5 });
    const busTexC = tex(genBusSign(), true);
    busTexC.wrapS = busTexC.wrapT = THREE.ClampToEdgeWrapping;
    const busSignMat = new THREE.MeshStandardMaterial({ map: busTexC, roughness: 0.45 });
    const glowTex = tex(genSoftDot(), false);
    const glowSprite = new THREE.SpriteMaterial({ map: glowTex, color: 0xffb466, blending: THREE.AdditiveBlending, depthWrite: false, transparent: true, opacity: 0.55 });
    const addGlow = (x, y, z, s) => { const sp = new THREE.Sprite(glowSprite); sp.position.set(x, y, z); sp.scale.setScalar(s); scene.add(sp); return sp; };

    // shared geometry
    const unitBox = new THREE.BoxGeometry(1, 1, 1);
    const paneGeo = new THREE.PlaneGeometry(1, 1);
    const icicleGeo = new THREE.ConeGeometry(0.05, 1, 5).rotateX(Math.PI).translate(0, -0.5, 0);
    const wheelGeo = new THREE.CylinderGeometry(1, 1, 1, 14).rotateX(Math.PI / 2);
    const cylGeo = new THREE.CylinderGeometry(1, 1, 1, 12);
    const coneGeo = new THREE.ConeGeometry(1, 1, 10);
    const sphereGeo = new THREE.SphereGeometry(1, 12, 8);

    // merged kit (static, one draw call per material) + instancing registry
    const kit = new Map(), inst = new Map();
    const boxGeo = (w, h, d, tile) => {
      const g = new THREE.BoxGeometry(w, h, d), uv = g.attributes.uv;
      const dims = [[d, h], [d, h], [w, d], [w, d], [w, h], [w, h]];
      for (let f = 0; f < 6; f++) for (let k = 0; k < 4; k++) { const i = f * 4 + k; uv.setXY(i, (uv.getX(i) * dims[f][0]) / tile, (uv.getY(i) * dims[f][1]) / tile); }
      return g;
    };
    const _tc = new THREE.Color();
    const kitAdd = (mat, geo, m, tint) => {
      if (DRY) return;
      geo.applyMatrix4(m);
      const g = geo.index ? geo.toNonIndexed() : geo;
      if (g !== geo) geo.dispose();
      for (const k of Object.keys(g.attributes)) if (!["position", "normal", "uv"].includes(k)) g.deleteAttribute(k);
      if (mat.vertexColors) { // per-piece tint so every building can differ while sharing one material
        _tc.set(tint === undefined ? 0xffffff : tint);
        const n = g.attributes.position.count, a = new Float32Array(n * 3);
        for (let i = 0; i < n; i++) { a[i * 3] = _tc.r; a[i * 3 + 1] = _tc.g; a[i * 3 + 2] = _tc.b; }
        g.setAttribute("color", new THREE.BufferAttribute(a, 3));
      }
      if (!kit.has(mat)) kit.set(mat, []);
      kit.get(mat).push(g);
    };
    const _dupInst = new Set(); // an identical piece at an identical pose can only z-fight with itself: drop repeats
    const addInst = (key, geo, mat, m, color, shadow = true) => {
      if (DRY) return;
      { const e = m.elements; let dk = key + "|" + color; for (let i = 0; i < 16; i++) dk += "," + Math.round(e[i] * 400); if (_dupInst.has(dk)) return; _dupInst.add(dk); }
      let e = inst.get(key);
      if (!e) inst.set(key, (e = { geo, mat, ms: [], cs: [], colored: false, shadow }));
      e.ms.push(m); e.cs.push(color === undefined ? 0xffffff : color);
      if (color !== undefined) e.colored = true;
    };
    const addBoxObstacle = (cx, cz, hx, hz, rot, y0, y1) => {
      if (DRY) return { box: true, cx, cz, hx, hz, c: 1, s: 0, y0, y1 };
      const o = { box: true, cx, cz, hx, hz, c: Math.cos(rot), s: Math.sin(rot), y0, y1 };
      const r = Math.hypot(hx, hz) + 1;
      for (let gx = Math.floor((cx - r) / OBS_CELL); gx <= Math.floor((cx + r) / OBS_CELL); gx++)
        for (let gz = Math.floor((cz - r) / OBS_CELL); gz <= Math.floor((cz + r) / OBS_CELL); gz++) {
          const k = (gx + 1000) * 4096 + (gz + 1000);
          if (!obsGrid.has(k)) obsGrid.set(k, []);
          obsGrid.get(k).push(o);
        }
      return o;
    };
    // a local building frame: everything is placed in (lx, ly, lz) relative to an origin + heading
    const SEATS = []; // [E] to sit: world seat points (x, floor y, z), facing yaw (camera convention) and seat height
    const seatAt = (f, lx, lz, ry = 0, h = 0.45) => { const w = f.world(lx, 0, lz); SEATS.push({ x: w.x, y: w.y, z: w.z, yaw: f.rot + ry + Math.PI, h }); };
    const frame = (x, y, z, rot, cmin = -Infinity) => {
      const B = M4(x, y, z, rot), c = Math.cos(rot), s = Math.sin(rot);
      const L = (lx, ly, lz, ry = 0, rx = 0, rz = 0, sx = 1, sy = 1, sz = 1) => B.clone().multiply(M4(lx, ly, lz, ry, rx, rz, sx, sy, sz));
      const api = {
        x, y, z, rot, L,
        box: (mat, w, h, d, lx, ly, lz, ry = 0, rx = 0, rz = 0, tint) => kitAdd(mat, boxGeo(w, h, d, mat.userData.tile || 2), L(lx, ly, lz, ry, rx, rz), tint),
        geo: (mat, g, lx, ly, lz, ry = 0, rx = 0, rz = 0, sx = 1, sy = 1, sz = 1, tint) => kitAdd(mat, g, L(lx, ly, lz, ry, rx, rz, sx, sy, sz), tint),
        ibox: (mat, w, h, d, lx, ly, lz, color, ry = 0, rx = 0, rz = 0) => addInst("box|" + mat.uuid, unitBox, mat, L(lx, ly, lz, ry, rx, rz, w, h, d), color),
        iget: (name, g, mat, lx, ly, lz, ry = 0, rx = 0, rz = 0, sx = 1, sy = 1, sz = 1, color, shadow = true) =>
          addInst(name + "|" + mat.uuid, g, mat, L(lx, ly, lz, ry, rx, rz, sx, sy, sz), color, shadow),
        world: (lx, ly, lz) => new THREE.Vector3(x + lx * c + lz * s, y + ly, z - lx * s + lz * c),
        collider: (lx, lz, hx, hz, y0, y1, rr = 0) => { const w = api.world(lx, 0, lz); return addBoxObstacle(w.x, w.z, hx, hz, rot + rr, y + Math.max(y0, cmin), y + y1); },
        sub: (lx, ly, lz, rr, cm) => { const w = api.world(lx, ly, lz); return frame(w.x, w.y, w.z, rot + rr, cm ?? cmin); },
      };
      return api;
    };
    const groundMin = (x, z, hx, hz, rot) => {
      const c = Math.cos(rot), s = Math.sin(rot);
      let m = Infinity;
      for (const [a, b] of [[-1, -1], [1, -1], [-1, 1], [1, 1], [0, 0]]) m = Math.min(m, sampleHeight(x + a * hx * c + b * hz * s, z - a * hx * s + b * hz * c));
      return m;
    };
    const archRng = mulberry32(2026);
    let rndSrc = archRng; const rnd = () => rndSrc();
    const HFH = 4.2, HW = 56, HD = 24; // grand hotel: storey height, width (x), depth (z)
    let DRY = false; // dry runs advance the shared RNG without adding any geometry

    // ---- reusable kit pieces ----
    const addIcicles = (f, x0, x1, y, z, ry = 0) => {
      for (let xx = x0; xx < x1; xx += 0.25 + rnd() * 0.35) {
        if (rnd() < 0.3) continue;
        const c = Math.cos(ry), s = Math.sin(ry);
        f.iget("icicle", icicleGeo, iceMat, xx * c + z * s, y, -xx * s + z * c, 0, 0, 0, 0.6 + rnd() * 0.8, 0.25 + rnd() * rnd() * 1.5, 0.6 + rnd() * 0.8, undefined, false);
      }
    };
    // gabled slate roof with snow load, deep eaves and icicles; ridge runs along local x
    const roofGable = (f, w, d, top, pitch, over, gableMat = timberMat, icicles = true, roofTint, gableTint, lenOver) => {
      const hd = d / 2, a = Math.atan(pitch), th = 0.35, Lr = w + (lenOver ?? over * 0.8) * 2;
      const span = (hd + over) / Math.cos(a), ridge = top + hd * pitch;
      for (const sg of [1, -1]) {
        const zc = (sg * (hd + over)) / 2, yc = ridge - ((hd + over) / 2) * pitch;
        const ny = Math.cos(a), nz = sg * Math.sin(a);
        f.box(slateMat, Lr, th, span, 0, yc + (ny * th) / 2, zc + (nz * th) / 2, 0, sg * a, 0, roofTint);
        f.box(roofSnowMat, Lr - 0.25, 0.28, span - 0.2, 0, yc + ny * (th + 0.13), zc + nz * (th + 0.13), 0, sg * a);
        f.box(darkWoodMat, Lr, 0.32, 0.12, 0, top - over * pitch - 0.1, sg * (hd + over + 0.02)); // fascia
        if (icicles) addIcicles(f, -Lr / 2 + 0.3, Lr / 2 - 0.3, top - over * pitch - 0.25, sg * (hd + over));
      }
      const shape = new THREE.Shape([new V2(-hd, 0), new V2(hd, 0), new V2(0, hd * pitch)]);
      for (const sg of [1, -1]) {
        const g = new THREE.ExtrudeGeometry(shape, { depth: 0.3, bevelEnabled: false });
        const uv = g.attributes.uv, t = gableMat.userData.tile || 2;
        for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) / t, uv.getY(i) / t);
        g.rotateY(Math.PI / 2);
        f.geo(gableMat, g, sg > 0 ? w / 2 - 0.3 : -w / 2, top, 0, 0, 0, 0, 1, 1, 1, gableTint);
      }
      return ridge;
    };
    const addWindow = (f, lx, ly, lz, ry, w, h, shutters = false) => {
      const nx = Math.sin(ry), nz = Math.cos(ry), tx = Math.cos(ry), tz = -Math.sin(ry);
      const r = rnd(), mat = r < 0.55 ? paneWarm : r < 0.78 ? paneDim : paneDark;
      f.iget("pane", paneGeo, mat, lx + nx * 0.11, ly, lz + nz * 0.11, ry, 0, 0, w, h, 1, undefined, false);
      f.ibox(darkWoodMat, w + 0.24, h + 0.24, 0.3, lx - nx * 0.1, ly, lz - nz * 0.1, undefined, ry); // frame sits behind the glass
      f.ibox(darkWoodMat, w + 0.45, 0.1, 0.32, lx + nx * 0.15, ly - h / 2 - 0.12, lz + nz * 0.15, undefined, ry);
      f.ibox(roofSnowMat, w + 0.35, 0.07, 0.26, lx + nx * 0.16, ly - h / 2 - 0.04, lz + nz * 0.16, undefined, ry);
      if (shutters) {
        const col = [0x2f5a36, 0x7a2a22, 0x3a4a5a][Math.floor(rnd() * 3)];
        for (const sg of [-1, 1]) f.ibox(woodMat, w * 0.48, h + 0.1, 0.06, lx + tx * sg * (w * 0.76 + 0.12) + nx * 0.1, ly, lz + tz * sg * (w * 0.76 + 0.12) + nz * 0.1, col, ry);
      }
    };
    const addBalcony = (f, lx, ly, lz, ry, bw) => {
      const nx = Math.sin(ry), nz = Math.cos(ry), tx = Math.cos(ry), tz = -Math.sin(ry), dep = 1.35;
      const cx = lx + (nx * dep) / 2, cz = lz + (nz * dep) / 2, fx = lx + nx * (dep - 0.06), fz = lz + nz * (dep - 0.06);
      f.ibox(darkWoodMat, bw, 0.16, dep, cx, ly, cz, undefined, ry);
      f.ibox(roofSnowMat, bw - 0.1, 0.06, dep - 0.12, cx, ly + 0.1, cz, undefined, ry);
      f.ibox(darkWoodMat, bw, 0.09, 0.12, fx, ly + 1.05, fz, undefined, ry);
      for (const sg of [-1, 1]) f.ibox(darkWoodMat, 0.12, 0.09, dep, cx + tx * sg * (bw / 2 - 0.06), ly + 1.05, cz + tz * sg * (bw / 2 - 0.06), undefined, ry);
      for (let k = -bw / 2 + 0.12; k <= bw / 2 - 0.1; k += 0.19) f.ibox(woodMat, 0.13, 0.92, 0.035, fx + tx * k, ly + 0.55, fz + tz * k, undefined, ry);
      for (const sg of [-1, 1]) f.ibox(darkWoodMat, 0.12, 0.5, 0.12, lx + tx * sg * (bw / 2 - 0.2) + nx * 0.5, ly - 0.32, lz + tz * sg * (bw / 2 - 0.2) + nz * 0.5, undefined, ry, 0.6 * Math.sign(nz || 1) * 0);
      for (let k = -bw / 2 + 0.2; k < bw / 2; k += 0.3 + rnd() * 0.3) if (rnd() < 0.5) f.iget("icicle", icicleGeo, iceMat, fx + tx * k, ly - 0.08, fz + tz * k, 0, 0, 0, 0.7, 0.2 + rnd() * 0.8, 0.7, undefined, false);
    };

    // ---- hotels & chalets ----
    // grand hotel roof: slate wings at both ends + a timber-and-glass vaulted nave over the atrium (ridge runs along local x)
    const hotelRoof = (f, o, H) => {
      const hd = o.d / 2, over = 1.7, a = Math.atan(o.pitch), ridge = H + hd * o.pitch, NX = 12.7;
      for (const sx of [-1, 1]) {
        const len = o.w / 2 - NX, sf = f.sub(sx * (NX + len / 2), 0, 0, 0);
        roofGable(sf, len, o.d, H, o.pitch, over, timberMat, true, undefined, undefined, 0.12);
      }
      const L = 2 * NX, span = (hd + over) / Math.cos(a), bays = Math.round(L / 1.45), bw = L / bays;
      for (const sg of [1, -1]) {
        const zc = (sg * (hd + over)) / 2, yc = ridge - ((hd + over) / 2) * o.pitch, ny = Math.cos(a), nz = sg * Math.sin(a);
        f.iget("roofglass", unitBox, winGlassMat, 0, yc + ny * 0.2, zc + nz * 0.2, 0, sg * a, 0, L, 0.05, span, undefined, false);
        for (let i = 0; i <= bays; i++) { // rafters down the slope
          const x = -NX + i * bw;
          f.box(darkWoodMat, 0.2, 0.3, span, x, yc + ny * 0.06, zc + nz * 0.06, 0, sg * a, 0, 0x5a3a24);
        }
        for (let h = 0.3; h < hd + over; h += 2.35) { // purlins across: together with the rafters they read as timber coffers
          const y = ridge - h * o.pitch, z = sg * h;
          f.box(darkWoodMat, L, 0.22, 0.26, 0, y - 0.04 + 0.04, z, 0, sg * a, 0, 0x4a2c18);
        }
        f.box(darkWoodMat, L, 0.32, 0.12, 0, H - over * o.pitch - 0.1, sg * (hd + over + 0.02)); // fascia
      }
      f.box(darkWoodMat, L, 0.34, 0.36, 0, ridge + 0.1, 0, 0, 0, 0, 0x3a2414);
      // triangular trusses with iron tie rods inside the nave, every 4 bays
      for (let i = 2; i < bays - 1; i += 4) {
        const x = -NX + i * bw, rise = hd * o.pitch;
        f.box(darkWoodMat, 0.3, 0.36, o.d - 0.6, x, H + 0.5, 0, 0, 0, 0, 0x3a2414); // tie beam
        for (const sg of [1, -1]) f.box(darkWoodMat, 0.24, 0.28, Math.hypot(hd - 0.5, rise) * 0.97, x, H + 0.5 + rise * 0.5, sg * (hd * 0.5), 0, sg * a, 0, 0x4a2c18);
        f.iget("cyl", cylGeo, ironMat, x, H + 0.5 + rise * 0.5, 0, 0, 0, 0, 0.03, rise, 0.03);
      }
      return ridge;
    };
    const buildHotel = (o) => {
      const NEW = !!o.grand && !o.legacy, rndSave = rndSrc;
      if (NEW) rndSrc = mulberry32(8841);
      const FH = NEW ? HFH : 3.2, H = o.floors * FH, sH = o.stone * FH;
      const y0 = groundMin(o.x, o.z, o.w / 2, o.d / 2, o.rot) + (o.grand ? 0.1 : -0.1);
      const f = frame(o.x, y0, o.z, o.rot);
      const HOL = o.grand ? 3 * FH : 0, NF = { ibox() {}, iget() {} }; // walk-in storeys are built by fitHotel; decals there are skipped (rnd draws kept identical)
      if (o.grand) {
        if (H - HOL > 0.01) f.box(timberMat, o.w - 0.3, H - HOL, o.d - 0.3, 0, HOL + (H - HOL) / 2, 0);
        for (let k = 1; k < 3; k++) { for (const sz of [-1, 1]) f.box(darkWoodMat, o.w + 0.12, 0.22, 0.36, 0, k * FH, sz * (o.d / 2 - 0.12)); for (const sx of [-1, 1]) f.box(darkWoodMat, 0.36, 0.22, o.d + 0.12, sx * (o.w / 2 - 0.12), k * FH, 0); }
        for (let k = 3; k <= o.floors; k++) f.box(darkWoodMat, o.w + 0.12, 0.22, o.d + 0.12, 0, k * FH, 0);
      } else {
        f.box(stoneMat, o.w, sH + 2, o.d, 0, sH / 2 - 1, 0);
        f.box(timberMat, o.w - 0.3, H - sH, o.d - 0.3, 0, sH + (H - sH) / 2, 0);
        for (let k = o.stone; k <= o.floors; k++) f.box(darkWoodMat, o.w + 0.12, 0.22, o.d + 0.12, 0, k * FH, 0);
      }
      for (const sx of [-1, 1]) for (const sz of [-1, 1]) f.box(darkWoodMat, 0.38, H - sH, 0.38, sx * (o.w / 2 - 0.12), sH + (H - sH) / 2, sz * (o.d / 2 - 0.12));
      for (let fl = 0; fl < o.floors; fl++) {
        const yC = fl * FH + 1.75, ground = fl < o.stone;
        const ww = ground ? 1.7 : 1.15, wh = ground ? 2.2 : 1.55, sp = 2.9;
        const n = Math.max(1, Math.floor((o.w - 2.5) / sp)), n2 = Math.max(1, Math.floor((o.d - 2.5) / sp));
        for (let i = 0; i < n; i++) {
          const lx = -((n - 1) * sp) / 2 + i * sp;
          for (const sg of [1, -1]) {
            if (ground && sg < 0 && o.portico && Math.abs(lx) < 8) continue;
            addWindow(o.grand && (NEW || fl === 0 || (fl < 3 && sg > 0)) ? NF : f, lx, yC, (sg * o.d) / 2, sg > 0 ? 0 : Math.PI, ww, wh, !ground && !o.grand);
            if (!ground && sg > 0 && i % 2 === 0 && rnd() < 0.85) addBalcony(o.grand && fl < 3 ? NF : f, lx + sp / 2 > (n - 1) * sp / 2 ? lx : lx + sp / 2, fl * FH + 0.12, o.d / 2, 0, Math.min(sp * 1.6, 4.4));
          }
        }
        for (let i = 0; i < n2; i++) {
          const lz = -((n2 - 1) * sp) / 2 + i * sp;
          for (const sg of [1, -1]) addWindow(o.grand && (NEW || fl === 0) ? NF : f, (sg * o.w) / 2, yC, lz, sg > 0 ? Math.PI / 2 : -Math.PI / 2, ww, wh, !ground);
        }
      }
      // grand entrance on the plaza side
      if (!o.grand) {
        f.iget("pane", paneGeo, paneWarm, 0, 1.55, o.d / 2 + 0.09, 0, 0, 0, 2.6, 2.7, 1, undefined, false);
        f.box(stoneMat, 4, 0.5, 2.6, 0, 3.4, o.d / 2 + 1.3);
        f.box(roofSnowMat, 3.9, 0.12, 2.5, 0, 3.7, o.d / 2 + 1.3);
      }
      const ridge = NEW ? hotelRoof(f, o, H) : roofGable(f, o.w, o.d, H, o.pitch, 1.7, timberMat);
      // chimneys
      for (const cx of o.w > 20 ? [-o.w * 0.28, o.w * 0.3] : [o.w * 0.25]) {
        const ch = ridge - H + 2.2;
        f.box(stoneMat, 1.3, ch, 1.3, cx, H + ch / 2 - 0.4, -o.d * 0.12);
        f.box(slateMat, 1.7, 0.18, 1.7, cx, H + ch - 0.3, -o.d * 0.12);
        f.box(roofSnowMat, 1.6, 0.14, 1.6, cx, H + ch - 0.13, -o.d * 0.12);
      }
      // dormers on the facade slope
      if (o.dormers) for (let i = 0; i < o.dormers; i++) {
        const lx = -o.w / 2 + (o.w / (o.dormers + 1)) * (i + 1), zz = o.d / 4 + 0.3, yy = H + (o.d / 2 - zz) * o.pitch;
        const df = f.sub(lx, yy - 0.3, zz, -Math.PI / 2);
        df.box(timberMat, 2.4, 2.1, 2.4, 0, 1.05, 0);
        addWindow(df, 1.25, 1.1, 0, Math.PI / 2, 1.0, 1.2, false);
        roofGable(df, 2.6, 2.6, 2.1, 0.8, 0.35, timberMat, false);
      }
      // central cross-gable wing (grand hotel)
      if (o.wing) {
        const wd = 7, ww2 = 13, wf = f.sub(0, 0, o.d / 2 + wd / 2 - (o.grand ? 0.1 : 0.5), -Math.PI / 2);
        wf.box(stoneMat, wd, sH + 2, ww2, 0, sH / 2 - 1, 0);
        wf.box(timberMat, wd - 0.3, H - sH, ww2 - 0.3, 0, sH + (H - sH) / 2, 0);
        for (let fl = 1; fl < o.floors; fl++) {
          addWindow(wf, wd / 2, fl * FH + 1.75, -2.8, Math.PI / 2, 1.3, 1.7, false);
          addWindow(wf, wd / 2, fl * FH + 1.75, 0, Math.PI / 2, 1.3, 1.7, false);
          addWindow(wf, wd / 2, fl * FH + 1.75, 2.8, Math.PI / 2, 1.3, 1.7, false);
          addBalcony(wf, wd / 2, fl * FH + 0.12, 0, Math.PI / 2, 9.5);
        }
        roofGable(wf, wd + 1, ww2, H, o.pitch, 1.4, timberMat);
        f.collider(0, o.d / 2 + wd / 2, ww2 / 2, wd / 2, -2, H + 5);
      }
      // stone corner towers with conical slate roofs (grand hotel)
      if (o.towers) for (const sx of [-1, 1]) {
        const tx = sx * (o.w / 2 - 0.5), tz = o.d / 2 - 0.5, th = H + 2.5, r = 3.1;
        const tb = NEW ? HOL - 0.3 : 9.3;
        if (o.grand) { f.geo(stoneMat, new THREE.CylinderGeometry(r, r * 1.05, th + 1 - tb, 20), tx, (th + 1 + tb) / 2, tz); f.geo(darkWoodMat, new THREE.TorusGeometry(r * 1.03, 0.14, 6, 28).rotateX(Math.PI / 2), tx, tb + 0.05, tz);
          if (NEW) { // stepped stone corbel courses that carry the turret down onto a buttress pier standing on the foundation
            const px = tx + sx * 1.5, pz = tz + 1.5, pr = 1.7, nC = 6, ch = 0.75, top0 = tb;
            for (let i = 0; i < nC; i++) { const k = (i + 1) / (nC + 1), cr = r * 1.05 + (pr - r * 1.05) * k, cxk = tx + (px - tx) * k, czk = tz + (pz - tz) * k; f.geo(stoneMat, new THREE.CylinderGeometry(cr, cr - 0.05, ch + 0.02, 20), cxk, top0 - ch / 2 - i * ch, czk); f.geo(darkWoodMat, new THREE.TorusGeometry(cr + 0.02, 0.05, 5, 24).rotateX(Math.PI / 2), cxk, top0 - i * ch - ch, czk); }
            const pTop = top0 - nC * ch; f.geo(stoneMat, new THREE.CylinderGeometry(pr, pr + 0.12, pTop + 1.2, 20), px, (pTop - 1.2) / 2, pz); f.geo(stoneMat, new THREE.CylinderGeometry(pr + 0.2, pr + 0.2, 0.35, 20), px, 0.0, pz);
            f.collider(px, pz, pr, pr, -1, pTop);
          } }
        else f.geo(stoneMat, new THREE.CylinderGeometry(r, r * 1.05, th + 2, 20), tx, th / 2 - 1, tz);
        f.geo(slateMat, new THREE.ConeGeometry(r + 0.6, 6.5, 20), tx, th + 3.25, tz);
        f.geo(roofSnowMat, new THREE.ConeGeometry(r * 0.55 + 0.35, 3.2, 20), tx, th + 4.95, tz);
        f.geo(goldMat, new THREE.CylinderGeometry(0.05, 0.05, 2.2, 6), tx, th + 7.4, tz);
        for (let k = 1; k < o.floors; k++) for (const a of [0.6, 1.6, 2.6]) {
          const ang = a + (sx > 0 ? 0 : Math.PI / 2);
          addWindow(o.grand && k < 3 ? NF : f, tx + Math.sin(ang) * (r + 0.02), k * FH + 1.75, tz + Math.cos(ang) * (r + 0.02), ang, 0.9, 1.5, false);
        }
        f.collider(tx, tz, r, r, o.grand ? (NEW ? HOL - 0.1 : 9.7) : -2, th);
      }
      f.collider(0, 0, o.w / 2 + 0.3, o.d / 2 + 0.3, o.grand ? (NEW ? HOL - 0.1 : 9.7) : -2, ridge + 1);
      if (NEW) rndSrc = rndSave;
      return f;
    };

    // ---- clocktower with live hands ----
    const clockHands = [];
    const buildClocktower = (x, z) => {
      const y0 = sampleHeight(x, z) - 0.3, f = frame(x, y0, z, 0);
      f.box(stoneMat, 6.6, 3.4, 6.6, 0, 0, 0);
      f.box(stoneMat, 5.6, 19.5, 5.6, 0, 9.75, 0);
      for (const sx of [-1, 1]) for (const sz of [-1, 1]) f.box(stoneMat, 0.9, 19.5, 0.9, sx * 2.75, 9.75, sz * 2.75);
      for (const yy of [6.5, 13, 19.5]) f.box(stoneMat, 6.3, 0.45, 6.3, 0, yy, 0);
      const handMat = plain(0x111111, 0.4, 0.6);
      for (let k = 0; k < 4; k++) {
        const ry = (k * Math.PI) / 2, nx = Math.sin(ry), nz = Math.cos(ry);
        f.geo(stoneMat, new THREE.CylinderGeometry(2.05, 2.05, 0.3, 32).rotateX(Math.PI / 2), nx * 2.85, 16, nz * 2.85, ry);
        f.geo(clockMat, new THREE.CircleGeometry(1.8, 40), nx * 3.02, 16, nz * 3.02, ry);
        const holder = new THREE.Group();
        holder.position.copy(f.world(nx * 3.08, 16, nz * 3.08));
        holder.rotation.y = ry;
        const mkHand = (len, wid) => {
          const p = new THREE.Group(), m = new THREE.Mesh(new THREE.BoxGeometry(wid, len, 0.05), handMat);
          m.position.y = len / 2 - 0.12; p.add(m); holder.add(p); return p;
        };
        clockHands.push({ h: mkHand(1.05, 0.16), m: mkHand(1.55, 0.1) });
        scene.add(holder);
        // belfry openings
        f.box(darkWoodMat, 2.4, 2.8, 0.2, nx * 2.75, 21.4, nz * 2.75, ry);
      }
      for (const sx of [-1, 1]) for (const sz of [-1, 1]) f.box(stoneMat, 1.2, 4.2, 1.2, sx * 2.4, 21.6, sz * 2.4);
      f.box(stoneMat, 6.4, 0.7, 6.4, 0, 24, 0);
      const bell = new THREE.LatheGeometry([new V2(0, 0), new V2(0.9, 0), new V2(0.8, 0.3), new V2(0.55, 1.1), new V2(0.45, 1.4), new V2(0, 1.5)], 18);
      f.geo(bronzeMat, bell, 0, 20.4, 0);
      f.geo(slateMat, new THREE.ConeGeometry(4.6, 8, 4).rotateY(Math.PI / 4), 0, 28.3, 0);
      f.geo(roofSnowMat, new THREE.ConeGeometry(2.4, 4.15, 4).rotateY(Math.PI / 4), 0, 30.3, 0);
      f.geo(goldMat, new THREE.CylinderGeometry(0.06, 0.06, 3, 6), 0, 33.5, 0);
      f.geo(goldMat, new THREE.SphereGeometry(0.28, 12, 8), 0, 32.6, 0);
      f.geo(goldMat, new THREE.BoxGeometry(1.4, 0.35, 0.04), 0.3, 34.6, 0);
      f.collider(0, 0, 3.4, 3.4, -2, 33);
    };

    // ---- plaza: cobblestones, fountain, lamps, benches, planters ----
    const groundPatch = (mat, x0, x1, z0, z1, inside, res = 2, yOff = 0.06) => {
      const nx = Math.ceil((x1 - x0) / res) + 1, nz = Math.ceil((z1 - z0) / res) + 1, t = mat.userData.tile || 4;
      const pos = new Float32Array(nx * nz * 3), uv = new Float32Array(nx * nz * 2), idx = [];
      for (let j = 0; j < nz; j++)
        for (let i = 0; i < nx; i++) {
          const k = j * nx + i, x = Math.min(x1, x0 + i * res), z = Math.min(z1, z0 + j * res);
          pos[k * 3] = x; pos[k * 3 + 1] = sampleHeight(x, z) + yOff; pos[k * 3 + 2] = z;
          uv[k * 2] = x / t; uv[k * 2 + 1] = z / t;
        }
      for (let j = 0; j < nz - 1; j++)
        for (let i = 0; i < nx - 1; i++) {
          const v00 = j * nx + i, v10 = v00 + 1, v01 = v00 + nx, v11 = v01 + 1;
          if (inside(pos[v00 * 3] + res / 2, pos[v00 * 3 + 2] + res / 2)) idx.push(v00, v01, v10, v10, v01, v11);
        }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
      g.setAttribute("uv", new THREE.BufferAttribute(uv, 2));
      g.setIndex(idx);
      g.computeVertexNormals();
      const m = new THREE.Mesh(g, mat);
      m.receiveShadow = true;
      scene.add(m);
    };
    const lamp = (x, z, hgt = 3.8) => {
      const f = frame(x, sampleHeight(x, z), z, 0);
      f.iget("cyl", cylGeo, ironMat, 0, hgt / 2, 0, 0, 0, 0, 0.07, hgt, 0.07);
      f.iget("cyl", cylGeo, ironMat, 0, 0.25, 0, 0, 0, 0, 0.18, 0.5, 0.18);
      f.ibox(lanternMat, 0.34, 0.5, 0.34, 0, hgt + 0.25, 0);
      f.iget("cone", coneGeo, ironMat, 0, hgt + 0.66, 0, 0, 0, 0, 0.32, 0.32, 0.32);
      f.iget("cone", coneGeo, roofSnowMat, 0, hgt + 0.74, 0, 0, 0, 0, 0.22, 0.18, 0.22);
      addGlow(x, f.y + hgt + 0.25, z, 2.2);
      addObstacle({ x, z, y: f.y, h: hgt, r: 0.2 });
    };
    const bench = (x, z, rot) => {
      const f = frame(x, sampleHeight(x, z), z, rot);
      for (let k = 0; k < 3; k++) f.ibox(woodMat, 1.8, 0.05, 0.12, 0, 0.46, -0.16 + k * 0.15);
      for (let k = 0; k < 2; k++) f.ibox(woodMat, 1.8, 0.12, 0.05, 0, 0.66 + k * 0.17, -0.28, undefined, 0, -0.15);
      for (const sx of [-0.8, 0.8]) f.ibox(ironMat, 0.06, 0.45, 0.5, sx, 0.22, -0.05);
      f.ibox(roofSnowMat, 1.7, 0.05, 0.4, 0, 0.51, 0);
      f.collider(0, 0, 0.95, 0.35, 0, 0.9);
      seatAt(f, 0, 0.02, 0, 0.46);
    };
    const planter = (x, z) => {
      const y = sampleHeight(x, z), f = frame(x, y, z, 0);
      f.box(stoneMat, 2.2, 0.8, 2.2, 0, 0.4, 0);
      f.box(roofSnowMat, 2.0, 0.1, 2.0, 0, 0.82, 0);
      addInst("tree|planter", treeGeo, foliageMat, M4(x, y + 0.6, z, rnd() * 6, 0, 0, 0.32, 0.36, 0.32));
      f.collider(0, 0, 1.15, 1.15, 0, 4);
    };

    // the grand hotel anchors the west side of the village (lobby is enterable)
    { DRY = true; buildHotel({ x: -70, z: 1070, rot: Math.PI / 2, w: 46, d: 18, floors: 5, stone: 1, pitch: 0.62, grand: true, legacy: true, wing: true, towers: true, dormers: 0, portico: true }); DRY = false; } // keeps the village's random stream identical
    const H1 = buildHotel({ x: -71, z: 1070, rot: Math.PI / 2, w: HW, d: HD, floors: 3, stone: 1, pitch: 0.55, grand: true, wing: true, towers: true, dormers: 0, portico: true });
    /* =================== Vail-style base village: streets, creek, plazas, buildings =================== */
    const PAINTS = [0x101214, 0xf2f2f2, 0x9aa1a8, 0x6a0f14, 0x14284a, 0x1d3a2a, 0x3a3f45, 0x8c6a3a];
    const SKI_COLS = [0xff5a1f, 0x1f8fff, 0xffd400, 0xe8e8e8, 0x00b36b, 0xd0206a];
    const firepits = [];
    const fireGeo = new THREE.ConeGeometry(0.28, 1, 7).translate(0, 0.5, 0);
    const hexGeo = new THREE.CylinderGeometry(1, 0.75, 1, 6), cone6Geo = new THREE.ConeGeometry(1, 1, 6), cone3Geo = new THREE.ConeGeometry(1, 1, 3);
    const torusGeo = new THREE.TorusGeometry(1, 0.35, 6, 16), logGeo = new THREE.CylinderGeometry(1, 1, 1, 7).rotateX(Math.PI / 2);
    const wreathMat = plain(0x1d3a22, 0.9), bowMat = plain(0xa01820, 0.6), mugMat = plain(0xf4efe6, 0.3), voidMat = plain(0x050505, 1);
    const vr = mulberry32(8128);
    const vrand = () => vr();
    const pick = (arr) => arr[Math.floor(vrand() * arr.length)];
    const ev = new THREE.Vector3();

    // smooth + densify a polyline (CatmullRom), return [[x,z],...] every ~step metres
    const densify = (pts, step = 1) => {
      const c = new THREE.CatmullRomCurve3(pts.map(([x, z]) => new THREE.Vector3(x, 0, z)), false, "catmullrom", 0.5);
      const n = Math.max(2, Math.ceil(c.getLength() / step));
      return c.getSpacedPoints(n).map((p) => [p.x, p.z]);
    };
    const tangentAt = (pts, i) => {
      const a = pts[Math.max(0, i - 1)], b = pts[Math.min(pts.length - 1, i + 1)];
      const dx = b[0] - a[0], dz = b[1] - a[1], l = Math.hypot(dx, dz) || 1;
      return [dx / l, dz / l];
    };
    // surface ribbon draped on the ground (streets, walkways, water)
    const ribbon = (pts, w, mat, yOff, yFn = null, tile = 2.4, vary = null) => {
      const ACR = Math.max(2, Math.ceil(w / 0.8)), rows = pts.length, pos = [], uv = [], idx = [];
      let dist = 0;
      for (let k = 0; k < rows; k++) {
        const [x, z] = pts[k], [tx, tz] = tangentAt(pts, k), nx = -tz, nz = tx;
        if (k) dist += Math.hypot(x - pts[k - 1][0], z - pts[k - 1][1]);
        const hw = (vary ? vary(k, dist) : w) / 2;
        for (let a = 0; a <= ACR; a++) {
          const s = (a / ACR) * 2 - 1, px = x + nx * s * hw, pz = z + nz * s * hw;
          pos.push(px, (yFn ? yFn(px, pz, x, z) : sampleHeight(px, pz)) + yOff, pz);
          uv.push((s * hw) / tile, dist / tile);
        }
      }
      const R1 = ACR + 1;
      for (let k = 0; k < rows - 1; k++)
        for (let a = 0; a < ACR; a++) {
          const v00 = k * R1 + a, v10 = v00 + 1, v01 = v00 + R1, v11 = v01 + 1;
          idx.push(v00, v10, v01, v10, v11, v01);
        }
      const g = new THREE.BufferGeometry();
      g.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
      g.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2));
      g.setIndex(idx);
      g.computeVertexNormals();
      if (g.attributes.normal.getY(0) < 0) { g.index.array.reverse(); g.index.needsUpdate = true; g.computeVertexNormals(); }
      const m = new THREE.Mesh(g, mat);
      m.receiveShadow = true;
      scene.add(m);
      return m;
    };

    // ---- extra materials for the village ----
    const waterBump = tex(powderC.bump, false);
    waterBump.repeat.set(0.35, 0.12);
    const waterMat = new THREE.MeshStandardMaterial({ color: 0x173238, roughness: 0.05, metalness: 0.3, envMapIntensity: 1.5, bumpMap: waterBump, bumpScale: 0.6, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 });
    const shelfIceMat = plain(0xe6f0fb, 0.35, 0, { polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3 });
    const bulbMat = plain(0x332211, 0.4, 0, glow(0xffd28a, 4));
    const greenIron = plain(0x1d2a22, 0.45, 0.7);
    const tubWaterMat = new THREE.MeshStandardMaterial({ color: 0x0f4a52, emissive: 0x1a8a96, emissiveIntensity: 0.6, roughness: 0.05, metalness: 0.2 });
    const awningMat = new THREE.MeshStandardMaterial({ map: tex(genAwning(), true), roughness: 0.85 });
    const blanketMat = new THREE.MeshStandardMaterial({ map: tex(genPlaid(), true), roughness: 0.95 });
    const mapTex = tex(genTrailMap(), true); window.__mapTex = mapTex;
    mapTex.wrapS = mapTex.wrapT = THREE.ClampToEdgeWrapping;
    const mapMat = new THREE.MeshStandardMaterial({ map: mapTex, roughness: 0.6 });
    const labelAtlas = genLabelAtlas();
    const labelTex = tex(labelAtlas.canvas, true);
    labelTex.wrapS = labelTex.wrapT = THREE.ClampToEdgeWrapping;
    const labelMat = new THREE.MeshStandardMaterial({ map: labelTex, roughness: 0.55 });
    const labelGeos = labelAtlas.labels.map((_, i) => {
      const g = new THREE.PlaneGeometry(1, 1), uv = g.attributes.uv, n = labelAtlas.labels.length;
      for (let k = 0; k < uv.count; k++) uv.setY(k, uv.getY(k) > 0.5 ? 1 - i / n : 1 - (i + 1) / n);
      return g;
    });
    const labelIdx = (name) => Math.max(0, labelAtlas.labels.indexOf(name));
    // a painted label centred on a board of thickness `gap`: front face (+ back face when both)
    const label = (f, name, lx, ly, lz, ry, w, h, both = true, gap = 0.1) => {
      const i = labelIdx(name), nx = Math.sin(ry) * (gap / 2 + 0.006), nz = Math.cos(ry) * (gap / 2 + 0.006);
      f.iget("label" + i, labelGeos[i], labelMat, lx + nx, ly, lz + nz, ry, 0, 0, w, h, 1, undefined, false);
      if (both) f.iget("label" + i, labelGeos[i], labelMat, lx - nx, ly, lz - nz, ry + Math.PI, 0, 0, w, h, 1, undefined, false);
    };
    const bulbGeo = new THREE.SphereGeometry(1, 6, 4);
    const capsule = (r, l) => new THREE.CapsuleGeometry(r, l, 4, 8);

    // ---- street furniture kit ----
    const victorianLamp = (x, z, ry = 0) => {
      const y = sampleHeight(x, z), f = frame(x, y, z, ry), dbl = vrand() < 0.3, hgt = 3.6 + vrand() * 0.5;
      lightSpots.push({ p: new THREE.Vector3(x, y + hgt + 0.4, z), i: 9, d: 15, flicker: 0, night: true });
      f.iget("cyl", cylGeo, greenIron, 0, 0.3, 0, 0, 0, 0, 0.22, 0.6, 0.22);
      f.iget("cyl", cylGeo, greenIron, 0, 0.65, 0, 0, 0, 0, 0.14, 0.12, 0.14);
      f.iget("cyl", cylGeo, greenIron, 0, hgt / 2 + 0.35, 0, 0, 0, 0, 0.065, hgt - 0.6, 0.065);
      f.iget("cyl", cylGeo, greenIron, 0, hgt - 0.1, 0, 0, 0, 0, 0.11, 0.1, 0.11);
      const heads = dbl ? [[-0.55, hgt + 0.05], [0.55, hgt + 0.05]] : [[0, hgt + 0.3]];
      if (dbl) f.ibox(greenIron, 1.25, 0.06, 0.06, 0, hgt - 0.05, 0);
      for (const [hx, hy] of heads) {
        f.iget("hex", hexGeo, lanternMat, hx, hy, 0, 0, 0, 0, 0.17, 0.42, 0.17);
        f.iget("cone6", cone6Geo, greenIron, hx, hy + 0.32, 0, 0, 0, 0, 0.24, 0.22, 0.24);
        f.iget("cone6", cone6Geo, roofSnowMat, hx, hy + 0.38, 0, 0, 0, 0, 0.16, 0.14, 0.16);
        f.iget("sphere", sphereGeo, greenIron, hx, hy + 0.5, 0, 0, 0, 0, 0.04, 0.04, 0.04);
        const w = f.world(hx, hy, 0);
        addGlow(w.x, w.y, w.z, 2.0);
      }
      if (vrand() < 0.35) { // seasonal banner
        const c = pick([0x8c1c24, 0x1d3a6b, 0x2d5a3a, 0xc98a2a]);
        f.ibox(greenIron, 0.04, 0.04, 0.7, 0, hgt - 0.5, 0.35);
        f.ibox(fabricMat, 0.03, 1.1, 0.6, 0, hgt - 1.1, 0.38, c);
      }
      addObstacle({ x, z, y, h: hgt, r: 0.22 });
    };
    const benchBlanket = (x, z, rot) => {
      bench(x, z, rot);
      if (vrand() < 0.6) {
        const f = frame(x, sampleHeight(x, z), z, rot), c = pick([0xb02a2a, 0x2a5a3a, 0x203a6a, 0xc0902a, 0x6a2a5a]), off = (vrand() - 0.5) * 0.8;
        f.ibox(blanketMat, 0.7, 0.03, 0.46, off, 0.5, 0, c);
        f.ibox(blanketMat, 0.7, 0.42, 0.03, off, 0.7, -0.3, c, 0, -0.15);
      }
    };
    const planterVar = (x, z) => {
      const y = sampleHeight(x, z), f = frame(x, y, z, vrand() * 6), kind = vrand();
      let top = 0.8;
      if (kind < 0.4) { f.box(stoneMat, 1.6, 0.8, 1.6, 0, 0.4, 0, 0, 0, 0, pick([0xffffff, 0xe8e0d0, 0xd8d8e0])); f.box(roofSnowMat, 1.45, 0.1, 1.45, 0, 0.82, 0); }
      else if (kind < 0.75) { // half whisky barrel with iron bands
        f.iget("cyl", cylGeo, woodMat, 0, 0.35, 0, 0, 0, 0, 0.6, 0.7, 0.6);
        for (const yy of [0.15, 0.55]) f.iget("cyl", cylGeo, ironMat, 0, yy, 0, 0, 0, 0, 0.62, 0.05, 0.62);
        f.iget("cyl", cylGeo, roofSnowMat, 0, 0.71, 0, 0, 0, 0, 0.55, 0.05, 0.55);
        top = 0.7;
      } else { f.geo(stoneMat, new THREE.LatheGeometry([new V2(0, 0), new V2(0.35, 0), new V2(0.25, 0.2), new V2(0.45, 0.9), new V2(0.5, 1.0), new V2(0, 1.0)], 14), 0, 0, 0); top = 1.0; }
      const s = 0.18 + vrand() * 0.28;
      addInst("tree|planter", treeGeo, foliageMat, M4(x, y + top - 0.2, z, vrand() * 6, 0, 0, s, s * (1 + vrand() * 0.3), s));
      if (vrand() < 0.35) for (let k = 0; k < 26; k++) { // fairy lights wrapped on the little tree
        const t = k / 26, a = t * Math.PI * 9, r = (1 - t) * 2.3 * s + 0.1;
        addInst("bulb", bulbGeo, bulbMat, M4(x + Math.cos(a) * r, y + top + t * 10 * s, z + Math.sin(a) * r, 0, 0, 0, 0.04, 0.04, 0.04), undefined, false);
      }
      addObstacle({ x, z, y, h: 2.5, r: 0.85 });
    };
    const bins = (x, z, rot) => {
      const f = frame(x, sampleHeight(x, z), z, rot);
      [[-0.38, 0x1f3a2a], [0.38, 0x1d3a66]].forEach(([bx, c]) => {
        f.ibox(paintMat, 0.62, 1.0, 0.6, bx, 0.5, 0, c);
        f.ibox(paintMat, 0.66, 0.08, 0.64, bx, 1.04, 0, 0x202020);
        f.ibox(lineMat, 0.4, 0.12, 0.01, bx, 0.75, 0.305);
        f.ibox(roofSnowMat, 0.6, 0.05, 0.58, bx, 1.1, 0);
      });
      f.collider(0, 0, 0.8, 0.35, 0, 1.2);
    };
    const firewood = (x, z, rot, len = 1.6) => {
      const f = frame(x, sampleHeight(x, z), z, rot);
      const rows = 4 + Math.floor(vrand() * 3);
      for (let r = 0; r < rows; r++)
        for (let c = 0; c < Math.floor(len / 0.2); c++) {
          const rad = 0.075 + vrand() * 0.03;
          f.iget("log", logGeo, woodMat, -len / 2 + 0.1 + c * 0.2 + (r % 2) * 0.1, 0.09 + r * 0.17, 0, 0, 0, 0, rad, rad, 0.42 + vrand() * 0.05, pick([0xffffff, 0xd8c0a0, 0xb89878, 0xe8d0b0]));
        }
      f.ibox(roofSnowMat, len + 0.1, 0.08, 0.5, 0, 0.12 + rows * 0.17, 0);
      f.collider(0, 0, len / 2, 0.3, 0, 1.2);
    };
    const signpost = (x, z, names) => {
      const y = sampleHeight(x, z), f = frame(x, y, z, vrand() * 6);
      f.ibox(woodMat, 0.14, 2.9, 0.14, 0, 1.45, 0);
      f.iget("cone", coneGeo, roofSnowMat, 0, 3.0, 0, 0, 0, 0, 0.14, 0.18, 0.14);
      names.forEach((n, k) => {
        const ry = k * 1.9 + vrand() * 0.4, yy = 2.55 - k * 0.42, ox = Math.cos(ry) * 0.55, oz = -Math.sin(ry) * 0.55;
        f.ibox(woodMat, 1.15, 0.32, 0.05, ox, yy, oz, undefined, ry);
        f.iget("cone3", cone3Geo, woodMat, ox + Math.cos(ry) * 0.64, yy, oz - Math.sin(ry) * 0.64, ry, 0, -Math.PI / 2, 0.19, 0.12, 0.03);
        label(f, n, ox, yy, oz, ry, 1.05, 0.26, true, 0.05);
      });
      addObstacle({ x, z, y, h: 3, r: 0.2 });
    };
    const kiosk = (x, z, rot) => {
      const y = sampleHeight(x, z), f = frame(x, y, z, rot);
      for (const sx of [-1.15, 1.15]) f.box(timberMat, 0.22, 2.6, 0.22, sx, 1.3, 0);
      f.box(darkWoodMat, 2.5, 1.55, 0.16, 0, 1.65, 0);
      for (const sg of [1, -1]) f.iget("map", paneGeo, mapMat, 0, 1.65, sg * 0.09, sg > 0 ? 0 : Math.PI, 0, 0, 2.2, 1.35, 1, undefined, false);
      f.ibox(woodMat, 1.4, 0.34, 0.06, 0, 2.62, 0);
      label(f, "Trail Map", 0, 2.62, 0, 0, 1.3, 0.28, true, 0.06);
      roofGable(f.sub(0, 2.75, 0, Math.PI / 2), 1.2, 3.0, 0, 0.6, 0.25, timberMat, true);
      f.collider(0, 0, 1.3, 0.25, 0, 3.4);
    };
    const statue = (x, z, rot, kind) => {
      const y = sampleHeight(x, z), f = frame(x, y, z, rot);
      f.box(stoneMat, 1.6, 1.3, 1.6, 0, 0.65, 0, 0, 0, 0, 0xe8e2d8);
      f.box(stoneMat, 1.8, 0.2, 1.8, 0, 1.35, 0, 0, 0, 0, 0xd0c8bc);
      f.box(roofSnowMat, 1.7, 0.06, 1.7, 0, 1.47, 0);
      const b = 1.45;
      if (kind === "skier") { // bronze skier carving a turn
        f.geo(bronzeMat, capsule(0.18, 0.5), 0, b + 1.05, -0.05, 0, 0.5, 0.3);
        f.geo(bronzeMat, new THREE.SphereGeometry(0.15, 12, 8), 0.12, b + 1.5, 0.12);
        for (const sx of [-0.13, 0.13]) {
          f.geo(bronzeMat, capsule(0.08, 0.36), sx, b + 0.62, 0.05, 0, -0.5, 0.25);
          f.geo(bronzeMat, capsule(0.07, 0.32), sx, b + 0.27, 0.0, 0, 0.35, 0.25);
          f.geo(bronzeMat, new THREE.BoxGeometry(0.1, 0.03, 1.5), sx * 1.2, b + 0.08, 0.15, 0, 0, 0.25);
          f.geo(bronzeMat, capsule(0.05, 0.4), sx * 2.6, b + 1.05, 0.2, 0, 0.9, sx > 0 ? -0.6 : 0.6);
          f.geo(bronzeMat, new THREE.CylinderGeometry(0.012, 0.012, 1.2, 5), sx * 3.6, b + 0.75, 0.45, 0, 0.5, sx > 0 ? 0.3 : -0.3);
        }
      } else { // bronze black bear
        f.geo(bronzeMat, new THREE.SphereGeometry(1, 16, 12), 0, b + 0.65, 0, 0, 0, 0, 0.45, 0.42, 0.75);
        f.geo(bronzeMat, new THREE.SphereGeometry(0.25, 12, 10), 0, b + 0.95, 0.72);
        f.geo(bronzeMat, new THREE.CylinderGeometry(0.08, 0.11, 0.25, 8).rotateX(Math.PI / 2), 0, b + 0.9, 0.98);
        for (const sx of [-0.13, 0.13]) f.geo(bronzeMat, new THREE.SphereGeometry(0.07, 8, 6), sx, b + 1.17, 0.68);
        for (const [lx, lz] of [[-0.25, 0.4], [0.25, 0.4], [-0.25, -0.45], [0.25, -0.45]]) f.geo(bronzeMat, new THREE.CylinderGeometry(0.11, 0.13, 0.5, 8), lx, b + 0.25, lz);
      }
      f.collider(0, 0, 0.9, 0.9, 0, 3);
    };
    const patioHeater = (x, z) => {
      const y = sampleHeight(x, z), f = frame(x, y, z, 0);
      f.iget("cyl", cylGeo, metalMat, 0, 0.1, 0, 0, 0, 0, 0.3, 0.2, 0.3);
      f.iget("cyl", cylGeo, metalMat, 0, 1.1, 0, 0, 0, 0, 0.05, 2.0, 0.05);
      f.iget("cyl", cylGeo, lanternMat, 0, 1.9, 0, 0, 0, 0, 0.1, 0.35, 0.1);
      f.iget("cone", coneGeo, metalMat, 0, 2.25, 0, 0, Math.PI, 0, 0.55, 0.2, 0.55);
      const w = f.world(0, 1.9, 0);
      addGlow(w.x, w.y, w.z, 1.6);
      addObstacle({ x, z, y, h: 2.3, r: 0.3 });
    };
    const cafeSet = (x, z) => {
      const y = sampleHeight(x, z), f = frame(x, y, z, vrand() * 6);
      f.iget("cyl", cylGeo, ironMat, 0, 0.37, 0, 0, 0, 0, 0.04, 0.74, 0.04);
      f.iget("cyl", cylGeo, pick([woodMat, ironMat]), 0, 0.75, 0, 0, 0, 0, 0.38, 0.03, 0.38);
      f.iget("cyl", cylGeo, mugMat, 0.1, 0.8, 0.05, 0, 0, 0, 0.05, 0.08, 0.05); // mug
      for (let k = 0; k < 2; k++) {
        const a = k * Math.PI + 0.3, cx = Math.cos(a) * 0.62, cz = Math.sin(a) * 0.62, ry = Math.atan2(cx, cz) + Math.PI;
        f.ibox(ironMat, 0.42, 0.04, 0.42, cx, 0.45, cz, undefined, ry);
        f.ibox(ironMat, 0.42, 0.42, 0.04, cx + Math.cos(a) * 0.2, 0.68, cz + Math.sin(a) * 0.2, undefined, ry);
        if (vrand() < 0.5) f.ibox(blanketMat, 0.36, 0.03, 0.36, cx, 0.48, cz, pick([0xb02a2a, 0x2a5a3a, 0x203a6a]), ry);
      }
      addObstacle({ x, z, y, h: 1, r: 0.9 });
    };
    const skiRack = (x, z, rot) => {
      const f = frame(x, sampleHeight(x, z), z, rot), len = 2.4;
      for (const sx of [-len / 2, len / 2]) f.ibox(metalMat, 0.06, 1.2, 0.06, sx, 0.6, 0);
      f.ibox(metalMat, len, 0.06, 0.06, 0, 1.15, 0);
      for (let k = -len / 2 + 0.2; k < len / 2; k += 0.24) if (vrand() < 0.7) {
        const c = pick(SKI_COLS);
        for (const sg of [-1, 1]) f.ibox(paintMat, 0.09, 1.7, 0.025, k + sg * 0.05, 0.85, 0.15, c, 0, -0.18);
      }
      f.collider(0, 0, len / 2 + 0.1, 0.35, 0, 1.6);
    };
    const snowPile = (x, z, s = 1) => {
      const y = sampleHeight(x, z);
      addInst("snowbank", sphereGeo, roofSnowMat, M4(x, y + 0.1 * s, z, vrand() * 3, 0, 0, (0.8 + vrand() * 0.8) * s, (0.35 + vrand() * 0.3) * s, (0.6 + vrand() * 0.6) * s));
    };
    const hotTubDeck = (f, lx, lz, w, d, ry = 0) => { // raised timber deck with steaming hot tubs
      const dk = f.sub(lx, 0, lz, ry), dy = 0.55;
      dk.box(timberMat, w, dy, d, 0, dy / 2, 0, 0, 0, 0, 0xc8b8a8);
      for (const [x0, z0, x1, z1] of [[-w / 2, -d / 2, w / 2, -d / 2], [-w / 2, d / 2, w / 2, d / 2], [w / 2, -d / 2, w / 2, d / 2]]) {
        const len = Math.hypot(x1 - x0, z1 - z0), ang = Math.atan2(-(z1 - z0), x1 - x0);
        dk.ibox(darkWoodMat, len, 0.08, 0.1, (x0 + x1) / 2, dy + 0.95, (z0 + z1) / 2, undefined, ang);
        for (let t = 0; t <= 1.001; t += 1.2 / len) dk.ibox(darkWoodMat, 0.08, 0.95, 0.08, x0 + (x1 - x0) * t, dy + 0.47, z0 + (z1 - z0) * t);
      }
      const tubs = w > 8 ? [[-w / 4, 0], [w / 4, 0]] : [[0, 0]];
      for (const [tx, tz] of tubs) {
        dk.geo(woodMat, new THREE.CylinderGeometry(1.25, 1.3, 0.9, 20, 1, true), tx, dy + 0.45, tz);
        dk.geo(darkWoodMat, new THREE.TorusGeometry(1.27, 0.08, 6, 24).rotateX(Math.PI / 2), tx, dy + 0.9, tz);
        dk.geo(tubWaterMat, new THREE.CircleGeometry(1.2, 24).rotateX(-Math.PI / 2), tx, dy + 0.8, tz);
        const w2 = dk.world(tx, dy + 0.9, tz);
        steamVents.push({ x: w2.x, y: w2.y, z: w2.z, r: 1.1 });
      }
      for (let k = 0; k < 2; k++) { // loungers + towels
        const zx = -w / 2 + 1 + k * 1.1;
        dk.ibox(woodMat, 0.65, 0.08, 1.8, zx, dy + 0.35, d / 2 - 1.2);
        dk.ibox(woodMat, 0.65, 0.6, 0.08, zx, dy + 0.62, d / 2 - 0.3, undefined, 0, 0.6);
        dk.ibox(fabricMat, 0.4, 0.12, 0.3, zx, dy + 0.46, d / 2 - 1.6, pick([0xffffff, 0xd8e8f0, 0xf0e0d0]));
      }
      const pw = dk.world(w / 2 - 0.8, 0, -d / 2 + 0.8);
      patioHeater(pw.x, pw.z);
      dk.collider(0, 0, w / 2, d / 2, -1, dy + 0.3);
    };
    const steamVents = [], steamPots = [], stations = [];

    // ---- streets, walks: smoothed + densified (and used for physics/placement) ----
    STREETS.forEach((s) => { s.raw = s.pts; s.pts = densify(s.pts, 1.5); });
    WALKS.forEach((s) => { s.raw = s.pts; s.pts = densify(s.pts, 1.5); });
    CREEK.dense = densify(CREEK, 1);

    // ---- creek: walls, water, ice shelves, floes, boulders, culverts ----
    {
      const pts = CREEK.dense, bank = (z) => villageY(z), f0 = frame(0, 0, 0, 0);
      ribbon(pts, CREEK_HW * 2 - 0.05, waterMat, 0, (px, pz, cx, cz) => bank(cz) - CREEK_DEPTH + 0.45, 6);
      for (const sg of [1, -1]) { // ice shelves clinging to each wall, ragged width
        const shelf = pts.map(([x, z], k) => { const [tx, tz] = tangentAt(pts, k), wv = 0.5 + 1.1 * (0.5 + 0.5 * vnoise(k * 0.11, sg * 7)); return [x - tz * sg * (CREEK_HW - wv / 2), z + tx * sg * (CREEK_HW - wv / 2), wv]; });
        ribbon(shelf.map((p) => [p[0], p[1]]), 1, shelfIceMat, 0, (px, pz, cx, cz) => bank(cz) - CREEK_DEPTH + 0.5, 3, (k) => shelf[k][2]);
      }
      for (let k = 6; k < pts.length - 6; k += 3) { // stone retaining walls with snow caps
        const [x, z] = pts[k], [tx, tz] = tangentAt(pts, k), ang = Math.atan2(-tz, tx), b = bank(z);
        for (const sg of [1, -1]) {
          const wx = x - tz * sg * (CREEK_HW + 0.25), wz = z + tx * sg * (CREEK_HW + 0.25);
          f0.box(stoneMat, 3.1, CREEK_DEPTH + 0.85, 0.55, wx, b - CREEK_DEPTH + (CREEK_DEPTH + 0.85) / 2 - 0.3, wz, ang, 0, 0, pick([0xffffff, 0xf0ece4, 0xe4e8ec]));
          addInst("box|snowcap", unitBox, roofSnowMat, M4(wx, b + 0.6, wz, ang, 0, 0, 3.0, 0.12, 0.6));
          if (vrand() < 0.25) addInst("icicle|creek", icicleGeo, iceMat, M4(wx + tz * sg * 0.3, b + 0.5, wz - tx * sg * 0.3, 0, 0, 0, 1.2, 0.4 + vrand() * 1.0, 1.2), undefined, false);
        }
        const o = addBoxObstacle(x - tz * (CREEK_HW + 0.25), z + tx * (CREEK_HW + 0.25), 1.6, 0.3, ang, b - 0.4, b + 0.55); o.tight = true;
        const o2 = addBoxObstacle(x + tz * (CREEK_HW + 0.25), z - tx * (CREEK_HW + 0.25), 1.6, 0.3, ang, b - 0.4, b + 0.55); o2.tight = true;
      }
      for (let i = 0; i < 46; i++) { // ice floes + snow-capped boulders in the stream
        const k = 4 + Math.floor(vrand() * (pts.length - 8)), [x, z] = pts[k], [tx, tz] = tangentAt(pts, k), off = (vrand() - 0.5) * (CREEK_HW * 1.4);
        const px = x - tz * off, pz = z + tx * off, wy = bank(z) - CREEK_DEPTH + 0.45;
        if (i % 2) {
          const sh = new THREE.Shape(), n = 9, r0 = 0.5 + vrand() * 1.1;
          for (let a = 0; a < n; a++) { const ang = (a / n) * Math.PI * 2, r = r0 * (0.7 + vrand() * 0.5); a ? sh.lineTo(Math.cos(ang) * r, Math.sin(ang) * r) : sh.moveTo(Math.cos(ang) * r, Math.sin(ang) * r); }
          const g = new THREE.ShapeGeometry(sh).rotateX(-Math.PI / 2);
          f0.geo(shelfIceMat, g, px, wy + 0.06 + i * 0.0005, pz, vrand() * 6);
        } else {
          const s = 0.35 + vrand() * 0.6;
          addInst("boulder", sphereGeo, stoneMat, M4(px, wy - s * 0.2, pz, vrand() * 6, 0, 0, s * 1.2, s * 0.75, s), 0xd8d8d8);
          addInst("boulderSnow", sphereGeo, roofSnowMat, M4(px, wy + s * 0.38, pz, 0, 0, 0, s * 0.9, s * 0.3, s * 0.75));
        }
      }
      for (const k of [0, pts.length - 1]) { // culvert headwalls where the creek enters / leaves
        const [x, z] = pts[k], [tx, tz] = tangentAt(pts, k), b = bank(z), cf = frame(x, b, z, Math.atan2(tx, tz));
        cf.box(stoneMat, CREEK_HW * 2 + 3, CREEK_DEPTH + 1.4, 1.2, 0, -CREEK_DEPTH + (CREEK_DEPTH + 1.4) / 2 - 0.4, k ? 0.6 : -0.6);
        cf.iget("pane", paneGeo, voidMat, 0, -CREEK_DEPTH + 0.9, k ? -0.02 : 0.02, k ? Math.PI : 0, 0, 0, CREEK_HW * 1.3, 1.6, 1, undefined, false);
        cf.ibox(roofSnowMat, CREEK_HW * 2 + 3, 0.15, 1.3, 0, 1.05, k ? 0.6 : -0.6);
      }
    }

    // ---- stone arch bridges wherever a street or walk crosses the creek ----
    const segX = (a, b, c, d) => {
      const r = [b[0] - a[0], b[1] - a[1]], s2 = [d[0] - c[0], d[1] - c[1]], den = r[0] * s2[1] - r[1] * s2[0];
      if (Math.abs(den) < 1e-9) return null;
      const t = ((c[0] - a[0]) * s2[1] - (c[1] - a[1]) * s2[0]) / den, u = ((c[0] - a[0]) * r[1] - (c[1] - a[1]) * r[0]) / den;
      return t >= 0 && t <= 1 && u >= 0 && u <= 1 ? [a[0] + r[0] * t, a[1] + r[1] * t] : null;
    };
    const bridges = [];
    for (const s of [...STREETS, ...WALKS]) {
      for (let i = 0; i < s.pts.length - 1; i++)
        for (let j = 0; j < CREEK.dense.length - 1; j++) {
          const p = segX(s.pts[i], s.pts[i + 1], CREEK.dense[j], CREEK.dense[j + 1]);
          if (p && !bridges.some((b) => Math.hypot(b.x - p[0], b.z - p[1]) < 8)) {
            const [tx, tz] = tangentAt(s.pts, i), [cx, cz] = tangentAt(CREEK.dense, j);
            const sinA = Math.max(0.5, Math.abs(tx * cz - tz * cx));
            bridges.push({ x: p[0], z: p[1], dx: tx, dz: tz, w: s.w + 1.4, L: Math.min(16, (2 * (CREEK_HW + 1.2)) / sinA) });
          }
        }
    }
    for (const b of bridges) {
      const bank = villageY(b.z), deckY = bank + 0.32, hl = b.L / 2 + 1.6;
      addFeature({ type: "bridge", cx: b.x, cz: b.z, dx: b.dx, dz: b.dz, hu: b.w / 2, hl, deckY, vMin: -hl, vMax: hl });
      const f = frame(b.x, bank, b.z, Math.atan2(-b.dz, b.dx)); // local x runs along the street
      const L = b.L, sp = L / 2 - 0.2, ah = 1.1;
      const shape = new THREE.Shape([new V2(-L / 2 - 0.6, -CREEK_DEPTH - 0.6), new V2(L / 2 + 0.6, -CREEK_DEPTH - 0.6), new V2(L / 2 + 0.6, 0.29), new V2(-L / 2 - 0.6, 0.29)]);
      const hole = new THREE.Path();
      hole.moveTo(-sp, -CREEK_DEPTH - 0.5); hole.lineTo(sp, -CREEK_DEPTH - 0.5); hole.lineTo(sp, -ah);
      for (let a = 1; a < 16; a++) { const t = (a / 16) * Math.PI; hole.lineTo(Math.cos(t) * sp, -ah + Math.sin(t) * (ah - 0.25)); }
      hole.lineTo(-sp, -ah);
      shape.holes.push(hole);
      const g = new THREE.ExtrudeGeometry(shape, { depth: b.w, bevelEnabled: false });
      const uv = g.attributes.uv; for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) / 3, uv.getY(i) / 3);
      f.geo(stoneMat, g, 0, 0, -b.w / 2, 0, 0, 0, 1, 1, 1, 0xe8e2d8);
      for (const sg of [1, -1]) { // parapets with snow, lamps at each end
        f.box(stoneMat, L + 1.4, 0.85, 0.42, 0, 0.29 + 0.42, sg * (b.w / 2 - 0.21), 0, 0, 0, 0xddd6ca);
        f.ibox(roofSnowMat, L + 1.3, 0.12, 0.46, 0, 0.29 + 0.9, sg * (b.w / 2 - 0.21));
        const o = f.collider(0, sg * (b.w / 2 - 0.21), L / 2 + 0.7, 0.25, -0.2, 1.3); o.tight = true;
        for (const ex of [-1, 1]) { const w = f.world(ex * (L / 2 + 0.9), 0, sg * (b.w / 2 + 0.35)); victorianLamp(w.x, w.z); }
      }
      for (let k = 0; k < 10; k++) f.iget("icicle", icicleGeo, iceMat, (vrand() - 0.5) * sp * 1.6, -0.3, sg2(k) * (b.w / 2 + 0.02), 0, 0, 0, 1.2, 0.3 + vrand() * 0.9, 1.2, undefined, false);
    }
    function sg2(k) { return k % 2 ? 1 : -1; }

    // ---- paved surfaces (distinct heights so overlaps never z-fight) ----
    WALKS.forEach((s, i) => ribbon(s.pts, s.w, flagMat, 0.035 + i * 0.006, null, 3));
    STREETS.forEach((s, i) => ribbon(s.pts, s.w, cobbleMat, 0.065 + i * 0.006, null, 2.4));

    // ---- sunken plazas: flagstone floors, stepped entrances, seat walls ----
    const plazaGaps = (sp) => { // angles where streets/walks enter
      const gaps = [];
      for (const s of [...STREETS, ...WALKS])
        s.pts.forEach(([x, z]) => {
          const d = Math.hypot(x - sp.x, z - sp.z);
          if (Math.abs(d - (sp.r + 1.6)) < 0.8) {
            const a = Math.atan2(z - sp.z, x - sp.x), half = (s.w / 2 + 0.3) / (sp.r + 1.75);
            if (!gaps.some((g) => Math.abs(Math.atan2(Math.sin(g.a - a), Math.cos(g.a - a))) < half)) gaps.push({ a, half });
          }
        });
      return gaps;
    };
    for (const sp of SUNKEN) {
      groundPatch(flagMat, sp.x - sp.r - 2, sp.x + sp.r + 2, sp.z - sp.r - 2, sp.z + sp.r + 2, (x, z) => Math.hypot(x - sp.x, z - sp.z) < sp.r + 1.7, 0.5, 0.1);
      const gaps = plazaGaps(sp), f = frame(sp.x, 0, sp.z, 0), R2 = sp.r + 1.75, top = villageY(sp.z) + 0.45;
      const nB = Math.ceil((2 * Math.PI * R2) / 1.15);
      for (let k = 0; k < nB; k++) {
        const a = (k / nB) * Math.PI * 2;
        const gap = gaps.find((g) => Math.abs(Math.atan2(Math.sin(g.a - a), Math.cos(g.a - a))) < g.half);
        const x = Math.cos(a) * R2, z = Math.sin(a) * R2;
        if (gap) { // stone steps down into the plaza
          for (let st = 0; st < 5; st++) {
            const rr = sp.r + 0.2 + st * 0.34, hY = sp.y + ((st + 1) * sp.depth) / 5;
            f.box(stoneMat, 1.2, hY - sp.y + 0.4, 0.36, Math.cos(a) * rr, (hY + sp.y - 0.4) / 2, Math.sin(a) * rr, Math.atan2(-Math.cos(a), -Math.sin(a)) + Math.PI / 2 + Math.PI / 2, 0, 0, 0xe0dad0);
          }
          continue;
        }
        const hgt = top - sp.y + 0.1;
        f.box(stoneMat, 1.18, hgt, 0.5, x, sp.y - 0.1 + hgt / 2, z, Math.atan2(-z, x) - Math.PI / 2 + Math.PI / 2 + Math.PI / 2, 0, 0, pick([0xffffff, 0xf2eee6, 0xe6e8ea]));
        addInst("box|snowcap", unitBox, roofSnowMat, M4(sp.x + x, top + 0.08, sp.z + z, Math.atan2(-z, x) + Math.PI / 2, 0, 0, 1.1, 0.1, 0.55));
        const o = addBoxObstacle(sp.x + x, sp.z + z, 0.58, 0.28, Math.atan2(-z, x) + Math.PI / 2, sp.y - 0.2, top); o.tight = true;
      }
    }
    { // Clock Tower Plaza: firepit ringed by benches with blankets
      const sp = SUNKEN[0], y = sp.y, f = frame(sp.x, y, sp.z, 0);
      f.geo(stoneMat, new THREE.CylinderGeometry(1.2, 1.3, 0.55, 18), 0, 0.28, 0);
      f.geo(ironMat, new THREE.CylinderGeometry(0.95, 0.95, 0.05, 18), 0, 0.56, 0);
      const fg = new THREE.Group(); fg.position.set(sp.x, y + 0.58, sp.z);
      const flames = [];
      for (let k = 0; k < 6; k++) { const m = new THREE.Mesh(fireGeo, fireMat); const a = (k / 6) * Math.PI * 2; m.position.set(Math.cos(a) * 0.35 * (k ? 1 : 0), 0, Math.sin(a) * 0.35 * (k ? 1 : 0)); fg.add(m); flames.push(m); }
      scene.add(fg);
      firepits.push({ flames, glow: addGlow(sp.x, y + 1.3, sp.z, 5), phase: 2, pos: new THREE.Vector3(sp.x, y + 1.3, sp.z) });
      addObstacle({ x: sp.x, z: sp.z, y, h: 1, r: 1.4 });
      for (let k = 0; k < 5; k++) { const a = (k / 5) * Math.PI * 2 + 0.6; benchBlanket(sp.x + Math.cos(a) * 4.2, sp.z + Math.sin(a) * 4.2, Math.atan2(Math.cos(a), Math.sin(a)) + Math.PI); }
      for (let k = 0; k < 4; k++) { const a = (k / 4) * Math.PI * 2 + 1.3; planterVar(sp.x + Math.cos(a) * (sp.r - 1), sp.z + Math.sin(a) * (sp.r - 1)); }
    }
    { // Creekside Plaza: bronze skier, café tables, heaters
      const sp = SUNKEN[1];
      statue(sp.x, sp.z, 0.4, "skier");
      for (let k = 0; k < 4; k++) { const a = (k / 4) * Math.PI * 2 + 0.3; cafeSet(sp.x + Math.cos(a) * 4.6, sp.z + Math.sin(a) * 4.6); }
      patioHeater(sp.x + 3, sp.z - 3); patioHeater(sp.x - 3.2, sp.z + 3.1);
      for (let k = 0; k < 3; k++) { const a = (k / 3) * Math.PI * 2 + 1.0; benchBlanket(sp.x + Math.cos(a) * (sp.r - 0.7), sp.z + Math.sin(a) * (sp.r - 0.7), Math.atan2(-Math.cos(a), -Math.sin(a))); }
    }
    buildClocktower(-36, 1054);

    // ---- buildings: procedural lots along the streets, every one different ----
    const lots = [{ cx: -70, cz: 1070, hx: 23.5, hz: 13, rot: Math.PI / 2 }, { cx: -36, cz: 1054, hx: 4, hz: 4, rot: 0 }];
    const obbOverlap = (a, b, gap) => {
      const axes = [[Math.cos(a.rot), -Math.sin(a.rot)], [Math.sin(a.rot), Math.cos(a.rot)], [Math.cos(b.rot), -Math.sin(b.rot)], [Math.sin(b.rot), Math.cos(b.rot)]];
      const proj = (o, ax) => { const ux = [Math.cos(o.rot), -Math.sin(o.rot)], uz = [Math.sin(o.rot), Math.cos(o.rot)]; return (o.hx + gap / 2) * Math.abs(ux[0] * ax[0] + ux[1] * ax[1]) + (o.hz + gap / 2) * Math.abs(uz[0] * ax[0] + uz[1] * ax[1]); };
      for (const ax of axes) { const d = Math.abs((b.cx - a.cx) * ax[0] + (b.cz - a.cz) * ax[1]); if (d > proj(a, ax) + proj(b, ax)) return false; }
      return true;
    };
    const rectSamples = (o, pad) => {
      const c = Math.cos(o.rot), s = Math.sin(o.rot), out = [];
      const hx = o.hx + pad, hz = o.hz + pad;
      for (let u = -hx; u <= hx + 0.01; u += Math.max(1.5, hx / 4)) for (let v = -hz; v <= hz + 0.01; v += Math.max(1.5, hz / 4)) out.push([o.cx + u * c + v * s, o.cz - u * s + v * c]);
      return out;
    };
    let LOT_ZMIN = 990;
    const lotOK = (o, ignore) => {
      for (const [x, z] of rectSamples(o, 0.4)) {
        if (x < -47 || x > 112 || z < LOT_ZMIN || z > 1179) return false;
        for (const s of STREETS) if (polyDist(x, z, s.pts) < s.w / 2 + 0.6) return false;
        for (const s of WALKS) if (polyDist(x, z, s.pts) < s.w / 2 + 0.5) return false;
        if (creekDist(x, z) < CREEK_HW + 2.2) return false;
        for (const sp of SUNKEN) if (Math.hypot(x - sp.x, z - sp.z) < sp.r + 2.6) return false;
        for (const b of bridges) if (Math.hypot(x - b.x, z - b.z) < b.L / 2 + 3) return false;
      }
      for (const b of lots) if (b !== ignore && obbOverlap(o, b, 1.3)) return false;
      return true;
    };
    for (const s of [STREETS[0], STREETS[1], STREETS[2], STREETS[4], STREETS[3], STREETS[5], ...WALKS]) {
      for (let k = 2; k < s.pts.length - 2; k += 2) {
        const [x, z] = s.pts[k], [tx, tz] = tangentAt(s.pts, k);
        for (const side of [1, -1]) {
          for (let tries = 0; tries < 4; tries++) {
            const w = 8 + vrand() * 11, d = 8 + vrand() * 7, setback = s.w / 2 + 0.9 + vrand() * 1.6;
            const nx = -tz * side, nz = tx * side, cx = x + nx * (setback + d / 2), cz = z + nz * (setback + d / 2);
            const o = { cx, cz, hx: w / 2, hz: d / 2, rot: Math.atan2(-nx, -nz), street: s.name ? s : null };
            if (lotOK(o)) { lots.push(o); break; }
          }
        }
      }
    }
    // a second pass fills the gaps behind the street-front buildings
    for (let a = 0; a < 500; a++) {
      const x = -45 + vrand() * 155, z = 992 + vrand() * 186, rot = Math.round((vrand() * 4)) * (Math.PI / 2) + (vrand() - 0.5) * 0.3;
      const o = { cx: x, cz: z, hx: 4 + vrand() * 5, hz: 4 + vrand() * 4, rot, street: null };
      if (lotOK(o)) lots.push(o);
    }

    // the enterable Ski & Boot Boutique / café takes a prime lot on Bridge Street, right off the base plaza
    const HERO = { cx: 7, cz: 1006, hx: 8, hz: 5.5, rot: Math.PI / 2, street: STREETS[0], hero: true };
    for (let i = lots.length - 1; i >= 2; i--) if (obbOverlap(HERO, lots[i], 1.6)) lots.splice(i, 1);
    lots.push(HERO);
    const claimLot = (cands) => {
      for (const o of cands) {
        const gone = [];
        for (let i = lots.length - 1; i >= 2; i--) if (obbOverlap(o, lots[i], 1.6)) gone.push(lots.splice(i, 1)[0]);
        if (lotOK(o, null)) { o.hero = true; lots.push(o); return o; }
        lots.push(...gone);
      }
      return null;
    };
    const cl = (cxs, czs, hx, hz, rot) => czs.flatMap((cz) => cxs.map((cx) => ({ cx, cz, hx, hz, rot, street: STREETS[0] })));
    const SHOPLOT = claimLot([...cl([28, 30, 33], [1006, 1014, 1000, 1022, 1030], 9, 6.5, -Math.PI / 2), ...cl([28, 30, 33], [1006, 1014, 1000, 1022, 1030], 7.5, 5.5, -Math.PI / 2)]);
    // Matterhorn Fondue & Alpine Steakhouse: front row on the Base Plaza, east of the ski-in lane, door facing uphill to the slopes
    LOT_ZMIN = 983;
    const RESTLOT = claimLot([[11, 7], [9, 6], [7.5, 5.5]].flatMap(([hx, hz]) => { const r = []; for (let cz = 991; cz <= 1012; cz += 3) for (let cx = 56; cx <= 100; cx += 3) r.push({ cx, cz, hx, hz, rot: Math.PI, street: STREETS[0] }); return r; }));
    LOT_ZMIN = 990;
    console.info("hero lots", !!SHOPLOT, !!RESTLOT, SHOPLOT && [SHOPLOT.cx, SHOPLOT.cz, SHOPLOT.hx], RESTLOT && [RESTLOT.cx, RESTLOT.cz, RESTLOT.hx]);
    const STUCCO = [0xf2e6cf, 0xe8c98e, 0xf2e2a4, 0xf6f3ec, 0xeec6ab, 0xd3dcc4, 0xccd8e4, 0xd39a74, 0xe9d8c4, 0xf0d2b0, 0xe2b8a0, 0xdcd0ba];
    const ROOFS = [0xffffff, 0xffffff, 0xe0d8d0, 0xc9a68a, 0x9fb7a6, 0x8a8c98, 0xb08870];
    const TIMBERS = [0xffffff, 0xffffff, 0xd6c8b8, 0xb8a898, 0xc8c8cc, 0xe8d8c0];
    const SHUTTERS = [0x2f5a36, 0x7a2a22, 0x3a4a5a, 0x5a3a22, 0x1d3a5a, 0x6a6a3a, 0xf0e6d0];
    const SHOPS = ["Ski & Board", "Bäckerei", "Café", "Fondue Stube", "Gallery", "Outfitters", "Chocolatier", "Rentals", "Apotheke", "Books", "Wine Bar", "Fudge Co.", "Pharmacy", "Boutique", "Pizzeria", "Gelato", "Tavern", "Kitchen", "Jeweler", "Toy Shop", "Coffee", "Spa", "Deli", "Optics"];
    const shuffled = [...SHOPS].sort(() => vrand() - 0.5);
    let shopN = 0;
    const halfTimber = (f, w, y0, y1, z, ry, beams) => { // dark beams over stucco: posts, rails, braces
      const nx = Math.sin(ry), nz = Math.cos(ry), tx = Math.cos(ry), tz = -Math.sin(ry), off = 0.06;
      const bays = Math.max(2, Math.round(w / 2.3)), bw = w / bays;
      for (let i = 0; i <= bays; i++) { const u = -w / 2 + i * bw; f.ibox(darkWoodMat, 0.18, y1 - y0, 0.08, tx * u + nx * (z + off), (y0 + y1) / 2, tz * u + nz * (z + off), undefined, ry); }
      for (const yy of [y0 + 0.1, (y0 + y1) / 2, y1 - 0.1]) f.ibox(darkWoodMat, w, 0.16, 0.08, nx * (z + off), yy, nz * (z + off), undefined, ry);
      if (beams) for (let i = 0; i < bays; i += 2) {
        const u = -w / 2 + (i + 0.5) * bw, len = Math.hypot(bw, (y1 - y0) / 2);
        f.ibox(darkWoodMat, 0.14, len, 0.07, tx * u + nx * (z + off + 0.01), y0 + (y1 - y0) * 0.27, tz * u + nz * (z + off + 0.01), undefined, ry, 0, Math.atan2(bw, (y1 - y0) / 2) * (i % 4 ? 1 : -1));
      }
    };
    const houses = [];
    const buildHouse = (o) => {
      const w = o.hx * 2, d = o.hz * 2, FH = 3.05;
      const floors = w * d > 160 ? pick([3, 3, 4, 4, 5]) : w * d > 90 ? pick([2, 3, 3, 4]) : pick([2, 2, 3]);
      const H = floors * FH;
      const y0 = groundMin(o.cx, o.cz, o.hx, o.hz, o.rot) - 0.1, f = frame(o.cx, y0, o.cz, o.rot);
      const groundStone = vrand() < 0.5, upperKind = vrand() < 0.58 ? "stucco" : "timber";
      const sTint = pick(STUCCO), rTint = pick(ROOFS), tTint = pick(TIMBERS), shut = pick(SHUTTERS), stTint = pick([0xffffff, 0xf0e8dc, 0xe0e4ea, 0xe8dccc]);
      // ground floor
      if (groundStone) f.box(stoneMat, w, FH + 2, d, 0, FH / 2 - 1, 0, 0, 0, 0, stTint);
      else { f.box(stuccoMat, w, FH + 2, d, 0, FH / 2 - 1, 0, 0, 0, 0, sTint); f.box(stoneMat, w + 0.12, 0.7, d + 0.12, 0, -0.1, 0, 0, 0, 0, stTint); }
      // upper floors
      if (floors > 1) {
        if (upperKind === "stucco") {
          f.box(stuccoMat, w - 0.16, H - FH, d - 0.16, 0, FH + (H - FH) / 2, 0, 0, 0, 0, sTint);
          if (vrand() < 0.45) { const top = FH + Math.min(2, floors - 1) * FH; halfTimber(f, w - 0.2, FH, top, d / 2 - 0.08, 0, vrand() < 0.7); halfTimber(f, w - 0.2, FH, top, d / 2 - 0.08, Math.PI, true); }
        } else f.box(timberMat, w - 0.25, H - FH, d - 0.25, 0, FH + (H - FH) / 2, 0, 0, 0, 0, tTint);
      }
      for (let k = 1; k < floors; k++) f.box(darkWoodMat, w + 0.08, 0.18, d + 0.08, 0, k * FH, 0);
      for (const sx of [-1, 1]) for (const sz of [-1, 1]) if (upperKind === "timber" && floors > 1) f.box(darkWoodMat, 0.3, H - FH, 0.3, sx * (w / 2 - 0.1), FH + (H - FH) / 2, sz * (d / 2 - 0.1));
      // roof: ridge along the street, or a Tyrolean front gable facing it
      const frontGable = vrand() < 0.5, pitch = 0.55 + vrand() * 0.35, over = 1.1 + vrand() * 0.8;
      const gMat = upperKind === "stucco" ? stuccoMat : timberMat, gTint = upperKind === "stucco" ? sTint : tTint;
      const ridge = frontGable ? roofGable(f.sub(0, 0, 0, Math.PI / 2), d, w, H, pitch, over, gMat, true, rTint, gTint) : roofGable(f, w, d, H, pitch, over, gMat, true, rTint, gTint);
      // ground floor: shopfront on the street side, or plain windows
      const shop = o.street && vrand() < 0.82;
      if (shop) {
        const name = shuffled[shopN++ % shuffled.length], doorX = (vrand() - 0.5) * (w - 4);
        const nWin = w > 12 ? 3 : 2;
        for (let i = 0; i < nWin; i++) {
          const lx = -w / 2 + (w / nWin) * (i + 0.5);
          if (Math.abs(lx - doorX) < 1.6) continue;
          const ww = Math.min(2.6, w / nWin - 0.9);
          f.iget("pane", paneGeo, paneWarm, lx, 1.5, d / 2 + 0.11, 0, 0, 0, ww, 2.1, 1, undefined, false);
          f.ibox(darkWoodMat, ww + 0.3, 2.4, 0.3, lx, 1.5, d / 2 - 0.1, undefined, 0);
          f.ibox(darkWoodMat, ww + 0.4, 0.5, 0.35, lx, 0.25, d / 2 + 0.05, undefined, 0);
          f.ibox(roofSnowMat, ww + 0.35, 0.06, 0.3, lx, 0.53, d / 2 + 0.06);
        }
        f.ibox(woodMat, 1.25, 2.35, 0.12, doorX, 1.17, d / 2 + 0.05, pick([0xffffff, 0x8a5a3a, 0x3a2a1a, 0x6a2020, 0x204a3a]));
        f.iget("pane", paneGeo, paneWarm, doorX, 1.55, d / 2 + 0.12, 0, 0, 0, 0.7, 1.0, 1, undefined, false);
        if (vrand() < 0.55) { // wreath on the door
          f.iget("torus", torusGeo, wreathMat, doorX, 2.05, d / 2 + 0.16, 0, 0, 0, 0.2, 0.2, 0.2);
          f.ibox(bowMat, 0.12, 0.1, 0.03, doorX, 1.88, d / 2 + 0.2);
        }
        if (vrand() < 0.65) { // striped canvas awning
          const ac = pick([0x8c1c24, 0x1d3a6b, 0x2d5a3a, 0x7a5a2a, 0x3a3a3a, 0x9a4a1a]), aw = w - 1.2;
          f.ibox(awningMat, aw, 0.05, 1.6, 0, 3.0, d / 2 + 0.75, ac, 0, 0.35);
          f.ibox(awningMat, aw, 0.32, 0.03, 0, 2.62, d / 2 + 1.5, ac);
          f.ibox(roofSnowMat, aw - 0.1, 0.05, 1.4, 0, 3.07, d / 2 + 0.7, undefined, 0, 0.35);
        }
        if (vrand() < 0.6) { // hanging bracket sign
          const sx = (vrand() < 0.5 ? -1 : 1) * (w / 2 - 0.5);
          f.ibox(ironMat, 0.05, 0.05, 1.1, sx, 3.45, d / 2 + 0.55);
          f.ibox(woodMat, 0.08, 0.62, 1.0, sx, 3.05, d / 2 + 0.7);
          label(f, name, sx, 3.05, d / 2 + 0.7, Math.PI / 2, 0.95, 0.55, true, 0.08);
        } else { // board over the shopfront
          f.ibox(woodMat, Math.min(4.4, w - 1), 0.6, 0.08, 0, 2.85, d / 2 + 0.06);
          label(f, name, 0, 2.85, d / 2 + 0.06, 0, Math.min(4.2, w - 1.2), 0.52, false, 0.08);
        }
        if (vrand() < 0.4) { // string lights scalloped along the shopfront
          for (let t = 0; t <= 1; t += 1 / Math.max(8, Math.round(w * 2))) addInst("bulb", bulbGeo, bulbMat, f.L(-w / 2 + 0.3 + t * (w - 0.6), 3.55 - Math.sin(t * Math.PI * Math.round(w / 2)) ** 2 * 0.18, d / 2 + 0.2, 0, 0, 0, 0.045, 0.045, 0.045), undefined, false);
        }
      } else {
        for (let i = 0, n = Math.max(1, Math.floor((w - 2) / 2.8)); i < n; i++) addWindow(f, -((n - 1) * 2.8) / 2 + i * 2.8, 1.7, d / 2, 0, 1.1, 1.4, vrand() < 0.5);
      }
      // upper floors: shuttered windows, flower boxes, balconies
      const sp = 2.6 + vrand() * 0.6;
      for (let fl = 1; fl < floors; fl++) {
        const n = Math.max(1, Math.floor((w - 1.8) / sp)), yC = fl * FH + 1.65;
        for (let i = 0; i < n; i++) {
          const lx = -((n - 1) * sp) / 2 + i * sp;
          addWindow(f, lx, yC, d / 2, 0, 1.05, 1.45, upperKind === "stucco" || vrand() < 0.4);
          if (vrand() < 0.4) { f.ibox(woodMat, 1.25, 0.25, 0.3, lx, yC - 0.98, d / 2 + 0.25, shut); f.ibox(roofSnowMat, 1.2, 0.08, 0.28, lx, yC - 0.82, d / 2 + 0.26); }
          addWindow(f, lx, yC, -d / 2, Math.PI, 1.05, 1.45, upperKind === "stucco");
        }
        if (vrand() < 0.4) addBalcony(f, 0, fl * FH + 0.1, d / 2, 0, Math.min(w - 1.5, 3 + vrand() * 4));
        const n2 = Math.max(1, Math.floor((d - 2) / 2.9));
        for (let i = 0; i < n2; i++) for (const sg of [1, -1]) if (vrand() < 0.8) addWindow(f, (sg * w) / 2, yC, -((n2 - 1) * 2.9) / 2 + i * 2.9, sg > 0 ? Math.PI / 2 : -Math.PI / 2, 1.0, 1.4, upperKind === "stucco");
      }
      // chimneys, dormers, downspouts, snow, firewood
      for (let c = 0; c < (vrand() < 0.7 ? 1 : 2); c++) {
        const cx = (vrand() - 0.5) * w * 0.6, ch = ridge - H + 1.8;
        f.box(stoneMat, 0.9, ch, 0.9, cx, H + ch / 2 - 0.3, (vrand() - 0.5) * d * 0.3, 0, 0, 0, stTint);
        f.box(roofSnowMat, 1.05, 0.14, 1.05, cx, H + ch - 0.2, 0);
      }
      if (!frontGable && floors >= 3 && vrand() < 0.6) {
        const nd = 1 + Math.floor(vrand() * 3);
        for (let i = 0; i < nd; i++) {
          const lx = -w / 2 + (w / (nd + 1)) * (i + 1), zz = d / 4 + 0.2, yy = H + (d / 2 - zz) * pitch;
          const df = f.sub(lx, yy - 0.3, zz, -Math.PI / 2);
          df.box(gMat, 2.0, 1.8, 2.0, 0, 0.9, 0, 0, 0, 0, gTint);
          addWindow(df, 1.05, 0.95, 0, Math.PI / 2, 0.85, 1.0, false);
          roofGable(df, 2.2, 2.2, 1.8, 0.8, 0.3, gMat, false, rTint, gTint);
        }
      }
      for (const sx of [-1, 1]) f.iget("cyl", cylGeo, metalMat, sx * (w / 2 + 0.05), H / 2, d / 2 + 0.05, 0, 0, 0, 0.06, H, 0.06);
      if (vrand() < 0.6) { const c = f.world((vrand() < 0.5 ? -1 : 1) * (w / 2 + 0.6), 0, d / 2 + 0.4); snowPile(c.x, c.z, 0.9); }
      if (vrand() < 0.35) { const sx = vrand() < 0.5 ? -1 : 1, c = f.world(sx * (w / 2 + 0.35), 0, (vrand() - 0.5) * (d - 3)); firewood(c.x, c.z, o.rot + Math.PI / 2, 1.2 + vrand()); }
      f.collider(0, 0, o.hx + 0.2, o.hz + 0.2, -2, ridge + 1);
      houses.push({ o, f, w, d, H });
    };
    lots.slice(2).forEach((o) => { if (!o.hero) buildHouse(o); });

    // spa decks with steaming hot tubs behind a few of the bigger buildings + the grand hotel terrace
    hotTubDeck(H1, -(HW / 2 + 4.5), -2.5, 8, 11);
    let tubs = 0;
    for (const h of houses.filter((h) => h.w >= 12).sort(() => vrand() - 0.5)) {
      if (tubs >= 3) break;
      const c = h.f.world(0, 0, -h.d / 2 - 3.2);
      const o = { cx: c.x, cz: c.z, hx: Math.min(5, h.w / 2 - 0.5), hz: 2.6, rot: h.o.rot };
      if (lotOK(o, null)) { lots.push(o); hotTubDeck(h.f, 0, -h.d / 2 - 3.2, o.hx * 2, 5); tubs++; }
    }

    // ---- street dressing: lamps, benches, planters, bins, racks, signs, string lights ----
    const furniture = [];
    let curSt = null; // the street currently being dressed (its own edge offset is by design; every OTHER street/walk is kept clear)
    const spotFree = (x, z, r) => {
      if (creekDist(x, z) < CREEK_HW + 1) return false;
      for (const st of STREETS) { if (st !== curSt && polyDist(x, z, st.pts) < st.w / 2 + 0.5) return false; }
      for (const st of WALKS) { if (st !== curSt && polyDist(x, z, st.pts) < st.w / 2 + 0.5) return false; }
      for (const f2 of furniture) if (Math.hypot(f2[0] - x, f2[1] - z) < r + f2[2]) return false;
      for (const b of lots) { const c = Math.cos(b.rot), s = Math.sin(b.rot), ex = x - b.cx, ez = z - b.cz, lzz = ex * s + ez * c; if (Math.abs(ex * c - ez * s) < b.hx + r + 0.3 && Math.abs(lzz) < b.hz + r + (lzz > 0 ? 1.8 : 0.3)) return false; } // 1.8 m of clear stoop in front of every entrance
      for (const b of bridges) if (Math.hypot(x - b.x, z - b.z) < b.L / 2 + 1.5) return false;
      return true;
    };
    const place = (x, z, r, fn) => { if (!spotFree(x, z, r)) return false; furniture.push([x, z, r]); fn(); return true; };
    for (const s of [...STREETS, ...WALKS]) {
      curSt = s;
      let lampAcc = 6 + vrand() * 6, itemAcc = 3, side = 1;
      for (let k = 1; k < s.pts.length - 1; k++) {
        const [x, z] = s.pts[k], [tx, tz] = tangentAt(s.pts, k), stepL = Math.hypot(x - s.pts[k - 1][0], z - s.pts[k - 1][1]);
        lampAcc -= stepL; itemAcc -= stepL;
        const edge = s.w / 2 + 0.45;
        if (lampAcc <= 0) {
          const px = x - tz * side * edge, pz = z + tx * side * edge;
          if (place(px, pz, 0.5, () => victorianLamp(px, pz, Math.atan2(tx, tz)))) { lampAcc = 13 + vrand() * 6; side = -side; } else lampAcc = 2;
        }
        if (itemAcc <= 0) {
          const sd = vrand() < 0.5 ? 1 : -1, px = x - tz * sd * (edge + 0.2), pz = z + tx * sd * (edge + 0.2), ang = Math.atan2(tx, tz), r = vrand();
          const ok = r < 0.3 ? place(px, pz, 1.1, () => benchBlanket(px, pz, Math.atan2(tz * sd, -tx * sd)))
            : r < 0.52 ? place(px, pz, 1.0, () => planterVar(px, pz))
            : r < 0.64 ? place(px, pz, 0.9, () => bins(px, pz, ang + Math.PI / 2))
            : r < 0.76 ? place(px, pz, 1.4, () => skiRack(px, pz, ang + Math.PI / 2))
            : r < 0.84 ? place(px, pz, 1.0, () => firewood(px, pz, ang + Math.PI / 2, 1.4 + vrand()))
            : r < 0.92 ? place(px, pz, 0.8, () => snowPile(px, pz, 1.2))
            : place(px, pz, 1.2, () => { cafeSet(px, pz); patioHeater(px + tx * 1.4, pz + tz * 1.4); });
          itemAcc = ok ? 6 + vrand() * 6 : 1.5;
        }
      }
    }
    curSt = null;
    // wayfinding signposts at the street ends + junctions
    const DEST = ["Village Plaza", "Grand Hotel", "Parking", "Lifts", "Creekside Walk", "Bridge Street", "Gore Creek Dr", "Clock Tower", "Spa", "Shuttle Stop"];
    for (const s of STREETS) for (const k of [3, s.pts.length - 4]) {
      const [x, z] = s.pts[k], [tx, tz] = tangentAt(s.pts, k), px = x - tz * (s.w / 2 + 0.6), pz = z + tx * (s.w / 2 + 0.6);
      place(px, pz, 0.6, () => signpost(px, pz, [pick(DEST), pick(DEST), pick(DEST)].filter((v, i, a) => a.indexOf(v) === i)));
    }
    // trail-map kiosks + bronze bear
    for (const [x, z, r] of [[26, 1000, 0.2], [-30, 1046, 1.4], [72, 1058, -1.2], [-44, 1110, 0.8]]) {
      for (let t = 0; t < 12; t++) { const px = x + (vrand() - 0.5) * t, pz = z + (vrand() - 0.5) * t; if (place(px, pz, 1.6, () => kiosk(px, pz, r))) break; }
    }
    for (let t = 0; t < 20; t++) { const b = bridges[0], px = b.x + b.dz * 6 + (vrand() - 0.5) * t, pz = b.z - b.dx * 6 + (vrand() - 0.5) * t; if (place(px, pz, 1.2, () => statue(px, pz, vrand() * 6, "bear"))) break; }
    // festoon string lights strung across the streets
    for (const s of STREETS) {
      for (let k = 6; k < s.pts.length - 6; k += Math.round(9 + vrand() * 5)) {
        const [x, z] = s.pts[k], [tx, tz] = tangentAt(s.pts, k), reach = s.w / 2 + 1.0;
        const A = [x - tz * reach, z + tx * reach], B = [x + tz * reach, z - tx * reach];
        const ends = [A, B].map(([ex, ez]) => {
          const nearWall = lots.some((b) => { const c = Math.cos(b.rot), sn = Math.sin(b.rot), dx = ex - b.cx, dz = ez - b.cz; return Math.abs(dx * c - dz * sn) < b.hx + 1.4 && Math.abs(dx * sn + dz * c) < b.hz + 1.4; });
          const gy = sampleHeight(ex, ez), hy = gy + 5.2 + vrand() * 0.6;
          if (!nearWall && spotFree(ex, ez, 0.3)) { addInst("cyl", cylGeo, darkWoodMat, M4(ex, (gy + hy) / 2, ez, 0, 0, 0, 0.08, hy - gy, 0.08)); addObstacle({ x: ex, z: ez, y: gy, h: 6, r: 0.15 }); furniture.push([ex, ez, 0.3]); }
          return [ex, hy, ez];
        });
        const [a, b] = ends, n = Math.max(10, Math.round(Math.hypot(a[0] - b[0], a[2] - b[2]) / 0.45));
        const pts3 = [];
        for (let i = 0; i <= n; i++) { const t = i / n, sag = Math.sin(t * Math.PI) * 0.7; pts3.push(new THREE.Vector3(lerp(a[0], b[0], t), lerp(a[1], b[1], t) - sag, lerp(a[2], b[2], t))); }
        f0wire(pts3);
        pts3.forEach((p, i) => { if (i % 1 === 0) addInst("bulb", bulbGeo, bulbMat, M4(p.x, p.y - 0.06, p.z, 0, 0, 0, 0.05, 0.065, 0.05), undefined, false); });
      }
    }
    function f0wire(pts3) { const g = new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts3), pts3.length, 0.012, 3, false); kitAdd(ironMat, g, new THREE.Matrix4()); }
    // extra snow piles in the nooks
    for (let a = 0; a < 120; a++) { const x = -45 + vrand() * 155, z = 992 + vrand() * 186; if (!pavedAt(x, z) && spotFree(x, z, 0.8)) snowPile(x, z, 0.8 + vrand() * 0.8); }

    /* =================== walk-in interiors (press F at the doors) ===================
       Interiors live in their own sealed spaces far below the map; walking through a door
       swaps you in, switches to warm interior lighting, and swaps you back on the way out. */
    const interiors = [], doorsOut = [];
    const tilesMat = pbr(genTiles(), { bumpScale: 0.6, envMapIntensity: 1.1 }, 2.2);
    const plankMat = pbr(genPlanks(), { bumpScale: 1.0 }, 3.2);
    const panelMat = pbr(genPanels(), { bumpScale: 1.0, vertexColors: true }, 2.2);
    const rugMats = [0, 1, 2].map((i) => new THREE.MeshStandardMaterial({ map: tex(genRug(i), true), roughness: 0.95, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 }));
    const posterMats = [0, 1, 2, 3, 4, 5].map((i) => { const t = tex(genPoster(i), true); t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping; return new THREE.MeshStandardMaterial({ map: t, roughness: 0.5 }); });
    const viewTex = tex(genViewTex(), true);
    viewTex.wrapS = viewTex.wrapT = THREE.ClampToEdgeWrapping;
    const viewMat = new THREE.MeshStandardMaterial({ map: viewTex, emissiveMap: viewTex, emissive: 0xffffff, emissiveIntensity: 0.85, roughness: 0.08, metalness: 0.2 });
    const leatherMat = plain(0xffffff, 0.42);
    const clothMat = plain(0xf7f5ef, 0.85);
    const ceramicMat = plain(0xfbfbf8, 0.15);
    const crystalMat = plain(0xffffff, 0.02, 0, { transparent: true, opacity: 0.3, envMapIntensity: 2.2, depthWrite: false });
    const bottleMat = plain(0xffffff, 0.06, 0.1, { transparent: true, opacity: 0.82, depthWrite: false });
    const candleMat = plain(0xfff2dc, 0.6, 0, glow(0xffb050, 2.4));
    const screenMat = plain(0x0a0a0a, 0.2, 0, glow(0x9fd0ff, 1.5));
    const chromeMat = plain(0xdde2e6, 0.12, 1);
    const mirrorMat = plain(0xa8b2ba, 0.03, 1);
    const shadeMat = plain(0xf2dcb4, 0.6, 0, glow(0xffc272, 1.7));
    const plantMat = plain(0x2e5a2c, 0.85), plantMat2 = plain(0x46703a, 0.8);
    const potMat = plain(0xffffff, 0.75);
    const rubberMat = plain(0x2a2c30, 0.9);
    const sootMat = plain(0x0c0a08, 1);
    const heaterMat = plain(0x331100, 0.5, 0, glow(0xff6a20, 2.2));
    const glassDoorMat = plain(0xbfd8e2, 0.04, 0.4, { transparent: true, opacity: 0.32, envMapIntensity: 2, depthWrite: false });
    const wineGlassGeo = new THREE.LatheGeometry([new V2(0, 0), new V2(0.035, 0), new V2(0.035, 0.006), new V2(0.004, 0.012), new V2(0.004, 0.09), new V2(0.03, 0.11), new V2(0.04, 0.16), new V2(0.036, 0.2), new V2(0.034, 0.2)], 10);
    const bottleGeo = new THREE.LatheGeometry([new V2(0, 0), new V2(0.04, 0), new V2(0.042, 0.02), new V2(0.042, 0.2), new V2(0.03, 0.24), new V2(0.013, 0.27), new V2(0.013, 0.33), new V2(0, 0.33)], 10);
    const helmetGeo = new THREE.SphereGeometry(1, 12, 8, 0, Math.PI * 2, 0, Math.PI / 2);
    const openCylGeo = new THREE.CylinderGeometry(1, 1.06, 1, 20, 1, true);
    const lightRig = [0, 1, 2, 3].map((i) => {
      const l = new THREE.PointLight(0xffc58a, 0, 0, 2);
      if (i < 2) { l.castShadow = true; l.shadow.mapSize.set(512, 512); l.shadow.bias = -0.0012; l.shadow.normalBias = 0.03; l.shadow.radius = 2.5; l.shadow.camera.near = 0.25; l.shadow.autoUpdate = false; l.shadow.needsUpdate = false; }
      scene.add(l); return l;
    });
    const foodMat = plain(0xc8902a, 0.7);
    const LEATHER = [0x5a3220, 0x7a4a2a, 0x3a2418, 0x8a5a3a, 0x2a1c14, 0x6a3a2a];

    // ---- shell: floor, ceiling, walls, door opening, vestibule with daylight beyond, sliding doors ----
    const room = (f, it, w, d, h, floorMat, wallMat, wallTint, ceilMat, doorX, ceiling = true) => {
      const DW = 3.2;
      f.box(floorMat, w, 0.4, d, 0, -0.2, 0);
      if (ceiling) f.box(ceilMat, w + 0.6, 0.3, d + 0.6, 0, h + 0.15, 0, 0, 0, 0, 0xd8c8b8);
      f.box(wallMat, w + 0.6, h, 0.3, 0, h / 2, -d / 2 - 0.15, 0, 0, 0, wallTint);
      for (const sx of [-1, 1]) f.box(wallMat, 0.3, h, d, sx * (w / 2 + 0.15), h / 2, 0, 0, 0, 0, wallTint);
      const lw = doorX - DW / 2 + w / 2, rw = w / 2 - doorX - DW / 2;
      f.box(wallMat, lw, h, 0.3, -w / 2 + lw / 2, h / 2, d / 2 + 0.15, 0, 0, 0, wallTint);
      f.box(wallMat, rw, h, 0.3, w / 2 - rw / 2, h / 2, d / 2 + 0.15, 0, 0, 0, wallTint);
      f.box(wallMat, DW, h - 2.9, 0.3, doorX, 2.9 + (h - 2.9) / 2, d / 2 + 0.15, 0, 0, 0, wallTint);
      f.collider(0, -d / 2 - 0.15, w / 2 + 0.3, 0.2, -1, h + 1);
      for (const sx of [-1, 1]) f.collider(sx * (w / 2 + 0.15), 0, 0.2, d / 2 + 0.3, -1, h + 1);
      f.collider(-w / 2 + lw / 2, d / 2 + 0.15, lw / 2, 0.2, -1, h + 1);
      f.collider(w / 2 - rw / 2, d / 2 + 0.15, rw / 2, 0.2, -1, h + 1);
      f.box(floorMat, DW + 1.2, 0.4, 2.6, doorX, -0.2, d / 2 + 1.5);
      f.iget("view", paneGeo, viewMat, doorX, 1.7, d / 2 + 2.75, Math.PI, 0, 0, DW + 1.4, 3.6, 1, undefined, false);
      for (const sx of [-1, 1]) f.box(wallMat, 0.3, 3.1, 2.9, doorX + sx * (DW / 2 + 0.6), 1.55, d / 2 + 1.5, 0, 0, 0, wallTint);
      f.box(wallMat, DW + 1.5, 0.3, 2.9, doorX, 3.05, d / 2 + 1.5, 0, 0, 0, wallTint);
      f.collider(doorX, d / 2 + 2.9, DW / 2 + 0.8, 0.2, -1, 4);
      for (const sx of [-1, 1]) f.collider(doorX + sx * (DW / 2 + 0.6), d / 2 + 1.5, 0.2, 1.5, -1, 4);
      const panels = [];
      for (const sx of [-1, 1]) {
        const m = new THREE.Mesh(unitBox, glassDoorMat);
        m.scale.set(DW / 2, 2.8, 0.05);
        const base = f.world(doorX + (sx * DW) / 4, 1.4, d / 2 + 0.15);
        m.position.copy(base);
        scene.add(m);
        panels.push({ m, base, dir: new THREE.Vector3(sx, 0, 0), slide: DW / 2 - 0.1 });
      }
      f.ibox(chromeMat, DW + 0.4, 0.12, 0.2, doorX, 2.86, d / 2 + 0.15);
      Object.assign(it, { panels, k: 0, exit: f.world(doorX, 0, d / 2 + 0.6), spawn: f.world(doorX, 0, d / 2 - 1.4) });
    };

    // ---- furniture kit ----
    const candle = (f, x, y, z) => { f.iget("cyl", cylGeo, candleMat, x, y + 0.06, z, 0, 0, 0, 0.025, 0.12, 0.025, undefined, false); const w = f.world(x, y + 0.15, z); addGlow(w.x, w.y, w.z, 0.35); };
    const sofa = (f, x, z, ry, len, col = pick(LEATHER)) => {
      const s = f.sub(x, 0, z, ry);
      for (const sx of len > 2.4 ? [-len / 4, len / 4] : [0]) seatAt(s, sx, 0.05, 0, 0.42);
      s.ibox(leatherMat, len, 0.42, 0.95, 0, 0.21, 0, col);
      s.ibox(leatherMat, len, 0.62, 0.24, 0, 0.73, -0.36, col);
      for (const sx of [-1, 1]) s.ibox(leatherMat, 0.24, 0.66, 0.95, sx * (len / 2 - 0.12), 0.33, 0, col);
      const n = Math.max(1, Math.round((len - 0.5) / 0.8)), cw = (len - 0.5) / n;
      for (let i = 0; i < n; i++) s.ibox(leatherMat, cw - 0.04, 0.14, 0.7, -(len - 0.5) / 2 + cw * (i + 0.5), 0.49, 0.06, col);
      if (len > 1.5) for (const sg of [-1, 1]) s.ibox(fabricMat, 0.42, 0.42, 0.12, sg * (len / 2 - 0.5), 0.75, -0.17, pick([0xb03a2a, 0xd8b46a, 0x2a4a6a, 0xefe6d2, 0x3a5a3a]), 0, -0.2, sg * 0.15);
      if (vrand() < 0.4) s.ibox(blanketMat, 0.6, 0.04, 0.9, -len / 2 + 0.5, 0.58, 0.05, pick([0xb02a2a, 0x2a5a3a, 0x203a6a, 0xc0902a]));
      s.collider(0, 0, len / 2, 0.5, -0.5, 1);
    };
    const coffeeTable = (f, x, z, ry, w = 1.6, d = 0.8) => {
      const s = f.sub(x, 0, z, ry);
      s.ibox(darkWoodMat, w, 0.08, d, 0, 0.42, 0);
      for (const [lx, lz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) s.ibox(darkWoodMat, 0.07, 0.38, 0.07, lx * (w / 2 - 0.08), 0.19, lz * (d / 2 - 0.08));
      for (let i = 0; i < 3; i++) s.ibox(paintMat, 0.28, 0.04, 0.2, -w / 4, 0.48 + i * 0.04, 0.05, pick([0x8a2a1a, 0x2a3a5a, 0xd8c8a0, 0x3a5a3a]), i * 0.3);
      candle(s, w / 4, 0.46, 0);
      s.collider(0, 0, w / 2, d / 2, -0.5, 0.5);
    };
    const tableLamp = (f, x, z) => {
      f.iget("cyl", cylGeo, darkWoodMat, x, 0.3, z, 0, 0, 0, 0.3, 0.6, 0.3);
      f.iget("cyl", cylGeo, goldMat, x, 0.82, z, 0, 0, 0, 0.06, 0.45, 0.06);
      f.iget("cone", coneGeo, shadeMat, x, 1.12, z, 0, 0, 0, 0.25, 0.3, 0.25, undefined, false);
      const w = f.world(x, 1.1, z); addGlow(w.x, w.y, w.z, 0.9);
      f.collider(x, z, 0.32, 0.32, -0.5, 1);
    };
    const rug = (f, x, z, w, d, ry, m) => f.iget("rug" + m.uuid, paneGeo, m, x, 0.032, z, ry, -Math.PI / 2, 0, w, d, 1, undefined, false);
    const plant = (f, x, z, big = 1) => {
      f.iget("cyl", cylGeo, potMat, x, 0.28 * big, z, 0, 0, 0, 0.28 * big, 0.56 * big, 0.24 * big, pick([0x8a4a2a, 0xd8d0c4, 0x3a3a3a, 0x5a6a5a]));
      if (vrand() < 0.5) addInst("tree|planter", treeGeo, foliageMat, f.L(x, 0.5 * big, z, vrand() * 6, 0, 0, 0.12 * big, 0.14 * big, 0.12 * big));
      else for (let k = 0; k < 7; k++) f.iget("leaf", sphereGeo, k % 2 ? plantMat : plantMat2, x + (vrand() - 0.5) * 0.5 * big, (0.7 + vrand() * 0.7) * big, z + (vrand() - 0.5) * 0.5 * big, 0, 0, 0, 0.22 * big, 0.3 * big, 0.22 * big);
      f.collider(x, z, 0.32 * big, 0.32 * big, -0.5, 1.5);
    };
    const poster = (f, x, y, z, ry, w = 1.1, h = 1.55) => {
      const nx = Math.sin(ry), nz = Math.cos(ry), m = pick(posterMats);
      f.ibox(darkWoodMat, w + 0.12, h + 0.12, 0.05, x + nx * 0.025, y, z + nz * 0.025, undefined, ry);
      f.iget("poster" + m.uuid, paneGeo, m, x + nx * 0.056, y, z + nz * 0.056, ry, 0, 0, w, h, 1, undefined, false);
    };
    const windowView = (f, x, y, z, ry, w, h) => {
      const nx = Math.sin(ry), nz = Math.cos(ry), tx = Math.cos(ry), tz = -Math.sin(ry);
      f.iget("view", paneGeo, viewMat, x + nx * 0.02, y, z + nz * 0.02, ry, 0, 0, w, h, 1, undefined, false);
      f.ibox(darkWoodMat, w + 0.2, 0.12, 0.12, x + nx * 0.06, y + h / 2, z + nz * 0.06, undefined, ry);
      f.ibox(darkWoodMat, w + 0.3, 0.1, 0.25, x + nx * 0.12, y - h / 2, z + nz * 0.12, undefined, ry);
      for (const sx of [-1, 0, 1]) f.ibox(darkWoodMat, 0.1, h, 0.1, x + tx * sx * (w / 2) + nx * 0.06, y, z + tz * sx * (w / 2) + nz * 0.06, undefined, ry);
      f.ibox(darkWoodMat, w, 0.07, 0.08, x + nx * 0.06, y + h * 0.18, z + nz * 0.06, undefined, ry);
    };
    const pendant = (f, x, y, z, drop = 1.2) => {
      f.iget("cyl", cylGeo, ironMat, x, y - drop / 2, z, 0, 0, 0, 0.008, drop, 0.008, undefined, false);
      f.iget("cone", coneGeo, shadeMat, x, y - drop - 0.1, z, 0, 0, 0, 0.22, 0.26, 0.22, undefined, false);
      const w = f.world(x, y - drop - 0.2, z); addGlow(w.x, w.y, w.z, 1.2);
    };
    const chandelier = (f, x, y, z, r = 1.1) => {
      f.iget("cyl", cylGeo, ironMat, x, y - 0.5, z, 0, 0, 0, 0.02, 1.0, 0.02, undefined, false);
      f.geo(ironMat, new THREE.TorusGeometry(r, 0.05, 6, 24).rotateX(Math.PI / 2), x, y - 1.0, z);
      for (let k = 0; k < 4; k++) { const a = (k / 4) * Math.PI * 2; f.iget("cyl", cylGeo, ironMat, x + (Math.cos(a) * r) / 2, y - 0.75, z + (Math.sin(a) * r) / 2, 0, 0, a > 0 ? 0.9 : 0.9, 0.012, r * 1.1, 0.012, undefined, false); }
      for (let k = 0; k < 10; k++) { const a = (k / 10) * Math.PI * 2; f.iget("cyl", cylGeo, candleMat, x + Math.cos(a) * r, y - 0.88, z + Math.sin(a) * r, 0, 0, 0, 0.03, 0.18, 0.03, undefined, false); }
      const w = f.world(x, y - 0.9, z); addGlow(w.x, w.y, w.z, 3.2);
    };
    const fireplace = (f, x, z, ry, W = 4.6, Ht = 6, np = false) => { // floor-to-ceiling stone chimney breast, roaring fire
      const s = f.sub(x, 0, z, ry), side = (W - 1.8) / 2, st = 0xd8d0c4;
      for (const sg of [-1, 1]) s.box(stoneMat, side, Ht, 1.3, sg * (W / 2 - side / 2), Ht / 2, 0.65, 0, 0, 0, st);
      s.box(stoneMat, 1.8, Ht - 1.5, 1.3, 0, 1.5 + (Ht - 1.5) / 2, 0.65, 0, 0, 0, st);
      s.box(stoneMat, 1.8, 1.5, 0.35, 0, 0.75, 0.18, 0, 0, 0, 0x5a5048);
      s.ibox(sootMat, 1.78, 1.48, 0.02, 0, 0.75, 0.37);
      s.box(stoneMat, W + 0.8, 0.25, 1.3, 0, 0.125, 1.75, 0, 0, 0, 0xa8a094);
      s.box(timberMat, W + 0.5, 0.24, 0.5, 0, 1.78, 1.45, 0, 0, 0, 0x8a6a50);
      for (let k = 0; k < 4; k++) s.iget("log", logGeo, woodMat, -0.45 + k * 0.3, 0.12 + (k % 2) * 0.08, 0.75, Math.PI / 2 + (vrand() - 0.5) * 0.4, 0, 0, 0.09, 0.09, 0.6, 0xc8a080);
      const fg = new THREE.Group(); fg.position.copy(s.world(0, 0.22, 0.75));
      const flames = [];
      for (let k = 0; k < 6; k++) { const m = new THREE.Mesh(fireGeo, fireMat); m.position.set((k - 2.5) * 0.18, 0, (vrand() - 0.5) * 0.15); fg.add(m); flames.push(m); }
      scene.add(fg);
      const gw = s.world(0, 0.8, 1.0);
      firepits.push({ flames, glow: addGlow(gw.x, gw.y, gw.z, 3.6), phase: vrand() * 9, pos: gw });
      if (!np) poster(s, 0, 3.2, 1.3, 0, 1.7, 1.15);
      for (let k = 0; k < 9; k++) s.iget("log", logGeo, woodMat, W / 2 + 0.55, 0.1 + Math.floor(k / 3) * 0.17, 1.5 + (k % 3) * 0.19 - 0.2, Math.PI / 2, 0, 0, 0.08, 0.08, 0.5, pick([0xffffff, 0xd8c0a0]));
      s.collider(0, 0.65, W / 2, 0.7, -1, Ht);
      s.collider(0, 1.75, W / 2 + 0.4, 0.65, -1, 0.3);
    };
    const reception = (f, x, z, len) => {
      f.box(stoneMat, len, 1.1, 0.8, x, 0.55, z, 0, 0, 0, 0xe6dccb);
      f.box(timberMat, len + 0.3, 0.08, 1.15, x, 1.14, z - 0.12, 0, 0, 0, 0x9a8070);
      f.ibox(darkWoodMat, len, 0.75, 0.6, x, 0.375, z - 0.9);
      for (let i = 0; i < 3; i++) {
        const mx = x - len / 2 + 1.3 + (i * (len - 2.6)) / 2;
        f.ibox(ironMat, 0.6, 0.38, 0.04, mx, 1.46, z - 0.3);
        f.iget("screen", paneGeo, screenMat, mx, 1.46, z - 0.33, Math.PI, 0, 0, 0.54, 0.32, 1, undefined, false);
        f.ibox(ironMat, 0.06, 0.2, 0.06, mx, 1.24, z - 0.28);
        f.ibox(ironMat, 0.45, 0.02, 0.16, mx, 1.19, z - 0.6);
      }
      f.iget("sphere", sphereGeo, goldMat, x + len / 2 - 0.5, 1.2, z + 0.1, 0, 0, 0, 0.07, 0.05, 0.07);
      f.ibox(paintMat, 0.22, 0.3, 0.04, x - len / 2 + 0.5, 1.33, z + 0.15, 0xc8a050, 0, -0.2);
      f.iget("cyl", cylGeo, crystalMat, x - 0.4, 1.28, z + 0.12, 0, 0, 0, 0.07, 0.22, 0.07, undefined, false);
      for (let k = 0; k < 5; k++) f.iget("sphere", sphereGeo, k % 2 ? bowMat : mugMat, x - 0.4 + (vrand() - 0.5) * 0.12, 1.45 + vrand() * 0.08, z + 0.12 + (vrand() - 0.5) * 0.1, 0, 0, 0, 0.05, 0.05, 0.05);
      f.collider(x, z - 0.4, len / 2 + 0.2, 0.9, -1, 1.3);
    };
    const luggageCart = (f, x, z, ry) => {
      const s = f.sub(x, 0, z, ry);
      s.ibox(paintMat, 1.1, 0.06, 0.65, 0, 0.32, 0, 0x7a1e22);
      s.ibox(goldMat, 1.15, 0.04, 0.7, 0, 0.28, 0);
      for (const sx of [-0.5, 0.5]) s.iget("cyl", cylGeo, goldMat, sx, 1.05, 0, 0, 0, 0, 0.02, 1.5, 0.02);
      s.geo(goldMat, new THREE.TorusGeometry(0.5, 0.02, 6, 16, Math.PI), 0, 1.8, 0);
      s.iget("cyl", cylGeo, goldMat, 0, 1.55, 0, 0, 0, Math.PI / 2, 0.015, 1.0, 0.015);
      for (const [wx, wz] of [[-0.45, -0.25], [0.45, -0.25], [-0.45, 0.25], [0.45, 0.25]]) s.iget("wheel", wheelGeo, tireMat, wx, 0.08, wz, 0, 0, 0, 0.08, 0.08, 0.04);
      let yy = 0.35;
      for (let i = 0; i < 3; i++) { const hh = 0.18 + vrand() * 0.2; s.ibox(paintMat, 0.7 - i * 0.12, hh, 0.45, (vrand() - 0.5) * 0.15, yy + hh / 2, 0, pick([0x2a2a2a, 0x7a5a3a, 0x1d3a5a, 0x8a1a1a, 0xc8b8a0])); yy += hh; }
      s.ibox(paintMat, 0.14, 1.4, 0.2, 0.38, 1.05, 0.18, pick(SKI_COLS), 0, 0, 0.08);
      s.collider(0, 0, 0.6, 0.4, -0.5, 2);
    };
    const chair = (f, x, z, ry, col = 0x7a2a22) => {
      const s = f.sub(x, 0, z, ry); seatAt(s, 0, 0.02, 0, 0.5);
      s.ibox(darkWoodMat, 0.44, 0.05, 0.44, 0, 0.46, 0);
      s.ibox(fabricMat, 0.4, 0.05, 0.4, 0, 0.5, 0, col);
      for (const [lx, lz] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) s.ibox(darkWoodMat, 0.04, 0.46, 0.04, lx * 0.19, 0.23, lz * 0.19);
      s.ibox(darkWoodMat, 0.44, 0.5, 0.04, 0, 0.75, -0.21);
    };
    const diningTable = (f, x, z, seats = 4) => {
      const r = 0.62, chairCol = pick([0x7a2a22, 0x2a3a5a, 0x5a4a2a]), nap = pick([0xc8a050, 0x7a1e22, 0x1e2f4a]);
      f.iget("cyl", cylGeo, clothMat, x, 0.76, z, 0, 0, 0, r + 0.04, 0.03, r + 0.04);
      f.iget("cylO", openCylGeo, clothMat, x, 0.42, z, 0, 0, 0, r + 0.05, 0.68, r + 0.05);
      for (let k = 0; k < seats; k++) {
        const a = (k / seats) * Math.PI * 2 + 0.4, cx = x + Math.cos(a) * 0.95, cz = z + Math.sin(a) * 0.95, ry = Math.atan2(x - cx, z - cz);
        chair(f, cx, cz, ry, chairCol);
        const px = x + Math.cos(a) * 0.4, pz = z + Math.sin(a) * 0.4;
        f.iget("cyl", cylGeo, ceramicMat, px, 0.79, pz, 0, 0, 0, 0.14, 0.015, 0.14);
        f.iget("cyl", cylGeo, ceramicMat, px, 0.8, pz, 0, 0, 0, 0.09, 0.012, 0.09);
        f.iget("wglass", wineGlassGeo, crystalMat, x + Math.cos(a + 0.42) * 0.44, 0.775, z + Math.sin(a + 0.42) * 0.44, 0, 0, 0, 1, 1, 1, undefined, false);
        for (const sg of [-1, 1]) { const ca = a + sg * 0.33; f.ibox(chromeMat, 0.015, 0.006, 0.17, x + Math.cos(ca) * 0.42, 0.785, z + Math.sin(ca) * 0.42, undefined, ry); }
        f.ibox(fabricMat, 0.12, 0.02, 0.12, x + Math.cos(a - 0.48) * 0.47, 0.79, z + Math.sin(a - 0.48) * 0.47, nap, ry);
      }
      candle(f, x, 0.78, z);
      f.iget("cyl", cylGeo, crystalMat, x + 0.13, 0.84, z, 0, 0, 0, 0.03, 0.12, 0.03, undefined, false);
      f.iget("sphere", sphereGeo, bowMat, x + 0.13, 0.94, z, 0, 0, 0, 0.035, 0.035, 0.035);
      f.collider(x, z, r, r, -0.5, 0.9);
    };
    const booth = (f, x, z, ry) => { // high-backed wood-paneled booth
      const s = f.sub(x, 0, z, ry), seat = pick([0x6a2a1e, 0x3a2a1e, 0x2a3a2a]);
      for (const sg of [-1, 1]) {
        seatAt(s, 0, sg * 0.95, sg < 0 ? 0 : Math.PI, 0.45);
        s.ibox(leatherMat, 2.2, 0.45, 0.55, 0, 0.23, sg * 0.95, seat);
        s.box(panelMat, 2.2, 1.45, 0.12, 0, 0.72, sg * 1.3, 0, 0, 0, 0xffffff);
        s.ibox(leatherMat, 2.1, 0.5, 0.1, 0, 0.75, sg * 1.2, seat);
      }
      s.ibox(darkWoodMat, 2.0, 0.06, 0.95, 0, 0.75, 0);
      s.ibox(ironMat, 0.12, 0.72, 0.12, 0, 0.36, 0);
      for (let k = 0; k < 4; k++) {
        const px = -0.5 + (k % 2) * 1.0, pz = k < 2 ? -0.28 : 0.28;
        s.iget("cyl", cylGeo, ceramicMat, px, 0.79, pz, 0, 0, 0, 0.13, 0.015, 0.13);
        s.iget("wglass", wineGlassGeo, crystalMat, px + 0.22, 0.775, pz, 0, 0, 0, 1, 1, 1, undefined, false);
      }
      candle(s, 0, 0.78, 0);
      s.collider(0, 0, 1.15, 1.4, -0.5, 1.5);
    };
    const bar = (f, cx, z, len, wallZ, sign) => { // counter, stools, taps, back bar w/ mirror, bottles, espresso
      f.box(panelMat, len, 1.08, 0.7, cx, 0.54, z, 0, 0, 0, 0xffffff);
      f.box(stoneMat, len + 0.3, 0.07, 0.95, cx, 1.115, z + 0.05, 0, 0, 0, 0x4a4440);
      f.iget("cyl", cylGeo, goldMat, cx, 0.22, z + 0.5, 0, 0, Math.PI / 2, 0.03, len, 0.03);
      const nS = Math.floor(len / 0.85);
      for (let i = 0; i < nS; i++) {
        const sx = cx - len / 2 + 0.45 + (i * (len - 0.9)) / (nS - 1);
        f.iget("cyl", cylGeo, leatherMat, sx, 0.8, z + 0.95, 0, 0, 0, 0.21, 0.08, 0.21, pick(LEATHER));
        f.iget("cyl", cylGeo, chromeMat, sx, 0.4, z + 0.95, 0, 0, 0, 0.03, 0.78, 0.03);
        f.iget("cyl", cylGeo, chromeMat, sx, 0.02, z + 0.95, 0, 0, 0, 0.2, 0.03, 0.2);
        f.iget("torus", torusGeo, chromeMat, sx, 0.3, z + 0.95, 0, Math.PI / 2, 0, 0.16, 0.16, 0.06);
      }
      for (let i = 0; i < 6; i++) { const tx = cx - 1.5 + i * 0.3; f.iget("cyl", cylGeo, goldMat, tx, 1.3, z - 0.15, 0, 0, 0, 0.015, 0.3, 0.015); f.ibox(darkWoodMat, 0.04, 0.13, 0.04, tx, 1.5, z - 0.15); }
      f.ibox(goldMat, 1.9, 0.06, 0.06, cx - 0.75, 1.42, z - 0.15);
      f.box(panelMat, len, 0.95, 0.6, cx, 0.475, wallZ + 0.3, 0, 0, 0, 0xffffff);
      f.ibox(darkWoodMat, len, 0.05, 0.62, cx, 0.97, wallZ + 0.3);
      f.iget("mirror", paneGeo, mirrorMat, cx, 1.85, wallZ + 0.02, 0, 0, 0, len - 0.4, 1.3, 1, undefined, false);
      for (const yy of [1.35, 1.8, 2.25]) {
        f.ibox(darkWoodMat, len - 0.2, 0.04, 0.32, cx, yy, wallZ + 0.18);
        for (let bx = cx - len / 2 + 0.25; bx < cx + len / 2 - 0.2; bx += 0.11 + vrand() * 0.05) if (vrand() < 0.85)
          f.iget("bottle", bottleGeo, bottleMat, bx, yy + 0.02, wallZ + 0.18 + (vrand() - 0.5) * 0.08, 0, 0, 0, 1, 0.85 + vrand() * 0.45, 1, pick([0x2a5a2a, 0x7a4a12, 0xe8e0c8, 0x8a1a1a, 0x1a3a6a, 0xc8901a, 0x3a2a1a, 0xd0e0d8]), false);
      }
      const ex = cx + len / 2 - 1.1;
      f.ibox(chromeMat, 0.8, 0.45, 0.5, ex, 1.22, wallZ + 0.3);
      for (let i = 0; i < 2; i++) { f.iget("cyl", cylGeo, chromeMat, ex - 0.18 + i * 0.36, 1.05, wallZ + 0.6, 0, 0, 0, 0.05, 0.1, 0.05); f.iget("cyl", cylGeo, ceramicMat, ex - 0.18 + i * 0.36, 1.0, wallZ + 0.62, 0, 0, 0, 0.035, 0.06, 0.035); }
      for (let i = 0; i < 6; i++) f.iget("cyl", cylGeo, ceramicMat, ex - 0.26 + (i % 3) * 0.13, 1.48 + Math.floor(i / 3) * 0.065, wallZ + 0.3, 0, 0, 0, 0.04, 0.06, 0.04);
      f.ibox(ironMat, 0.25, 0.5, 0.25, ex - 0.62, 1.22, wallZ + 0.3);
      for (let i = 0; i < 24; i++) f.iget("wglass", wineGlassGeo, crystalMat, cx - 2 + (i % 12) * 0.32, 2.55, z - 0.1 + Math.floor(i / 12) * 0.2, 0, Math.PI, 0, 1, 1, 1, undefined, false);
      f.ibox(darkWoodMat, 4.2, 0.06, 0.6, cx, 2.62, z);
      if (sign) label(f, sign, cx, 2.95, wallZ + 0.03, 0, 3.0, 0.48, false, 0);
      f.collider(cx, z, len / 2 + 0.2, 0.45, -1, 1.2);
      f.collider(cx, wallZ + 0.3, len / 2, 0.35, -1, 1.2);
    };
    const benchWood = (f, x, z, ry, len = 2.6) => {
      const s = f.sub(x, 0, z, ry);
      s.box(timberMat, len, 0.08, 0.42, 0, 0.45, 0, 0, 0, 0, 0xd8c0a0);
      for (const sx of [-1, 1]) s.ibox(darkWoodMat, 0.08, 0.43, 0.36, sx * (len / 2 - 0.2), 0.215, 0);
      s.collider(0, 0, len / 2, 0.25, -0.5, 0.5);
    };
    const bootDryer = (f, x, z, ry, len = 2.4) => {
      const s = f.sub(x, 0, z, ry);
      s.ibox(darkWoodMat, len, 1.3, 0.1, 0, 1.15, 0);
      s.ibox(heaterMat, len - 0.2, 0.06, 0.06, 0, 0.45, 0.1);
      for (let r = 0; r < 2; r++) for (let i = 0; i < Math.floor(len / 0.4); i++) {
        const bx = -len / 2 + 0.25 + i * 0.4, by = 0.95 + r * 0.6;
        s.iget("cyl", cylGeo, chromeMat, bx, by, 0.18, 0, Math.PI / 2, 0, 0.012, 0.3, 0.012);
        if (vrand() < 0.75) {
          const c = pick([0x1a1a1a, 0xe8e8e8, 0x1f6fd1, 0xd02a2a, 0xffb000, 0x2a8a5a]);
          for (const sg of [-1, 1]) { s.ibox(paintMat, 0.12, 0.34, 0.24, bx + sg * 0.07, by + 0.05, 0.3, c); s.ibox(paintMat, 0.11, 0.12, 0.3, bx + sg * 0.07, by + 0.25, 0.36, c); }
        }
      }
      s.collider(0, 0.2, len / 2, 0.35, -0.5, 2);
    };
    const helmetCubbies = (f, x, z, ry, cols = 8, rows = 4) => {
      const s = f.sub(x, 0, z, ry), cw = 0.45, ch = 0.42, W = cols * cw, Hc = rows * ch;
      s.box(timberMat, W + 0.06, Hc + 0.06, 0.04, 0, 0.6 + Hc / 2, 0, 0, 0, 0, 0xc8a888);
      for (let i = 0; i <= cols; i++) s.ibox(woodMat, 0.03, Hc, 0.42, -W / 2 + i * cw, 0.6 + Hc / 2, 0.21);
      for (let j = 0; j <= rows; j++) s.ibox(woodMat, W, 0.03, 0.42, 0, 0.6 + j * ch, 0.21);
      s.ibox(woodMat, W, 0.6, 0.42, 0, 0.3, 0.21);
      for (let i = 0; i < cols; i++) for (let j = 0; j < rows; j++) if (vrand() < 0.75) {
        const hx = -W / 2 + (i + 0.5) * cw, hy = 0.6 + j * ch + 0.02;
        s.iget("helmet", helmetGeo, paintMat, hx, hy, 0.22, vrand() * 6, 0, 0, 0.15, 0.17, 0.17, pick([0x111111, 0xf2f2f2, 0xd02a2a, 0x1f6fd1, 0x2a8a5a, 0xffb000, 0x7a3aa0]));
        if (vrand() < 0.6) s.ibox(paintMat, 0.18, 0.06, 0.04, hx, hy + 0.1, 0.38, pick([0xff7a1a, 0x3aa0ff, 0xffd400, 0xd0206a]));
      }
      s.collider(0, 0.2, W / 2, 0.3, -0.5, 2.5);
    };
    const skiWall = (f, x, z, ry, len = 6) => {
      const s = f.sub(x, 0, z, ry);
      s.ibox(darkWoodMat, len, 0.08, 0.1, 0, 1.3, 0.05);
      s.ibox(darkWoodMat, len, 0.08, 0.25, 0, 0.12, 0.15);
      for (let k = -len / 2 + 0.15; k < len / 2 - 0.1; k += 0.2) {
        if (vrand() < 0.12) continue;
        const c = pick(SKI_COLS), hgt = 1.6 + vrand() * 0.2;
        for (const sg of [-1, 1]) s.ibox(paintMat, 0.09, hgt, 0.025, k + sg * 0.05, hgt / 2 + 0.05, 0.12, c, 0, -0.08);
      }
      s.collider(0, 0.15, len / 2, 0.3, -0.5, 2);
    };
    const lockers = (f, x, z, ry, n = 6) => {
      const s = f.sub(x, 0, z, ry);
      for (let i = 0; i < n; i++) {
        const lx = -n * 0.3 + 0.3 + i * 0.6;
        s.box(timberMat, 0.58, 1.9, 0.5, lx, 0.95, 0.25, 0, 0, 0, pick([0xb89878, 0xa88868, 0xc8a888]));
        s.ibox(goldMat, 0.03, 0.12, 0.03, lx + 0.2, 1.05, 0.51);
        for (const yy of [1.6, 1.68, 1.76]) s.ibox(darkWoodMat, 0.36, 0.025, 0.01, lx, yy, 0.505);
      }
      s.collider(0, 0.25, n * 0.3, 0.3, -0.5, 2);
    };
    const highTable = (f, x, z) => {
      f.iget("cyl", cylGeo, darkWoodMat, x, 1.05, z, 0, 0, 0, 0.42, 0.05, 0.42);
      f.iget("cyl", cylGeo, ironMat, x, 0.52, z, 0, 0, 0, 0.05, 1.04, 0.05);
      f.iget("cyl", cylGeo, ironMat, x, 0.02, z, 0, 0, 0, 0.3, 0.04, 0.3);
      for (let k = 0; k < 3; k++) { const a = (k / 3) * Math.PI * 2, sx = x + Math.cos(a) * 0.7, sz = z + Math.sin(a) * 0.7; f.iget("cyl", cylGeo, leatherMat, sx, 0.78, sz, 0, 0, 0, 0.19, 0.07, 0.19, pick(LEATHER)); f.iget("cyl", cylGeo, chromeMat, sx, 0.39, sz, 0, 0, 0, 0.025, 0.78, 0.025); }
      for (let k = 0; k < 2; k++) f.iget("cyl", cylGeo, crystalMat, x + (k - 0.5) * 0.3, 1.13, z + 0.1, 0, 0, 0, 0.04, 0.13, 0.04, undefined, false);
      f.collider(x, z, 0.45, 0.45, -0.5, 1.1);
    };
    const longTable = (f, x, z, len) => { // communal lodge table with benches, mugs, trays
      f.box(timberMat, len, 0.09, 1.05, x, 0.76, z, 0, 0, 0, 0xc8a888);
      for (const sx of [-1, 1]) { f.ibox(darkWoodMat, 0.12, 0.72, 0.8, x + sx * (len / 2 - 0.4), 0.36, z); }
      f.ibox(darkWoodMat, len - 0.8, 0.1, 0.1, x, 0.25, z);
      for (const sg of [-1, 1]) benchWood(f, x, z + sg * 0.85, 0, len - 0.3);
      for (let k = 0; k < Math.floor(len / 0.75); k++) {
        const px = x - len / 2 + 0.45 + k * 0.75, sg = k % 2 ? 1 : -1;
        if (vrand() < 0.75) f.iget("cyl", cylGeo, ceramicMat, px, 0.815, z + sg * 0.3, 0, 0, 0, 0.12, 0.012, 0.12);
        if (vrand() < 0.6) f.iget("cyl", cylGeo, mugMat, px + 0.2, 0.86, z + sg * 0.32, 0, 0, 0, 0.045, 0.1, 0.045, pick([0xffffff, 0x2a3a5a, 0x8a2a1a, 0xd8c8a0]));
        if (vrand() < 0.3) { f.ibox(paintMat, 0.45, 0.025, 0.32, px, 0.82, z - sg * 0.18, pick([0x7a2a1a, 0x2a2a2a, 0x3a5a3a])); f.iget("sphere", sphereGeo, foodMat, px, 0.86, z - sg * 0.18, 0, 0, 0, 0.09, 0.04, 0.07); }
      }
      for (let k = 0; k < 2; k++) candle(f, x + (k - 0.5) * len * 0.5, 0.81, z);
      f.collider(x, z, len / 2, 0.55, -0.5, 0.9);
    };

    /* =================== seamless architecture: real walls, real openings, same world coordinates =================== */
    const backlitMat = plain(0x1a1006, 0.4, 0, glow(0xffb45a, 3.2));
    const pianoMat = plain(0x040405, 0.07, 0.15, { envMapIntensity: 1.6 });
    const keyWhiteMat = plain(0xf6f2e8, 0.3), keyBlackMat = plain(0x0a0a0a, 0.35);
    const pastryMat = plain(0xd89a4a, 0.6), creamMat = plain(0xf6efe0, 0.5);

    const inZones = []; // world boxes that count as "indoors" for the lighting blend
    const people = []; // animated resort guests + staff, drawn as instanced body parts
    const netPeople = []; // pooled body slots for other players in a multiplayer room (hidden until someone joins)
    const chimneys = [], opsAnim = { spinners: [], socks: [] }, dust = [];
    const rayMat = new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide, fog: false });
    rayMat.onBeforeCompile = (sh) => { // fade each shaft out as the lens approaches it: smoothstep(0.3, 1.8, distance), per fragment
      sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vRayV;").replace("#include <project_vertex>", "#include <project_vertex>\nvRayV = mvPosition.xyz;");
      sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec3 vRayV;").replace("#include <dithering_fragment>", "#include <dithering_fragment>\ngl_FragColor.rgb *= smoothstep(0.3, 1.8, length(vRayV));");
    };
    const steelMat = plain(0x9aa3ab, 0.35, 0.85), concreteM2 = plain(0xa9a7a0, 0.92), yellowGun = plain(0xf2c21a, 0.45, 0.2);
    const rbox2 = (w, h, d, r) => {
      r = Math.min(r, w / 2 - 0.001, h / 2 - 0.001, d / 2 - 0.001);
      const sh = new THREE.Shape(), x0 = -w / 2 + r, x1 = w / 2 - r, y0 = -h / 2 + r, y1 = h / 2 - r;
      sh.moveTo(x0, -h / 2); sh.lineTo(x1, -h / 2); sh.quadraticCurveTo(w / 2, -h / 2, w / 2, y0); sh.lineTo(w / 2, y1); sh.quadraticCurveTo(w / 2, h / 2, x1, h / 2); sh.lineTo(x0, h / 2); sh.quadraticCurveTo(-w / 2, h / 2, -w / 2, y1); sh.lineTo(-w / 2, y0); sh.quadraticCurveTo(-w / 2, -h / 2, x0, -h / 2);
      const g = new THREE.ExtrudeGeometry(sh, { depth: Math.max(0.001, d - 2 * r), bevelEnabled: true, bevelSize: r * 0.98, bevelThickness: r, bevelSegments: 3, curveSegments: 5 });
      g.translate(0, 0, -(d - 2 * r) / 2); return g;
    };
    const person = (o) => { people.push(o); return o; };
    const addZone = (f, x0, x1, z0, z1, y0, y1) => {
      const a = f.world(x0, y0, z0), b = f.world(x1, y1, z1);
      inZones.push({ x0: Math.min(a.x, b.x), x1: Math.max(a.x, b.x), z0: Math.min(a.z, b.z), z1: Math.max(a.z, b.z), y0: a.y, y1: b.y });
    };
    const addSpot = (f, x, y, z, i, d = 16, flicker = 0) => { const w = f.world(x, y, z); lightSpots.push({ p: w, i, d, flicker }); };
    // A straight wall in a frame: axis "x" runs along local x at z = pos, axis "z" runs along local z at x = pos.
    // cols: openings { c: centre along the wall, w: width, holes: [{ s: sill, t: head, door }] } — doors are open doorways.
    // o.n = which side (+1/-1 on the wall normal) is the interior; outer skin + optional inner lining with its own material.
    // ---- working doors: single / double hinged leaves, or sliding glass for wide openings ----
    const doorBoxGeo = new THREE.BoxGeometry(1, 1, 1);
    const makeDoor = (f, axis, pos, u0, u1, yb, yt, n, T, style) => {
      if (DRY) return;
      const w = u1 - u0, c = (u0 + u1) / 2, h = yt - yb - 0.04, base = axis === "x" ? 0 : -Math.PI / 2;
      const at = (u, y) => (axis === "x" ? f.world(u, y, pos) : f.world(pos, y, u));
      const col = axis === "x" ? f.collider(c, pos, w / 2, T / 2, yb - 0.05, yt) : f.collider(pos, c, T / 2, w / 2, yb - 0.05, yt);
      const d = { t: 0, target: 0, col, y0: col.y0, y1: col.y1, center: at(c, yb), leaves: [], slide: false, w };
      const mk = (mat, sx, sy, sz, x, y, z, parent) => { const m = new THREE.Mesh(doorBoxGeo, mat); m.scale.set(sx, sy, sz); m.position.set(x, y, z); m.castShadow = false; parent.add(m); return m; };
      if (w >= 4.0) { // sliding glass: two panes on separate rails
        d.slide = true;
        const G = new THREE.Group(); G.position.copy(at(c, yb + 0.02)); G.rotation.y = f.rot + base; scene.add(G);
        for (const k of [0, 1]) {
          const P1 = new THREE.Group(); P1.position.set(k ? w / 4 : -w / 4, 0, k ? -0.04 : 0.04); G.add(P1);
          mk(winGlassMat, w / 2 - 0.02, h, 0.025, 0, h / 2, 0, P1);
          mk(darkWoodMat, w / 2, 0.07, 0.05, 0, h - 0.035, 0, P1); mk(darkWoodMat, w / 2, 0.07, 0.05, 0, 0.035, 0, P1);
          for (const e of [-1, 1]) mk(darkWoodMat, 0.06, h, 0.05, e * (w / 4 - 0.03), h / 2, 0, P1);
          mk(goldMat, 0.03, 0.4, 0.06, (k ? -1 : 1) * (w / 4 - 0.1), h * 0.45, 0, P1);
          d.leaves.push({ g: P1, x0: P1.position.x, k });
        }
      } else {
        const dbl = w > 1.8, nl = dbl ? 2 : 1, wl = w / nl - 0.02;
        for (let k = 0; k < nl; k++) {
          const dir = k === 0 ? 1 : -1, pu = k === 0 ? u0 + 0.01 : u1 - 0.01;
          const g = new THREE.Group(); g.position.copy(at(pu, yb + 0.02)); scene.add(g);
          if (style === "frost") { // frameless frosted-glass leaf in a slim bronze frame, bronze pull
            mk(frostMat, wl - 0.04, h - 0.04, 0.02, dir * wl / 2, h / 2, 0, g);
            for (const e of [0.015, wl - 0.015]) mk(brushedBronze, 0.03, h, 0.035, dir * e, h / 2, 0, g);
            for (const yy of [0.015, h - 0.015]) mk(brushedBronze, wl, 0.03, 0.035, dir * wl / 2, yy, 0, g);
            mk(brushedBronze, 0.025, 0.5, 0.025, dir * (wl - 0.1), h * 0.47, 0.05, g); mk(brushedBronze, 0.025, 0.5, 0.025, dir * (wl - 0.1), h * 0.47, -0.05, g);
          } else {
          mk(darkWoodMat, wl, h, 0.05, dir * wl / 2, h / 2, 0, g);
          mk(timberMat, wl - 0.24, h - 0.3, 0.07, dir * wl / 2, h / 2, 0, g);
          mk(goldMat, 0.05, 0.05, 0.14, dir * (wl - 0.12), h * 0.45, 0, g);
          }
          if (dbl && h > 2.8) mk(winGlassMat, wl - 0.3, 0.9, 0.09, dir * wl / 2, h * 0.72, 0, g);
          const sg = axis === "x" ? (dir > 0 ? -n : n) : (dir > 0 ? n : -n);
          d.leaves.push({ g, sg, base: f.rot + base, dir });
          g.rotation.y = f.rot + base;
        }
      }
      doorList.push(d);
    };
    const sWall = (f, axis, pos, a, b, h, cols, o) => {
      const T = o.t || 0.4, ti = o.inMat ? 0.07 : 0, n = o.n || 1, baseH = o.baseH || 0, y0w = o.y0 || 0, ry = axis === "x" ? 0 : Math.PI / 2;
      const at = (u, y, off) => (axis === "x" ? [u, y, pos + off] : [pos + off, y, u]);
      const box = (mat, u0, u1, ya, yb, off, th, tint) => {
        if (u1 - u0 < 0.01 || yb - ya < 0.01) return;
        const [x, y, z] = at((u0 + u1) / 2, (ya + yb) / 2, off);
        if (axis === "x") f.box(mat, u1 - u0, yb - ya, th, x, y, z, 0, 0, 0, tint);
        else f.box(mat, th, yb - ya, u1 - u0, x, y, z, 0, 0, 0, tint);
      };
      const piece = (u0, u1, ya, yb) => {
        const oc = (-n * ti) / 2, oth = T - ti;
        if (baseH > ya) { box(o.baseMat || stoneMat, u0, u1, ya, Math.min(yb, baseH), oc, oth, o.baseTint); if (yb > baseH) box(o.outMat, u0, u1, baseH, yb, oc, oth, o.outTint); }
        else box(o.outMat, u0, u1, ya, yb, oc, oth, o.outTint);
        if (ti) { const la = Math.max(ya, o.inY0 ?? -10), lb = Math.min(yb, o.inY1 ?? 1e3); if (lb > la) box(o.inMat, u0, u1, la, lb, n * (T / 2 - ti / 2), ti, o.inTint); }
      };
      const col = (u0, u1) => {
        if (u1 - u0 < 0.01) return;
        const uc = (u0 + u1) / 2, hu = (u1 - u0) / 2;
        const cy = o.cy0 ?? -1; if (axis === "x") f.collider(uc, pos, hu, T / 2, cy, h); else f.collider(pos, uc, T / 2, hu, cy, h);
      };
      const trim = (u0, u1, s, t, door) => { // timber casing on both faces, glass + mullions in windows
        const w = u1 - u0, c = (u0 + u1) / 2, fm = o.frameMat || darkWoodMat;
        for (const sg of [-1, 1]) {
          const off = sg * (T / 2 + 0.04);
          f.ibox(fm, w + 0.3, 0.16, 0.1, ...at(c, t + 0.08, off), undefined, ry);
          for (const e of [u0 - 0.07, u1 + 0.07]) f.ibox(fm, 0.16, t - s + (door ? 0 : 0.16), 0.1, ...at(e, (s + t) / 2, off), undefined, ry);
          if (!door) f.ibox(fm, w + 0.36, 0.08, 0.2, ...at(c, s - 0.04, off + sg * 0.05), undefined, ry);
        }
        if (door) { f.ibox(stoneMat, w, 0.03, T + 0.1, ...at(c, 0.015 + y0w, 0), 0x8a8478, ry); return; }
        f.iget("wglass", unitBox, winGlassMat, ...at(c, (s + t) / 2, 0), ry, 0, 0, w, t - s, 0.03, undefined, false);
        if (w >= 1.3 && t - s >= 1.1 && !o.noBeam) { // remember the opening: live sunbeams are cast through it at run time
          const cw = f.world(...at(c, (s + t) / 2, 0)), tw = f.world(...at(c + 1, (s + t) / 2, 0)).sub(cw).setY(0).normalize(), nw = f.world(...at(c, (s + t) / 2, 0.5)).sub(cw).setY(0).normalize();
          beamWins.push({ c: cw, tu: tw, n: nw, w, h: t - s, floorY: cw.y - (s + t) / 2 + (o.y0 || 0), side: 0 });
        }
        const nm = Math.max(1, Math.round(w / 1.5));
        for (let k = 1; k < nm; k++) f.ibox(fm, 0.09, t - s, 0.12, ...at(u0 + (w * k) / nm, (s + t) / 2, 0), undefined, ry);
        if (t - s > 2.6) f.ibox(fm, w, 0.09, 0.12, ...at(c, s + (t - s) * 0.78, 0), undefined, ry);
      };
      let u = a;
      for (const p of [...cols].sort((q, r) => q.c - r.c)) {
        const u0 = p.c - p.w / 2, u1 = p.c + p.w / 2;
        piece(u, u0, y0w, h); col(u, u0);
        const holes = [...p.holes].sort((q, r) => q.s - r.s);
        let y = y0w;
        for (const hl of holes) { piece(u0, u1, y, hl.door ? y0w : hl.s); trim(u0, u1, hl.door ? y0w : hl.s, hl.t, hl.door); if (hl.door) makeDoor(f, axis, pos, u0, u1, Math.max(hl.s, y0w), hl.t, n, T); y = hl.t; }
        piece(u0, u1, y, h);
        if (!holes.some((hl) => hl.door)) col(u0, u1); // glass stops you; doorways don't
        u = u1;
      }
      piece(u, b, y0w, h); col(u, b);
    };
    // straight run of steps down from a deck edge: dir = outward unit vector in the frame (x or z axis), drop = metres to the ground
    const steps = (f, cx, cz, dx, dz, width, drop, mat = stoneMat, tint = 0xcfc7ba) => {
      if (drop <= 0.12) return;
      const n = Math.max(1, Math.round(drop / 0.27)), rise = drop / (n + 1);
      for (let i = 1; i <= n; i++) {
        const top = -rise * i, d0 = (i - 1) * 0.42, mid = d0 + 0.21, bot = -drop - 0.6;
        const x = cx + dx * mid, z = cz + dz * mid, sx = dx ? 0.42 : width, sz = dz ? 0.42 : width;
        f.box(mat, sx, top - bot, sz, x, (top + bot) / 2, z, 0, 0, 0, tint);
        f.ibox(roofSnowMat, sx * 0.96, 0.03, sz * 0.96, x + dx * 0.04, top + 0.012, z + dz * 0.04);
        f.collider(x, z, sx / 2, sz / 2, bot, top);
      }
    };
    const railRun = (f, x0, z0, x1, z1, y = 0, mat = darkWoodMat) => {
      const len = Math.hypot(x1 - x0, z1 - z0), ry = Math.atan2(-(z1 - z0), x1 - x0);
      if (len < 0.2) return;
      f.ibox(mat, len, 0.13, 0.15, (x0 + x1) / 2, y + 1.02, (z0 + z1) / 2, undefined, ry);
      f.ibox(roofSnowMat, len, 0.06, 0.17, (x0 + x1) / 2, y + 1.115, (z0 + z1) / 2, undefined, ry);
      f.ibox(mat, len, 0.08, 0.08, (x0 + x1) / 2, y + 0.5, (z0 + z1) / 2, undefined, ry);
      const nb = Math.max(1, Math.round(len / 1.7));
      for (let k = 0; k <= nb; k++) { const t = k / nb; f.ibox(mat, 0.15, 1.05, 0.15, x0 + (x1 - x0) * t, y + 0.52, z0 + (z1 - z0) * t); }
      for (let t = 0.06; t < 1; t += 0.11 / len * 3) f.ibox(woodMat, 0.05, 0.9, 0.05, x0 + (x1 - x0) * t, y + 0.5, z0 + (z1 - z0) * t);
      const cx = (x0 + x1) / 2, cz = (z0 + z1) / 2;
      if (Math.abs(x1 - x0) > Math.abs(z1 - z0)) f.collider(cx, cz, len / 2, 0.12, y - 0.5, y + 1.1); else f.collider(cx, cz, 0.12, len / 2, y - 0.5, y + 1.1);
    };
    const gableFill = (f, x, y, halfSpan, pitch, mat, tint, th = 0.3) => { // triangular timber gable wall in the y-z plane
      const g = new THREE.ExtrudeGeometry(new THREE.Shape([new V2(-halfSpan, 0), new V2(halfSpan, 0), new V2(0, halfSpan * pitch)]), { depth: th, bevelEnabled: false });
      const uv = g.attributes.uv; for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) / 2.4, uv.getY(i) / 2.4);
      g.rotateY(Math.PI / 2);
      f.geo(mat, g, x - th / 2, y, 0, 0, 0, 0, 1, 1, 1, tint);
    };

    // ---- hero props ----
    const wagonWheel = (f, x, y, z, r = 1.5, hang = 4) => { // wrought-iron wagon-wheel chandelier on chains
      f.iget("cyl", cylGeo, ironMat, x, y - hang / 4, z, 0, 0, 0, 0.022, hang / 2, 0.022, undefined, false);
      for (let k = 0; k < 3; k++) { const an = (k / 3) * Math.PI * 2; f.iget("cyl", cylGeo, ironMat, x + Math.cos(an) * r * 0.5, y - hang / 2 + 0.45, z + Math.sin(an) * r * 0.5, 0, 0, 0, 0.012, 0.95, 0.012, undefined, false); }
      f.geo(ironMat, new THREE.TorusGeometry(r, 0.06, 6, 32).rotateX(Math.PI / 2), x, y - hang / 2, z);
      f.geo(ironMat, new THREE.TorusGeometry(r * 0.94, 0.03, 4, 32).rotateX(Math.PI / 2), x, y - hang / 2 + 0.09, z);
      f.iget("cyl", cylGeo, darkWoodMat, x, y - hang / 2, z, 0, 0, 0, 0.18, 0.22, 0.18);
      for (let k = 0; k < 8; k++) { const a = (k / 8) * Math.PI * 2; f.ibox(ironMat, r * 2, 0.05, 0.05, x, y - hang / 2, z, undefined, a); }
      for (let k = 0; k < 14; k++) {
        const a = (k / 14) * Math.PI * 2, cx = x + Math.cos(a) * r, cz = z + Math.sin(a) * r;
        f.iget("cyl", cylGeo, ironMat, cx, y - hang / 2 + 0.06, cz, 0, 0, 0, 0.05, 0.03, 0.05, undefined, false);
        f.iget("cyl", cylGeo, candleMat, cx, y - hang / 2 + 0.17, cz, 0, 0, 0, 0.028, 0.2, 0.028, undefined, false);
      }
      const w = f.world(x, y - hang / 2 + 0.3, z); addGlow(w.x, w.y, w.z, r * 3.4);
    };
    const grandPiano = (f, x, z, ry) => { // concert grand: curved rim, open lid on its prop, three legs, lyre, bench
      const s = f.sub(x, 0, z, ry), L = 2.74, Wd = 1.55;
      const sh = new THREE.Shape();
      sh.moveTo(-Wd / 2, 0); sh.lineTo(Wd / 2, 0); sh.lineTo(Wd / 2, 0.9);
      sh.bezierCurveTo(Wd / 2, 1.45, -0.05, 1.5, -0.12, 2.05); sh.bezierCurveTo(-0.2, 2.55, -0.38, L, -0.62, L); sh.bezierCurveTo(-0.76, L, -Wd / 2, 2.6, -Wd / 2, 2.3); sh.lineTo(-Wd / 2, 0);
      const body = new THREE.ExtrudeGeometry(sh, { depth: 0.34, bevelEnabled: true, bevelSize: 0.02, bevelThickness: 0.02, bevelSegments: 2, curveSegments: 20 });
      body.rotateX(-Math.PI / 2);
      s.geo(pianoMat, body, 0, 0.62, 0);
      const lid = new THREE.ExtrudeGeometry(sh, { depth: 0.025, bevelEnabled: false, curveSegments: 20 }); lid.rotateX(-Math.PI / 2);
      const lidOpen = lid.clone(); lidOpen.translate(Wd / 2, 0, 0); lidOpen.rotateZ(0.6); lidOpen.translate(-Wd / 2, 0, 0); // hinged on the long straight side
      s.geo(pianoMat, lidOpen, 0, 0.985, -0.02);
      s.iget("cyl", cylGeo, pianoMat, Wd / 2 - 0.2, 1.38, -1.25, 0, 0, 0, 0.012, 0.78, 0.012);
      s.ibox(goldMat, Wd - 0.3, 0.32, 0.03, 0, 0.87, -1.0); // the golden harp/plate visible inside
      for (const [lx, lz] of [[-0.62, -0.25], [0.62, -0.25], [-0.45, -2.35]]) { s.iget("cyl", cylGeo, pianoMat, lx, 0.31, lz, 0, 0, 0, 0.075, 0.62, 0.065); s.iget("cyl", cylGeo, goldMat, lx, 0.03, lz, 0, 0, 0, 0.05, 0.06, 0.05); }
      s.ibox(pianoMat, 0.18, 0.5, 0.06, 0, 0.32, -0.55); for (const sx of [-0.04, 0, 0.04]) s.ibox(goldMat, 0.025, 0.012, 0.09, sx, 0.08, -0.52);
      s.ibox(pianoMat, Wd, 0.14, 0.35, 0, 0.66, 0.16); // keybed
      s.ibox(keyWhiteMat, Wd - 0.18, 0.025, 0.15, 0, 0.745, 0.2);
      for (let k = 0; k < 36; k++) { const oct = Math.floor(k / 5), p = [0, 1, 3, 4, 5][k % 5], kx = -Wd / 2 + 0.13 + (oct * 7 + p + 0.7) * ((Wd - 0.18) / 52); if (kx < Wd / 2 - 0.12) s.ibox(keyBlackMat, 0.014, 0.022, 0.09, kx, 0.765, 0.17); }
      for (const sx of [-1, 1]) s.ibox(pianoMat, 0.07, 0.22, 0.38, sx * (Wd / 2 - 0.035), 0.78, 0.17);
      s.ibox(pianoMat, Wd - 0.16, 0.02, 0.26, 0, 0.92, 0.0, undefined, 0, -1.2); // music desk
      s.ibox(paintMat, 0.42, 0.28, 0.01, -0.1, 0.96, -0.02, 0xf0e8d8, 0, -1.2);
      s.ibox(pianoMat, 0.85, 0.07, 0.36, 0, 0.5, 0.82); s.ibox(leatherMat, 0.8, 0.05, 0.33, 0, 0.555, 0.82, 0x1a1a1a);
      for (const sx of [-0.36, 0.36]) for (const sz of [0.68, 0.96]) s.iget("cyl", cylGeo, pianoMat, sx, 0.24, sz, 0, 0, 0, 0.025, 0.48, 0.025);
      s.collider(0, -1.2, Wd / 2 + 0.05, 1.45, -0.5, 1.1);
      s.collider(0, 0.82, 0.45, 0.22, -0.5, 0.6);
      return s.world(0, 0, 0.82);
    };
    const bookcase = (f, x, z, ry, w = 2.6, h = 2.6) => {
      const s = f.sub(x, 0, z, ry);
      s.box(timberMat, w, h, 0.38, 0, h / 2, 0.19, 0, 0, 0, 0x6a4a30);
      for (let r = 0; r < 5; r++) {
        const yy = 0.15 + r * (h - 0.3) / 5;
        s.ibox(darkWoodMat, w - 0.1, 0.035, 0.36, 0, yy, 0.2);
        for (let bx = -w / 2 + 0.12; bx < w / 2 - 0.1;) { const bw = 0.03 + vrand() * 0.05, bh = 0.2 + vrand() * 0.16; if (vrand() < 0.88) s.ibox(paintMat, bw, bh, 0.22, bx + bw / 2, yy + 0.02 + bh / 2, 0.26, pick([0x6a1a14, 0x1d2f4a, 0x2a4a2a, 0xc8b080, 0x3a2a1a, 0x8a5a2a, 0xe8dcc0, 0x4a1a3a]), vrand() < 0.08 ? 0.25 : 0); bx += bw + 0.005; }
      }
      s.collider(0, 0.19, w / 2, 0.22, -0.5, h);
    };
    const wineWall = (f, x, z, ry, w = 6, h = 3.4) => { // floor-to-ceiling wine racking with bottles lying in diamond bins
      const s = f.sub(x, 0, z, ry);
      s.box(timberMat, w, h, 0.42, 0, h / 2, 0.21, 0, 0, 0, 0x5a3a24);
      const nc = Math.floor(w / 0.5), nr = Math.floor((h - 0.3) / 0.5);
      for (let i = 0; i <= nc; i++) s.ibox(darkWoodMat, 0.04, h - 0.2, 0.4, -w / 2 + i * (w / nc), h / 2, 0.24);
      for (let j = 0; j <= nr; j++) s.ibox(darkWoodMat, w, 0.04, 0.4, 0, 0.15 + j * 0.5, 0.24);
      for (let i = 0; i < nc; i++) for (let j = 0; j < nr; j++) for (let b = 0; b < 4; b++) if (vrand() < 0.8)
        s.iget("bottleL", bottleGeo, bottleMat, -w / 2 + (i + 0.5) * (w / nc) + ((b % 2) - 0.5) * 0.15, 0.27 + j * 0.5 + Math.floor(b / 2) * 0.14, 0.42, 0, Math.PI / 2, 0, 1, 1, 1, pick([0x2a5a2a, 0x3a1a12, 0x1a2a1a, 0x5a1a1a]), false);
      s.collider(0, 0.21, w / 2, 0.24, -0.5, h);
    };
    const keyWall = (f, x, z, ry) => {
      const s = f.sub(x, 0, z, ry);
      s.box(panelMat, 5.6, 2.7, 0.12, 0, 2.05, 0.06, 0, 0, 0, 0xffffff);
      for (let i = 0; i < 11; i++) for (let j = 0; j < 5; j++) { s.ibox(darkWoodMat, 0.42, 0.34, 0.06, -2.35 + i * 0.47, 1.05 + j * 0.42, 0.15); if (vrand() < 0.5) s.ibox(goldMat, 0.04, 0.12, 0.02, -2.35 + i * 0.47, 1.05 + j * 0.42, 0.19); }
      label(s, "Reception", 0, 3.75, 0.13, 0, 2.4, 0.42, false, 0);
    };
    const bistro = (f, x, z) => { // café table + two bentwood chairs
      f.iget("cyl", cylGeo, stoneMat, x, 0.74, z, 0, 0, 0, 0.36, 0.04, 0.36, 0xf0ece4);
      f.iget("cyl", cylGeo, ironMat, x, 0.37, z, 0, 0, 0, 0.035, 0.72, 0.035);
      f.iget("cyl", cylGeo, ironMat, x, 0.02, z, 0, 0, 0, 0.25, 0.03, 0.25);
      for (const sg of [-1, 1]) chair(f, x + sg * 0.62, z, sg > 0 ? -Math.PI / 2 : Math.PI / 2, 0x3a2418);
      f.iget("cyl", cylGeo, ceramicMat, x + 0.1, 0.8, z + 0.08, 0, 0, 0, 0.05, 0.08, 0.05);
      f.iget("cyl", cylGeo, ceramicMat, x + 0.1, 0.765, z + 0.08, 0, 0, 0, 0.08, 0.01, 0.08);
      f.iget("torus", torusGeo, pastryMat, x - 0.12, 0.79, z - 0.06, 0, Math.PI / 2, 0, 0.07, 0.07, 0.07);
      f.collider(x, z, 0.4, 0.4, -0.5, 0.8);
    };
    const pastryCase = (f, x, z, ry, len = 3) => { // marble counter with a curved-glass pastry display
      const s = f.sub(x, 0, z, ry);
      s.box(panelMat, len, 0.95, 0.75, 0, 0.475, 0, 0, 0, 0, 0xffffff);
      s.box(stoneMat, len + 0.1, 0.06, 0.85, 0, 0.98, 0, 0, 0, 0, 0xf2eee8);
      s.iget("wglass", unitBox, winGlassMat, 0, 1.25, 0.32, 0, 0, 0, len - 0.1, 0.5, 0.02, undefined, false);
      s.iget("wglass", unitBox, winGlassMat, 0, 1.5, 0.05, 0, 0, 0, len - 0.1, 0.02, 0.55, undefined, false);
      for (const sx of [-1, 1]) s.iget("wglass", unitBox, winGlassMat, sx * (len / 2 - 0.05), 1.25, 0.05, 0, 0, 0, 0.02, 0.5, 0.55, undefined, false);
      s.ibox(chromeMat, len - 0.1, 0.02, 0.02, 0, 1.5, 0.32);
      s.ibox(backlitMat, len - 0.2, 0.015, 0.02, 0, 1.49, 0.1);
      for (const yy of [1.03, 1.27]) {
        s.ibox(chromeMat, len - 0.2, 0.01, 0.4, 0, yy, 0.05);
        for (let px = -len / 2 + 0.2; px < len / 2 - 0.15; px += 0.17) {
          const k = Math.floor(vrand() * 4);
          if (k === 0) s.iget("torus", torusGeo, pastryMat, px, yy + 0.04, 0.05, 0, Math.PI / 2, vrand(), 0.06, 0.06, 0.09); // croissant-ish
          else if (k === 1) { s.iget("cyl", cylGeo, creamMat, px, yy + 0.05, 0.05, 0, 0, 0, 0.065, 0.08, 0.065, pick([0xf6efe0, 0x6a3a1a, 0xf0c0c8])); s.iget("sphere", sphereGeo, bowMat, px, yy + 0.1, 0.05, 0, 0, 0, 0.018, 0.018, 0.018); }
          else if (k === 2) for (let m = 0; m < 3; m++) s.iget("sphere", sphereGeo, paintMat, px - 0.05 + m * 0.05, yy + 0.025, 0.05, 0, 0, 0, 0.022, 0.016, 0.022, pick([0xf0a0b8, 0xc8e0a0, 0xf8e0a0, 0x9ad0e8, 0x7a4a2a]));
          else s.iget("cyl", cylGeo, pastryMat, px, yy + 0.03, 0.05, 0, 0, 0, 0.07, 0.04, 0.07, pick([0xd89a4a, 0xc88038, 0xe8b060]));
        }
      }
      s.collider(0, 0, len / 2 + 0.05, 0.45, -0.5, 1.5);
    };
    const espressoBar = (f, x, z, ry, len = 3.2) => { // back counter: twin-group espresso machine, grinders, cups, menu boards
      const s = f.sub(x, 0, z, ry);
      s.box(panelMat, len, 0.92, 0.65, 0, 0.46, 0.32, 0, 0, 0, 0xffffff);
      s.box(stoneMat, len + 0.05, 0.05, 0.7, 0, 0.945, 0.32, 0, 0, 0, 0x2a2826);
      s.ibox(chromeMat, 0.9, 0.48, 0.5, -0.4, 1.21, 0.3); s.ibox(paintMat, 0.92, 0.08, 0.52, -0.4, 1.49, 0.3, 0x8a1a14);
      for (const gx of [-0.62, -0.18]) { s.iget("cyl", cylGeo, chromeMat, gx, 1.07, 0.6, 0, 0, 0, 0.045, 0.08, 0.045); s.ibox(ironMat, 0.03, 0.03, 0.16, gx, 1.03, 0.7); s.iget("cyl", cylGeo, ceramicMat, gx, 0.995, 0.62, 0, 0, 0, 0.035, 0.06, 0.035); }
      for (let i = 0; i < 8; i++) s.iget("cyl", cylGeo, ceramicMat, -0.75 + (i % 4) * 0.12, 1.56 + Math.floor(i / 4) * 0.07, 0.3, 0, 0, 0, 0.04, 0.06, 0.04);
      for (const gx of [0.45, 0.8]) { s.ibox(ironMat, 0.2, 0.3, 0.25, gx, 1.12, 0.3); s.iget("cone", coneGeo, crystalMat, gx, 1.42, 0.3, Math.PI, 0, 0, 0.1, 0.25, 0.1, undefined, false); }
      s.ibox(chromeMat, 0.35, 0.18, 0.3, 1.25, 1.06, 0.3);
      for (const [mx, w2] of [[-0.6, 1.3], [0.85, 1.1]]) { s.ibox(darkWoodMat, w2 + 0.1, 0.9, 0.04, mx, 2.25, 0.02); s.ibox(paintMat, w2, 0.8, 0.01, mx, 2.25, 0.045, 0x1c1e1c); for (let l = 0; l < 6; l++) s.ibox(paintMat, w2 * (0.5 + vrand() * 0.4), 0.03, 0.005, mx - 0.05, 2.5 - l * 0.1, 0.052, 0xe8e2d0); }
      s.collider(0, 0.32, len / 2, 0.35, -0.5, 1.2);
    };
    const bootWall = (f, x, z, ry, len = 4.2) => { // stepped boot display: every buckle shell a different colour
      const s = f.sub(x, 0, z, ry);
      s.box(panelMat, len, 2.5, 0.08, 0, 1.25, 0.04, 0, 0, 0, 0xffffff);
      for (let r = 0; r < 4; r++) {
        const yy = 0.45 + r * 0.5;
        s.ibox(goldMat, len - 0.2, 0.025, 0.3, 0, yy, 0.2);
        s.ibox(backlitMat, len - 0.3, 0.01, 0.02, 0, yy - 0.02, 0.33);
        for (let bx = -len / 2 + 0.35; bx < len / 2 - 0.3; bx += 0.42) {
          const c = pick([0x111111, 0xf2f2f2, 0x1f6fd1, 0xd02a2a, 0xffb000, 0x2a8a5a, 0x7a3aa0, 0xff5a1f]);
          s.ibox(paintMat, 0.11, 0.13, 0.27, bx, yy + 0.08, 0.2, c); s.ibox(paintMat, 0.11, 0.17, 0.14, bx, yy + 0.23, 0.15, c, 0, 0.18);
          for (let k = 0; k < 3; k++) s.ibox(chromeMat, 0.115, 0.012, 0.03, bx, yy + 0.12 + k * 0.07, 0.28 - k * 0.05);
        }
      }
      s.collider(0, 0.15, len / 2, 0.25, -0.5, 2.5);
    };
    const goggleCase = (f, x, z, ry) => { // glass-topped display table of goggles + helmets on stands
      const s = f.sub(x, 0, z, ry);
      s.box(timberMat, 2.2, 0.85, 1.0, 0, 0.425, 0, 0, 0, 0, 0x8a6a50);
      s.iget("wglass", unitBox, winGlassMat, 0, 1.0, 0, 0, 0, 0, 2.1, 0.3, 0.9, undefined, false);
      for (let i = 0; i < 10; i++) { const gx = -0.85 + (i % 5) * 0.42, gz = i < 5 ? -0.2 : 0.2; s.iget("sphere", sphereGeo, paintMat, gx, 0.9, gz, 0, 0, 0, 0.11, 0.04, 0.06, pick([0xff8a1a, 0x3a9aff, 0xffd400, 0xd0206a, 0x2ad0a0, 0x9a6aff])); s.ibox(paintMat, 0.2, 0.012, 0.02, gx, 0.9, gz + 0.06, 0x111111); }
      for (const sx of [-0.8, 0.8]) { s.iget("cyl", cylGeo, chromeMat, sx, 1.08, -0.3, 0, 0, 0, 0.02, 0.16, 0.02); s.iget("sphere", sphereGeo, ceramicMat, sx, 1.24, -0.3, 0, 0, 0, 0.1, 0.12, 0.1); s.iget("helmet", helmetGeo, paintMat, sx, 1.26, -0.3, vrand() * 6, 0, 0, 0.13, 0.14, 0.15, pick([0x111111, 0xf2f2f2, 0xd02a2a, 0x1f6fd1])); s.ibox(paintMat, 0.2, 0.05, 0.04, sx, 1.27, -0.18, pick([0xff8a1a, 0x3a9aff, 0xffd400])); }
      s.collider(0, 0, 1.15, 0.55, -0.5, 1.2);
    };
    const fittingStation = (f, x, z, ry) => { // boot-fitting bench, fitter's stool, foot scanner, shoehorn
      const s = f.sub(x, 0, z, ry);
      benchWood(s, 0, 0, 0, 2.2);
      s.ibox(darkWoodMat, 0.4, 0.4, 0.4, 0, 0.2, 0.75); s.ibox(leatherMat, 0.36, 0.06, 0.36, 0, 0.43, 0.75, 0x5a3220);
      s.ibox(ironMat, 0.5, 0.06, 0.4, -0.7, 0.03, 0.55); s.ibox(screenMat, 0.38, 0.01, 0.3, -0.7, 0.065, 0.55);
      for (const o of [-0.08, 0.08]) { s.ibox(paintMat, 0.11, 0.13, 0.27, 0.6 + o, 0.08, 0.5, 0xf2f2f2); s.ibox(paintMat, 0.11, 0.17, 0.14, 0.6 + o, 0.22, 0.45, 0xf2f2f2, 0, 0.18); }
      s.ibox(paintMat, 0.3, 0.12, 0.2, -0.4, 0.06, 0.45, 0xd0c8b8);
    };
    const checkout = (f, x, z, ry) => {
      const s = f.sub(x, 0, z, ry);
      s.box(timberMat, 2.4, 1.0, 0.7, 0, 0.5, 0, 0, 0, 0, 0x8a6a50);
      s.box(stoneMat, 2.5, 0.05, 0.8, 0, 1.025, 0, 0, 0, 0, 0x3a3836);
      s.ibox(ironMat, 0.4, 0.28, 0.03, 0.5, 1.22, -0.1, undefined, 0, -0.2); s.iget("screen", paneGeo, screenMat, 0.5, 1.22, -0.12, Math.PI, 0.2, 0, 0.36, 0.24, 1, undefined, false);
      for (let i = 0; i < 4; i++) s.ibox(paintMat, 0.06, 0.18, 0.12, -0.8 + i * 0.09, 1.14, 0.1, pick([0x1f6fd1, 0xd02a2a, 0x111111, 0xffb000]));
      s.collider(0, 0, 1.25, 0.4, -0.5, 1.1);
    };
    const hostStand = (f, x, z, ry) => {
      const s = f.sub(x, 0, z, ry);
      s.box(timberMat, 0.7, 1.1, 0.5, 0, 0.55, 0, 0, 0, 0, 0x6a4a30);
      s.ibox(darkWoodMat, 0.8, 0.05, 0.55, 0, 1.12, 0, undefined, 0, -0.15);
      s.ibox(paintMat, 0.3, 0.02, 0.4, 0.05, 1.15, 0, 0x7a1e22, 0, -0.15);
      tableLamp(s, -0.2, 0); // small brass lamp on the stand
      s.collider(0, 0, 0.4, 0.3, -0.5, 1.2);
    };
    const sconce = (f, x, y, z, ry) => { const nx = Math.sin(ry) * 0.12, nz = Math.cos(ry) * 0.12; f.ibox(goldMat, 0.12, 0.25, 0.06, x, y, z, undefined, ry); f.iget("cone", coneGeo, shadeMat, x + nx, y + 0.12, z + nz, 0, Math.PI, 0, 0.13, 0.2, 0.13, undefined, false); const w = f.world(x + nx * 1.4, y + 0.1, z + nz * 1.4); addGlow(w.x, w.y, w.z, 1.1); };


    /* =================== GRAND HOTEL — walk-in lobby, switchback stair, four guest suites (built in the same world as the shell) =================== */
    const bed = (f, x, z, ry) => { // king bed, head toward local -z
      const s = f.sub(x, 0, z, ry), col = pick([0x7a1e22, 0x1e3a5a, 0x2a4a3a, 0x8a6a3a]);
      s.ibox(darkWoodMat, 2.1, 0.32, 2.2, 0, 0.16, 0);
      s.ibox(fabricMat, 1.96, 0.26, 2.08, 0, 0.45, 0.02, 0xf2eee6);
      s.ibox(darkWoodMat, 2.2, 1.35, 0.14, 0, 0.68, -1.12);
      s.ibox(leatherMat, 2.0, 0.9, 0.08, 0, 0.78, -1.03, 0x6a4a32);
      for (const sx of [-0.52, 0.52]) { s.ibox(fabricMat, 0.8, 0.14, 0.45, sx, 0.64, -0.78, 0xf8f6f0, 0, -0.15); s.ibox(fabricMat, 0.5, 0.12, 0.3, sx, 0.74, -0.64, col, 0, -0.25); }
      s.ibox(fabricMat, 2.0, 0.07, 1.1, 0, 0.6, 0.12, col);
      s.ibox(blanketMat, 2.02, 0.05, 0.7, 0, 0.65, 0.7);
      s.collider(0, 0, 1.15, 1.2, -0.5, 0.95);
    };
    const nightstand = (f, x, z) => {
      f.ibox(darkWoodMat, 0.5, 0.55, 0.42, x, 0.275, z);
      f.iget("cyl", cylGeo, goldMat, x, 0.7, z, 0, 0, 0, 0.03, 0.26, 0.03);
      f.iget("cone", coneGeo, shadeMat, x, 0.95, z, 0, 0, 0, 0.17, 0.22, 0.17, undefined, false);
      const w = f.world(x, 0.95, z); addGlow(w.x, w.y, w.z, 0.8);
      f.collider(x, z, 0.26, 0.22, -0.5, 0.6);
    };
    const runnerMat = plain(0x7a1420, 0.92, 0, { polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 }), octaGeo = new THREE.OctahedronGeometry(1, 0), ringGeo = new THREE.TorusGeometry(1, 0.05, 6, 20);
    const dropMat = plain(0xfff1d0, 0.05, 0, { transparent: true, opacity: 0.6, depthWrite: false, envMapIntensity: 2.4, emissive: new THREE.Color(0xffcf8a), emissiveIntensity: 0.6 });
    const LIME = 0xe8dcc4, RIVER = [0x8e8472, 0x7e7464, 0x9a9080, 0x72685c, 0x867c6a, 0x655c50];
    // flat floor covering with its own height so overlapping rugs never fight each other
    const rugY = (f, x, z, w, d, ry, m, y) => f.iget("rug" + m.uuid, paneGeo, m, x, y + 0.02, z, ry, -Math.PI / 2, 0, w, d, 1, undefined, false);
    // beam / rail between two 3D points (one axis of travel in plan, any slope)
    const slopeBox = (f, mat, x0, y0, z0, x1, y1, z1, th, tall, color) => {
      const dx = x1 - x0, dz = z1 - z0, dy = y1 - y0, len = Math.hypot(dx, dy, dz), hz = Math.hypot(dx, dz);
      f.ibox(mat, len, tall, th, (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2, color, Math.atan2(-dz, dx), 0, Math.atan2(dy, hz));
    };
    /* ---- architectural railings: heavy timber handrail, dark-bronze stanchions on flush base plates, tempered-glass infill (no shadow), solid collision ---- */
    const railGlassMat = plain(0xcfe6ec, 0.04, 0.1, { transparent: true, opacity: 0.2, depthWrite: false, envMapIntensity: 2.2 });
    const bronzeDark = plain(0x3a2a1c, 0.4, 0.9), brushedBronze = plain(0x8a6238, 0.36, 0.95);
    const ledMat = plain(0xfff4e0, 0.4, 0, { emissive: new THREE.Color(0xffe6bc), emissiveIntensity: 2.4 });
    const frostMat = plain(0xe8f0f2, 0.75, 0, { transparent: true, opacity: 0.62, depthWrite: false, envMapIntensity: 0.6 });
    const railPost = (F, x, y, z) => { // stanchion with a flush base plate, collar and cap
      F.ibox(bronzeDark, 0.15, 0.02, 0.15, x, y + 0.01, z); F.ibox(bronzeDark, 0.075, 0.07, 0.075, x, y + 0.055, z);
      F.ibox(bronzeDark, 0.052, 1.0, 0.052, x, y + 0.52, z); F.iget("sph", sphereGeo, bronzeDark, x, y + 1.03, z, 0, 0, 0, 0.034, 0.034, 0.034, undefined, false);
    };
    // ornate wrought-iron + carved-wood balustrade on a level line (axis aligned); collides like a wall
    const ornRail = (F, x0, z0, x1, z1, y = 0, nocol = false) => {
      const len = Math.hypot(x1 - x0, z1 - z0); if (len < 0.2) return;
      const ry = Math.atan2(-(z1 - z0), x1 - x0), cx = (x0 + x1) / 2, cz = (z0 + z1) / 2, ux = (x1 - x0) / len, uz = (z1 - z0) / len;
      F.ibox(darkWoodMat, len, 0.12, 0.22, cx, y + 1.08, cz, 0x4a2c18, ry);
      F.ibox(goldMat, len, 0.02, 0.1, cx, y + 1.15, cz, undefined, ry);
      F.ibox(darkWoodMat, len, 0.1, 0.14, cx, y + 0.1, cz, 0x3a2414, ry);
      F.ibox(ironMat, len, 0.03, 0.03, cx, y + 0.95, cz, undefined, ry);
      const nb = Math.max(2, Math.round(len / 0.15));
      for (let k = 0; k <= nb; k++) { const t = k / nb; F.ibox(ironMat, 0.022, 0.86, 0.022, x0 + (x1 - x0) * t, y + 0.52, z0 + (z1 - z0) * t); }
      const nr = Math.max(1, Math.round(len / 0.45));
      for (let k = 0; k < nr; k++) { const t = (k + 0.5) / nr, px = x0 + (x1 - x0) * t, pz = z0 + (z1 - z0) * t; F.iget("ring", ringGeo, k % 2 ? goldMat : ironMat, px, y + 0.55, pz, ry, 0, 0, 0.13, 0.13, 0.13, undefined, false); F.iget("ring", ringGeo, ironMat, px, y + 0.55, pz, ry, 0, 0, 0.07, 0.07, 0.07, undefined, false); }
      const np = Math.max(1, Math.round(len / 2.2));
      for (let k = 0; k <= np; k++) { const t = k / np, px = x0 + (x1 - x0) * t, pz = z0 + (z1 - z0) * t; F.ibox(darkWoodMat, 0.17, 1.22, 0.17, px, y + 0.61, pz, 0x4a2c18); F.iget("sph", sphereGeo, goldMat, px, y + 1.3, pz, 0, 0, 0, 0.085, 0.085, 0.085, undefined, false); }
      if (!nocol) { if (Math.abs(ux) > Math.abs(uz)) F.collider(cx, cz, len / 2 + 0.05, 0.1, y - 0.1, y + 1.15); else F.collider(cx, cz, 0.1, len / 2 + 0.05, y - 0.1, y + 1.15); }
    };
    // sloped balustrade along a flight (absolute y in frame f); stone = carved limestone balusters
    const flightRail = (f, x0, y0, z0, x1, y1, z1, stone) => {
      const len = Math.hypot(x1 - x0, z1 - z0), n = Math.max(2, Math.round(len / 0.3));
      slopeBox(f, stone ? stoneMat : darkWoodMat, x0, y0 + 1.0, z0, x1, y1 + 1.0, z1, 0.2, 0.1, stone ? LIME : 0x4a2c18);
      slopeBox(f, goldMat, x0, y0 + 1.06, z0, x1, y1 + 1.06, z1, 0.08, 0.02);
      for (let k = 0; k <= n; k++) {
        const t = k / n, x = x0 + (x1 - x0) * t, z = z0 + (z1 - z0) * t, y = y0 + (y1 - y0) * t;
        if (stone) { f.iget("bal", cylGeo, stoneMat, x, y + 0.48, z, 0, 0, 0, 0.055, 0.92, 0.055, LIME); f.iget("bal", cylGeo, stoneMat, x, y + 0.7, z, 0, 0, 0, 0.085, 0.1, 0.085, LIME); }
        else f.ibox(ironMat, 0.022, 0.9, 0.022, x, y + 0.5, z);
      }
      const cx = (x0 + x1) / 2, cz = (z0 + z1) / 2, lo = Math.min(y0, y1), hi = Math.max(y0, y1);
      if (Math.abs(x1 - x0) > Math.abs(z1 - z0)) f.collider(cx, cz, Math.abs(x1 - x0) / 2 + 0.05, 0.1, lo - 0.3, hi + 1.1); else f.collider(cx, cz, 0.1, Math.abs(z1 - z0) / 2 + 0.05, lo - 0.3, hi + 1.1);
    };
    const archRail = ornRail;
    // tiered wrought-iron chandelier with warm crystal drops, hung on a long chain from the ridge
    const tierChandelier = (f, x, z, yTop, yBot, R) => {
      const ys = [yBot + 1.6, yBot + 0.8, yBot], rs = [R, R * 0.7, R * 0.42];
      f.iget("cyl", cylGeo, ironMat, x, (yTop + ys[0] + 0.7) / 2, z, 0, 0, 0, 0.035, yTop - ys[0] - 0.7, 0.035, undefined, false);
      for (let t = 0; t < 3; t++) {
        const y = ys[t], r = rs[t];
        f.geo(ironMat, new THREE.TorusGeometry(r, 0.055, 6, 32).rotateX(Math.PI / 2), x, y, z);
        f.geo(goldMat, new THREE.TorusGeometry(r * 0.96, 0.018, 4, 32).rotateX(Math.PI / 2), x, y + 0.09, z);
        const nc = Math.round(8 + r * 4);
        for (let k = 0; k < nc; k++) {
          const a = (k / nc) * Math.PI * 2, cx = x + Math.cos(a) * r, cz = z + Math.sin(a) * r;
          f.iget("cyl", cylGeo, candleMat, cx, y + 0.18, cz, 0, 0, 0, 0.028, 0.2, 0.028, undefined, false);
          f.iget("sph", sphereGeo, shadeMat, cx, y + 0.3, cz, 0, 0, 0, 0.035, 0.05, 0.035, undefined, false);
          if (k % 2 === 0) for (let j = 0; j < 2; j++) f.iget("crys", octaGeo, dropMat, cx + (Math.random() - 0.5) * 0.05, y - 0.16 - j * 0.2 - (k % 4) * 0.04, cz, 0, 0, 0, 0.032, 0.085, 0.032, undefined, false);
        }
        for (let k = 0; k < 4; k++) { const a = (k / 4) * Math.PI * 2 + 0.4; slopeBox(f, ironMat, x + Math.cos(a) * r, y, z + Math.sin(a) * r, x, t < 2 ? ys[t + 1] + 0.2 + (t === 0 ? 0.8 : 0.4) : y + 0.7, z, 0.025, 0.025); }
        if (t < 2) f.iget("cyl", cylGeo, ironMat, x, (y + ys[t + 1]) / 2 + 0.1, z, 0, 0, 0, 0.03, y - ys[t + 1], 0.03, undefined, false);
      }
      f.iget("sph", sphereGeo, dropMat, x, yBot - 0.35, z, 0, 0, 0, 0.2, 0.26, 0.2, undefined, false);
      f.iget("crys", octaGeo, dropMat, x, yBot - 0.75, z, 0, 0, 0, 0.1, 0.32, 0.1, undefined, false);
      f.iget("cyl", cylGeo, goldMat, x, yBot - 0.05, z, 0, 0, 0, 0.09, 0.1, 0.09, undefined, false);
      const w1 = f.world(x, ys[0] + 0.2, z), w2 = f.world(x, ys[1] + 0.2, z), w3 = f.world(x, yBot, z);
      addGlow(w1.x, w1.y, w1.z, R * 3.4); addGlow(w2.x, w2.y, w2.z, R * 2.6); addGlow(w3.x, w3.y, w3.z, R * 1.8);
      addSpot(f, x, ys[1], z, 34, 30, 0);
    };
    const BATHS = []; // every 3-zone en-suite built (audit / debug)
    let leafMatC = null; const leafMat2 = () => leafMatC || (leafMatC = plain(0x3f6a3a, 0.8));
    const roundTub = (w, l) => { const sh = new THREE.Shape(), r = w / 2, hl = l / 2 - r; sh.moveTo(-r, -hl); sh.lineTo(-r, hl); sh.absarc(0, hl, r, Math.PI, 0, true); sh.lineTo(r, -hl); sh.absarc(0, -hl, r, 0, -Math.PI, true); return sh; };
    const bathroom2 = (F, X, R) => { // 3-zone spa en-suite (west coords, mirrored by X) under a 3.0 m ceiling:
      // Zone 1 entry + floating double vanity (east, through the bedroom door) | Zone 2 enclosed water closet (north-east, frosted [E] door) | Zone 3 wet spa (west strip under the window: soaking tub + walk-in rain shower)
      const x0 = -27.6, x1 = -20.625, z0 = -11.6, z1 = -1.725, W = x1 - x0, D = z1 - z0, cx = (x0 + x1) / 2, cz = (z0 + z1) / 2, CH = 3.0;
      const PAX = -24.9, PBZ = -4.3, PCX = -22.3, PT = 0.12, ht = PT / 2;          // partition lines: A (zone 1 | spa strip), B (zone 1 | shower + WC), C (shower | WC)
      const SPA0 = -6.35, SPA1 = -5.1, WCD0 = -21.86, WCD1 = -21.06, VX = -22.75;   // spa archway on A, WC door on B, vanity centre
      const wy = (lx, ly, lz) => F.world(X(lx), ly, lz);
      const gx = (a, b) => [Math.min(X(a), X(b)), Math.max(X(a), X(b))];
      const slab = (mat, ax0, ax1, ay0, ay1, az0, az1, tint) => { if (ax1 - ax0 < 0.005 || ay1 - ay0 < 0.005 || az1 - az0 < 0.005) return; F.box(mat, ax1 - ax0, ay1 - ay0, az1 - az0, X((ax0 + ax1) / 2), (ay0 + ay1) / 2, (az0 + az1) / 2, 0, 0, 0, tint); };
      const islab = (mat, ax0, ax1, ay0, ay1, az0, az1, tint) => { if (ax1 - ax0 < 0.005 || ay1 - ay0 < 0.005 || az1 - az0 < 0.005) return; F.ibox(mat, ax1 - ax0, ay1 - ay0, az1 - az0, X((ax0 + ax1) / 2), (ay0 + ay1) / 2, (az0 + az1) / 2, tint); };
      const colBox = (ax0, ax1, az0, az1, y1) => F.collider(X((ax0 + ax1) / 2), (az0 + az1) / 2, (ax1 - ax0) / 2, (az1 - az0) / 2, -0.5, y1);
      const TILE = 0xa89c86, TILE_D = 0x8e8270, SLATE = 0x3a3d40;
      // ---- limestone floor + 3.0 m plaster ceiling (the room's upper 1.2 m becomes a hidden plenum) ----
      F.iget("tile", paneGeo, tilesMat, X(cx), 0.012, cz, 0, -Math.PI / 2, 0, W, D, 1, 0x76694f, false);
      islab(stuccoMat, x0, x1, CH, CH + 0.05, z0, z1, 0xf2ebe0);
      // ---- outer-wall finishes: stone wainscot (ledge + bronze cap) where the wall is plain, full-height tile behind the vanity and inside the WC ----
      const wain = (axis, face, dir, a, b, h, tint = TILE) => {
        const len = b - a, mid = (a + b) / 2; if (len < 0.05) return;
        if (axis === "x") { F.box(tilesMat, len, h, 0.03, X(mid), h / 2, face + dir * 0.015, 0, 0, 0, tint); if (h < 2) { F.ibox(stoneMat, len, 0.025, 0.075, X(mid), h + 0.0125, face + dir * 0.037, 0xf0ece4); F.ibox(brushedBronze, len, 0.012, 0.02, X(mid), h + 0.031, face + dir * 0.02); } }
        else { F.box(tilesMat, 0.03, h, len, X(face + dir * 0.015), h / 2, mid, 0, 0, 0, tint); if (h < 2) { F.ibox(stoneMat, 0.075, 0.025, len, X(face + dir * 0.037), h + 0.0125, mid, 0xf0ece4); F.ibox(brushedBronze, 0.02, 0.012, len, X(face + dir * 0.02), h + 0.031, mid); } }
      };
      wain("z", x0, 1, z0, z1, 1.15);                                                    // west wall under the tub window
      wain("x", z0, 1, x0, PAX - ht, 1.15);                                              // south wall, spa strip
      wain("x", z0, 1, PAX + ht, x1, CH, TILE_D);                                        // south wall, full-height feature tile behind the vanity
      wain("z", x1, -1, z0, -6.8 - 0.62, 1.15); wain("z", x1, -1, -6.8 + 0.62, PBZ - ht, 1.15); // east wall around the bedroom door
      wain("z", x1, -1, PBZ + ht, z1, CH);                                               // east wall inside the WC
      wain("x", z1, -1, x0, PAX, 1.15);                                                  // north wall, spa strip (the old living-room door is closed off)
      // ---- full-height tiled partitions (0 to 3.0 m), bronze jamb edges, 2D colliders ----
      // A: x = -24.9 from the south wall to line B, archway into the spa strip
      for (const [a, b] of [[z0, SPA0], [SPA1, PBZ - ht]]) { slab(tilesMat, PAX - ht, PAX + ht, 0, CH, a, b, TILE); colBox(PAX - ht, PAX + ht, a, b, CH); }
      slab(tilesMat, PAX - ht, PAX + ht, 2.25, CH, SPA0, SPA1, TILE);                      // header over the archway
      for (const zz of [SPA0, SPA1]) islab(brushedBronze, PAX - ht - 0.006, PAX + ht + 0.006, 0, 2.25, zz - 0.012, zz + 0.012);
      islab(brushedBronze, PAX - ht - 0.006, PAX + ht + 0.006, 2.238, 2.262, SPA0, SPA1);
      islab(stoneMat, PAX - ht, PAX + ht, 0.012, 0.03, SPA0, SPA1, 0xd8d0c0);             // stone threshold
      // B: z = -4.3 from A to the east wall; solid behind the shower, frosted [E] door into the WC
      for (const [a, b] of [[PAX - ht, WCD0], [WCD1, x1]]) { slab(tilesMat, a, b, 0, CH, PBZ - ht, PBZ + ht, TILE); colBox(a, b, PBZ - ht, PBZ + ht, CH); }
      slab(tilesMat, WCD0, WCD1, 2.12, CH, PBZ - ht, PBZ + ht, TILE);
      for (const xx of [WCD0, WCD1]) islab(brushedBronze, xx - 0.012, xx + 0.012, 0, 2.12, PBZ - ht - 0.006, PBZ + ht + 0.006);
      { const [u0, u1] = gx(WCD0 + 0.01, WCD1 - 0.01); makeDoor(F, "x", PBZ, u0, u1, 0, 2.12, 1, PT, "frost"); }
      // C: x = -22.3 from line B to the north wall (shower | WC)
      slab(tilesMat, PCX - ht, PCX + ht, 0, CH, PBZ + ht, z1, TILE); colBox(PCX - ht, PCX + ht, PBZ + ht, z1, CH);
      // ---- recessed-niche false walls (a real 0.12-0.16 m recess, lit from the top) ----
      const nicheWall = (ax0, ax1, zf, depth, n0, n1, ny0, ny1, tint, shelves) => { // a wall built out from the north face (z1) to zf, with a niche n0..n1 x ny0..ny1
        slab(tilesMat, ax0, n0, 0, CH, zf, z1, tint); slab(tilesMat, n1, ax1, 0, CH, zf, z1, tint);
        slab(tilesMat, n0, n1, 0, ny0, zf, z1, tint); slab(tilesMat, n0, n1, ny1, CH, zf, z1, tint);
        islab(tilesMat, n0, n1, ny0, ny1, z1 - 0.03, z1, 0x6a6050);                     // niche back, darker
        islab(brushedBronze, n0, n1, ny0, ny0 + 0.014, zf - 0.002, zf + depth - 0.03);  // sill
        islab(ledMat, n0 + 0.02, n1 - 0.02, ny1 - 0.014, ny1 - 0.002, zf + 0.02, zf + 0.05); // LED strip in the niche head
        for (const sy of shelves) islab(darkWoodMat, n0, n1, sy - 0.012, sy + 0.012, zf + 0.005, z1 - 0.03, 0x4a2e1c);
        const w = wy((n0 + n1) / 2, (ny0 + ny1) / 2, zf + 0.06); addGlow(w.x, w.y, w.z, 0.9);
      };
      // ======== ZONE 3a: walk-in glass rain shower (x -24.9..-22.36, z -4.24..-1.725) ========
      const SH0 = PAX, SH1 = PCX - ht, SHZ0 = PBZ + ht, SHF = z1 - 0.15;                // SHF: face of the 0.15 m tiled feature wall
      nicheWall(SH0 + 0.02, SH1, SHF, 0.15, -23.95, -23.25, 1.12, 1.52, 0x9a8e78, []);
      islab(stoneMat, SH0 + 0.04, SH1, 0.012, 0.04, SHZ0, SHF, SLATE);                    // slate floor pan
      islab(stoneMat, SH0 - 0.04, SH0 + 0.04, 0.012, 0.07, SHZ0, z1, 0xb8ac98);           // threshold curb under the glass
      islab(chromeMat, SH0 + 0.1, SH0 + 0.16, 0.04, 0.046, SHZ0 + 0.15, SHF - 0.15);     // linear drain along the glass
      // niche contents: three bottles + a folded wash cloth on the sill
      for (const [bx, bh, bt] of [[-23.8, 0.17, 0xd8d0c0], [-23.65, 0.13, 0x3a5a4a], [-23.5, 0.15, 0x8a6a4a]]) F.iget("cyl", cylGeo, paintMat, X(bx), 1.134 + bh / 2, z1 - 0.09, 0, 0, 0, 0.03, bh, 0.03, bt, false);
      islab(fabricMat, -23.42, -23.27, 1.134, 1.17, z1 - 0.13, z1 - 0.05, 0xf6f2ea);
      // ceiling-height rainfall head (face at 2.15 m) on a bronze arm, thermostatic valve + handheld wand on a slide bar
      const RZ = -3.0;
      islab(brushedBronze, -23.66, -23.6, 2.28, 2.34, RZ, SHF);                            // arm
      islab(brushedBronze, -23.68, -23.58, 2.2, 2.34, SHF - 0.02, SHF);                    // wall flange
      islab(brushedBronze, -23.65, -23.61, 2.17, 2.31, RZ - 0.02, RZ + 0.02);              // drop
      islab(brushedBronze, -23.83, -23.43, 2.15, 2.17, RZ - 0.2, RZ + 0.2);                // 400 mm square head (face 2.15 m)
      islab(chromeMat, -23.81, -23.45, 2.148, 2.152, RZ - 0.18, RZ + 0.18);
      islab(brushedBronze, SH1 - 0.03, SH1, 0.95, 2.0, -3.02, -2.98);                      // slide bar on partition C
      islab(brushedBronze, SH1 - 0.06, SH1 - 0.01, 1.6, 1.66, -3.04, -2.96);              // wand holder
      F.iget("cyl", cylGeo, brushedBronze, X(SH1 - 0.09), 1.66, -3.0, 0, 0, 0, 0.026, 0.24, 0.026);  // handheld wand
      F.iget("cyl", cylGeo, chromeMat, X(SH1 - 0.09), 1.79, -3.0, 0, 0, 0, 0.045, 0.02, 0.045, undefined, false);
      F.iget("cyl", cylGeo, brushedBronze, X(SH1 - 0.03), 1.1, -3.6, 0, 0, Math.PI / 2, 0.075, 0.04, 0.075, undefined, false); // valve trim
      islab(brushedBronze, SH1 - 0.07, SH1 - 0.03, 1.08, 1.12, -3.7, -3.5);
      // frameless 2.4 m tempered glass on line A: fixed panel, hinged door standing open into the spa strip, return panel
      const glassPane = (ax, az, bx, bz, y0, y1) => { const dx = X(bx) - X(ax), dz = bz - az, L = Math.hypot(dx, dz); F.iget("gpane", unitBox, glassDoorMat, (X(ax) + X(bx)) / 2, (y0 + y1) / 2, (az + bz) / 2, Math.atan2(-dz, dx), 0, 0, L, y1 - y0, 0.012, undefined, false); };
      glassPane(SH0, SHZ0 + 0.02, SH0, -3.15, 0.07, 2.47); glassPane(SH0, -2.24, SH0, z1 - 0.02, 0.07, 2.47);
      const HZ = -3.12, ANG = 1.0, DL = 0.86, ex = SH0 - Math.sin(ANG) * DL, ez = HZ + Math.cos(ANG) * DL; // open ~57 degrees
      glassPane(SH0, HZ, ex, ez, 0.08, 2.46);
      for (const hy of [0.35, 1.2, 2.1]) F.iget("cyl", cylGeo, brushedBronze, X(SH0), hy, HZ, 0, 0, 0, 0.03, 0.08, 0.03);
      for (const hy of [0.35, 2.1]) F.iget("cyl", cylGeo, brushedBronze, X(SH0), hy, -2.22, 0, 0, 0, 0.025, 0.06, 0.025);
      F.iget("cyl", cylGeo, brushedBronze, X(SH0 + (ex - SH0) * 0.9), 1.05, HZ + (ez - HZ) * 0.9, 0, 0, 0, 0.014, 0.5, 0.014);   // pull bar
      colBox(SH0 - 0.05, SH0 + 0.05, SHZ0, -3.15, 2.5); colBox(SH0 - 0.05, SH0 + 0.05, -2.24, z1, 2.5);
      // ======== ZONE 2: enclosed water closet (x -22.24..-20.625, z -4.24..-1.725) ========
      const WC0 = PCX + ht, WCF = z1 - 0.2;                                                 // 0.2 m in-wall cistern / plumbing wall with a recessed shelf niche
      nicheWall(WC0, x1, WCF, 0.2, -21.88, -21.02, 1.25, 2.05, TILE, [1.52, 1.79]);
      const TX = -21.45, TZ = WCF - 0.3;
      F.iget("cyl", cylGeo, ceramicMat, X(TX), 0.3, TZ, 0, 0, 0, 0.18, 0.24, 0.28);       // wall-hung bowl (0.18..0.42)
      islab(ceramicMat, TX - 0.17, TX + 0.17, 0.2, 0.42, TZ + 0.05, WCF, 0xfbfbf8);       // bowl back meeting the wall
      F.iget("cyl", cylGeo, ceramicMat, X(TX), 0.435, TZ - 0.01, 0, 0, 0, 0.185, 0.03, 0.29, 0xf2eee8);     // seat: top at 0.45 m
      F.iget("cyl", cylGeo, ceramicMat, X(TX), 0.458, TZ - 0.01, 0, 0, 0, 0.18, 0.016, 0.28, 0xf8f6f2);     // lid
      islab(brushedBronze, TX - 0.12, TX + 0.12, 0.92, 1.08, WCF - 0.012, WCF);           // flush plate
      islab(chromeMat, TX - 0.05, TX - 0.01, 0.98, 1.02, WCF - 0.016, WCF - 0.012); islab(chromeMat, TX + 0.01, TX + 0.07, 0.98, 1.02, WCF - 0.016, WCF - 0.012);
      // niche contents: rolled towels, spare rolls, a small plant
      for (let k = 0; k < 3; k++) F.iget("cyl", cylGeo, fabricMat, X(-21.75 + k * 0.13), 1.31, z1 - 0.12, 0, 0, Math.PI / 2, 0.055, 0.2, 0.055, 0xf6f2ea, false);
      for (let k = 0; k < 2; k++) F.iget("cyl", cylGeo, fabricMat, X(-21.3 + k * 0.13), 1.588, z1 - 0.1, 0, 0, 0, 0.055, 0.11, 0.055, 0xfaf8f4, false);
      F.iget("cyl", cylGeo, ceramicMat, X(-21.6), 1.862, z1 - 0.1, 0, 0, 0, 0.06, 0.12, 0.06); F.iget("sph", sphereGeo, leafMat2(), X(-21.6), 1.98, z1 - 0.1, 0, 0, 0, 0.09, 0.08, 0.09, undefined, false);
      islab(brushedBronze, WC0, WC0 + 0.03, 0.72, 0.76, -2.75, -2.6); F.iget("cyl", cylGeo, fabricMat, X(WC0 + 0.09), 0.68, -2.675, 0, 0, Math.PI / 2, 0.06, 0.11, 0.06, 0xfaf8f4, false); // paper holder
      islab(brushedBronze, x1 - 0.03, x1, 1.45, 1.47, -3.6, -3.3); islab(fabricMat, x1 - 0.06, x1 - 0.03, 1.08, 1.45, -3.58, -3.32, 0xf2eee6); // hand-towel bar + towel
      colBox(TX - 0.2, TX + 0.2, TZ - 0.3, WCF, 0.47);
      // ======== ZONE 1: entry + floating double vanity (0.90 m), backlit mirror 1.2-2.4 m, sconces ========
      const VZ = z0 + 0.03;                                                                // face of the feature tile
      islab(darkWoodMat, VX - 1.5, VX + 1.5, 0.295, 0.855, VZ, VZ + 0.56, 0x4a2e1c);        // floating walnut cabinet
      for (const dx of [-0.76, 0.76]) for (const [dy, hh] of [[0.43, 0.23], [0.7, 0.26]]) {
        islab(darkWoodMat, VX + dx - 0.7, VX + dx + 0.7, dy - hh / 2, dy + hh / 2, VZ + 0.56, VZ + 0.58, 0x5a3822);
        islab(brushedBronze, VX + dx - 0.25, VX + dx + 0.25, dy + hh / 2 - 0.058, dy + hh / 2 - 0.042, VZ + 0.58, VZ + 0.605);
      }
      islab(ledMat, VX - 1.45, VX + 1.45, 0.281, 0.293, VZ + 0.44, VZ + 0.46); { const w = wy(VX, 0.15, VZ + 0.6); addGlow(w.x, w.y, w.z, 1.5); }
      islab(stoneMat, VX - 1.55, VX + 1.55, 0.855, 0.9, VZ, VZ + 0.64, 0xf0ece4);           // stone top: surface at 0.90 m
      islab(stoneMat, VX - 1.55, VX + 1.55, 0.9, 1.04, VZ, VZ + 0.022, 0xf0ece4);           // backsplash
      for (const bx of [VX - 0.75, VX + 0.75]) {
        F.iget("cyl", cylGeo, ceramicMat, X(bx), 0.97, VZ + 0.33, 0, 0, 0, 0.22, 0.14, 0.22);   // vessel sink sits on the stone (0.90..1.04)
        F.iget("cyl", cylGeo, paintMat, X(bx), 1.036, VZ + 0.33, 0, 0, 0, 0.185, 0.004, 0.185, 0x9aa4a8, false);
        F.iget("ring", ringGeo, ceramicMat, X(bx), 1.038, VZ + 0.33, 0, Math.PI / 2, 0, 0.21, 0.21, 0.21, undefined, false);
        F.iget("cyl", cylGeo, brushedBronze, X(bx), 0.9 + 0.18, VZ + 0.1, 0, 0, 0, 0.02, 0.36, 0.02);                   // tall brushed-bronze spout
        islab(brushedBronze, bx - 0.014, bx + 0.014, 1.226, 1.254, VZ + 0.1, VZ + 0.3);
        F.iget("cyl", cylGeo, brushedBronze, X(bx), 0.91, VZ + 0.1, 0, 0, 0, 0.034, 0.02, 0.034);
        islab(brushedBronze, bx + 0.12, bx + 0.15, 0.9, 0.98, VZ + 0.09, VZ + 0.12);                                     // lever
      }
      F.iget("halo", paneGeo, backlitMat, X(VX), 1.8, VZ + 0.006, 0, 0, 0, 2.86, 1.36, 1, undefined, false);           // backlight bloom
      F.iget("mirror", paneGeo, mirrorMat, X(VX), 1.8, VZ + 0.016, 0, 0, 0, 2.6, 1.2, 1, undefined, false);            // mirror 1.2-2.4 m
      for (const dy of [-0.6, 0.6]) islab(ledMat, VX - 1.32, VX + 1.32, 1.8 + dy - 0.014, 1.8 + dy + 0.014, VZ + 0.016, VZ + 0.034);
      for (const dx of [-1.31, 1.31]) islab(ledMat, VX + dx - 0.014, VX + dx + 0.014, 1.2, 2.4, VZ + 0.016, VZ + 0.034);
      { const w = wy(VX, 1.8, VZ + 0.2); addGlow(w.x, w.y, w.z, 2.6); }
      for (const dx of [-1.5, 1.5]) { sconce(F, X(VX + dx), 1.85, VZ + 0.05, 0); const w = wy(VX + dx, 1.9, VZ + 0.25); addGlow(w.x, w.y, w.z, 0.8); }
      for (let k = 0; k < 4; k++) islab(fabricMat, VX + 1.08, VX + 1.42, 0.9 + k * 0.04, 0.94 + k * 0.04, VZ + 0.36, VZ + 0.6, 0xf6f2ea); // folded white hand towels on the stone
      for (const dz of [0.36, 0.5]) F.iget("cyl", cylGeo, fabricMat, X(VX - 1.3), 0.95, VZ + dz, 0, 0, Math.PI / 2, 0.05, 0.3, 0.05, 0xf6f2ea, false); // rolled towels
      colBox(VX - 1.55, VX + 1.55, VZ, VZ + 0.64, 1.0);
      rugY(F, X(VX), -10.25, 2.4, 0.8, 0, rugMats[1], 0.016);
      // heated bronze towel rail with robes on the east wall (between the bedroom door and partition B)
      for (let k = 0; k < 6; k++) F.ibox(brushedBronze, 0.03, 0.025, 0.55, X(-20.72), 0.85 + k * 0.2, -5.4); for (const dz of [-0.3, 0.3]) F.ibox(brushedBronze, 0.03, 1.1, 0.03, X(-20.72), 1.3, -5.4 + dz);
      F.ibox(fabricMat, 0.05, 0.62, 0.46, X(-20.76), 1.35, -5.4, 0xf2eee6); F.ibox(fabricMat, 0.05, 0.4, 0.44, X(-20.76), 0.95, -5.4, 0xe8e2d8);
      plant(F, X(-24.45), -4.72, 0.8);
      // ======== ZONE 3b: spa strip (x -27.6..-24.96): freestanding soaking tub under the window, brass filler, teak mat, robes ========
      const TBX = -26.3, TBZ = -8.2;
      const tubOut = roundTub(0.86, 1.78); tubOut.holes.push(new THREE.Path(roundTub(0.7, 1.62).getPoints(24).reverse()));
      F.geo(ceramicMat, new THREE.ExtrudeGeometry(roundTub(0.58, 1.5), { depth: 0.13, bevelEnabled: false, curveSegments: 14 }).rotateX(-Math.PI / 2), X(TBX), 0.012, TBZ);       // recessed plinth
      F.geo(ceramicMat, new THREE.ExtrudeGeometry(tubOut, { depth: 0.46, bevelEnabled: true, bevelThickness: 0.05, bevelSize: 0.04, bevelSegments: 3, curveSegments: 14 }).rotateX(-Math.PI / 2), X(TBX), 0.142, TBZ);
      F.geo(ceramicMat, new THREE.ExtrudeGeometry(roundTub(0.72, 1.64), { depth: 0.05, bevelEnabled: false, curveSegments: 14 }).rotateX(-Math.PI / 2), X(TBX), 0.2, TBZ); // basin floor
      F.iget("water", paneGeo, plain(0xa8d8e0, 0.04, 0.1, { transparent: true, opacity: 0.5, depthWrite: false }), X(TBX), 0.52, TBZ, 0, -Math.PI / 2, 0, 0.66, 1.5, 1, undefined, false);
      // floor-mounted brass filler at the foot of the tub, arcing over the rim
      F.iget("cyl", cylGeo, goldMat, X(TBX), 0.06, TBZ - 1.1, 0, 0, 0, 0.07, 0.04, 0.07); F.iget("cyl", cylGeo, goldMat, X(TBX), 0.56, TBZ - 1.1, 0, 0, 0, 0.022, 1.0, 0.022);
      islab(goldMat, TBX - 0.015, TBX + 0.015, 1.04, 1.07, TBZ - 1.1, TBZ - 0.78); F.iget("cyl", cylGeo, goldMat, X(TBX), 0.99, TBZ - 0.79, 0, 0, 0, 0.018, 0.1, 0.018);
      islab(goldMat, TBX + 0.04, TBX + 0.12, 0.84, 0.87, TBZ - 1.11, TBZ - 1.09); islab(goldMat, TBX - 0.12, TBX - 0.04, 0.84, 0.87, TBZ - 1.11, TBZ - 1.09);
      colBox(TBX - 0.48, TBX + 0.48, TBZ - 1.15, TBZ + 0.95, 0.7);
      // teak bath mat beside the tub
      for (let k = 0; k < 13; k++) islab(woodMat, -25.72, -25.08, 0.02, 0.045, TBZ - 0.6 + k * 0.1 - 0.035, TBZ - 0.6 + k * 0.1 + 0.035, 0xb07a40);
      islab(brushedBronze, -25.73, -25.07, 0.02, 0.04, TBZ - 0.66, TBZ - 0.64); islab(brushedBronze, -25.73, -25.07, 0.02, 0.04, TBZ + 0.64, TBZ + 0.66);
      // teak side stool with candles at the head of the tub
      islab(woodMat, -27.38, -26.98, 0.0, 0.42, -7.05, -6.75, 0x9a6a38); islab(woodMat, -27.42, -26.94, 0.42, 0.45, -7.08, -6.72, 0xb07a40);
      for (const [dx, dz, hh] of [[0, 0, 0.12], [0.1, 0.06, 0.08], [-0.08, 0.07, 0.1]]) { F.iget("cyl", cylGeo, candleMat, X(-27.18 + dx), 0.45 + hh / 2, -6.9 + dz, 0, 0, 0, 0.035, hh, 0.035, undefined, false); }
      { const w = wy(-27.18, 0.62, -6.88); addGlow(w.x, w.y, w.z, 0.7); }
      // teak bench with folded spa robes + slippers at the south end of the strip
      islab(woodMat, -27.1, -25.5, 0.42, 0.47, -11.42, -11.0, 0xb07a40); for (const bx of [-26.95, -25.65]) islab(woodMat, bx - 0.04, bx + 0.04, 0, 0.42, -11.4, -11.02, 0x8a5a30);
      for (const [bx, tint] of [[-26.65, 0xf6f2ea], [-26.0, 0xeae4da]]) { islab(fabricMat, bx - 0.24, bx + 0.24, 0.47, 0.6, -11.38, -11.04, tint); islab(fabricMat, bx - 0.24, bx + 0.24, 0.6, 0.64, -11.36, -11.06, 0xffffff); }
      for (const sx of [-26.55, -26.35]) islab(fabricMat, sx - 0.06, sx + 0.06, 0.01, 0.05, -10.85, -10.6, 0xf2eee6);
      colBox(-27.1, -25.5, -11.42, -11.0, 0.5);
      plant(F, X(-27.15), -9.9, 0.9);
      // dressing corner in front of the shower: heated towel ladder with bath sheets, teak stool
      for (let k = 0; k < 5; k++) F.ibox(brushedBronze, 0.025, 0.025, 0.5, X(x0 + 0.08), 0.6 + k * 0.28, -3.0); for (const dz of [-0.25, 0.25]) F.ibox(brushedBronze, 0.025, 1.3, 0.025, X(x0 + 0.08), 1.15, -3.0 + dz);
      F.ibox(fabricMat, 0.05, 0.7, 0.46, X(x0 + 0.12), 1.3, -3.0, 0xf6f2ea); F.ibox(fabricMat, 0.05, 0.45, 0.44, X(x0 + 0.12), 0.85, -3.0, 0xe8e2d8);
      islab(woodMat, -26.4, -26.0, 0, 0.44, -4.0, -3.6, 0x9a6a38); islab(woodMat, -26.44, -25.96, 0.44, 0.47, -4.04, -3.56, 0xb07a40);
      // ---- recessed warm downlights in the 3.0 m ceiling, one or more per zone ----
      for (const [lx, lz] of [[VX, -10.3], [VX, -7.6], [-22.8, -5.3], [-21.45, -3.0], [-23.6, -3.4], [TBX, TBZ], [TBX, -10.6], [-26.2, -5.6], [-26.2, -3.0]]) {
        F.iget("cyl", cylGeo, brushedBronze, X(lx), CH - 0.006, lz, 0, 0, 0, 0.14, 0.012, 0.14, undefined, false); F.iget("cyl", cylGeo, ledMat, X(lx), CH - 0.014, lz, 0, 0, 0, 0.1, 0.012, 0.1, undefined, false);
        const w = wy(lx, CH - 0.2, lz); addGlow(w.x, w.y, w.z, 0.55);
      }
      addSpot(F, X(VX), 2.6, -9.0, 10, 9); addSpot(F, X(-23.6), 2.5, -3.0, 8, 7); addSpot(F, X(TBX), 2.6, TBZ, 9, 8); addSpot(F, X(-21.45), 2.5, -3.0, 5, 5);
      BATHS.push({ F, X });
    };
    /* ---- the Grand Atrium: double-return stair, mezzanine galleries, hearth, four suites ---- */
    const fitHotel = () => {
      const f = H1, FH = HFH, IX = 27.6, IZ = 11.6, EX = 27.8, EZ = 11.8, VX = 10, VZ = 7.5, PX = 12.7, TOP = 3 * FH;
      const F1 = f.sub(0, FH, 0, 0, 0.15), F2 = f.sub(0, 2 * FH, 0, 0, 0.15), FL = [f, F1, F2];
      const NFZ = (fl) => (fl === 0 ? -1 : fl * FH - 0.05);
      const sw = (E, axis, pos, a, b, h, cols, o) => { // written for the west half; E mirrors across x = 0
        if (!E) return sWall(f, axis, pos, a, b, h, cols, o);
        const mc = cols.map((c) => ({ ...c, c: axis === "x" ? -c.c : c.c }));
        if (axis === "x") return sWall(f, "x", pos, -b, -a, h, mc, o);
        return sWall(f, "z", -pos, a, b, h, mc, { ...o, n: -(o.n || 1) });
      };
      const win = (c, w, fl, s, t) => ({ c, w, holes: [{ s: fl * FH + s, t: fl * FH + t }] });
      const door = (c, w, fl, t) => ({ c, w, holes: [{ s: fl * FH, t: fl * FH + t, door: true }] });
      // ---- ground floor, floor slabs (void stays open), ceiling over the wings ----
      f.box(stoneMat, 2 * (IX + 0.4), 1.0, 2 * (IZ + 0.4), 0, -0.52, 0, 0, 0, 0, 0x9a948a);
      f.box(tilesMat, 2 * (IX + 0.1), 0.04, 2 * (IZ + 0.1), 0, -0.02, 0, 0, 0, 0, 0xffffff);
      f.collider(0, 0, IX, IZ, -0.5, 0);
      const slab = (fl, x0, x1, z0, z1) => {
        f.box(plankMat, x1 - x0, 0.3, z1 - z0, (x0 + x1) / 2, fl * FH - 0.15, (z0 + z1) / 2, 0, 0, 0, 0xffffff);
        f.collider((x0 + x1) / 2, (z0 + z1) / 2, (x1 - x0) / 2, (z1 - z0) / 2, fl * FH - 0.05, fl * FH);
      };
      for (const fl of [1, 2]) { // ring around the open atrium: west block, east block, north + south strips (pieces abut exactly: no coplanar overlaps)
        slab(fl, -EX, -VX, -EZ, EZ); slab(fl, VX, EX, -EZ, EZ);
        slab(fl, -VX, VX, -EZ, -VZ); slab(fl, -VX, VX, VZ, EZ);
      }
      slab(1, 7.6, VX, -3.66, -0.66); slab(1, -VX, -7.6, -3.66, -0.66); // stair landings that float into the void
      slab(2, 7.6, VX, 6.54, VZ); slab(2, -VX, -7.6, 6.54, VZ);
      for (const sx of [-1, 1]) { // wing ceilings (the nave is open to the glass roof)
        const x0 = sx < 0 ? -EX : PX, x1 = sx < 0 ? -PX : EX;
        f.box(plankMat, x1 - x0, 0.3, 2 * EZ, (x0 + x1) / 2, TOP - 0.15, 0, 0, 0, 0, 0xffffff);
        for (let z = -9.6; z <= 9.7; z += 3.2) f.box(darkWoodMat, x1 - x0, 0.22, 0.3, (x0 + x1) / 2, TOP - 0.41, z, 0, 0, 0, 0x4a2c18);
      }
      // ---- exterior shell: storeys 0-2 ----
      for (let fl = 0; fl < 3; fl++) {
        const y0w = fl === 0 ? 0 : fl * FH - 0.3, h = fl < 2 ? (fl + 1) * FH - 0.3 : TOP;
        const base = { outMat: fl === 0 ? stoneMat : timberMat, inMat: fl === 0 ? panelMat : stuccoMat, inTint: fl === 0 ? 0xe0c8a8 : 0xeadcc4, inY0: fl * FH, inY1: fl === 0 ? 1.3 : h, t: 0.4, y0: y0w, cy0: NFZ(fl), noBeam: true };
        const nave = { ...base, inMat: panelMat, inTint: 0xc8a880, inY1: fl === 0 ? 1.8 : h };
        const NZ = (fl === 0 ? [] : [...[-9, -5.4, -1.8, 1.8, 5.4, 9].map((c) => win(c, 2.4, fl, 0.6, 3.5)), door(-11.6, 1.4, fl, 2.6), door(11.6, 1.4, fl, 2.6)]);
        if (fl === 0) {
          sWall(f, "x", -EZ, -EX - 0.2, -PX, h, [door(-14.6, 1.4, 0, 2.6)], { ...base, n: 1 });
          sWall(f, "x", -EZ, -PX, PX, h, [door(-3.4, 2.2, 0, 3.4), door(0, 3.4, 0, 3.5), door(3.4, 2.2, 0, 3.4), win(-6.9, 2.2, 0, 0.6, 3.3), win(6.9, 2.2, 0, 0.6, 3.3)], { ...nave, n: 1, frameMat: bronzeDark });
          sWall(f, "x", -EZ, PX, EX + 0.2, h, [door(14.6, 1.4, 0, 2.6)], { ...base, n: 1 });
          sWall(f, "x", EZ, -EX - 0.2, -PX, h, [win(-25.4, 2.0, 0, 0.5, 3.2), door(-21.2, 1.9, 0, 2.8), win(-16.6, 2.6, 0, 0.5, 3.2)], { ...base, n: -1 });
          sWall(f, "x", EZ, -PX, PX, h, [], { ...nave, n: -1 });
          sWall(f, "x", EZ, PX, EX + 0.2, h, [win(16.6, 2.6, 0, 0.5, 3.2), door(21.2, 1.9, 0, 2.8), win(25.4, 2.0, 0, 0.5, 3.2)], { ...base, n: -1 });
          for (const sx of [-1, 1]) sWall(f, "z", sx * EX, -EZ - 0.2, EZ + 0.2, h, [win(-6, 2.4, 0, 0.5, 3.2), win(6, 2.4, 0, 0.5, 3.2)], { ...base, n: -sx });
        } else {
          sWall(f, "x", -EZ, -EX - 0.2, -PX, h, [], { ...base, n: 1 });
          sWall(f, "x", -EZ, -PX, PX, h, NZ, { ...nave, n: 1 });
          sWall(f, "x", -EZ, PX, EX + 0.2, h, [], { ...base, n: 1 });
          sWall(f, "x", EZ, -EX - 0.2, -PX, h, [win(-26.2, 1.4, fl, 1.0, 3.2), door(-20.5, 4.4, fl, 2.65), win(-14.6, 1.4, fl, 1.0, 3.2)], { ...base, n: -1 });
          sWall(f, "x", EZ, -PX, PX, h, [], { ...nave, n: -1 });
          sWall(f, "x", EZ, PX, EX + 0.2, h, [win(14.6, 1.4, fl, 1.0, 3.2), door(20.5, 4.4, fl, 2.65), win(26.2, 1.4, fl, 1.0, 3.2)], { ...base, n: -1 });
          for (const sx of [-1, 1]) sWall(f, "z", sx * EX, -EZ - 0.2, EZ + 0.2, h, [win(-8.2, 1.4, fl, 1.2, 3.0), win(6.6, 2.4, fl, 0.9, 3.2)], { ...base, n: -sx });
        }
      }
      // ---- nave: arcade piers + architraves on the ground floor, entrance doors, rails and stair ----
      for (const sx of [-1, 1]) {
        for (const z of [-10.9, -5.4, 5.4, 10.9]) {
          f.box(stoneMat, 0.95, 3.45, 0.95, sx * PX, 1.725, z, 0, 0, 0, LIME); f.box(stoneMat, 1.2, 0.35, 1.2, sx * PX, 0.175, z, 0, 0, 0, 0xcfc4ae); f.box(stoneMat, 1.2, 0.3, 1.2, sx * PX, 3.6, z, 0, 0, 0, 0xcfc4ae);
          f.collider(sx * PX, z, 0.6, 0.6, -1, 4);
        }
        f.box(stoneMat, 1.0, 0.4, 2 * IZ, sx * PX, 3.65, 0, 0, 0, 0, 0xd8ccb4);
        for (const z of [-8.15, 0, 8.15]) { f.iget("sph", sphereGeo, goldMat, sx * (PX - 0.5), 3.4, z, 0, 0, 0, 0.12, 0.12, 0.12, undefined, false); }
      }
      // grand staircase (double return): central flight to a half landing, two side flights to the first gallery, two long flights to the second
      const R = 0.175, tread = (x, y, z, w, d, ry = 0) => f.box(plankMat, w, 0.05, d, x, y - 0.025, z, ry, 0, 0, 0xc09060);
      for (let i = 1; i <= 12; i++) { // central flight, solid carved stone
        const top = R * i, zc = -VZ + (i - 0.5) * 0.32;
        f.box(stoneMat, 4.4, top + 0.95, 0.32, 0, (top - 0.05 - 1) / 2, zc, 0, 0, 0, 0xd8ccb4);
        tread(0, top, zc - 0.03, 4.5, 0.38); f.ibox(runnerMat, 2.4, 0.012, 0.3, 0, top + 0.006, zc - 0.02); f.ibox(goldMat, 0.05, 0.014, 0.3, -1.25, top + 0.007, zc - 0.02); f.ibox(goldMat, 0.05, 0.014, 0.3, 1.25, top + 0.007, zc - 0.02);
        f.collider(0, zc, 2.2, 0.16, -0.5, top);
      }
      f.box(stoneMat, 4.4, 3.05, 3.0, 0, 0.525, -2.16, 0, 0, 0, 0xd8ccb4); f.box(plankMat, 4.4, 0.05, 3.0, 0, 2.075, -2.16, 0, 0, 0, 0xc09060); f.ibox(runnerMat, 2.4, 0.012, 3.0, 0, 2.106, -2.16);
      f.collider(0, -2.16, 2.2, 1.5, -0.5, 2.1);
      for (const sx of [-1, 1]) {
        for (let i = 1; i <= 12; i++) { // side flights, solid stone, outward to the first gallery
          const top = 2.1 + R * i, xc = 2.2 + (i - 0.5) * 0.45;
          f.box(stoneMat, 0.45, top + 0.95, 3.0, sx * xc, (top - 0.05 - 1) / 2, -2.16, 0, 0, 0, 0xd8ccb4);
          f.box(plankMat, 0.5, 0.05, 3.1, sx * (xc - 0.03), top - 0.025, -2.16, 0, 0, 0, 0xc09060); f.ibox(runnerMat, 0.44, 0.012, 1.8, sx * (xc - 0.02), top + 0.006, -2.16);
          f.collider(sx * xc, -2.16, 0.225, 1.5, -0.5, top);
        }
        for (let i = 1; i <= 24; i++) { // long flights up the void's side to the second gallery (floating oak, iron-braced)
          const top = FH + R * i, zc = -0.66 + (i - 0.5) * 0.3;
          f.box(timberMat, 2.4, 0.28, 0.3, sx * 8.8, top - 0.2, zc, 0, 0, 0, 0x6a4a30); f.box(plankMat, 2.46, 0.05, 0.34, sx * 8.8, top - 0.025, zc - 0.02, 0, 0, 0, 0xc09060);
          f.ibox(runnerMat, 1.5, 0.012, 0.3, sx * 8.8, top + 0.006, zc - 0.02);
          f.collider(sx * 8.8, zc, 1.2, 0.15, top - 0.2, top);
        }
        for (const [x, z] of [[9.5, -3.3], [9.5, -1.0], [9.6, 6.8]]) { f.box(stoneMat, 0.9, z > 5 ? 8.2 : 4.0, 0.9, sx * x, z > 5 ? 4.0 : 1.9, z, 0, 0, 0, LIME); f.collider(sx * x, z, 0.46, 0.46, -1, z > 5 ? 8.4 : 4.1); }
        // balustrades
        flightRail(f, sx * 2.2, 0, -VZ, sx * 2.2, 2.1, -3.66, true); // main flight, outer sides
        flightRail(f, sx * 2.2, 2.1, -0.66, sx * 7.6, 4.2, -0.66, true); flightRail(f, sx * 2.2, 2.1, -3.66, sx * 7.6, 4.2, -3.66, true); // side flights
        ornRail(FL[1], sx * 7.6, -3.66, sx * VX, -3.66, 0); // landing north edge
        flightRail(f, sx * 7.6, FH, -0.66, sx * 7.6, 2 * FH, 6.54, false); flightRail(f, sx * 9.9, FH, -0.66, sx * 9.9, 2 * FH, 6.54, false); // long flights
        ornRail(FL[2], sx * 7.6, 6.54, sx * 7.6, VZ, 0);
        // gallery rails around the void: first gallery (openings where the flights land)
        ornRail(FL[1], sx * VX, -VZ, sx * VX, -3.66, 0); ornRail(FL[1], sx * VX, 6.54, sx * VX, VZ, 0);
        ornRail(FL[2], sx * VX, -VZ, sx * VX, VZ - 0.96, 0);
      }
      flightRail(f, -2.2, 2.1, -0.66, 2.2, 2.1, -0.66, true); // landing front
      ornRail(FL[1], -VX, -VZ, VX, -VZ, 0); ornRail(FL[1], -VX, VZ, VX, VZ, 0); ornRail(FL[2], -VX, -VZ, VX, -VZ, 0); ornRail(FL[2], -7.6, VZ, 7.6, VZ, 0);
      // ---- monumental limestone + river-rock hearth: chimney breast climbs to the roof glass ----
      {
        const hs = f.sub(0, 0, IZ, Math.PI), rr = mulberry32(5150), R1 = () => rr();
        for (const sg of [-1, 1]) hs.box(stoneMat, 2.3, 4.0, 1.9, sg * 2.85, 2.0, 0.95, 0, 0, 0, 0x8a7e6e);
        hs.box(stoneMat, 3.4, 1.7, 1.9, 0, 3.15, 0.95, 0, 0, 0, LIME);
        hs.box(stoneMat, 3.4, 2.3, 0.3, 0, 1.15, 0.15, 0, 0, 0, 0x1c1814); hs.box(stoneMat, 4.8, 0.14, 2.6, 0, 0.07, 1.3, 0, 0, 0, 0xa89c88);
        hs.box(darkWoodMat, 8.2, 0.32, 2.3, 0, 2.56, 1.2, 0, 0, 0, 0x4a2c18); for (const sg of [-1, 1]) for (const k of [0, 1]) hs.box(darkWoodMat, 0.3, 0.5, 0.3, sg * (1.2 + k * 2.7), 2.2, 2.25, 0, 0, 0, 0x3a2414);
        hs.box(stoneMat, 8.4, 0.35, 2.4, 0, 4.15, 1.2, 0, 0, 0, LIME);
        hs.box(stoneMat, 6.6, 4.075, 1.6, 0, 6.36, 0.8, 0, 0, 0, 0x8a7e6e);
        hs.box(stoneMat, 2.6, 2.8, 0.12, 0, 6.4, 1.66, 0, 0, 0, LIME); hs.box(darkWoodMat, 2.8, 0.14, 0.2, 0, 7.86, 1.68, 0, 0, 0, 0x4a2c18); hs.box(darkWoodMat, 2.8, 0.14, 0.2, 0, 4.94, 1.68, 0, 0, 0, 0x4a2c18);
        hs.iget("sph", sphereGeo, goldMat, 0, 6.4, 1.76, 0, 0, 0, 0.62, 0.78, 0.08, undefined, false); hs.iget("sph", sphereGeo, ironMat, 0, 6.4, 1.8, 0, 0, 0, 0.42, 0.55, 0.06, undefined, false);
        for (const sg of [-1, 1]) { hs.iget("ring", ringGeo, goldMat, sg * 0.95, 6.9, 1.78, 0, 0, 0, 0.4, 0.4, 0.4, undefined, false); hs.iget("ring", ringGeo, goldMat, sg * 0.95, 5.9, 1.78, 0, 0, 0, 0.3, 0.3, 0.3, undefined, false); }
        hs.box(stoneMat, 7.0, 0.35, 1.9, 0, 8.575, 0.95, 0, 0, 0, LIME);
        hs.box(stoneMat, 4.8, 3.7, 1.25, 0, 10.6, 0.625, 0, 0, 0, 0xb8ac98); hs.box(stoneMat, 5.1, 0.26, 1.5, 0, 12.58, 0.75, 0, 0, 0, LIME);
        for (const y of [4.3, 8.55]) { hs.iget("sph", sphereGeo, goldMat, 0, y + 0.2, 2.45 - (y > 8 ? 0.4 : 0), 0, 0, 0, 0.1, 0.1, 0.1, undefined, false); }
        for (let k = 0; k < 6; k++) hs.iget("log", logGeo, woodMat, -0.9 + k * 0.36, 0.22 + (k % 2) * 0.12, 0.9, Math.PI / 2 + (R1() - 0.5) * 0.4, 0, 0, 0.12, 0.12, 1.1, 0xc8a080);
        for (const sg of [-1, 1]) { hs.ibox(ironMat, 0.08, 0.6, 0.08, sg * 1.35, 0.4, 0.7); hs.ibox(ironMat, 0.08, 0.08, 0.9, sg * 1.35, 0.7, 1.15); }
        const fg = new THREE.Group(); fg.position.copy(hs.world(0, 0.3, 0.9)); const flames = [];
        for (let k = 0; k < 9; k++) { const m = new THREE.Mesh(fireGeo, fireMat); m.position.set((k - 4) * 0.3, 0, (R1() - 0.5) * 0.3); m.scale.setScalar(1.35); fg.add(m); flames.push(m); }
        scene.add(fg); const gw = hs.world(0, 1.0, 1.1);
        firepits.push({ flames, glow: addGlow(gw.x, gw.y, gw.z, 7), phase: 1.7, pos: gw });
        addSpot(hs, 0, 1.3, 1.6, 36, 22, 1); addSpot(hs, 0, 3.3, 3.0, 20, 16, 0);
        hs.collider(0, 0.95, 4.2, 1.0, -1, 12.8); hs.collider(0, 2.15, 4.3, 0.25, -1, 0.3);
        label(hs, "The Grand Hotel", 0, 11.2, 1.28, 0, 3.4, 0.44, false, 0);
      }
      // ---- chandeliers hanging through the void ----
      const RIDGE = TOP + 12 * 0.55;
      tierChandelier(f, 0, 0, RIDGE - 0.4, 8.7, 2.3); tierChandelier(f, -6.3, 0, RIDGE - 0.4, 9.4, 1.55); tierChandelier(f, 6.3, 0, RIDGE - 0.4, 9.4, 1.55);
      for (const sx of [-1, 1]) for (const z of [-5.2, 5.4]) { // lanterns on the gallery rails of the second floor, hanging lower tier
        f.iget("cyl", cylGeo, ironMat, sx * 11.4, TOP - 0.9, z, 0, 0, 0, 0.02, 1.3, 0.02, undefined, false); f.ibox(lanternMat, 0.3, 0.45, 0.3, sx * 11.4, TOP - 1.7, z); const w = f.world(sx * 11.4, TOP - 1.7, z); addGlow(w.x, w.y, w.z, 2.2);
      }
      // ---- ground-floor nave: reception, luggage, piano lounge, hearth seating ----
      rugY(f, 0, -9.7, 5.4, 3.6, 0, rugMats[2], 0.006); rugY(f, 0, 5.4, 10.4, 5.4, 0, rugMats[0], 0.006); rugY(f, -7.3, 4.2, 4.6, 3.8, 0, rugMats[1], 0.012);
      reception(f, -7.6, -8.7, 6); f.box(panelMat, 6.4, 2.6, 0.12, -7.6, 1.5, -11.52, 0, 0, 0, 0xc8a880);
      for (let i = 0; i < 5; i++) for (let j = 0; j < 3; j++) f.ibox(goldMat, 0.2, 0.18, 0.03, -9.8 + i * 1.1, 1.4 + j * 0.3, -11.44);
      label(f, "Reception", -7.6, 3.0, -11.44, 0, 3.0, 0.28, false, 0);
      luggageCart(f, 4.6, -9.6, 0.2); luggageCart(f, 6.3, -10.0, -0.3); hostStand(f, 3.3, -10.4, 0);
      grandPiano(f, -9.1, 4.3, -Math.PI / 2); sofa(f, -6.4, 7.0, Math.PI, 1.2, 0x2a3a2a); sofa(f, -8.4, 1.3, 0, 1.2, 0x6a3a22); tableLamp(f, -9.6, 7.0);
      sofa(f, 0, 3.0, 0, 3.6, 0x5a3220); coffeeTable(f, 0, 5.3, 0, 1.8, 0.9); sofa(f, -3.6, 5.4, Math.PI / 2, 1.2, 0x6a3a22); sofa(f, 3.6, 5.4, -Math.PI / 2, 1.2, 0x6a3a22);
      sofa(f, 6.2, 8.2, Math.PI, 1.8, 0x2a3a2a);
      plant(f, -9.3, -10.4, 1.2); plant(f, 9.3, -10.4, 1.2); plant(f, 9.3, 9.6, 1.3); plant(f, -9.3, 9.6, 1.3); plant(f, 4.6, -2.2, 1.0); plant(f, -4.6, -2.2, 1.0);
      poster(f, 7.4, 2.1, EZ - 0.28, Math.PI, 1.0, 1.5);
      addSpot(f, -7.6, 3.2, -8.5, 26, 14); addSpot(f, 0, 3.4, -8.5, 24, 14); addSpot(f, -7.3, 3.0, 4.2, 22, 12); addSpot(f, 0, 3.4, 5.0, 24, 14);
      // ---- ground floor west wing: library & hearth lounge ----
      fireplace(f, -IX + 0.1, 0, Math.PI / 2, 5.2, 3.9, true);
      rugY(f, -20.5, 0, 8.0, 9.0, 0, rugMats[1], 0.006);
      sofa(f, -16.8, 0, -Math.PI / 2, 3.4, 0x5a3220); sofa(f, -22.0, -4.3, 0, 1.2, 0x6a3a22); sofa(f, -22.0, 4.3, Math.PI, 1.2, 0x6a3a22);
      coffeeTable(f, -20.8, 0, Math.PI / 2, 1.8, 0.9); tableLamp(f, -16.7, -2.5); tableLamp(f, -16.7, 2.5);
      for (const x of [-16.6, -20.6, -24.6]) bookcase(f, x, -IZ + 0.03, 0, 3.6, 3.3);
      sofa(f, -24.8, 8.6, Math.PI, 2.2, 0x2a3a2a); coffeeTable(f, -22.5, 8.6, 0, 1.2, 0.8); plant(f, -26.6, 10.6, 1.2); plant(f, -26.6, -10.6, 1.2); plant(f, -13.6, 10.6, 1.1);
      poster(f, -14.5, 2.0, IZ - 0.02, Math.PI, 1.1, 1.5);
      chandelier(f, -20.5, 3.9, 0, 1.2); chandelier(f, -20.5, 3.9, 8.0, 0.8);
      addSpot(f, -17, 2.8, 0, 30, 16, 1); addSpot(f, -23, 2.8, 5, 24, 13); addSpot(f, -21, 2.8, -5, 24, 13);
      // ---- ground floor east wing: Après Bar & bistro ----
      bar(f, 20.5, -8.4, 9.5, -IZ + 0.02, "Après Bar");
      for (const [bx, bz] of [[16.2, 3.6], [20.8, 3.6], [16.2, 8.0], [20.8, 8.0], [24.6, 8.0]]) { bistro(f, bx, bz); pendant(f, bx, 3.85, bz, 0.9); }
      fireplace(f, IX - 0.1, 0, -Math.PI / 2, 5.2, 3.9, true); rugY(f, 23.4, -0.6, 5.0, 7.0, 0, rugMats[0], 0.006);
      sofa(f, 20.2, -1.2, Math.PI / 2, 3.2, 0x2a3a2a); sofa(f, 24.2, -4.4, 0, 1.2, 0x6a3a22); sofa(f, 24.2, 2.6, Math.PI, 1.2, 0x6a3a22); coffeeTable(f, 23.0, -0.8, Math.PI / 2, 1.6, 0.8);
      plant(f, 14.0, 10.6, 1.1); plant(f, 26.8, 10.6, 1.2); plant(f, 26.8, -10.6, 1.0); poster(f, 14.6, 2.0, IZ - 0.02, Math.PI, 1.1, 1.5);
      chandelier(f, 23.5, 3.9, 0, 1.0); addSpot(f, 20.5, 2.8, -6.5, 28, 14); addSpot(f, 19, 2.8, 5.5, 24, 14); addSpot(f, 24, 2.8, -0.8, 26, 13, 1);
      // ---- galleries (floors 2 and 3): runners, benches, paintings, sconces, suite doors ----
      for (const fl of [1, 2]) {
        const F = FL[fl], yF = fl * FH;
        rugY(F, 0, -9.6, 18.5, 1.8, 0, rugMats[2], 0.006); rugY(F, 0, 8.55, 17.0, 1.2, 0, rugMats[2], 0.006);
        for (const sx of [-1, 1]) {
          rugY(F, sx * 11.35, 0, 1.5, 19.6, 0, rugMats[2], 0.012);
          for (const z of [-9.2, -4.8, 1.2, 6.4]) { sconce(F, sx * 12.5, 2.4, z, sx > 0 ? -Math.PI / 2 : Math.PI / 2); }
          F.ibox(leatherMat, 0.55, 0.1, 1.7, sx * 12.25, 0.46, -7.4, 0x5a3220); F.ibox(darkWoodMat, 0.5, 0.45, 1.6, sx * 12.25, 0.22, -7.4); F.collider(sx * 12.25, -7.4, 0.3, 0.9, -0.5, 0.6);
          F.ibox(leatherMat, 0.55, 0.1, 1.7, sx * 12.25, 0.46, 8.3, 0x5a3220); F.ibox(darkWoodMat, 0.5, 0.45, 1.6, sx * 12.25, 0.22, 8.3); F.collider(sx * 12.25, 8.3, 0.3, 0.9, -0.5, 0.6);
          plant(F, sx * 11.2, -10.6, 1.0); plant(F, sx * 11.2, 10.6, 1.0);
          poster(F, sx * 12.55, 2.0, -2.6, sx > 0 ? -Math.PI / 2 : Math.PI / 2, 1.0, 1.4);
          poster(F, sx * 7.2, 2.0, IZ - 0.02, Math.PI, 1.5, 2.1); poster(F, sx * 3.6, 2.0, -IZ + 0.02, 0, 0.8, 1.3);
          for (const z of [-5.6, 5.6]) addSpot(F, sx * 11.4, 3.2, z, 20, 13);
        }
        for (const x of [-7.2, -3.6, 3.6, 7.2]) sconce(F, x, 2.4, -IZ + 0.1, 0);
        for (const x of [-9.0, 9.0]) sconce(F, x, 2.4, IZ - 0.1, Math.PI);
        for (const x of [-6, 0, 6]) { F.ibox(darkWoodMat, 1.5, 0.8, 0.45, x, 0.4, IZ - 0.35); F.ibox(stoneMat, 1.6, 0.05, 0.5, x, 0.83, IZ - 0.35, 0xf0ece4); tableLamp(F, x - 0.45, IZ - 0.35); F.collider(x, IZ - 0.35, 0.8, 0.26, -0.5, 0.9); }
        addSpot(F, 0, 3.3, -9.4, 22, 14); addSpot(F, 0, 3.3, 9.2, 22, 14);
      }
      addZone(f, -IX, IX, -IZ, IZ, -0.3, RIDGE);
      // ---- four suites off the galleries: 201 / 202 (second floor) and 301 / 302 (third floor) ----
      for (const [fl, nums] of [[1, ["201", "202"]], [2, ["301", "302"]]]) {
        const F = FL[fl], top = (fl + 1) * FH - 0.3, y0w = fl * FH - 0.3, cy0 = fl * FH - 0.05, yF = fl * FH;
        const part = { outMat: stuccoMat, outTint: 0xeadcc4, t: 0.25, y0: y0w, cy0, inMat: panelMat, inTint: 0xc8a880, inY0: yF, noBeam: true };
        const dh = (c, w, t) => ({ c, w, holes: [{ s: yF, t: yF + t, door: true }] });
        [false, true].forEach((E, si) => {
          const X = (x) => (E ? -x : x), R = (r) => (E ? -r : r);
          sw(E, "z", -PX, -11.75, 11.75, top, [dh(3.5, 1.3, 2.5)], { ...part, n: -1, outMat: panelMat, outTint: 0xa88052, inMat: stuccoMat, inTint: 0xeadcc4 });
          sw(E, "x", -1.6, -27.75, -PX, top, [dh(-16.4, 1.1, 2.3)], { ...part, n: 1 }); // (the old living-room door into the bath is closed: the WC never opens toward the lounge)
          sw(E, "z", -20.5, -11.75, -1.6, top, [dh(-6.8, 1.0, 2.3)], { ...part, n: 1, outMat: tilesMat, outTint: 0xffffff });
          // door leaf swung open, brass plaque + number on the gallery wall
          F.ibox(goldMat, 0.03, 0.2, 0.34, X(-12.54), 1.55, 2.0); label(F, nums[si], X(-12.52), 1.56, 2.0, R(Math.PI / 2), 0.3, 0.11, false, 0);
          F.ibox(goldMat, 0.03, 0.1, 0.1, X(-12.54), 1.05, 2.7);
          // ---- living room ----
          rugY(F, X(-21.0), 4.3, 9.6, 8.2, 0, rugMats[1], 0.006);
          fireplace(F, X(-21.5), -1.47, 0, 3.8, 3.9, true);
          sofa(F, X(-23.6), 1.6, Math.PI, 1.15, 0x5a3220); sofa(F, X(-19.4), 1.6, Math.PI, 1.15, 0x6a3a22); // fireside leather armchairs
          coffeeTable(F, X(-21.5), 3.9, 0, 1.5, 0.8); sofa(F, X(-21.5), 6.1, Math.PI, 3.2, 0x7a4a2a);
          tableLamp(F, X(-18.7), 6.1); tableLamp(F, X(-24.3), 6.1);
          sconce(F, X(-24.3), 2.3, -1.35, 0); sconce(F, X(-18.7), 2.3, -1.35, 0);
          espressoBar(F, X(-12.88), 8.4, R(-Math.PI / 2), 3.4);
          for (const z of [7.3, 8.4, 9.5]) { F.iget("cyl", cylGeo, leatherMat, X(-14.3), 0.74, z, 0, 0, 0, 0.21, 0.08, 0.21, 0x5a3220); F.iget("cyl", cylGeo, chromeMat, X(-14.3), 0.37, z, 0, 0, 0, 0.03, 0.74, 0.03); F.iget("cyl", cylGeo, chromeMat, X(-14.3), 0.02, z, 0, 0, 0, 0.2, 0.03, 0.2); }
          bookcase(F, X(-27.52), 0.2, R(Math.PI / 2), 2.6, 3.2); bookcase(F, X(-27.52), 3.0, R(Math.PI / 2), 2.6, 3.2);
          F.ibox(darkWoodMat, 0.8, 0.05, 1.8, X(-27.0), 0.76, 6.6); for (const dz of [-0.8, 0.8]) F.ibox(darkWoodMat, 0.7, 0.74, 0.05, X(-27.0), 0.37, 6.6 + dz); F.collider(X(-27.0), 6.6, 0.45, 0.95, -0.5, 0.8);
          chair(F, X(-26.0), 6.6, R(-Math.PI / 2), 0x3a2418); tableLamp(F, X(-27.1), 5.9);
          plant(F, X(-13.7), 10.8, 1.0); plant(F, X(-26.6), 10.8, 1.1); poster(F, X(-12.88), 2.2, 1.0, R(-Math.PI / 2), 0.9, 1.3);
          pendant(F, X(-21.5), 3.85, 4.2, 1.3); pendant(F, X(-16.5), 3.85, 4.6, 1.0);
          addSpot(F, X(-21.5), 3.3, 4.2, 28, 17); addSpot(F, X(-21.5), 1.6, 0.4, 22, 9, 1); addSpot(F, X(-14), 3.2, 8.5, 18, 10);
          // sliding glass doors (one panel slid open) onto the private balcony over the plaza
          f.box(plankMat, 8.6, 0.2, 3.1, X(-20.5), yF - 0.1, EZ + 1.65, 0, 0, 0, 0xffffff);
          for (const bx of [-24.4, -16.6]) f.box(darkWoodMat, 0.2, 0.2, 2.8, X(bx), yF - 0.3, EZ + 1.6, 0, 0, 0, 0x3a2414);
          f.collider(X(-20.5), EZ + 1.65, 4.3, 1.55, yF - 0.05, yF);
          ornRail(F, X(-24.7), EZ + 0.1, X(-24.7), EZ + 3.1, 0); ornRail(F, X(-24.7), EZ + 3.1, X(-16.3), EZ + 3.1, 0); ornRail(F, X(-16.3), EZ + 3.1, X(-16.3), EZ + 0.1, 0);
          bistro(F, X(-19.2), EZ + 1.9); plant(F, X(-24.0), EZ + 2.6, 0.9); plant(F, X(-17.0), EZ + 2.6, 0.9);
          addSpot(F, X(-20.5), 2.6, EZ + 1.6, 16, 9);
          // ---- bedroom ----
          rugY(F, X(-16.7), -7.3, 5.0, 5.8, 0, rugMats[0], 0.006);
          bed(F, X(-16.7), -10.35, 0); nightstand(F, X(-18.75), -10.9); nightstand(F, X(-14.65), -10.9);
          F.ibox(leatherMat, 1.9, 0.18, 0.55, X(-16.7), 0.5, -8.75, 0x3a2418); F.ibox(darkWoodMat, 1.8, 0.3, 0.45, X(-16.7), 0.17, -8.75); F.collider(X(-16.7), -8.75, 0.95, 0.3, -0.5, 0.65);
          poster(F, X(-16.7), 2.2, -IZ + 0.04, 0, 1.8, 1.0);
          F.box(timberMat, 0.65, 2.9, 2.6, X(-13.45), 1.45, -6.2, 0, 0, 0, 0x6a4a30); for (const dz of [-0.65, 0.65]) F.ibox(darkWoodMat, 0.03, 2.6, 0.04, X(-13.1), 1.4, -6.2 + dz * 0.0 + dz); F.ibox(goldMat, 0.04, 0.3, 0.04, X(-13.1), 1.2, -6.35); F.ibox(goldMat, 0.04, 0.3, 0.04, X(-13.1), 1.2, -6.05); F.collider(X(-13.45), -6.2, 0.35, 1.3, -0.5, 2.9);
          F.ibox(darkWoodMat, 1.6, 0.9, 0.5, X(-19.0), 0.45, -2.05); F.collider(X(-19.0), -2.05, 0.82, 0.27, -0.5, 0.95);
          F.iget("mirror", paneGeo, mirrorMat, X(-19.0), 1.75, -1.82, Math.PI, 0, 0, 1.2, 1.0, 1, undefined, false);
          sofa(F, X(-14.4), -3.4, R(Math.PI * 0.75), 1.1, 0x7a4a2a); tableLamp(F, X(-14.0), -2.4);
          sconce(F, X(-19.9), 2.0, -11.45, 0); sconce(F, X(-13.5), 2.0, -11.45, 0);
          pendant(F, X(-16.7), 3.85, -6.5, 1.1); addSpot(F, X(-16.7), 3.1, -6.8, 22, 11); addSpot(F, X(-16.7), 1.5, -10.0, 14, 7);
          // ---- en-suite: soaking tub, glass shower, vanity ----
          bathroom2(F, X, R);
          // ---- timber baseboards + stepped crown molding on every room face (door casings already frame each opening); bath faces get the crown only (they wear tile) ----
          const trimWall = (axis, pos, a, b, faceOff, gaps = [], crownOnly = false) => {
            const sgn = Math.sign(faceOff), segs = []; let u = a;
            for (const [g0, g1] of [...gaps].sort((q, r) => q[0] - r[0])) { if (g0 > u) segs.push([u, g0]); u = Math.max(u, g1); }
            if (b > u) segs.push([u, b]);
            const put = (u0, u1, y, h, th, tint) => { const len = u1 - u0, mid = (u0 + u1) / 2, off = faceOff + sgn * th / 2; if (axis === "x") F.ibox(darkWoodMat, len, h, th, X(mid), y, pos + off, tint); else F.ibox(darkWoodMat, th, h, len, X(pos + off), y, mid, tint); };
            for (const [u0, u1] of segs) {
              if (!crownOnly) { put(u0, u1, 0.12, 0.24, 0.034, 0x4a2c16); put(u0, u1, 0.255, 0.03, 0.054, 0x5e3c20); }
              put(u0, u1, 3.865, 0.07, 0.07, 0x5a3a22); put(u0, u1, 3.8, 0.06, 0.05, 0x4a2e1a); put(u0, u1, 3.755, 0.04, 0.03, 0x6a4a30);
            }
          };
          const dg = (c, w) => [c - w / 2 - 0.16, c + w / 2 + 0.16];
          // gallery partition (suite face and hallway face), door 3.5
          trimWall("z", -12.7, -11.6, 11.6, -0.125, [dg(3.5, 1.3)]); trimWall("z", -12.7, -11.6, 11.6, 0.125, [dg(3.5, 1.3)]);
          // lounge | bedroom + bath partition: bedroom side, bath side (crown only), living side (hearth gap)
          trimWall("x", -1.6, -20.375, -12.825, -0.125, [dg(-16.4, 1.1)]); trimWall("x", -1.6, -27.6, -20.625, -0.125, [], true);
          trimWall("x", -1.6, -27.6, -12.825, 0.125, [dg(-16.4, 1.1), [-23.5, -19.5]]);
          // bedroom | bath partition
          trimWall("z", -20.5, -11.6, -1.725, 0.125, [dg(-6.8, 1.0)]); trimWall("z", -20.5, -11.6, -1.725, -0.125, [], true);
          // exterior shell faces
          trimWall("x", -11.8, -20.375, -12.825, 0.2); trimWall("x", -11.8, -27.6, -20.625, 0.2, [], true);
          trimWall("x", 11.8, -27.6, -12.825, -0.2, [dg(-20.5, 4.4)]);
          trimWall("z", -27.8, -1.475, 11.6, 0.2, [[-1.3, 4.5]]); trimWall("z", -27.8, -11.6, -1.725, 0.2, [], true);
        });
      }
      // ---- people ----
      const w1 = (lx, lz, yaw, pose, extra = {}, fl = 0) => { const w = f.world(lx, 0, lz); person({ x: w.x, z: w.z, y: f.y + fl * FH, yaw: f.rot + yaw, pose, ...extra }); };
      w1(-7.6, -10.35, 0, "stand", { jacket: 0x14223a, hatKind: "hair" }); w1(-3.5, -5.4, Math.PI, "talk", { hatKind: "beanie" }); w1(-16.9, 0.2, -Math.PI / 2, "sit", { hipH: 0.5, hatKind: "hair" });
      w1(20.5, -9.9, Math.PI, "bar", { jacket: 0xf2f2f2, hatKind: "hair" }); w1(-9.9, 4.3, -Math.PI / 2, "sit", { hipH: 0.5, jacket: 0x111111, hatKind: "hair" });
    };

    /* =================== playable 88-key concert grand =================== */
    // local frame: keyboard at +z (the pianist sits on +z facing -z), the case runs back toward -z; straight bass side at -x
    let pianoRig = null;
    const buildPlayablePiano = (f, lx, lz, rr) => {
      const s = f.sub(lx, 0, lz, rr), g = new THREE.Group();
      g.position.copy(s.world(0, 0, 0)); g.rotation.y = f.rot + rr; scene.add(g);
      const lacquer = new THREE.MeshPhysicalMaterial({ color: 0x010102, roughness: 0.22, metalness: 0.0, clearcoat: 0.55, clearcoatRoughness: 0.08, envMapIntensity: 0.32, specularIntensity: 0.35 });
      const spruce = plain(0xd8b47a, 0.55), brass = plain(0xc9a04a, 0.28, 1), steelS = plain(0xd8dde2, 0.2, 1), copperS = plain(0xb87333, 0.3, 1), felt = plain(0x7a1420, 0.95), feltG = plain(0x2a3a2a, 0.95);
      const add = (geo, mat, x = 0, y = 0, z = 0, rx = 0, ry = 0, rz = 0, parent = g) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.rotation.set(rx, ry, rz); m.castShadow = m.receiveShadow = true; parent.add(m); return m; };
      const W = 1.56, L = 2.75, Y0 = 0.6, RH = 0.36; // case width, length, rim bottom, rim height
      // outline as a polygon (x, back distance d >= 0 toward -z)
      const outline = [];
      const curve = new THREE.CubicBezierCurve(new V2(W / 2, 0.95), new V2(W / 2, 1.55), new V2(-0.02, 1.55), new V2(-0.12, 2.1));
      const curve2 = new THREE.CubicBezierCurve(new V2(-0.12, 2.1), new V2(-0.2, 2.6), new V2(-0.42, L), new V2(-0.64, L));
      const curve3 = new THREE.QuadraticBezierCurve(new V2(-0.64, L), new V2(-W / 2, L), new V2(-W / 2, 2.35));
      outline.push(new V2(-W / 2, 0), new V2(W / 2, 0));
      for (const c of [curve, curve2, curve3]) outline.push(...c.getPoints(14).slice(1));
      outline.push(new V2(-W / 2, 0.02));
      const toShape = (pts, sc = 1, cx = 0, cy = 1.2) => new THREE.Shape(pts.map((p) => new V2(cx + (p.x - cx) * sc, cy + (p.y - cy) * sc)));
      const extr = (shape, depth, holes) => { if (holes) shape.holes.push(holes); const e = new THREE.ExtrudeGeometry(shape, { depth, bevelEnabled: false, curveSegments: 4 }); e.rotateX(-Math.PI / 2); return e; };
      // shape y = +d → after rotateX(-PI/2) it maps to z = -d: the case runs back toward -z, away from the keys
      const inner = new THREE.Path(toShape(outline, 0.955, 0, 1.25).getPoints().reverse());
      add(extr(toShape(outline), RH, inner), lacquer, 0, Y0, 0);
      add(extr(toShape(outline, 0.99), 0.025), lacquer, 0, Y0 - 0.005, 0); // bottom
      add(extr(toShape(outline, 0.95, 0, 1.25), 0.012), spruce, 0, Y0 + 0.1, 0); // soundboard
      // cast-iron plate (gold), braces, tuning pins, dampers, strings
      add(extr(toShape(outline, 0.9, 0, 1.3), 0.018), brass, 0, Y0 + 0.17, 0);
      for (const [x0, d0, x1, d1] of [[-0.6, 0.25, -0.55, 2.4], [-0.2, 0.25, -0.15, 2.0], [0.25, 0.25, 0.35, 1.45], [0.55, 0.25, 0.6, 1.05]]) {
        const len = Math.hypot(x1 - x0, d1 - d0); const b = add(new THREE.BoxGeometry(0.035, 0.05, len), brass, (x0 + x1) / 2, Y0 + 0.2, -(d0 + d1) / 2); b.rotation.y = Math.atan2(-(x1 - x0), -(d1 - d0)) + Math.PI;
      }
      const rimAt = (x) => { let d = 0.4; for (let i = 0; i < outline.length - 1; i++) { const a = outline[i], b = outline[i + 1]; if ((a.x - x) * (b.x - x) <= 0 && a.x !== b.x) { const t = (x - a.x) / (b.x - a.x); d = Math.max(d, a.y + (b.y - a.y) * t); } } return d; };
      const NS = 86, strG = new THREE.CylinderGeometry(0.0012, 0.0012, 1, 4).rotateX(Math.PI / 2).translate(0, 0, -0.5);
      const strSteel = new THREE.InstancedMesh(strG, steelS, NS), strCu = new THREE.InstancedMesh(strG, copperS, NS), pinIM = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.004, 0.004, 0.03, 5), steelS, NS), dampIM = new THREE.InstancedMesh(new THREE.BoxGeometry(0.012, 0.03, 0.05), feltG, NS);
      const tm = new THREE.Matrix4(), tq = new THREE.Quaternion(), tv = new THREE.Vector3(), ts = new THREE.Vector3(), te = new THREE.Euler();
      let nCu = 0, nSt = 0;
      for (let i = 0; i < NS; i++) {
        const u = i / (NS - 1), x = -W / 2 + 0.12 + u * (W - 0.22), back = rimAt(x) * 0.93 - 0.2, fz = -0.2;
        const len = Math.max(0.3, back + fz * 0), ang = (1 - u) * 0.13 - 0.03; // bass strings fan across the trebles
        te.set(0, ang, 0); tq.setFromEuler(te); tv.set(x, Y0 + 0.235 + (u < 0.3 ? 0.012 : 0), fz); ts.set(u < 0.3 ? 2.6 : 1, u < 0.3 ? 2.6 : 1, len - 0.05);
        tm.compose(tv, tq, ts);
        if (u < 0.3) strCu.setMatrixAt(nCu++, tm); else strSteel.setMatrixAt(nSt++, tm);
        tm.makeTranslation(x, Y0 + 0.25, -0.12); pinIM.setMatrixAt(i, tm);
        tm.makeTranslation(x, Y0 + 0.26, -0.28); dampIM.setMatrixAt(i, tm);
      }
      strCu.count = nCu; strSteel.count = nSt;
      for (const im of [strSteel, strCu, pinIM, dampIM]) { im.castShadow = true; im.receiveShadow = true; g.add(im); }
      // lid: hinged along the straight bass side, propped up on the treble side
      const lidPivot = new THREE.Group(); lidPivot.position.set(-W / 2, Y0 + RH + 0.012, 0); lidPivot.rotation.z = 0.62; g.add(lidPivot);
      const lidShape = toShape(outline); lidShape.curves = lidShape.curves; // same outline
      const lidGeo = new THREE.ExtrudeGeometry(lidShape, { depth: 0.022, bevelEnabled: false, curveSegments: 4 }); lidGeo.rotateX(-Math.PI / 2); lidGeo.translate(W / 2, 0, 0);
      add(lidGeo, lacquer, 0, 0, 0, 0, 0, 0, lidPivot);
      const prop = add(new THREE.CylinderGeometry(0.011, 0.011, 1, 8), lacquer, W / 2 - 0.16, 0, -0.95);
      prop.scale.y = (W - 0.16) * Math.sin(0.62) - 0.02; prop.position.y = Y0 + RH + prop.scale.y / 2;
      // keybed, cheeks, fallboard, key slip
      add(new THREE.BoxGeometry(W, 0.1, 0.38), lacquer, 0, Y0 + 0.02, 0.17);
      for (const sx of [-1, 1]) add(new THREE.BoxGeometry(0.075, 0.24, 0.4), lacquer, sx * (W / 2 - 0.0375), Y0 + 0.13, 0.17);
      add(new THREE.BoxGeometry(W - 0.15, 0.13, 0.03), lacquer, 0, Y0 + 0.155, 0.185); // fallboard back
      add(new THREE.BoxGeometry(W - 0.15, 0.035, 0.025), lacquer, 0, Y0 + 0.085, 0.36); // key slip
      // music desk + sheet music
      const desk = add(new THREE.BoxGeometry(W * 0.62, 0.3, 0.02), lacquer, 0, Y0 + RH + 0.17, -0.12, -0.32);
      for (let k = 0; k < 2; k++) { const sh = add(new THREE.PlaneGeometry(0.21, 0.29), plain(0xf4efe2, 0.9), (k - 0.5) * 0.22, Y0 + RH + 0.18, -0.105, -0.32); sh.castShadow = false; }
      // the 88 keys: A0 (MIDI 21) … C8 (108). White keys pivot at the back; black keys sit higher and shorter.
      const isBlack = (m) => [1, 3, 6, 8, 10].includes(m % 12);
      const keyW = (W - 0.18) / 52, whiteG = new THREE.BoxGeometry(keyW - 0.0015, 0.022, 0.15).translate(0, 0, 0.075), blackG = new THREE.BoxGeometry(keyW * 0.56, 0.018, 0.095).translate(0, 0, 0.0475);
      const whiteIM = new THREE.InstancedMesh(whiteG, keyWhiteMat, 52), blackIM = new THREE.InstancedMesh(blackG, keyBlackMat, 36);
      whiteIM.castShadow = blackIM.castShadow = true; whiteIM.receiveShadow = blackIM.receiveShadow = true;
      whiteIM.instanceMatrix.setUsage(THREE.DynamicDrawUsage); blackIM.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
      g.add(whiteIM, blackIM);
      const keys88 = [];
      let wi = 0, bi = 0;
      for (let m = 21; m <= 108; m++) {
        const black = isBlack(m);
        let x;
        if (!black) { x = -(W - 0.18) / 2 + (wi + 0.5) * keyW; keys88.push({ m, black, x, idx: wi++, depth: 0, target: 0 }); }
        else { const prevW = keys88[keys88.length - 1]; x = prevW.x + keyW / 2; keys88.push({ m, black, x, idx: bi++, depth: 0, target: 0 }); }
      }
      const KY = Y0 + 0.095, KZ = 0.2;
      const placeKey = (k) => {
        te.set(k.depth * (k.black ? 0.07 : 0.06), 0, 0); tq.setFromEuler(te);
        tv.set(k.x, KY + (k.black ? 0.022 : 0), KZ); ts.set(1, 1, 1);
        tm.compose(tv, tq, ts);
        (k.black ? blackIM : whiteIM).setMatrixAt(k.idx, tm);
      };
      keys88.forEach(placeKey);
      // legs, casters, pedal lyre with three brass pedals, bench
      for (const [x, z] of [[-0.66, -0.1], [0.66, -0.1], [-0.5, -2.35]]) {
        const leg = add(new THREE.CylinderGeometry(0.075, 0.06, Y0 - 0.05, 12), lacquer, x, (Y0 - 0.05) / 2 + 0.05, z);
        add(new THREE.CylinderGeometry(0.09, 0.09, 0.05, 12), lacquer, x, Y0 - 0.06, z);
        add(new THREE.SphereGeometry(0.035, 8, 6), brass, x, 0.035, z);
      }
      add(new THREE.BoxGeometry(0.22, 0.05, 0.12), lacquer, 0, 0.09, 0.02);
      for (const sx of [-0.07, 0.07]) add(new THREE.BoxGeometry(0.025, Y0 - 0.1, 0.035), lacquer, sx, Y0 / 2, -0.02);
      const pedals = [-0.055, 0, 0.055].map((x) => { const pv = new THREE.Group(); pv.position.set(x, 0.1, 0.03); g.add(pv); add(new THREE.BoxGeometry(0.03, 0.014, 0.12), brass, 0, 0, 0.06, 0, 0, 0, pv); return pv; });
      const bench = new THREE.Group(); bench.position.set(0, 0, 0.82); g.add(bench);
      add(new THREE.BoxGeometry(0.9, 0.08, 0.38), lacquer, 0, 0.47, 0, 0, 0, 0, bench);
      add(new THREE.BoxGeometry(0.86, 0.07, 0.35), new THREE.MeshStandardMaterial({ color: 0x1a1210, roughness: 0.55 }), 0, 0.545, 0, 0, 0, 0, bench);
      for (const sx of [-0.4, 0.4]) for (const sz of [-0.15, 0.15]) add(new THREE.CylinderGeometry(0.025, 0.02, 0.44, 8), lacquer, sx, 0.22, sz, 0, 0, 0, bench);
      for (const sx of [-1, 1]) add(new THREE.CylinderGeometry(0.02, 0.02, 0.08, 10), brass, sx * 0.46, 0.43, 0, 0, 0, Math.PI / 2, bench);
      // colliders (case + bench)
      s.collider(-0.1, -1.25, W / 2 + 0.05, 1.45, -0.5, 1.1);
      s.collider(0, 0.82, 0.47, 0.22, -0.5, 0.58);
      const seat = s.world(0, 0, 0.84), approach = s.world(0, 0, 1.4);
      pianoRig = { g, keys88, placeKey, whiteIM, blackIM, pedals, seat, approach, yaw: f.rot + rr, sustain: false, byMidi: new Map(keys88.map((k) => [k.m, k])) };
      return pianoRig;
    };

    /* =================== THE SNOWLI VALLEY LODGE (front of the base area, facing the bottom of the runs) =================== */
    const ML = { x: -30, z: 973, rot: Math.PI, W: 46, D: 22 };
    const buildMainLodge = () => {
      const { W, D } = ML, hw = W / 2, hd = D / 2, DECK = 6.5, SIDE = 4;
      let gmax = -1e9;
      for (let lx = -hw - SIDE; lx <= hw + SIDE; lx += 2) for (let lz = -hd; lz <= hd + DECK; lz += 2) gmax = Math.max(gmax, sampleHeight(ML.x - lx, ML.z - lz));
      const Yf = gmax + 0.28, f = frame(ML.x, Yf, ML.z, ML.rot); ML.floorY = Yf;
      const groundAt = (lx, lz) => { const w = f.world(lx, 0, lz); return sampleHeight(w.x, w.z) - Yf; };
      const EH = 12, FL2 = 5.2, FL3 = 8.6, DIN0 = 3, DINC = 4.6;
      const extTimber = 0xa88868, lobbyIn = 0xe2caa8, stoneTint = 0xd2cabe;
      // ---- foundation, floors, wrap-around sun deck ----
      f.box(stoneMat, W + 0.5, 3.2, D + 0.5, 0, -1.6, 0, 0, 0, 0, stoneTint);
      f.box(stoneMat, W + 2 * SIDE, 3.1, DECK, 0, -1.65, hd + DECK / 2, 0, 0, 0, 0xbab2a6);
      for (const sx of [-1, 1]) f.box(stoneMat, SIDE, 3.1, D, sx * (hw + SIDE / 2), -1.65, 0, 0, 0, 0, 0xbab2a6);
      f.box(timberMat, W + 2 * SIDE, 0.12, DECK, 0, -0.06, hd + DECK / 2, 0, 0, 0, 0xb89a7a);
      for (const sx of [-1, 1]) f.box(timberMat, SIDE, 0.12, D + 0.5, sx * (hw + SIDE / 2), -0.06, 0, 0, 0, 0, 0xb89a7a);
      for (let k = 0; k < 9; k++) f.ibox(roofSnowMat, 1.6 + vrand() * 3, 0.04, 0.4 + vrand() * 0.6, (vrand() - 0.5) * (W + 6), 0.02, hd + DECK - 0.3 - vrand() * 0.4);
      f.box(tilesMat, DIN0 + hw - 0.2, 0.03, D - 0.4, (-hw + DIN0) / 2, 0.015, 0);
      f.box(plankMat, hw - DIN0 - 0.2, 0.03, D - 0.4, (hw + DIN0) / 2, 0.015, 0);
      f.collider(0, DECK / 2, hw + SIDE, hd + DECK / 2, -3.2, 0);
      // ---- walls: fieldstone ground floor, timber above, warm timber lining in the lobby, panelling in the tavern ----
      const outer = { outMat: timberMat, outTint: extTimber, baseMat: stoneMat, baseTint: stoneTint, baseH: FL2, t: 0.45 };
      const lob = { ...outer, inMat: timberMat, inTint: lobbyIn }, din = { ...outer, inMat: panelMat, inTint: 0xffffff, inY1: DINC };
      const win = (c, w, s, t, up) => ({ c, w, holes: up ? [{ s, t }, { s: 6.0, t: 10.8 }] : [{ s, t }] });
      sWall(f, "x", hd, -hw, DIN0, EH, [win(-19.6, 3.6, 0.5, 4.4, true), win(-15, 3.2, 0.5, 4.4), { c: -10, w: 4.4, holes: [{ s: 0, t: 3.8, door: true }] }, win(-5, 3.2, 0.5, 4.4), win(-0.4, 3.6, 0.5, 4.4, true)], { ...lob, n: -1 });
      sWall(f, "x", hd, DIN0, hw, EH, [6.5, 11, 15.5, 20].map((c) => win(c, 3.0, 0.7, 3.9)), { ...din, n: -1 });
      sWall(f, "x", -hd, -hw, DIN0, EH, [win(-20.5, 3, 0.6, 4.4, true), { c: -10, w: 3.6, holes: [{ s: 0, t: 3.4, door: true }, { s: 6.0, t: 10.8 }] }, win(-1.5, 3, 0.6, 4.4, true)], { ...lob, n: 1 });
      sWall(f, "x", -hd, DIN0, hw, EH, [], { ...din, n: 1 });
      sWall(f, "z", -hw, -hd + 0.22, hd - 0.22, EH, [win(-7.8, 3, 0.5, 4.4, true), win(7.8, 3, 0.5, 4.4, true)], { ...lob, n: 1 });
      sWall(f, "z", hw, -hd + 0.22, hd - 0.22, EH, [-4.4, -1.4, 1.6, 4.6, 7.6].map((c) => win(c, 1.6, 0.9, 2.9)), { ...din, n: -1 });
      // lobby / tavern partition with the open timber archway
      sWall(f, "z", DIN0, -hd + 0.22, hd - 0.22, EH, [{ c: 1, w: 4.2, holes: [{ s: 0, t: 3.8, door: true }] }], { outMat: timberMat, outTint: lobbyIn, inMat: panelMat, inTint: 0xffffff, inY1: DINC, n: 1, t: 0.4 });
      for (const sz of [-1, 1]) f.geo(darkWoodMat, new THREE.CylinderGeometry(0.26, 0.3, 3.9, 12), DIN0 - 0.34, 1.95, 1 + sz * 2.38);
      const arch = new THREE.TorusGeometry(2.38, 0.2, 8, 24, Math.PI); arch.rotateY(Math.PI / 2);
      f.geo(darkWoodMat, arch, DIN0 - 0.34, 3.0, 1, 0, 0, 0, 1, 0.42, 1);
      f.box(darkWoodMat, 0.5, 0.4, 5.6, DIN0 - 0.34, 4.1, 1);
      label(f, "Après Bar", DIN0 - 0.6, 4.55, 1, -Math.PI / 2, 2.6, 0.42, false, 0);
      // tavern ceiling (two more storeys sit above it), heavy beams
      f.box(timberMat, hw - DIN0, 0.3, D - 0.2, (hw + DIN0) / 2, DINC + 0.15, 0, 0, 0, 0, 0xc8a888);
      for (let x = DIN0 + 1.6; x < hw - 0.5; x += 3.2) f.box(darkWoodMat, 0.32, 0.36, D - 0.3, x, DINC - 0.18, 0);
      // exterior storey bands, corner posts, decorative upper windows + balconies on the tavern wing
      for (const yy of [FL2, FL3]) { for (const sz of [1, -1]) f.box(darkWoodMat, W + 0.7, 0.3, 0.14, 0, yy, sz * (hd + 0.3)); for (const sx of [1, -1]) f.box(darkWoodMat, 0.14, 0.3, D + 0.6, sx * (hw + 0.3), yy, 0); }
      for (const sx of [-1, 1]) for (const sz of [-1, 1]) f.geo(darkWoodMat, new THREE.CylinderGeometry(0.34, 0.38, EH, 12), sx * (hw + 0.05), EH / 2, sz * (hd + 0.05));
      for (const c of [6.5, 11, 15.5, 20]) for (const yy of [6.9, 10.1]) { addWindow(f, c, yy, hd + 0.23, 0, 1.6, 1.9, true); addWindow(f, c, yy, -hd - 0.23, Math.PI, 1.6, 1.9, true); }
      for (const c of [-6, 0, 6]) for (const yy of [6.9, 10.1]) addWindow(f, hw + 0.23, yy, c, Math.PI / 2, 1.6, 1.9, true);
      for (const c of [8.75, 17.75]) { addBalcony(f, c, FL3 - 0.1, hd + 0.23, 0, 3.6); addBalcony(f, c, FL3 - 0.1, -hd - 0.23, Math.PI, 3.6); }
      // ---- the roof: deep eaves, snow load, icicles; vaulted over the lobby ----
      const pitch = 0.65, a = Math.atan(pitch), ridge = roofGable(f, W, D, EH, pitch, 2.4, timberMat, true, undefined, extTimber);
      gableFill(f, DIN0, EH, hd + 0.05, pitch, timberMat, lobbyIn, 0.4); // closes the lobby vault over the partition
      const lineY = (zAbs) => ridge - zAbs * pitch;
      for (const sg of [1, -1]) { // tongue-and-groove lining under the slabs, lobby only
        const zc = (sg * hd) / 2, yc = lineY(hd / 2) - Math.cos(a) * 0.05;
        f.box(timberMat, hw + DIN0 - 0.2, 0.06, hd / Math.cos(a) + 0.4, (-hw + DIN0) / 2, yc, zc - sg * Math.sin(a) * 0.05, 0, sg * a, 0, 0xd8b890);
      }
      for (const x of [-20, -14.5, -9, -3.5]) { // king-post trusses, struts, iron straps
        f.box(darkWoodMat, 0.42, 0.55, D - 0.4, x, EH - 0.45, 0);
        f.box(darkWoodMat, 0.38, ridge - EH, 0.38, x, (EH + ridge) / 2 - 0.25, 0);
        for (const sg of [1, -1]) {
          f.box(darkWoodMat, 0.4, 0.45, hd / Math.cos(a), x, lineY(hd / 2) - 0.35, (sg * hd) / 2, 0, sg * a, 0);
          f.box(darkWoodMat, 0.26, 0.26, 4.4, x, EH + 1.6, sg * 2.1, 0, -sg * 0.82, 0);
          f.ibox(ironMat, 0.44, 0.06, 0.6, x, EH - 0.17, sg * 1.2);
        }
        for (const sz of [-1, 1]) f.box(darkWoodMat, 0.5, 1.1, 0.5, x, EH - 1.1, sz * (hd - 0.45)); // corbels
      }
      for (const sg of [1, -1]) f.geo(darkWoodMat, new THREE.CylinderGeometry(0.24, 0.24, hw + DIN0, 10).rotateZ(Math.PI / 2), (-hw + DIN0) / 2, lineY(5.5) - 0.42, sg * 5.5);
      f.geo(darkWoodMat, new THREE.CylinderGeometry(0.3, 0.3, hw + DIN0, 10).rotateZ(Math.PI / 2), (-hw + DIN0) / 2, ridge - 0.5, 0);
      // dormers on the tavern wing
      for (const dx of [9, 17]) for (const sg of [1, -1]) {
        const zf = sg * 7.6, s = f.sub(dx, 0, zf - sg * 0.9, Math.PI / 2);
        f.box(timberMat, 3.0, 2.3, 0.3, dx, lineY(7.6) + 0.9, zf, 0, 0, 0, extTimber);
        for (const sx of [-1, 1]) f.box(timberMat, 0.25, 2.3, 2.4, dx + sx * 1.4, lineY(7.6) + 0.9, zf - sg * 1.0, 0, 0, 0, extTimber);
        addWindow(f, dx, lineY(7.6) + 0.95, zf + sg * 0.16, sg > 0 ? 0 : Math.PI, 1.3, 1.3);
        roofGable(s, 2.6, 3.0, lineY(7.6) + 2.05, 0.9, 0.35, timberMat, true, undefined, extTimber);
      }
      // massive fieldstone chimneys: fireplace stack at the lobby end, a second one through the tavern roof
      f.box(stoneMat, 2.6, ridge + 3.2 + 3, 3.6, -hw - 1.5, (ridge + 3.2 - 3) / 2, 0, 0, 0, 0, 0xd8d0c4);
      f.box(stoneMat, 3.0, 0.3, 4.0, -hw - 1.5, ridge + 3.3, 0, 0, 0, 0, 0x9a948a);
      f.box(roofSnowMat, 2.8, 0.18, 3.8, -hw - 1.5, ridge + 3.55, 0);
      f.collider(-hw - 1.5, 0, 1.3, 1.8, -3, ridge + 3);
      f.box(stoneMat, 1.9, ridge + 2.6 - lineY(5) + 1, 1.9, 16, (ridge + 2.6 + lineY(5) - 1) / 2, -5, 0, 0, 0, 0xd8d0c4);
      f.box(roofSnowMat, 2.0, 0.18, 2.0, 16, ridge + 2.7, -5);
      // ---- grand timber portico over the front doors ----
      for (const [px, pz] of [[-14.6, 17.0], [-5.4, 17.0], [-14.6, 11.75], [-5.4, 11.75]]) {
        f.box(stoneMat, 1.1, 1.0, 1.1, px, 0.5, pz, 0, 0, 0, 0xc8c0b4);
        f.geo(darkWoodMat, new THREE.CylinderGeometry(0.3, 0.36, 5.0, 12), px, 3.5, pz);
        f.collider(px, pz, 0.58, 0.58, -1, 6);
        const w = f.world(px, 2.6, pz + (pz > 14 ? 0.62 : -0.62)); f.ibox(lanternMat, 0.3, 0.42, 0.3, px, 2.6, pz + (pz > 14 ? 0.62 : -0.62)); addGlow(w.x, w.y, w.z, 1.8);
      }
      for (const pz of [17.0, 11.75]) f.box(darkWoodMat, 10.2, 0.55, 0.5, -10, 6.25, pz);
      for (const px of [-14.6, -5.4]) f.box(darkWoodMat, 0.5, 0.55, 6.0, px, 6.25, 14.38);
      roofGable(f.sub(-10, 0, 14.4, Math.PI / 2), 6.6, 11.2, 6.5, 0.75, 0.55, timberMat, true, undefined, extTimber);
      f.box(timberMat, 5.8, 0.95, 0.12, -10, 7.75, 17.7, 0, 0, 0, 0x4a3020);
      label(f, "Snowli Valley Lodge", -10, 7.75, 17.77, 0, 5.4, 0.82, false, 0);
      // ---- deck railings, stairs, back porch ----
      const dz1 = hd + DECK - 0.12, ex = hw + SIDE - 0.12;
      railRun(f, -ex, dz1, -13.2, dz1); railRun(f, -6.8, dz1, 11.2, dz1); railRun(f, 14.8, dz1, ex, dz1);
      railRun(f, ex, -hd + 0.1, ex, dz1); railRun(f, -ex, -hd + 0.1, -ex, 7.6); railRun(f, -ex, 11.4, -ex, dz1);
      railRun(f, -ex, -hd + 0.1, -hw - 0.3, -hd + 0.1); railRun(f, hw + 0.3, -hd + 0.1, ex, -hd + 0.1);
      steps(f, -10, hd + DECK, 0, 1, 6.2, -groundAt(-10, hd + DECK + 0.6));
      steps(f, 13, hd + DECK, 0, 1, 3.4, -groundAt(13, hd + DECK + 0.6));
      steps(f, -hw - SIDE, 9.5, -1, 0, 3.6, -groundAt(-hw - SIDE - 0.6, 9.5));
      f.box(timberMat, 7.2, 0.12, 2.6, -10, -0.06, -hd - 1.3, 0, 0, 0, 0xb89a7a);
      f.box(stoneMat, 7.0, 3.0, 2.4, -10, -1.62, -hd - 1.3, 0, 0, 0, 0xbab2a6);
      f.collider(-10, -hd - 1.3, 3.6, 1.3, -3.2, 0);
      steps(f, -10, -hd - 2.6, 0, -1, 4.2, -groundAt(-10, -hd - 3.2));
      for (const sx of [-1, 1]) railRun(f, -10 + sx * 3.5, -hd - 0.2, -10 + sx * 3.5, -hd - 2.5);
      // ======== interior: Grand Lobby + Fireside Lounge (vaulted to the ridge) ========
      fireplace(f, -hw + 0.22, 0, Math.PI / 2, 6.4, EH);
      rug(f, -16.6, 0, 6.4, 8.6, 0, rugMats[0]);
      sofa(f, -12.9, 0, -Math.PI / 2, 3.0, 0x5a3220); sofa(f, -16.6, 4.1, Math.PI, 2.8, 0x6a3a22); sofa(f, -16.6, -4.1, 0, 2.8, 0x6a3a22);
      coffeeTable(f, -16.6, 0, Math.PI / 2, 2.0, 0.95); tableLamp(f, -12.9, 2.25); tableLamp(f, -12.9, -2.25);
      sofa(f, -20.4, -6.4, Math.PI * 0.18, 1.1, 0x3a2418); sofa(f, -1.4, 6.2, -Math.PI * 0.6, 1.1, 0x3a2418); sofa(f, -1.0, 8.6, -Math.PI * 0.4, 1.1, 0x3a2418);
      rug(f, -6.2, 6.0, 5.2, 4.2, 0, rugMats[2]);
      sofa(f, -6.2, 7.9, Math.PI, 2.6); sofa(f, -6.2, 4.1, 0, 2.6); coffeeTable(f, -6.2, 6.0, 0, 1.6, 0.8);
      rug(f, -6.6, -5.0, 4.4, 3.6, 0, rugMats[1]);
      sofa(f, -8.4, -5.0, Math.PI / 2, 1.1, 0x7a4a2a); sofa(f, -4.8, -5.0, -Math.PI / 2, 1.1, 0x7a4a2a); coffeeTable(f, -6.6, -5.0, Math.PI / 2, 0.8, 0.7);
      reception(f, -15.4, -7.6, 6.4);
      keyWall(f, -15.4, -hd + 0.25, 0);
      luggageCart(f, -6.4, -8.6, 0.4); luggageCart(f, -3.4, -9.2, -0.3);
      bookcase(f, -1.0, -hd + 0.24, 0, 3.4, 3.0); bookcase(f, 2.55, -6.6, -Math.PI / 2, 3.6, 3.0);
      buildPlayablePiano(f, -18.4, 7.6, Math.PI / 2); // concert grand beside the fireplace; the pianist faces the fire wall + mountain window
      rug(f, -19.4, 7.6, 4.0, 3.8, 0, rugMats[1]);
      for (const [x, z, b] of [[-22.2, -10.2, 1.3], [-22.2, 10.2, 1.3], [2.3, 10.2, 1.1], [-10, -10.3, 0.9], [-13.2, 10.3, 1.0], [2.3, -10.2, 1.0]]) plant(f, x, z, b);
      for (const [x, z, ry] of [[-6.5, -hd + 0.24, 0], [-21.3, -hd + 0.24, 0], [2.78, -1.9, -Math.PI / 2]]) poster(f, x, 2.6, z, ry, 1.0, 1.4);
      for (const x of [-17.25, -11.75, -6.25]) wagonWheel(f, x, EH - 0.6, 0, x === -17.25 ? 1.8 : 1.5, 4.6);
      for (const [x, z, ry] of [[-hw + 0.25, -4.6, Math.PI / 2], [-hw + 0.25, 4.6, Math.PI / 2], [-12.4, -hd + 0.25, 0], [-12.4, hd - 0.25, Math.PI], [-17.4, hd - 0.25, Math.PI], [-7.6, hd - 0.25, Math.PI], [-2.6, hd - 0.25, Math.PI]]) sconce(f, x, 3.0, z, ry);
      label(f, "Fireside Lounge", -hw + 1.55, 6.6, 0, Math.PI / 2, 3.0, 0.46, false, 0);
      // ======== interior: Fine Dining + Après-Ski Tavern ========
      bar(f, 13, -7.9, 12, -hd + 0.25, "Après Bar");
      for (const yy of [1.35, 1.8, 2.25]) f.ibox(backlitMat, 11.4, 0.02, 0.03, 13, yy - 0.035, -hd + 0.58);
      for (let k = 0; k < 4; k++) { const w = f.world(8.5 + k * 3, 1.85, -hd + 0.4); addGlow(w.x, w.y, w.z, 1.6); }
      for (const z of [-4.4, -1.4, 1.6, 4.6, 7.6]) { booth(f, 21.4, z, 0); pendant(f, 21.0, DINC, z, 1.7); }
      for (const x of [7, 10.6, 14.2, 17.6]) for (const z of [-3.6, 0.4, 4.4, 8.4]) { diningTable(f, x, z, (x + z) % 3 > 1 ? 2 : 4); pendant(f, x, DINC, z, 1.9); }
      wineWall(f, DIN0 + 0.22, -6.4, Math.PI / 2, 7.2, 4.2);
      hostStand(f, 4.6, 4.4, -Math.PI / 2);
      for (const [x, z, b] of [[3.8, 10.1, 1.1], [22.2, -10.0, 1.2], [3.8, -2.0, 0.9]]) plant(f, x, z, b);
      for (const [x, z, ry] of [[DIN0 + 0.22, 7.6, Math.PI / 2], [6.5, hd - 0.25, Math.PI]]) poster(f, x, 2.7, z, ry, 0.9, 1.25);
      // lights, indoor zone
      addSpot(f, -20.4, 1.4, 0, 34, 15, 1); addSpot(f, -11.75, 6.2, 0, 40, 22); addSpot(f, 12, 3.6, 2, 32, 16); addSpot(f, 13, 3.0, -8.2, 20, 10);
      addZone(f, -hw, hw, -hd, hd, -0.5, ridge);
      chimneys.push(f.world(-hw - 1.5, ridge + 3.8, 0), f.world(16, ridge + 2.9, -5));
      // volumetric sunbeams slanting through the sun-side windows + floating dust motes
      const Ld = SUN_DIR.clone().negate();
      // (the old translucent shaft meshes are gone: light shafts now come from the real sun shadow map + the screen-space god-ray pass)
      const nM = 520, mp = new Float32Array(nM * 3), base = [];
      for (let i = 0; i < nM; i++) { const lx = -22 + Math.random() * 44, lz = -10 + Math.random() * 20, ly = 0.4 + Math.random() * (lx < DIN0 ? 9 : 3.8), w = f.world(lx, ly, lz); base.push(w); mp[i * 3] = w.x; mp[i * 3 + 1] = w.y; mp[i * 3 + 2] = w.z; }
      const mg = new THREE.BufferGeometry(); mg.setAttribute("position", new THREE.BufferAttribute(mp, 3));
      const motes = new THREE.Points(mg, new THREE.PointsMaterial({ color: 0xfff0d0, size: 0.022, transparent: true, opacity: 0.55, depthWrite: false, blending: THREE.AdditiveBlending }));
      scene.add(motes); dust.push({ motes, base, mp, c: f.world(0, 4, 0) });
      return { f, Yf, ridge, groundAt };
    };

    /* =================== Village Ski & Boot Boutique + Pâtisserie café (enterable, on Bridge Street) =================== */
    const buildBoutique = (o) => {
      const W = o.hx * 2, D = o.hz * 2, hw = W / 2, hd = D / 2, H1 = 3.7, H = 7.0;
      let gmax = -1e9; for (const [a, b] of [[-1, -1], [1, -1], [-1, 1], [1, 1], [0, 0], [0, 1.25]]) { const c = Math.cos(o.rot), s = Math.sin(o.rot); gmax = Math.max(gmax, sampleHeight(o.cx + a * hw * c + b * hd * s, o.cz - a * hw * s + b * hd * c)); }
      const f = frame(o.cx, gmax + 0.12, o.cz, o.rot), Yf = gmax + 0.12;
      const groundAt = (lx, lz) => { const w = f.world(lx, 0, lz); return sampleHeight(w.x, w.z) - Yf; };
      f.box(stoneMat, W + 0.3, 2.2, D + 0.3, 0, -1.1, 0, 0, 0, 0, 0xc8c0b4);
      f.box(plankMat, W - 0.4, 0.03, D - 0.4, 0, 0.015, 0);
      f.collider(0, 0, hw + 0.15, hd + 0.15, -2.2, 0);
      const out = { outMat: stuccoMat, outTint: 0xf2e6cf, baseMat: stoneMat, baseTint: 0xe0d8cc, baseH: 0.9, inMat: timberMat, inTint: 0xe8d4b8, inY1: H1, t: 0.4 };
      const shop = (c, w) => ({ c, w, holes: [{ s: 0.45, t: 2.9 }] });
      sWall(f, "x", hd, -hw, hw, H, [shop(-5.2, 4.0), { c: 0, w: 3.0, holes: [{ s: 0, t: 2.9, door: true }] }, shop(5.2, 4.0)], { ...out, n: -1 });
      sWall(f, "x", -hd, -hw, hw, H, [], { ...out, n: 1 });
      sWall(f, "z", -hw, -hd + 0.2, hd - 0.2, H, [{ c: 2.0, w: 2.2, holes: [{ s: 0.9, t: 2.7 }] }], { ...out, n: 1 });
      sWall(f, "z", hw, -hd + 0.2, hd - 0.2, H, [{ c: 2.0, w: 2.2, holes: [{ s: 0.9, t: 2.7 }] }], { ...out, n: -1 });
      f.box(timberMat, W - 0.3, 0.3, D - 0.3, 0, H1 + 0.15, 0, 0, 0, 0, 0xd8c0a0);
      for (let x = -hw + 2; x < hw - 0.5; x += 2) f.box(darkWoodMat, 0.26, 0.3, D - 0.4, x, H1 - 0.15, 0);
      halfTimber(f, W - 0.2, H1 + 0.4, H, hd + 0.12, 0, true); halfTimber(f, W - 0.2, H1 + 0.4, H, -hd - 0.12, Math.PI, true);
      for (const c of [-5, -1.7, 1.7, 5]) { addWindow(f, c, 5.3, hd + 0.2, 0, 1.2, 1.5, true); addWindow(f, c, 5.3, -hd - 0.2, Math.PI, 1.2, 1.5, true); }
      addBalcony(f, 0, H1 + 0.6, hd + 0.2, 0, 4.6);
      roofGable(f, W, D, H, 0.7, 1.4, timberMat, true, undefined, 0xd8c0a0);
      // awnings + signs over the two shopfronts
      for (const [c, nm] of [[-5.2, "Ski & Boot"], [5.2, "Café"]]) {
        f.iget("awn", unitBox, awningMat, c, 3.25, hd + 0.75, 0, 0.45, 0, 4.4, 0.05, 1.3, undefined, true);
        f.box(timberMat, 3.2, 0.5, 0.1, c, 3.85, hd + 0.26, 0, 0, 0, 0x3a2414);
        label(f, nm, c, 3.85, hd + 0.31, 0, 3.0, 0.44, false, 0);
      }
      steps(f, 0, hd + 0.2, 0, 1, 3.4, -groundAt(0, hd + 0.8));
      for (const sx of [-1, 1]) { const w = f.world(sx * 1.85, 2.4, hd + 0.35); f.ibox(lanternMat, 0.24, 0.34, 0.24, sx * 1.85, 2.4, hd + 0.35); addGlow(w.x, w.y, w.z, 1.4); }
      // ---- interior: ski & boot side (local -x) ----
      skiWall(f, -4.3, -hd + 0.22, 0, 6.6);
      helmetCubbies(f, -hw + 0.22, -1.6, Math.PI / 2, 7, 4);
      bootWall(f, -hw + 0.22, 3.0, Math.PI / 2, 2.8);
      goggleCase(f, -4.2, 0.4, 0.15);
      fittingStation(f, -2.0, 3.4, Math.PI);
      checkout(f, -1.4, -2.0, Math.PI * 0.5);
      poster(f, -6.2, 2.5, -hd + 0.26, 0, 0.9, 1.2); poster(f, -1.2, 2.5, -hd + 0.26, 0, 0.9, 1.2);
      // ---- interior: pâtisserie + espresso side (local +x) ----
      espressoBar(f, 4.6, -hd + 0.22, 0, 4.4);
      pastryCase(f, 4.6, -2.3, Math.PI, 3.6);
      bistro(f, 2.2, 2.6); bistro(f, 5.4, 3.6); bistro(f, 6.4, 0.9);
      label(f, "Café", 4.6, 3.05, -hd + 0.25, 0, 1.6, 0.36, false, 0);
      for (const x of [3.0, 4.6, 6.2]) pendant(f, x, H1, -2.3, 1.2);
      for (const x of [-5.4, -2.6]) pendant(f, x, H1, 0.6, 1.0);
      plant(f, 0.5, -hd + 0.6, 1.0); plant(f, hw - 0.6, hd - 0.6, 0.9);
      addSpot(f, 4.4, 2.8, -1.4, 18, 10); addSpot(f, -3.6, 2.8, 0.6, 18, 10);
      addZone(f, -hw, hw, -hd, hd, -0.5, H1);
      return { f, Yf };
    };


    /* =================== Matterhorn Fondue & Alpine Steakhouse + Wasatch Powder Works: walk-in village shops =================== */
    const copperMat = plain(0xb4683a, 0.28, 1);
    const fonduePot = (f, x, y, z) => {
      f.iget("cyl", cylGeo, copperMat, x, y + 0.07, z, 0, 0, 0, 0.13, 0.14, 0.13);
      f.iget("cyl", cylGeo, paintMat, x, y + 0.145, z, 0, 0, 0, 0.115, 0.01, 0.115, 0xf0c050);
      f.iget("cyl", cylGeo, ironMat, x, y - 0.03, z, 0, 0, 0, 0.15, 0.05, 0.15);
      for (const sg of [-1, 1]) f.ibox(ironMat, 0.2, 0.02, 0.02, x + sg * 0.17, y + 0.12, z);
      f.iget("sphere", sphereGeo, fireMat, x, y - 0.05, z + 0.12, 0, 0, 0, 0.03, 0.05, 0.03, undefined, false);
      for (const a of [0.8, 2.4, 4.0]) f.ibox(chromeMat, 0.012, 0.012, 0.3, x + Math.cos(a) * 0.19, y + 0.2, z + Math.sin(a) * 0.19, undefined, a, 0.4);
    };
    const cellarWall = (f, x, z, ry, len, rows = 6) => { // glass-front, back-lit bottle wall
      const s = f.sub(x, 0, z, ry);
      s.box(darkWoodMat, len + 0.2, 2.7, 0.3, 0, 1.35, 0.15, 0, 0, 0, 0x6a4a30);
      s.ibox(backlitMat, len, 2.3, 0.02, 0, 1.4, 0.3);
      for (let j = 0; j < rows; j++) {
        const yy = 0.5 + j * 0.34;
        s.ibox(darkWoodMat, len, 0.03, 0.28, 0, yy, 0.32);
        for (let bx = -len / 2 + 0.12; bx < len / 2 - 0.1; bx += 0.115) s.iget("bottle", bottleGeo, bottleMat, bx, yy + 0.015, 0.33, 0, 0, 0, 1, 0.9, 1, pick([0x2a5a2a, 0x7a4a12, 0xe8e0c8, 0x8a1a1a, 0x1a3a6a, 0x3a2a1a]), false);
      }
      s.ibox(glassDoorMat, len, 2.3, 0.03, 0, 1.4, 0.55);
      for (let i = 0; i <= Math.round(len / 1.2); i++) s.ibox(goldMat, 0.04, 2.3, 0.05, -len / 2 + (i * len) / Math.round(len / 1.2), 1.4, 0.56);
      s.ibox(darkWoodMat, len + 0.2, 0.7, 0.55, 0, 0.35, 0.3); // cabinet base
      const w = s.world(0, 1.4, 1.0); addGlow(w.x, w.y, w.z, 3.0);
      s.collider(0, 0.3, len / 2, 0.4, -0.5, 2.7);
    };
    const hearthOven = (f, x, z, ry) => { // stone dome oven with a live fire
      const s = f.sub(x, 0, z, ry);
      s.box(stoneMat, 2.4, 1.0, 2.0, 0, 0.5, 0, 0, 0, 0, 0xcfc7b8);
      s.geo(stoneMat, new THREE.SphereGeometry(1.2, 18, 10, 0, Math.PI * 2, 0, Math.PI / 2), 0, 1.0, 0, 0, 0, 0, 1, 0.85, 0.95, 0xd8cfc0);
      s.box(stoneMat, 0.9, 1.9, 0.9, 0, 2.0, -0.55, 0, 0, 0, 0xb8b0a0);
      s.ibox(sootMat, 0.8, 0.55, 0.08, 0, 1.35, 0.93); s.ibox(darkWoodMat, 0.95, 0.07, 0.1, 0, 1.66, 0.95);
      s.ibox(darkWoodMat, 0.2, 0.7, 0.4, 1.35, 0.35, 0.8); for (let k = 0; k < 6; k++) s.iget("log", logGeo, woodMat, 1.35 + (k % 2) * 0.05, 0.12 + Math.floor(k / 2) * 0.17, 0.75, Math.PI / 2, 0, 0, 0.08, 0.08, 0.5, 0xc8a080);
      const fg = new THREE.Group(); fg.position.copy(s.world(0, 1.15, 0.75)); const flames = [];
      for (let k = 0; k < 4; k++) { const m = new THREE.Mesh(fireGeo, fireMat); m.position.set((k - 1.5) * 0.14, 0, (vrand() - 0.5) * 0.1); m.scale.setScalar(0.7); fg.add(m); flames.push(m); }
      scene.add(fg); const gw = s.world(0, 1.4, 1.1);
      firepits.push({ flames, glow: addGlow(gw.x, gw.y, gw.z, 3.0), phase: vrand() * 9, pos: gw });
      s.collider(0, 0, 1.3, 1.1, -0.5, 3);
    };
    const copperRack = (f, x, y, z, ry, len) => { // pot rack hanging from the beams
      const s = f.sub(x, y, z, ry);
      s.ibox(ironMat, len, 0.05, 0.05, 0, 0, 0); for (const sg of [-1, 1]) s.iget("cyl", cylGeo, ironMat, sg * len * 0.45, 0.35, 0, 0, 0, 0, 0.01, 0.7, 0.01, undefined, false);
      for (let i = 0; i < Math.floor(len / 0.35); i++) { const px = -len / 2 + 0.2 + i * 0.35, r = 0.09 + (i % 3) * 0.03; s.iget("cyl", cylGeo, copperMat, px, -0.2 - r, 0, 0, 0, 0, r, r * 1.3, r); s.ibox(ironMat, 0.01, 0.16, 0.01, px, -0.1, 0); }
    };
    const heatPass = (f, x, z, ry, len) => { // chef's pass: stone counter, heat lamps, plated dishes, range behind
      const s = f.sub(x, 0, z, ry);
      s.box(panelMat, len, 1.05, 0.7, 0, 0.525, 0, 0, 0, 0, 0xffffff); s.box(stoneMat, len + 0.1, 0.06, 0.95, 0, 1.08, 0.05, 0, 0, 0, 0x4a4440);
      s.ibox(steelMat, len, 0.05, 0.5, 0, 1.75, -0.05);
      for (let i = 0; i < Math.floor(len / 1.3); i++) {
        const px = -len / 2 + 0.7 + i * 1.3;
        s.iget("cone", coneGeo, heaterMat, px, 1.68, -0.05, 0, 0, 0, 0.16, 0.16, 0.16, undefined, false); const w = s.world(px, 1.55, 0.05); addGlow(w.x, w.y, w.z, 1.1);
        s.iget("cyl", cylGeo, ceramicMat, px, 1.12, 0.1, 0, 0, 0, 0.17, 0.015, 0.17); s.iget("sphere", sphereGeo, foodMat, px, 1.15, 0.1, 0, 0, 0, 0.07, 0.04, 0.07); s.iget("sphere", sphereGeo, plantMat2, px + 0.07, 1.16, 0.06, 0, 0, 0, 0.03, 0.02, 0.03);
      }
      for (let i = 0; i < 3; i++) s.ibox(ironMat, 0.03, 0.55, 0.03, -len / 2 + 0.3 + i * (len - 0.6) / 2, 1.5, -0.05);
      // range + prep counter behind the pass
      s.ibox(steelMat, len, 0.92, 0.75, 0, 0.46, -1.35); s.ibox(ironMat, len * 0.5, 0.06, 0.7, -len * 0.2, 0.95, -1.35);
      for (let i = 0; i < 4; i++) { s.iget("cyl", cylGeo, copperMat, -len * 0.38 + i * 0.5, 1.07, -1.35, 0, 0, 0, 0.17, 0.2, 0.17); const w = s.world(-len * 0.38 + i * 0.5, 1.0, -1.2); if (i < 2) addGlow(w.x, w.y, w.z, 0.6); }
      s.ibox(steelMat, len * 0.55, 0.6, 0.9, -len * 0.2, 2.5, -1.7); // extraction hood
      s.collider(0, 0, len / 2 + 0.2, 0.5, -0.5, 1.2); s.collider(0, -1.35, len / 2, 0.4, -0.5, 1.2);
    };
    const tuneBench = (f, x, z, ry) => { // ski tuning bench: clamped ski, vise, waxing iron, P-tex, edge tools
      const s = f.sub(x, 0, z, ry);
      s.box(timberMat, 2.6, 0.08, 0.85, 0, 0.92, 0, 0, 0, 0, 0xb89878);
      for (const sx of [-1.15, 1.15]) for (const sz of [-0.32, 0.32]) s.ibox(darkWoodMat, 0.08, 0.9, 0.08, sx, 0.45, sz);
      s.ibox(darkWoodMat, 2.5, 0.05, 0.7, 0, 0.3, 0);
      for (const sx of [-0.8, 0.8]) { s.ibox(ironMat, 0.2, 0.22, 0.14, sx, 1.07, -0.12); s.ibox(chromeMat, 0.04, 0.04, 0.3, sx, 1.07, -0.34); }
      s.ibox(paintMat, 2.0, 0.02, 0.1, 0, 1.2, -0.12, pick(SKI_COLS)); s.ibox(darkWoodMat, 1.9, 0.015, 0.09, 0, 1.19, -0.12, 0x111111);
      s.ibox(steelMat, 0.22, 0.09, 0.12, 0.75, 0.99, 0.25); s.ibox(paintMat, 0.2, 0.05, 0.1, 0.75, 1.045, 0.25, 0xd02a2a);
      const w = s.world(0.75, 1.0, 0.25); addGlow(w.x, w.y, w.z, 0.5);
      for (let i = 0; i < 3; i++) s.ibox(paintMat, 0.05, 0.05, 0.16, -0.4 + i * 0.1, 0.98, 0.25, pick([0xf2f2f2, 0xd8d8d8, 0xffb000]));
      for (let i = 0; i < 4; i++) s.ibox(ironMat, 0.025, 0.025, 0.2, 0.1 + i * 0.1, 0.97, 0.3, undefined, i * 0.2);
      s.ibox(steelMat, 0.14, 0.14, 0.34, -0.95, 1.02, 0.28);
      s.collider(0, 0, 1.4, 0.5, -0.5, 1.0);
    };
    const pegboard = (f, x, z, ry, len) => {
      const s = f.sub(x, 0, z, ry);
      s.box(timberMat, len, 1.1, 0.05, 0, 1.55, 0.03, 0, 0, 0, 0x8a6a50);
      for (let i = 0; i < Math.floor(len / 0.3); i++) { const px = -len / 2 + 0.2 + i * 0.3, h = 0.2 + (i % 4) * 0.08; s.ibox(i % 2 ? ironMat : steelMat, 0.035, h, 0.03, px, 1.75 - (i % 3) * 0.25, 0.07); s.ibox(paintMat, 0.06, 0.1, 0.03, px, 1.55 - (i % 3) * 0.2, 0.07, pick([0xd02a2a, 0x1f6fd1, 0xffb000])); }
    };
    const brannock = (f, x, z, ry) => { const s = f.sub(x, 0, z, ry); s.ibox(steelMat, 0.32, 0.025, 0.9, 0, 0.02, 0); s.ibox(ironMat, 0.34, 0.03, 0.03, 0, 0.04, 0.2); s.ibox(ironMat, 0.03, 0.04, 0.5, 0.12, 0.045, 0.1); s.ibox(ironMat, 0.3, 0.06, 0.04, 0, 0.05, -0.43); };
    const boardRack = (f, x, z, ry, len) => { // snowboard wall: boards on angled pegs
      const s = f.sub(x, 0, z, ry);
      s.box(timberMat, len, 2.3, 0.06, 0, 1.2, 0.03, 0, 0, 0, 0x6a4a34);
      for (let k = -len / 2 + 0.25; k < len / 2 - 0.15; k += 0.3) { const c = pick([0xff5a1f, 0x1f8fff, 0xffd400, 0x00b36b, 0xd0206a, 0x7a3aa0, 0xf2f2f2]), hh = 1.45 + vrand() * 0.25; s.ibox(paintMat, 0.27, hh, 0.03, k, hh / 2 + 0.35, 0.12, c, 0, -0.06); s.ibox(darkWoodMat, 0.27, 0.35, 0.032, k, hh * 0.7 + 0.35, 0.123, 0x111111, 0, -0.06); }
      s.ibox(darkWoodMat, len, 0.05, 0.12, 0, 0.3, 0.1);
      s.collider(0, 0.12, len / 2, 0.25, -0.5, 2.3);
    };
    const jacketRail = (f, x, z, ry, len) => {
      const s = f.sub(x, 0, z, ry);
      s.ibox(chromeMat, len, 0.03, 0.03, 0, 1.55, 0); for (const sg of [-1, 1]) s.iget("cyl", cylGeo, chromeMat, sg * (len / 2 - 0.05), 0.78, 0, 0, 0, 0, 0.02, 1.56, 0.02);
      for (let k = -len / 2 + 0.25; k < len / 2 - 0.15; k += 0.2) { const c = pick([0xd02a2a, 0x1f6fd1, 0x111111, 0xffb000, 0x2a8a5a, 0xf2f2f2, 0xff5a1f]); s.ibox(fabricMat, 0.16, 0.7, 0.3, k, 1.18, 0, c, 0.3); s.ibox(fabricMat, 0.06, 0.55, 0.08, k + 0.06, 1.1, 0.12, c, 0.3); }
      s.collider(0, 0, len / 2, 0.3, -0.5, 1.6);
    };
    const heroShell = (o, front, sides, sign, signW, H1 = 3.7, H = 7.0) => { // timber-and-stucco village building, glass shopfront, steps, sign; front is local +z
      const W = o.hx * 2, D = o.hz * 2, hw = o.hx, hd = o.hz;
      let gmax = -1e9; for (const [a, b] of [[-1, -1], [1, -1], [-1, 1], [1, 1], [0, 0], [0, 1.25]]) { const c = Math.cos(o.rot), s = Math.sin(o.rot); gmax = Math.max(gmax, sampleHeight(o.cx + a * hw * c + b * hd * s, o.cz - a * hw * s + b * hd * c)); }
      const f = frame(o.cx, gmax + 0.12, o.cz, o.rot), Yf = gmax + 0.12;
      const groundAt = (lx, lz) => { const w = f.world(lx, 0, lz); return sampleHeight(w.x, w.z) - Yf; };
      f.box(stoneMat, W + 0.3, 2.2, D + 0.3, 0, -1.1, 0, 0, 0, 0, 0xc8c0b4);
      f.box(plankMat, W - 0.4, 0.03, D - 0.4, 0, 0.015, 0);
      f.collider(0, 0, hw + 0.15, hd + 0.15, -2.2, 0);
      const out = { outMat: stuccoMat, outTint: o.tint || 0xf2e6cf, baseMat: stoneMat, baseTint: 0xe0d8cc, baseH: 0.9, inMat: timberMat, inTint: 0xe8d4b8, inY1: H1, t: 0.4 };
      sWall(f, "x", hd, -hw, hw, H, front, { ...out, n: -1 });
      sWall(f, "x", -hd, -hw, hw, H, [], { ...out, n: 1 });
      sWall(f, "z", -hw, -hd + 0.2, hd - 0.2, H, sides, { ...out, n: 1 });
      sWall(f, "z", hw, -hd + 0.2, hd - 0.2, H, sides, { ...out, n: -1 });
      f.box(timberMat, W - 0.3, 0.3, D - 0.3, 0, H1 + 0.15, 0, 0, 0, 0, 0xd8c0a0);
      for (let x = -hw + 2; x < hw - 0.5; x += 2) f.box(darkWoodMat, 0.26, 0.3, D - 0.4, x, H1 - 0.15, 0);
      halfTimber(f, W - 0.2, H1 + 0.4, H, hd + 0.12, 0, true); halfTimber(f, W - 0.2, H1 + 0.4, H, -hd - 0.12, Math.PI, true);
      for (let c = -hw + 2.2; c < hw - 1; c += 3.4) { addWindow(f, c, 5.3, hd + 0.2, 0, 1.2, 1.5, true); addWindow(f, c, 5.3, -hd - 0.2, Math.PI, 1.2, 1.5, true); }
      addBalcony(f, 0, H1 + 0.6, hd + 0.2, 0, 4.6);
      roofGable(f, W, D, H, 0.7, 1.4, timberMat, true, undefined, 0xd8c0a0);
      f.iget("awn", unitBox, awningMat, 0, 3.25, hd + 0.75, 0, 0.45, 0, signW + 0.8, 0.05, 1.3, undefined, true);
      f.box(timberMat, signW + 0.2, 0.62, 0.1, 0, 3.78, hd + 0.26, 0, 0, 0, 0x3a2414);
      label(f, sign, 0, 3.78, hd + 0.32, 0, signW, signW / 10.67, false, 0);
      steps(f, 0, hd + 0.2, 0, 1, 3.4, -groundAt(0, hd + 0.8));
      for (const sx of [-1, 1]) { const w = f.world(sx * 1.85, 2.4, hd + 0.35); f.ibox(lanternMat, 0.24, 0.34, 0.24, sx * 1.85, 2.4, hd + 0.35); addGlow(w.x, w.y, w.z, 1.4); }
      return { f, Yf, hw, hd, H1 };
    };
    const buildRestaurant = (o) => {
      const sh = heroShell({ ...o, tint: 0xe8d4b0 }, [{ c: -6.6, w: 4.2, holes: [{ s: 0.45, t: 2.9 }] }, { c: 0, w: 3.0, holes: [{ s: 0, t: 2.9, door: true }] }, { c: 6.6, w: 4.2, holes: [{ s: 0.45, t: 2.9 }] }], [], "Matterhorn Fondue & Alpine Steakhouse", 7.4);
      const { f, hw, hd, H1 } = sh;
      rug(f, 0, 0.5, 6.5, 14, 0, rugMats[2]);
      // wood-paneled booths down both sides, each with a copper fondue pot
      for (const bx of [-7.4, 7.4]) for (const bz of [-1.2, 1.3, 3.8]) {
        const bs = f.sub(bx, 0, bz, Math.PI / 2); booth(f, bx, bz, Math.PI / 2); fonduePot(bs, 0.25, 0.78, 0.18);
        pendant(f, bx, H1, bz, 1.4);
      }
      // white-tablecloth four-tops in the middle
      for (const [tx, tz] of [[-3.6, -0.6], [3.6, -0.6], [-3.6, 2.9], [3.6, 2.9], [-3.6, -4.0], [0, -4.4]]) { diningTable(f, tx, tz, 4); fonduePot(f, tx + 0.2, 0.78, tz - 0.25); pendant(f, tx, H1, tz, 1.3); }
      hostStand(f, -2.0, hd - 1.3, Math.PI * 0.8);
      plant(f, -hw + 0.7, hd - 0.7, 1.1); plant(f, hw - 0.7, hd - 0.7, 1.1);
      // back: wine wall and open kitchen
      cellarWall(f, -6.6, -hd + 0.32, 0, 6.6, 6);
      label(f, "Wine Bar", -6.6, 3.0, -hd + 0.68, 0, 2.2, 0.21, false, 0);
      heatPass(f, 4.9, -hd + 3.6, 0, 6.2);
      hearthOven(f, hw - 2.0, -hd + 1.4, 0); hearthOven;
      copperRack(f, 3.6, 2.7, -hd + 1.9, 0, 3.2); copperRack(f, 8, 2.7, -hd + 1.9, 0, 2.2);
      for (let x = -hw + 2; x < hw - 1; x += 2.6) pendant(f, x, H1, -hd + 3.2, 0.9);
      poster(f, -hw + 0.3, 2.3, 1.2, Math.PI / 2, 1.0, 1.3); poster(f, hw - 0.3, 2.3, 1.2, -Math.PI / 2, 1.0, 1.3);
      addSpot(f, -4, 2.8, 1, 24, 14); addSpot(f, 4, 2.8, 1, 24, 14); addSpot(f, hw - 3, 2.4, -hd + 2, 28, 11, 1); addSpot(f, -6.6, 2.4, -hd + 1.5, 16, 8);
      addZone(f, -hw, hw, -hd, hd, -0.5, H1);
      return sh;
    };
    const buildSkiShop = (o) => {
      const sh = heroShell({ ...o, tint: 0xeadbc4 }, [{ c: -5.2, w: 4.6, holes: [{ s: 0.45, t: 2.9 }] }, { c: 0, w: 3.0, holes: [{ s: 0, t: 2.9, door: true }] }, { c: 5.2, w: 4.6, holes: [{ s: 0.45, t: 2.9 }] }], [], "Wasatch Powder Works", 5.6);
      const { f, hw, hd, H1 } = sh;
      const split = -1.4; // z of the half-wall between retail and workshop
      // retail floor
      skiWall(f, -4.4, split + 0.2, 0, 5.6); skiWall(f, 4.4, split + 0.2, 0, 5.6);
      boardRack(f, -hw + 0.15, 2.6, Math.PI / 2, 5.5); boardRack(f, hw - 0.15, 2.6, -Math.PI / 2, 5.5);
      goggleCase(f, -3.2, 2.2, 0); goggleCase(f, 3.2, 2.2, 0); // (the third centre case sat in the workshop opening: removed so the aisle stays 3 m clear)
      jacketRail(f, -6.0, 4.9, 0, 3.0); jacketRail(f, 6.0, 4.9, 0, 3.0);
      helmetCubbies(f, -hw + 0.22, 5.3, Math.PI / 2, 3, 3);
      checkout(f, 6.2, 0.6, -Math.PI / 2);
      rug(f, 0, 3.2, 5, 4.2, 0, rugMats[0]);
      poster(f, -2.2, 2.4, hd - 0.26, Math.PI, 1.0, 1.3); poster(f, 2.2, 2.4, hd - 0.26, Math.PI, 1.0, 1.3);
      for (const px of [-5.2, 0, 5.2]) pendant(f, px, H1, 3.0, 1.3);
      plant(f, -1.8, hd - 0.7, 1.0);
      // half-wall + wide opening into the workshop
      sWall(f, "x", split, -hw + 0.2, hw - 0.2, 3.5, [{ c: 0, w: 3.2, holes: [{ s: 0, t: 2.6, door: true }] }], { outMat: stuccoMat, outTint: 0xe8dcc8, inMat: timberMat, inTint: 0xd8b890, inY1: 1.0, t: 0.3, n: 1 });
      label(f, "Tuning Lab", 0, 3.05, split + 0.17, 0, 2.2, 0.21, false, 0);
      // tuning lab (back centre / left)
      for (const [tx, tz] of [[-6.2, -4.7], [-2.6, -4.7]]) tuneBench(f, tx, tz, 0);
      pegboard(f, -4.4, -hd + 0.25, 0, 6.8);
      f.ibox(steelMat, 1.0, 1.0, 0.9, -7.6, 0.5, -2.7); f.ibox(ironMat, 0.7, 0.4, 0.6, -7.6, 1.2, -2.7); const gw = f.world(-7.6, 1.45, -2.4); addGlow(gw.x, gw.y, gw.z, 0.9); f.collider(-7.6, -2.7, 0.6, 0.5, -0.5, 1.5); // stone-grinder
      f.box(timberMat, 0.7, 1.1, 2.4, -hw + 0.55, 0.55, -4.7, 0, 0, 0, 0x7a5a40); f.collider(-hw + 0.55, -4.7, 0.4, 1.2, -0.5, 1.1);
      // boot-fitting lounge (back right)
      label(f, "Boot Fitting", 5.4, 3.05, -hd + 0.25, 0, 2.2, 0.21, false, 0);
      bootWall(f, 5.4, -hd + 0.22, 0, 4.0);
      fittingStation(f, 3.4, -2.6, Math.PI); fittingStation(f, 7.0, -2.6, Math.PI);
      brannock(f, 3.4, -1.95, 0.1); brannock(f, 7.0, -1.95, -0.1);
      sofa(f, 1.2, -4.2, Math.PI / 2, 1.8, 0x5a3220); coffeeTable(f, 2.4, -4.2, Math.PI / 2, 0.8, 0.6);
      for (const px of [3.4, 7.0]) pendant(f, px, H1, -3.3, 1.2);
      pendant(f, -4.4, H1, -3.4, 1.2); pendant(f, -1.2, H1, -3.4, 1.2);
      addSpot(f, 0, 2.8, 3, 24, 14); addSpot(f, -4.4, 2.6, -3.5, 22, 10); addSpot(f, 5.2, 2.6, -3.5, 20, 10);
      addZone(f, -hw, hw, -hd, hd, -0.5, H1);
      return sh;
    };

    /* =================== Mid-mountain lodge interior, built inside its own glass shell =================== */
    const fitLodgeInterior = (f, o, Hw) => { // f origin = lodge floor; o.w x o.d footprint; walls Hw high under the roof
      const hw = o.w / 2 - 0.25, hd = o.d / 2 - 0.25;
      f.box(plankMat, o.w - 0.6, 0.03, o.d - 0.6, 0, 0.015, 0);
      for (let x = -hw + 4; x < hw - 1; x += 4) { // trusses under the real roof
        f.box(darkWoodMat, 0.32, 0.4, o.d - 0.4, x, Hw - 0.25, 0);
        f.box(darkWoodMat, 0.3, 3.0, 0.3, x, Hw + 1.3, 0);
      }
      fireplace(f, -hw + 0.1, -2.6, Math.PI / 2, 4.4, Hw + 1.5);
      rug(f, -hw + 4.4, -2.6, 4.2, 5.6, 0, rugMats[1]);
      sofa(f, -hw + 6.8, -2.6, -Math.PI / 2, 2.6); sofa(f, -hw + 4.4, -5.6, 0, 1.1); sofa(f, -hw + 4.4, 0.4, Math.PI, 1.1);
      coffeeTable(f, -hw + 4.4, -2.6, Math.PI / 2, 1.5, 0.8);
      wagonWheel(f, -hw + 4.4, Hw - 0.3, -2.6, 1.2, 2.2);
      plant(f, -hw + 0.7, -hd + 0.6, 1.1);
      f.box(plain(0xe8eef2, 0.3, 0, { transparent: true, opacity: 0.88, depthWrite: false }), 5.0, 2.7, 0.03, -hw + 2.65, 1.9, hd - 0.12); // frosted glass behind the restrooms
      // communal dining + après bar
      const bs = f.sub(hw - 3.6, 0, -0.4, -Math.PI / 2);
      bar(bs, 0, -1.0, 9, -3.4, "Après Bar");
      plant(f, hw - 0.7, hd - 0.6, 1.1);
      addSpot(f, -hw + 3, 1.4, -2.6, 26, 12, 1); addSpot(f, hw - 4.6, 3.0, 0, 22, 11);
      addZone(f, -o.w / 2, o.w / 2, -o.d / 2, o.d / 2, -0.5, Hw + 4);
    };

    // ---- THE GRAND HOTEL: lobby + lounge, fine dining + après bar, ski concierge + locker room ----
    const buildHotelInterior = () => {
      const OX = 6000, OY = -800, OZ = 6000, f = frame(OX, OY, OZ, 0), W = 44, D = 30, Hh = 6, it = { name: "The Grand Hotel", y: OY };
      room(f, it, W, D, Hh, tilesMat, stuccoMat, 0xf3e6cf, timberMat, -11);
      f.box(plankMat, 22, 0.02, 19, 11, 0.01, -5.5);
      f.box(rubberMat, 22, 0.02, 11, 11, 0.01, 9.5);
      for (let x = -20; x <= 20; x += 4) f.box(darkWoodMat, 0.35, 0.45, D, x, Hh - 0.22, 0);
      f.box(panelMat, 22, 1.2, 0.06, -11, 0.6, -14.97, 0, 0, 0, 0xffffff);
      f.box(panelMat, 0.06, 1.2, 30, -21.97, 0.6, 0, 0, 0, 0, 0xffffff);
      f.box(panelMat, 22, Hh, 0.06, 11, Hh / 2, -14.96, 0, 0, 0, 0xffffff);
      f.box(panelMat, 0.06, Hh, 19, 21.96, Hh / 2, -5.5, 0, 0, 0, 0xffffff);
      // partitions between the three sections
      for (const zc of [-11, -6, -1, 3.6]) { f.box(timberMat, 0.5, Hh, 0.5, 0, Hh / 2, zc, 0, 0, 0, 0x9a8a7a); f.collider(0, zc, 0.3, 0.3, -1, Hh); }
      const pw = (x, z, w, d) => { f.box(stuccoMat, w, Hh, d, x, Hh / 2, z, 0, 0, 0, 0xe8dcc8); f.collider(x, z, w / 2, d / 2, -1, Hh); };
      pw(0, 6.15, 0.25, 4.3); pw(0, 13.15, 0.25, 3.7); f.box(stuccoMat, 0.25, Hh - 2.8, 3, 0, 2.8 + (Hh - 2.8) / 2, 9.8, 0, 0, 0, 0xe8dcc8);
      pw(2, 4, 4, 0.25); pw(14.5, 4, 15, 0.25); f.box(stuccoMat, 3, Hh - 2.8, 0.25, 5.5, 2.8 + (Hh - 2.8) / 2, 4, 0, 0, 0, 0xe8dcc8);
      label(f, "Ski Valet", 0, 3.3, 9.8, Math.PI / 2, 1.6, 0.3, true, 0.25);
      label(f, "Dining", 5.5, 3.3, 4, Math.PI, 1.4, 0.3, true, 0.25);
      label(f, "Lounge", -16, 4.6, -14.94, 0, 1.6, 0.32, false, 0);
      // lobby: reception, key wall, luggage carts
      reception(f, -9, -10.5, 8);
      f.box(panelMat, 6.4, 2.8, 0.12, -9, 2.0, -14.86, 0, 0, 0, 0xffffff);
      for (let i = 0; i < 12; i++) for (let j = 0; j < 5; j++) { f.ibox(darkWoodMat, 0.42, 0.34, 0.06, -11.6 + i * 0.47, 1.0 + j * 0.42, -14.77); if (vrand() < 0.5) f.ibox(goldMat, 0.04, 0.12, 0.02, -11.6 + i * 0.47, 1.0 + j * 0.42, -14.73); }
      label(f, "Reception", -9, 3.75, -14.84, 0, 2.4, 0.42, false, 0);
      luggageCart(f, -17, 9.5, 0.5); luggageCart(f, -4.5, 11.5, -0.4);
      // lounge: floor-to-ceiling stone fireplace, rug, leather sofas, lamps
      fireplace(f, -21.9, 2, Math.PI / 2, 4.8, Hh);
      rug(f, -15.2, 2, 6, 8, 0, rugMats[0]);
      sofa(f, -12.4, 2, -Math.PI / 2, 2.8);
      sofa(f, -15.4, 5.3, Math.PI, 2.4);
      sofa(f, -15.4, -1.3, 0, 2.4);
      coffeeTable(f, -15.4, 2, Math.PI / 2, 1.8, 0.9);
      tableLamp(f, -12.4, 4.1); tableLamp(f, -12.4, -0.1);
      sofa(f, -19, -9.5, Math.PI / 2 + 0.4, 1.1); sofa(f, -19, -6.6, Math.PI / 2 - 0.4, 1.1); coffeeTable(f, -17.6, -8, 0, 0.7, 0.7);
      rug(f, -18.5, -8, 3.4, 4.4, 0, rugMats[2]);
      windowView(f, -21.95, 2.7, -8.5, Math.PI / 2, 2.6, 3.4); windowView(f, -21.95, 2.7, 10.5, Math.PI / 2, 2.6, 3.4);
      for (const [x, z, b] of [[-21, -13.8, 1.3], [-1.3, -13.8, 1.1], [-1.4, 13.6, 1.2], [-7.2, 13.7, 1], [-21, 13.7, 1.2], [-13.6, -13.6, 0.9]]) plant(f, x, z, b);
      for (const [x, z, ry] of [[-19, -14.93, 0], [-3.2, -14.93, 0], [-18.5, 14.93, Math.PI], [-4, 14.93, Math.PI], [-21.92, -2.8, Math.PI / 2]]) poster(f, x, 3.0, z, ry);
      chandelier(f, -11, Hh - 0.45, 2, 1.3); chandelier(f, -11, Hh - 0.45, -7, 1.0);
      // fine dining + après bar
      bar(f, 11, -12.3, 15, -14.93, "Après Bar");
      for (const z of [-9.4, -6.4, -3.4, -0.4, 2.5]) { booth(f, 20.7, z, 0); windowView(f, 21.93, 2.45, z, -Math.PI / 2, 1.8, 1.5); pendant(f, 20.4, Hh - 0.45, z, 2.1); }
      for (const [x, z] of [[4, -7.6], [8, -7.6], [12, -7.6], [16, -7.6], [4, -3.2], [8, -3.2], [12, -3.2], [16, -3.2], [6, 1.3], [10, 1.3], [14, 1.3]]) { diningTable(f, x, z, x === 16 ? 2 : vrand() < 0.5 ? 4 : 3); pendant(f, x, Hh - 0.45, z, 2.3); }
      plant(f, 1.2, -13.8, 1.1); plant(f, 1.3, 3, 0.9);
      poster(f, 5.5, 3.5, -14.92, 0, 1.0, 1.4); poster(f, 16.5, 3.5, -14.92, 0, 1.0, 1.4);
      // ski concierge + locker room
      helmetCubbies(f, 14.5, 4.15, 0, 14, 4);
      for (const z of [6.6, 9.5, 12.4]) bootDryer(f, 21.8, z, -Math.PI / 2, 2.6);
      skiWall(f, 15, 14.82, Math.PI, 9);
      lockers(f, 4.6, 14.82, Math.PI, 7);
      benchWood(f, 10.5, 8.4, 0, 3.2); benchWood(f, 10.5, 11.2, 0, 3.2); benchWood(f, 17.6, 9.6, Math.PI / 2, 2.4);
      f.box(timberMat, 0.8, 1.05, 2.4, 2.6, 0.52, 6.7, 0, 0, 0, 0x8a6a50);
      f.ibox(ironMat, 0.04, 0.35, 0.55, 2.3, 1.3, 6.7); f.iget("screen", paneGeo, screenMat, 2.33, 1.3, 6.7, Math.PI / 2, 0, 0, 0.5, 0.3, 1, undefined, false);
      f.collider(2.6, 6.7, 0.45, 1.25, -1, 1.2);
      f.ibox(darkWoodMat, 1.6, 0.9, 0.7, 8, 0.45, 13.4); f.ibox(chromeMat, 0.25, 0.25, 0.35, 8, 1.03, 13.4); // tuning bench + vise
      poster(f, 21.9, 3.6, 13.6, -Math.PI / 2, 0.9, 1.25);
      it.lights = [[OX - 11, OY + 4.6, OZ + 2, 70], [OX - 11, OY + 4.6, OZ - 9, 50], [OX + 11, OY + 3.8, OZ - 5, 60], [OX + 11, OY + 3.6, OZ + 9.5, 45]];
      return it;
    };

    // ---- MOUNTAIN LODGE: vaulted timber hall, fireplace lounge, communal dining, après bar, boot room ----
    const buildLodgeInterior = () => {
      const OX = 6000, OY = -800, OZ = 6300, f = frame(OX, OY, OZ, 0), W = 30, D = 16, Hw = 4.2, it = { name: "Mountain Lodge", y: OY };
      room(f, it, W, D, Hw, plankMat, timberMat, 0xd8c0a8, timberMat, 0, false);
      const ridge = 8.2, half = D / 2 + 0.3, slope = Math.atan2(ridge - Hw, half), span = Math.hypot(ridge - Hw, half);
      for (const sg of [1, -1]) f.box(timberMat, W + 0.6, 0.25, span + 0.2, 0, (Hw + ridge) / 2 + 0.1, (sg * half) / 2, 0, sg * slope, 0, 0xc8b098);
      const tri = new THREE.Shape([new V2(-half, 0), new V2(half, 0), new V2(0, ridge - Hw)]);
      for (const sx of [-1, 1]) {
        const g = new THREE.ExtrudeGeometry(tri, { depth: 0.3, bevelEnabled: false }), uv = g.attributes.uv;
        for (let i = 0; i < uv.count; i++) uv.setXY(i, uv.getX(i) / 2.4, uv.getY(i) / 2.4);
        g.rotateY(Math.PI / 2);
        f.geo(timberMat, g, sx > 0 ? W / 2 : -W / 2 - 0.3, Hw, 0, 0, 0, 0, 1, 1, 1, 0xd8c0a8);
      }
      for (let x = -W / 2 + 3.75; x < W / 2 - 0.1; x += 3.75) { // king-post trusses
        f.box(darkWoodMat, 0.3, 0.35, D, x, Hw - 0.1, 0);
        f.box(darkWoodMat, 0.3, ridge - Hw, 0.3, x, (Hw + ridge) / 2 - 0.1, 0);
        for (const sg of [1, -1]) { f.box(darkWoodMat, 0.28, 0.32, span, x, (Hw + ridge) / 2 - 0.25, (sg * half) / 2, 0, sg * slope, 0); f.box(darkWoodMat, 0.2, 0.22, 2.4, x, Hw + 1.2, sg * 1.25, 0, -sg * 0.95, 0); }
      }
      f.box(darkWoodMat, W, 0.35, 0.35, 0, ridge - 0.3, 0);
      for (let x = -13.5; x <= 13.6; x += 2.7) { // big glass walls on both long sides
        windowView(f, x, 2.45, -7.97, 0, 2.4, 3.1);
        if (Math.abs(x) > 2 && x > -9.5) windowView(f, x, 2.45, 7.97, Math.PI, 2.4, 3.1);
      }
      // fireplace lounge
      fireplace(f, -14.9, -2.6, Math.PI / 2, 4.4, 7.4);
      rug(f, -11, -2.6, 4.2, 5.6, 0, rugMats[1]);
      sofa(f, -8.6, -2.6, -Math.PI / 2, 2.6);
      sofa(f, -11, -5.7, 0, 1.1); sofa(f, -11, 0.5, Math.PI, 1.1);
      coffeeTable(f, -11, -2.6, Math.PI / 2, 1.5, 0.8);
      chandelier(f, -11.25, Hw - 0.25, -2.6, 0.9);
      plant(f, -14.2, -7.3, 1.1); plant(f, -7.4, -7.3, 0.9);
      // boot room
      const pw = (x, z, w, d) => { f.box(timberMat, w, Hw, d, x, Hw / 2, z, 0, 0, 0, 0xc8b098); f.collider(x, z, w / 2, d / 2, -1, Hw); };
      pw(-14.3, 3.5, 1.4, 0.2); pw(-10.8, 3.5, 1.6, 0.2); pw(-10, 5.75, 0.2, 4.5);
      f.box(timberMat, 2.0, Hw - 2.8, 0.2, -12.6, 2.8 + (Hw - 2.8) / 2, 3.5, 0, 0, 0, 0xc8b098);
      label(f, "Boot Room", -12.6, 3.3, 3.5, Math.PI, 1.6, 0.3, true, 0.2);
      bootDryer(f, -12.5, 7.85, Math.PI, 3.6);
      benchWood(f, -12.5, 5.6, 0, 2.8);
      helmetCubbies(f, -14.85, 5.75, Math.PI / 2, 5, 4);
      skiWall(f, -10.12, 5.75, -Math.PI / 2, 3.8);
      // communal dining
      for (const z of [-5.4, -2.0, 1.4]) { longTable(f, -1.4, z, 8.5); for (const x of [-4.2, 1.4]) pendant(f, x, Hw - 0.25, z, 1.0); }
      // après bar
      const bs = f.sub(10.9, 0, 0, -Math.PI / 2);
      bar(bs, 0, -1.0, 9, -3.85, "Après Bar");
      highTable(f, 7.6, -5.6); highTable(f, 7.6, 5.4);
      for (const [x, z, ry] of [[-14.88, -6.8, Math.PI / 2], [-14.88, 1.6, Math.PI / 2], [6.5, -7.9, 0]]) poster(f, x, 2.6, z, ry, 0.9, 1.25);
      plant(f, 14.2, 7.3, 1.1); plant(f, 3.2, 7.2, 1);
      it.lights = [[OX - 11, OY + 3.4, OZ - 2.6, 45], [OX - 1, OY + 4.6, OZ - 2, 55], [OX + 11, OY + 3.6, OZ, 50], [OX - 12.5, OY + 3, OZ + 5.8, 25]];
      return it;
    };

    // glass sliding doors in the real buildings that lead inside
    const addOutdoorDoor = (f, lx, ly, lz, ry, it, trig, trig2) => {
      const nx = Math.sin(ry), nz = Math.cos(ry), tx = Math.cos(ry), tz = -Math.sin(ry), c = Math.cos(f.rot), s = Math.sin(f.rot);
      const toWorld = (x, z) => new THREE.Vector3(x * c + z * s, 0, -x * s + z * c);
      const panels = [];
      for (const sg of [-1, 1]) {
        const m = new THREE.Mesh(unitBox, glassDoorMat);
        m.scale.set(1.25, 2.6, 0.05);
        m.rotation.y = f.rot + ry;
        const base = f.world(lx + tx * sg * 0.62 + nx * 0.2, ly + 1.3, lz + tz * sg * 0.62 + nz * 0.2);
        m.position.copy(base);
        scene.add(m);
        panels.push({ m, base, dir: toWorld(tx * sg, tz * sg), slide: 1.2 });
      }
      f.ibox(chromeMat, 2.8, 0.12, 0.22, lx + nx * 0.2, ly + 2.66, lz + nz * 0.2, undefined, ry);
      for (const sg of [-1, 1]) f.ibox(chromeMat, 0.08, 2.7, 0.15, lx + tx * sg * 1.3 + nx * 0.2, ly + 1.35, lz + tz * sg * 1.3 + nz * 0.2, undefined, ry);
      const out = toWorld(nx, nz);
      doorsOut.push({ it, trig, trigs: trig2 ? [trig, trig2] : [trig], yawOut: Math.atan2(-out.x, -out.z), panels, k: 0 });
    };
    { // the grand hotel's front doors, under the porte-cochère
      const f = H1, z0 = -HD / 2 - 0.12;
      for (const sg of [-1, 1]) { f.box(stoneMat, 0.7, 4.3, 0.7, sg * 2.05, 2.15, z0 - 0.25, 0, 0, 0, 0xe8e2d8); f.box(stoneMat, 0.95, 0.3, 0.95, sg * 2.05, 0.15, z0 - 0.25, 0, 0, 0, 0xcfc7ba); f.box(stoneMat, 0.95, 0.3, 0.95, sg * 2.05, 4.15, z0 - 0.25, 0, 0, 0, 0xcfc7ba); }
      f.box(stoneMat, 5.2, 0.7, 0.75, 0, 4.15, z0 - 0.25, 0, 0, 0, 0xe8e2d8);
      f.box(stoneMat, 5.6, 0.25, 0.95, 0, 4.62, z0 - 0.3, 0, 0, 0, 0xcfc7ba);
      label(f, "The Grand Hotel", 0, 4.15, z0 - 0.66, Math.PI, 3.8, 0.5, false, 0);
    }


    /* =================== Snowli Valley Base Plaza: runs-to-village transition (Deer Valley / Front de Neige style) =================== */
    {
      const SB = { x0: -64, x1: 106, z0: 938, z1: 990 };
      groundPatch(cordMat, SB.x0, SB.x1, SB.z0, SB.z1, () => true, 2, 0.05); // wide, flat, freshly groomed terrace
      const sheepMat = new THREE.MeshStandardMaterial({ color: 0xf3ede2, roughness: 1, bumpMap: powder.bump, bumpScale: 3 });
      const SKIN = [0xf1c8a8, 0xd9a47e, 0xa8714f, 0x7a4a32, 0xe8b894];
      const canopyMat = fabricMat.clone(); canopyMat.side = THREE.DoubleSide; // visible from underneath
      const at = (x, z, rot = 0) => frame(x, sampleHeight(x, z) + 0.05, z, rot);

      // staff member in resort uniform (static, low-poly)
      // staff in resort uniform: animated people now (see the people system)
      const staff = (x, z, rot, coat = 0xb0262c, pose = 0, kind) => person({ x, z, yaw: rot, pose: kind || (pose ? "talk" : "stand"), jacket: coat, pants: 0x1d2430, hat: coat === 0xb0262c ? 0x1d2430 : 0xb0262c, hatKind: "beanie", solid: true });
      // timber A-frame ski rack loaded both sides
      const longRack = (x, z, rot, len) => {
        const f = at(x, z, rot); if (Math.abs(rot) < 0.01) racks.push({ x, z, len });
        for (let px = -len / 2; px <= len / 2 + 0.01; px += len / Math.ceil(len / 3)) {
          for (const sg of [-1, 1]) f.box(timberMat, 0.14, 1.5, 0.14, px, 0.7, sg * 0.32, 0, sg * 0.22, 0, 0xd8c0a0);
        }
        for (const sg of [-1, 1]) { f.box(timberMat, len + 0.3, 0.12, 0.16, 0, 1.18, sg * 0.18, 0, 0, 0, 0xc8a888); f.box(timberMat, len + 0.3, 0.1, 0.22, 0, 0.22, sg * 0.5, 0, 0, 0, 0xc8a888); }
        f.ibox(roofSnowMat, len + 0.2, 0.06, 0.4, 0, 1.27, 0);
        for (const sg of [-1, 1]) for (let k = -len / 2 + 0.15; k < len / 2 - 0.1; k += 0.19) {
          if (vrand() < 0.14) continue;
          const c = pick(SKI_COLS), lean = sg * (0.24 + vrand() * 0.05), hgt = 1.6 + vrand() * 0.25;
          for (const o of [-0.045, 0.045]) f.ibox(paintMat, 0.09, hgt, 0.025, k + o, hgt / 2 + 0.02, sg * 0.43, c, 0, lean);
          if (vrand() < 0.25) f.iget("cyl", cylGeo, metalMat, k + 0.08, 0.65, sg * 0.5, 0, sg * 0.15, 0, 0.012, 1.25, 0.012);
        }
        f.collider(0, 0, len / 2 + 0.2, 0.65, -1, 1.6);
      };
      // heated boot-changing bench: timber slats over a glowing radiant bar, boots underneath
      const heatedBench = (x, z, rot, len = 2.6) => {
        const f = at(x, z, rot);
        for (let k = 0; k < 4; k++) f.box(timberMat, len, 0.05, 0.11, 0, 0.47, -0.18 + k * 0.12, 0, 0, 0, 0xd8b890);
        for (const sx of [-1, 1]) f.ibox(ironMat, 0.06, 0.45, 0.46, sx * (len / 2 - 0.15), 0.22, 0);
        f.ibox(heaterMat, len - 0.4, 0.05, 0.08, 0, 0.3, 0);
        const w = f.world(0, 0.3, 0); addGlow(w.x, w.y, w.z, 1.1);
        for (let i = 0; i < 3; i++) if (vrand() < 0.7) { const c = pick([0x1a1a1a, 0xe8e8e8, 0x1f6fd1, 0xd02a2a, 0x2a8a5a]), bx = -len / 2 + 0.5 + i * (len - 1) / 2; for (const o of [-0.08, 0.08]) { f.ibox(paintMat, 0.12, 0.3, 0.28, bx + o, 0.15, 0.35, c); f.ibox(paintMat, 0.11, 0.1, 0.12, bx + o, 0.05, 0.53, c); } }
        if (vrand() < 0.6) f.ibox(sheepMat, 0.7, 0.06, 0.5, (vrand() - 0.5) * len * 0.5, 0.52, 0, 0xffffff);
        f.collider(0, 0, len / 2, 0.3, -0.5, 0.6);
      };
      // Adirondack chair with a sheepskin throw
      const adirondack = (x, z, rot) => {
        const f = at(x, z, rot), c = pick([0xffffff, 0xe8dcc8, 0x2f5a46, 0x7a2a22, 0x1d3a5a, 0xc8a070]);
        seatAt(f, 0, 0.05, 0, 0.42);
        f.ibox(paintMat, 0.75, 0.07, 0.72, 0, 0.36, 0.05, c, 0, -0.14);
        f.ibox(paintMat, 0.75, 0.95, 0.07, 0, 0.78, -0.34, c, 0, 0.38);
        for (const sx of [-1, 1]) { f.ibox(paintMat, 0.12, 0.05, 0.85, sx * 0.43, 0.6, 0.08, c); f.ibox(paintMat, 0.06, 0.6, 0.06, sx * 0.43, 0.3, 0.42, c); }
        f.ibox(sheepMat, 0.62, 0.08, 0.6, 0, 0.42, 0.04, undefined, 0, -0.14);
        f.ibox(sheepMat, 0.6, 0.6, 0.07, 0, 0.82, -0.28, undefined, 0, 0.38);
        if (vrand() < 0.35) f.iget("cyl", cylGeo, mugMat, 0.43, 0.67, 0.25, 0, 0, 0, 0.045, 0.1, 0.045, pick([0xffffff, 0x8a2a1a, 0x2a3a5a]));
        f.collider(0, 0, 0.5, 0.5, -0.5, 1.1);
      };
      // roaring stone firepit ringed by Adirondacks
      const firepitRing = (x, z, n = 6, r = 2.7) => {
        const y = sampleHeight(x, z) + 0.05, f = frame(x, y, z, 0);
        f.geo(stoneMat, new THREE.CylinderGeometry(1.25, 1.4, 0.6, 20), 0, 0.3, 0, 0, 0, 0, 1, 1, 1, 0xd8d0c4);
        f.geo(stoneMat, new THREE.TorusGeometry(1.28, 0.16, 8, 24).rotateX(Math.PI / 2), 0, 0.62, 0, 0, 0, 0, 1, 1, 1, 0xc8c0b4);
        f.geo(sootMat, new THREE.CircleGeometry(1.05, 20).rotateX(-Math.PI / 2), 0, 0.6, 0);
        for (let k = 0; k < 5; k++) f.iget("log", logGeo, woodMat, (k - 2) * 0.25, 0.68, (vrand() - 0.5) * 0.3, vrand() * 3, 0, 0, 0.09, 0.09, 0.8, 0xc8a080);
        const fg = new THREE.Group(); fg.position.set(x, y + 0.66, z);
        const flames = [];
        for (let k = 0; k < 7; k++) { const m = new THREE.Mesh(fireGeo, fireMat); const a = (k / 7) * Math.PI * 2; m.position.set(Math.cos(a) * 0.4 * (k ? 1 : 0), 0, Math.sin(a) * 0.4 * (k ? 1 : 0)); m.scale.set(1.3, 1, 1.3); fg.add(m); flames.push(m); }
        scene.add(fg);
        firepits.push({ flames, glow: addGlow(x, y + 1.4, z, 6), phase: vrand() * 9, pos: new THREE.Vector3(x, y + 1.4, z) });
        addObstacle({ x, z, y, h: 1, r: 1.5 });
        const chairs = [];
        for (let k = 0; k < n; k++) { const a = (k / n) * Math.PI * 2 + vrand() * 0.3, cx = x + Math.cos(a) * r, cz = z + Math.sin(a) * r; adirondack(cx, cz, Math.atan2(x - cx, z - cz)); chairs.push({ x: cx, z: cz, yaw: Math.atan2(x - cx, z - cz), a }); }
        for (let k = 0; k < 8; k++) f.iget("log", logGeo, woodMat, 2.2 + (k % 4) * 0.2, 0.1 + Math.floor(k / 4) * 0.17, -1.8, Math.PI / 2, 0, 0, 0.08, 0.08, 0.5, pick([0xffffff, 0xd8c0a0]));
        return chairs;
      };
      // European market umbrella (square canopy, snow on top)
      const umbrella = (x, z, size, col) => {
        const f = at(x, z, vrand() * 0.3);
        f.iget("cyl", cylGeo, darkWoodMat, 0, 1.55, 0, 0, 0, 0, 0.06, 3.1, 0.06);
        f.iget("cyl", cylGeo, stoneMat, 0, 0.1, 0, 0, 0, 0, 0.4, 0.2, 0.4, 0x9a9488);
        f.iget("umbSq", new THREE.ConeGeometry(1, 1, 4, 1, true).rotateY(Math.PI / 4), canopyMat, 0, 3.25, 0, 0, 0, 0, size, 0.8, size, col);
        f.iget("umbSq", new THREE.ConeGeometry(1, 1, 4, 1, true).rotateY(Math.PI / 4), roofSnowMat, 0, 3.33, 0, 0, 0, 0, size * 0.75, 0.62, size * 0.75);
        for (let k = 0; k < 4; k++) f.ibox(fabricMat, size * 1.4, 0.22, 0.02, Math.cos((k * Math.PI) / 2) * size * 0.7, 2.75, Math.sin((k * Math.PI) / 2) * size * 0.7, col, (k * Math.PI) / 2 + Math.PI / 2);
        for (let k = 0; k < 4; k++) { const a = (k / 4) * Math.PI * 2 + Math.PI / 4; for (let t = 0.15; t < 1; t += 0.12) addInst("bulb", bulbGeo, bulbMat, f.L(Math.cos(a) * size * t * 0.98, 3.55 - 0.8 * t + 0.02, Math.sin(a) * size * t * 0.98, 0, 0, 0, 0.045, 0.045, 0.045), undefined, false); }
        addObstacle({ x, z, y: f.y, h: 3, r: 0.25 });
      };
      // umbrella bar right off the snow
      const umbrellaBar = (x, z) => {
        const f = at(x, z, 0), L = 9, Dd = 5.5;
        // U-shaped counter: timber front, dark stone top
        for (const [cx, cz, w, d] of [[0, -Dd / 2, L, 0.7], [-L / 2 + 0.35, 0, 0.7, Dd], [L / 2 - 0.35, 0, 0.7, Dd]]) {
          f.box(timberMat, w, 1.08, d, cx, 0.54, cz, 0, 0, 0, 0xb89070);
          f.box(stoneMat, w + 0.3, 0.07, d + 0.3, cx, 1.115, cz, 0, 0, 0, 0x4a4440);
          f.ibox(roofSnowMat, w + 0.2, 0.03, 0.2, cx, 1.16, cz + (d > 1 ? 0 : -0.25));
        }
        // central back-bar island with bottles, taps, espresso
        f.box(timberMat, 5, 1.0, 1.2, 0, 0.5, 0.6, 0, 0, 0, 0x8a6a50);
        for (const yy of [1.1, 1.45]) {
          f.ibox(darkWoodMat, 4.6, 0.04, 0.5, 0, yy, 0.6);
          for (let bx = -2.2; bx < 2.2; bx += 0.12 + vrand() * 0.05) if (vrand() < 0.8) f.iget("bottle", bottleGeo, bottleMat, bx, yy + 0.02, 0.6 + (vrand() - 0.5) * 0.2, 0, 0, 0, 1, 0.85 + vrand() * 0.45, 1, pick([0x2a5a2a, 0x7a4a12, 0xe8e0c8, 0x8a1a1a, 0x1a3a6a, 0xc8901a, 0xd0e0d8]), false);
        }
        for (let i = 0; i < 6; i++) { f.iget("cyl", cylGeo, goldMat, -1.5 + i * 0.3, 1.3, -Dd / 2 + 0.05, 0, 0, 0, 0.015, 0.3, 0.015); f.ibox(darkWoodMat, 0.04, 0.13, 0.04, -1.5 + i * 0.3, 1.5, -Dd / 2 + 0.05); }
        f.ibox(chromeMat, 0.8, 0.45, 0.5, 2.0, 1.22, 0.6);
        for (let i = 0; i < 6; i++) f.iget("cyl", cylGeo, ceramicMat, 1.75 + (i % 3) * 0.13, 1.48 + Math.floor(i / 3) * 0.065, 0.6, 0, 0, 0, 0.04, 0.06, 0.04);
        for (let i = 0; i < 14; i++) f.iget("wglass", wineGlassGeo, crystalMat, -3.6 + (i % 7) * 0.4, 1.15, -Dd / 2 + (i < 7 ? 0.1 : -0.05), 0, 0, 0, 1, 1, 1, undefined, false);
        // stools around the outside
        const stool = (sx, sz) => { f.iget("cyl", cylGeo, leatherMat, sx, 0.8, sz, 0, 0, 0, 0.21, 0.08, 0.21, pick(LEATHER)); f.iget("cyl", cylGeo, chromeMat, sx, 0.4, sz, 0, 0, 0, 0.03, 0.78, 0.03); f.iget("cyl", cylGeo, chromeMat, sx, 0.02, sz, 0, 0, 0, 0.2, 0.03, 0.2); if (vrand() < 0.4) f.ibox(sheepMat, 0.4, 0.05, 0.4, sx, 0.86, sz); };
        for (let i = 0; i < 9; i++) stool(-L / 2 + 0.6 + i * 0.98, -Dd / 2 - 0.95);
        for (let i = 0; i < 5; i++) { stool(-L / 2 - 0.6, -Dd / 2 + 0.6 + i * 1.05); stool(L / 2 + 0.6, -Dd / 2 + 0.6 + i * 1.05); }
        // big umbrella over the bar + the sign
        f.iget("cyl", cylGeo, darkWoodMat, 0, 1.9, 1.6, 0, 0, 0, 0.1, 3.8, 0.1);
        f.iget("umbSq", new THREE.ConeGeometry(1, 1, 4, 1, true).rotateY(Math.PI / 4), canopyMat, 0, 4.0, -0.4, 0, 0, 0, 6.4, 1.3, 6.4, 0xf1ead8);
        f.iget("umbSq", new THREE.ConeGeometry(1, 1, 4, 1, true).rotateY(Math.PI / 4), roofSnowMat, 0, 4.12, -0.4, 0, 0, 0, 4.6, 0.96, 4.6);
        for (let k = 0; k < 4; k++) f.ibox(fabricMat, 6.4 * 1.4, 0.32, 0.02, Math.cos((k * Math.PI) / 2) * 6.4 * 0.7, 3.2, -0.4 + Math.sin((k * Math.PI) / 2) * 6.4 * 0.7, 0x7a1e22, (k * Math.PI) / 2 + Math.PI / 2);
        for (let k = 0; k < 4; k++) { const a = (k / 4) * Math.PI * 2 + Math.PI / 4; for (let t = 0.1; t < 1; t += 0.06) addInst("bulb", bulbGeo, bulbMat, f.L(Math.cos(a) * 6.3 * t, 4.65 - 1.3 * t, -0.4 + Math.sin(a) * 6.3 * t, 0, 0, 0, 0.05, 0.05, 0.05), undefined, false); }
        f.box(timberMat, 3.6, 0.6, 0.1, 0, 2.5, 1.25, 0, 0, 0, 0x5a4030);
        label(f, "Umbrella Bar", 0, 2.5, 1.25, Math.PI, 3.3, 0.48, true, 0.1);
        const gw = f.world(0, 3.2, -0.4); addGlow(gw.x, gw.y, gw.z, 7);
        staff(x + 0.8, z + 0.0, Math.PI, 0x1d2430);
        f.collider(0, -Dd / 2, L / 2 + 0.2, 0.4, -1, 1.2);
        for (const sx of [-1, 1]) f.collider(sx * (L / 2 - 0.35), 0, 0.4, Dd / 2, -1, 1.2);
        f.collider(0, 0.6, 2.6, 0.7, -1, 1.2);
      };
      // ski valet booth: little timber chalet with a service window and staff
      const valetBooth = (x, z, rot) => {
        const f = at(x, z, rot), w = 5, d = 3.4, h = 3.5;
        f.box(stoneMat, w, 0.9, d, 0, 0.35, 0, 0, 0, 0, 0xe0d8cc);
        f.box(timberMat, w - 0.1, h - 0.8, d - 0.1, 0, 0.8 + (h - 0.8) / 2, 0, 0, 0, 0, 0xc8a888);
        f.iget("pane", paneGeo, paneWarm, 0, 1.75, d / 2 + 0.06, 0, 0, 0, 3.2, 1.2, 1, undefined, false);
        f.box(timberMat, 3.8, 0.1, 0.6, 0, 1.12, d / 2 + 0.25, 0, 0, 0, 0x8a6a50);
        f.ibox(roofSnowMat, 3.6, 0.04, 0.4, 0, 1.19, d / 2 + 0.3);
        roofGable(f, w, d, h, 0.7, 0.8, timberMat, true, 0xffffff, 0xc8a888);
        f.box(timberMat, 3.2, 0.5, 0.08, 0, 2.62, d / 2 + 0.1, 0, 0, 0, 0x5a4030);
        label(f, "Ski Valet", 0, 2.62, d / 2 + 0.1, 0, 2.9, 0.42, false, 0.08);
        f.iget("cyl", cylGeo, crystalMat, 0.9, 1.25, d / 2 + 0.3, 0, 0, 0, 0.05, 0.14, 0.05, undefined, false);
        f.ibox(paintMat, 0.3, 0.02, 0.22, -0.8, 1.18, d / 2 + 0.3, 0xf0e8d8);
        staff(...(() => { const p = f.world(0, 0, d / 2 - 0.6); return [p.x, p.z]; })(), rot, 0xb0262c);
        const s2 = f.world(-3.4, 0, d / 2 + 1.6); staff(s2.x, s2.z, rot + 0.6, 0xb0262c, 1);
        f.collider(0, 0, w / 2 + 0.1, d / 2 + 0.4, -1, h + 2);
        // valet storage racks behind the booth
        const r1 = f.world(0, 0, -d / 2 - 1.4); longRack(r1.x, r1.z, rot, 6);
      };

      // ---- lay out the plaza (a clear ski-in lane is left open around x 18–50; the lodge anchors the west side) ----
      for (const [x, z, len] of [[-50, 944, 10], [-36, 944, 10], [-22, 944, 10], [-8, 944, 8], [-50, 950.4, 10], [-36, 950.4, 10], [-8, 950.4, 8]]) longRack(x, z, 0, len);
      valetBooth(6, 980, Math.PI);
      for (const [x, z, r] of [[-2, 975.5, 0], [1.6, 970, Math.PI / 2], [12.5, 976, 0], [-29, 953.4, 0], [-43, 953.4, 0], [-1, 953.6, 0]]) heatedBench(x, z, r, 2.8);
      const pitA = firepitRing(5, 957.5, 5, 2.6);
      const pitB = firepitRing(60, 976, 6, 2.8);
      const pitC = firepitRing(60, 947, 5, 2.6);
      umbrellaBar(84, 962);
      for (const [x, z, c] of [[70, 954, 0x7a1e22], [96, 952, 0xf1ead8], [72, 970, 0xf1ead8], [98, 972, 0x1e2f4a]].filter(([x, z]) => !inCorral(x, z, 3))) {
        umbrella(x, z, 2.2, c);
        if (x < 75) for (const [tx, tz, k] of [[x + 1.2, z + 0.4, 0], [x - 1.1, z - 0.8, 1]]) { const an = (k * 2 * Math.PI) / 3, sx = tx + Math.cos(an) * 0.7, sz = tz + Math.sin(an) * 0.7; person({ x: sx, z: sz, yaw: Math.atan2(tx - sx, tz - sz), pose: "stool", hipH: 0.84 }); }
        highTable(at(x + 1.2, z + 0.4), 0, 0); highTable(at(x - 1.1, z - 0.8), 0, 0);
        patioHeater(x + 2.0, z - 1.6);
      }
      // entrance arch + flags + a few loose details
      { const f = at(36, 942, Math.PI); // arch over the ski-in lane
        for (const sx of [-1, 1]) f.box(timberMat, 0.45, 5.2, 0.45, sx * 7.5, 2.6, 0, 0, 0, 0, 0xb89070);
        f.box(timberMat, 16, 0.5, 0.5, 0, 5.0, 0, 0, 0, 0, 0x8a6a50);
        f.ibox(roofSnowMat, 15.8, 0.12, 0.55, 0, 5.3, 0);
        f.box(timberMat, 5.2, 0.9, 0.12, 0, 4.2, 0, 0, 0, 0, 0x5a4030);
        label(f, "Snowli Valley Base Plaza", 0, 4.2, 0, 0, 5.0, 0.7, true, 0.12);
        for (const sx of [-1, 1]) { f.collider(sx * 7.5, 0, 0.3, 0.3, -1, 5.3); for (let t = 0; t < 1; t += 0.05) addInst("bulb", bulbGeo, bulbMat, f.L(-7.5 + t * 15, 4.7 - Math.sin(t * Math.PI) * 0.4, 0.28, 0, 0, 0, 0.05, 0.05, 0.05), undefined, false); } }
      for (const [x, z, c] of [[-62, 940, 0xb0262c], [-62, 987, 0x1d3a6b], [104, 940, 0xb0262c], [104, 985, 0x2d5a3a]].filter(([x, z]) => !inCorral(x, z, 3))) {
        const f = at(x, z, 0);
        f.iget("cyl", cylGeo, metalMat, 0, 4, 0, 0, 0, 0, 0.05, 8, 0.05);
        f.ibox(fabricMat, 0.02, 1.0, 1.6, 0, 7.3, 0.82, c);
        addObstacle({ x, z, y: f.y, h: 8, r: 0.12 });
      }
      for (let i = 0; i < 6; i++) staffless(i);
      function staffless(i) { const x = -40 + vrand() * 140, z = 940 + vrand() * 44; if (Math.abs(x - 34) > 18 && x > 0 && !inCorral(x, z, 3)) snowPile(x, z, 0.7); }
      for (const [x, z, r] of [[12, 951, 0.3], [46, 984, -0.2]]) skiRack(x, z, r);
      for (const [x, z] of [[-60, 953], [24, 984], [52, 986], [102, 978], [-1, 986]].filter(([x, z]) => !inCorral(x, z, 3))) victorianLamp(x, z);
      kiosk(52, 940, 0);

      // ---- the Snowli Valley Lodge itself + its sun deck life ----
      const MLB = buildMainLodge(), mf = MLB.f;
      for (const [tx, tz] of [[0, 14.6], [5, 14.6], [17.5, 14.6], [22, 14.6], [25, -6], [25, 3]]) {
        mf.iget("cyl", cylGeo, metalMat, tx, 0.38, tz, 0, 0, 0, 0.05, 0.75, 0.05); mf.iget("cyl", cylGeo, woodMat, tx, 0.77, tz, 0, 0, 0, 0.55, 0.05, 0.55);
        for (let k = 0; k < 4; k++) { const an = (k / 4) * Math.PI * 2 + 0.4, cx = tx + Math.cos(an) * 0.85, cz = tz + Math.sin(an) * 0.85, ry = Math.atan2(tx - cx, tz - cz); chair(mf, cx, cz, ry, 0x2a2a2a); }
        mf.iget("cyl", cylGeo, metalMat, tx, 1.3, tz, 0, 0, 0, 0.035, 2.4, 0.035);
        mf.iget("umb", coneGeo, fabricMat, tx, 2.55, tz, vrand() * 3, 0, 0, 1.7, 0.6, 1.7, pick([0xf1ead8, 0x7a1e22, 0x1e2f4a]));
        mf.iget("umb", coneGeo, roofSnowMat, tx, 2.72, tz, 0, 0, 0, 0.9, 0.32, 0.9);
        mf.collider(tx, tz, 0.6, 0.6, -0.5, 0.8);
      }
      for (const [tx, tz, ks] of [[0, 14.6, [0, 2]], [17.5, 14.6, [1]], [25, -6, [0, 3]]]) for (const k of ks) { const an = (k / 4) * Math.PI * 2 + 0.4, cx = tx + Math.cos(an) * 0.85, cz = tz + Math.sin(an) * 0.85, w = mf.world(cx, 0, cz), c = mf.world(tx, 0, tz); person({ x: w.x, z: w.z, y: MLB.Yf, yaw: Math.atan2(c.x - w.x, c.z - w.z), pose: "sit", hipH: 0.52 }); }
      for (const [lx, lz] of [[-24.5, 13], [-21, 15.5], [9, 15.8], [-0.5, 16.2]]) { const w = mf.world(lx, 0, lz); const fd = frame(w.x, MLB.Yf, w.z, ML.rot + (vrand() - 0.5)); adirondackAt(fd); }
      function adirondackAt(fd) { const c = pick([0xffffff, 0x2f5a46, 0x7a2a22]); fd.ibox(paintMat, 0.75, 0.07, 0.72, 0, 0.36, 0.05, c, 0, -0.14); fd.ibox(paintMat, 0.75, 0.95, 0.07, 0, 0.78, -0.34, c, 0, 0.38); for (const sx of [-1, 1]) { fd.ibox(paintMat, 0.12, 0.05, 0.85, sx * 0.43, 0.6, 0.08, c); fd.ibox(paintMat, 0.06, 0.6, 0.06, sx * 0.43, 0.3, 0.42, c); } fd.ibox(sheepMat, 0.62, 0.08, 0.6, 0, 0.42, 0.04, undefined, 0, -0.14); fd.collider(0, 0, 0.5, 0.5, -0.5, 1.1); }
      { const w = mf.world(-21, 0, 15.5); person({ x: w.x, z: w.z, y: MLB.Yf, yaw: ML.rot + Math.PI, pose: "lounge", hipH: 0.42 }); }
      for (let k = 0; k < 7; k++) { const lx = -26 + k * 0.32; mf.ibox(paintMat, 0.09, 1.7, 0.025, lx, 0.85, 17.25, pick(SKI_COLS), 0, -0.22); }
      // guests around the firepits, at the bar, by the racks
      const ground = (x, z) => sampleHeight(x, z) + 0.05;
      for (const [pit, sitIdx, standN] of [[pitA, [0, 3], 1], [pitB, [1, 4], 2], [pitC, [2], 2]]) {
        for (const i of sitIdx) { const c = pit[i]; person({ x: c.x, z: c.z, yaw: c.yaw, pose: "lounge", hipH: 0.42 }); }
        const cx = pit.reduce((s2, c) => s2 + c.x, 0) / pit.length, cz = pit.reduce((s2, c) => s2 + c.z, 0) / pit.length;
        for (let k = 0; k < standN; k++) { const an = pit[0].a + Math.PI / pit.length + k * 1.3, x = cx + Math.cos(an) * 1.95, z = cz + Math.sin(an) * 1.95; person({ x, z, yaw: Math.atan2(cx - x, cz - z), pose: k ? "talk" : "warm" }); }
      }
      for (const i of [1, 4, 7]) person({ x: 84 - 4.5 + 0.6 + i * 0.98, z: 962 - 2.75 - 0.95, yaw: 0, pose: "stool", hipH: 0.86 });
      person({ x: -21.2, z: 953.0, yaw: 0.9, pose: "talk", hatKind: "helmet" }); person({ x: -19.9, z: 953.4, yaw: -2.2, pose: "talk", hatKind: "helmet" });
      person({ x: -9.4, z: 947.2, yaw: Math.PI, pose: "carry", jacket: 0xb0262c, pants: 0x1d2430, hat: 0x1d2430, hatKind: "beanie" });
      // village strollers: Bridge Street, Gore Creek Drive, Wall Street, Hanson Lane, across the plaza
      const routes = [[[30, 968], [24, 982], [18, 992], ...STREETS[0].pts.slice(1, 5)], STREETS[0].pts.slice(3), STREETS[1].pts, STREETS[1].pts.slice(2), STREETS[2].pts, STREETS[4].pts, [[-60, 958], [-30, 955.2], [0, 960], [30, 968], [60, 960]]];
      routes.forEach((pts, i) => { const dp = densify(pts, 1); person({ x: dp[0][0], z: dp[0][1], pose: "walk", path: dp, t: vrand() * dp.length, speed: 1.05 + vrand() * 0.35, dir: i % 2 ? 1 : -1 }); });
      person({ ...{ pose: "walk", speed: 1.2, dir: 1 }, path: densify([[-58, 980], [-58, 962], [-40, 953], [-10, 952]], 1), t: 3, x: -58, z: 980 });

      // ---- people inside the lodge ----
      const inL = (lx, lz, yaw, pose, extra = {}) => { const w = mf.world(lx, 0, lz); person({ x: w.x, z: w.z, y: MLB.Yf, yaw: ML.rot + yaw, pose, ...extra }); };
      inL(-15.4, -8.6, 0, "stand", { jacket: 0x1d2430, pants: 0x1d2430, hatKind: "hair" }); // receptionist behind the desk
      inL(-12.9, 0, -Math.PI / 2, "sit", { hipH: 0.5, hatKind: "hair" }); inL(-16.6, 4.1, Math.PI, "sit", { hipH: 0.5, hatKind: "hair" }); inL(-17.4, -4.1, 0, "sit", { hipH: 0.5 });
      inL(-1.6, 4.6, -0.5, "stand", { hatKind: "hair" }); inL(-6.2, 7.9, Math.PI, "sit", { hipH: 0.5, hatKind: "hair" });
      inL(-9.2, -2.2, 0.6, "talk", { hatKind: "hair" }); inL(-8.0, -1.4, -2.4, "talk");
      inL(-5.4, -7.8, 0.4, "stand", { jacket: 0x7a1e22, pants: 0x1d1d1d, hatKind: "hair" }); // bellhop with the carts
      // tavern: diners at their tables, bartender, people at the bar
      for (const [x, z, seats, ks] of [[7, 0.4, 4, [0, 2]], [10.6, 4.4, 2, [0, 1]], [14.2, -3.6, 4, [1, 3]], [17.6, 8.4, 4, [0, 1, 2]]]) for (const k of ks) { const an = (k / seats) * Math.PI * 2 + 0.4, cx = x + Math.cos(an) * 0.95, cz = z + Math.sin(an) * 0.95; inL(cx, cz, Math.atan2(x - cx, z - cz), "sit", { hipH: 0.52, hatKind: vrand() < 0.7 ? "hair" : "beanie" }); }
      inL(12.4, -9.3, 0, "bar", { jacket: 0xf2f2f2, pants: 0x111111, hatKind: "hair" });
      for (const sx of [9.4, 15.6]) inL(sx, -7.0, Math.PI, "stool", { hipH: 0.86, hatKind: "hair" });
      inL(5.3, 4.4, -Math.PI / 2, "stand", { jacket: 0x111111, pants: 0x111111, hatKind: "hair" }); // host

      fitHotel();
      if (SHOPLOT) {
        const SS = buildSkiShop(SHOPLOT), sf = SS.f, inS = (lx, lz, yaw, pose, extra = {}) => { const w = sf.world(lx, 0, lz); person({ x: w.x, z: w.z, y: SS.Yf, yaw: SHOPLOT.rot + yaw, pose, ...extra }); };
        inS(6.2, 1.6, Math.PI / 2, "stand", { jacket: 0x1f6fd1, hatKind: "hair" }); inS(-3.0, 4.0, 0, "browse", { hatKind: "beanie" }); inS(-6.5, 1.4, -Math.PI / 2, "browse"); inS(-4.4, -3.7, Math.PI, "stand", { jacket: 0x2a2a2a, hatKind: "hair" }); inS(3.4, -3.3, 0, "sit", { hipH: 0.5, hatKind: "beanie" });
      }
      if (RESTLOT) {
        const RR = buildRestaurant(RESTLOT), rf = RR.f, inR = (lx, lz, yaw, pose, extra = {}) => { const w = rf.world(lx, 0, lz); person({ x: w.x, z: w.z, y: RR.Yf, yaw: RESTLOT.rot + yaw, pose, ...extra }); };
        inR(-2.0, RESTLOT.hz - 2.2, 0, "stand", { jacket: 0x14223a, hatKind: "hair" }); inR(3.6 + 0.9, -0.6, Math.PI / 2, "sit", { hipH: 0.5, hatKind: "hair" }); inR(-3.6 - 0.9, 2.9, -Math.PI / 2, "sit", { hipH: 0.5 }); inR(4.9, -RESTLOT.hz + 4.3, 0, "stand", { jacket: 0xf6f6f6, hatKind: "hair" });
      }
      // ---- the Ski & Boot Boutique / café across Bridge Street ----
      const BB = buildBoutique(HERO), bf = BB.f;
      const inB = (lx, lz, yaw, pose, extra = {}) => { const w = bf.world(lx, 0, lz); person({ x: w.x, z: w.z, y: BB.Yf, yaw: HERO.rot + yaw, pose, ...extra }); };
      inB(-0.6, -2.0, -Math.PI / 2, "stand", { jacket: 0x2a2a2a, hatKind: "hair" }); inB(-4.3, -4.1, Math.PI, "browse"); inB(-6.4, -1.6, -Math.PI / 2, "browse", { hatKind: "hair" });
      inB(-2.0, 2.6, Math.PI, "sit", { hipH: 0.5 }); inB(4.6, -3.6, 0, "bar", { jacket: 0xf2f2f2, pants: 0x3a2a1a, hatKind: "hair" });
      inB(2.2 + 0.62, 2.6, -Math.PI / 2, "sit", { hipH: 0.5, hatKind: "hair" }); inB(4.0, -0.9, Math.PI, "stand", { hatKind: "beanie" });
    }

    // ---- vehicles ----
    const suv = (x, z, rot, snowy = false) => {
      const col = PAINTS[Math.floor(rnd() * PAINTS.length)];
      const f = frame(x, sampleHeight(x, z) + 0.02, z, rot);
      f.ibox(paintMat, 4.8, 0.85, 1.95, 0, 0.8, 0, col);
      f.ibox(paintMat, 1.3, 0.25, 1.9, 1.75, 1.3, 0, col);
      f.ibox(carGlassMat, 2.95, 0.7, 1.84, -0.4, 1.57, 0);
      f.ibox(paintMat, 3.05, 0.1, 1.88, -0.4, 1.96, 0, col);
      for (const sx of [1.55, -1.5]) for (const sz of [0.86, -0.86]) {
        f.iget("wheel", wheelGeo, tireMat, sx, 0.4, sz, 0, 0, 0, 0.4, 0.4, 0.3);
        f.iget("wheel", wheelGeo, metalMat, sx, 0.4, sz * 1.02, 0, 0, 0, 0.24, 0.24, 0.3);
      }
      for (const sz of [0.65, -0.65]) { f.ibox(headMat, 0.06, 0.16, 0.42, 2.41, 0.98, sz); f.ibox(tailMat, 0.06, 0.18, 0.3, -2.41, 1.0, sz); }
      f.ibox(ironMat, 0.06, 0.4, 1.2, 2.42, 0.62, 0);
      for (const bx of [-1.4, 0.5]) f.ibox(metalMat, 0.07, 0.07, 1.9, bx, 2.07, 0);
      for (const sz of [-0.86, 0.86]) f.ibox(metalMat, 2.7, 0.06, 0.06, -0.45, 2.03, sz);
      const pairs = 1 + Math.floor(rnd() * 4);
      for (let k = 0; k < pairs; k++) {
        const sc = SKI_COLS[Math.floor(rnd() * SKI_COLS.length)];
        for (const off of [-0.06, 0.06]) f.ibox(paintMat, 1.78, 0.03, 0.09, -0.45, 2.13 + k * 0.001, -0.6 + k * 0.38 + off, sc);
      }
      if (snowy) { f.ibox(roofSnowMat, 1.2, 0.07, 1.8, 1.75, 1.46, 0); }
      f.collider(0, 0, 2.5, 1.05, 0, 2.2);
    };
    const bus = (x, z, rot) => {
      const f = frame(x, sampleHeight(x, z) + 0.02, z, rot);
      f.ibox(paintMat, 11.6, 2.5, 2.55, 0, 1.75, 0, 0xf4f4f0);
      f.ibox(carGlassMat, 9.6, 0.9, 2.58, -0.6, 2.35, 0);
      f.ibox(carGlassMat, 0.1, 1.5, 2.3, 5.82, 2.1, 0);
      f.ibox(paintMat, 11.62, 0.35, 2.57, 0, 1.0, 0, 0x14365c);
      for (const sg of [1, -1]) f.iget("busSign", paneGeo, busSignMat, -0.5, 1.45, sg * 1.31, sg > 0 ? 0 : Math.PI, 0, 0, 6, 0.75, 1);
      f.ibox(paintMat, 11.3, 0.1, 2.4, 0, 3.05, 0, 0xdedede);
      f.ibox(roofSnowMat, 10, 0.1, 2.2, 0, 3.12, 0);
      f.ibox(lanternMat, 0.08, 0.3, 1.6, 5.83, 2.85, 0);
      for (const sx of [3.9, -3.4, -4.6]) for (const sz of [1.2, -1.2]) f.iget("wheel", wheelGeo, tireMat, sx, 0.5, sz, 0, 0, 0, 0.5, 0.5, 0.35);
      for (const sz of [0.95, -0.95]) { f.ibox(headMat, 0.06, 0.2, 0.4, 5.83, 0.95, sz); f.ibox(tailMat, 0.06, 0.3, 0.25, -5.83, 1.1, sz); }
      f.collider(0, 0, 5.9, 1.35, 0, 3.2);
    };
    const buildPlow = (target, x, z, rot) => { // static: instanced; moving: target = Group
      const parts = [];
      const add = (mat, w, h, d, lx, ly, lz, rx = 0, ry = 0) => parts.push([mat, w, h, d, lx, ly, lz, rx, ry]);
      add(plowOrange, 2.4, 1.9, 2.5, 2.3, 2.05, 0);
      add(carGlassMat, 1.4, 0.8, 2.52, 2.6, 2.5, 0);
      add(plowOrange, 4.8, 1.6, 2.5, -1.4, 1.9, 0);
      add(ironMat, 7.4, 0.35, 2.2, 0, 0.95, 0);
      add(plowYellow, 0.25, 1.15, 3.6, 4.4, 0.75, 0, 0, 0.35);
      add(ironMat, 1.0, 0.25, 0.4, 3.9, 0.9, 0);
      add(beaconA, 0.25, 0.22, 0.3, 2.3, 3.1, 0.7);
      add(beaconB, 0.25, 0.22, 0.3, 2.3, 3.1, -0.7);
      add(headMat, 0.06, 0.2, 0.45, 3.52, 1.6, 0.85);
      add(headMat, 0.06, 0.2, 0.45, 3.52, 1.6, -0.85);
      add(roofSnowMat, 4.6, 0.12, 2.3, -1.4, 2.75, 0);
      const wheels = [[2.5, 0.6, 1.2], [2.5, 0.6, -1.2], [-1.4, 0.6, 1.2], [-1.4, 0.6, -1.2], [-2.8, 0.6, 1.2], [-2.8, 0.6, -1.2]];
      if (target) {
        for (const [mat, w, h, d, lx, ly, lz, rx, ry] of parts) {
          const m = new THREE.Mesh(unitBox, mat);
          m.scale.set(w, h, d); m.position.set(lx, ly, lz); m.rotation.set(rx, ry, 0);
          m.castShadow = true; target.add(m);
        }
        for (const [lx, ly, lz] of wheels) { const m = new THREE.Mesh(wheelGeo, tireMat); m.scale.set(0.6, 0.6, 0.4); m.position.set(lx, ly, lz); m.castShadow = true; target.add(m); }
      } else {
        const f = frame(x, sampleHeight(x, z) + 0.02, z, rot);
        for (const [mat, w, h, d, lx, ly, lz, rx, ry] of parts) f.ibox(mat, w, h, d, lx, ly, lz, undefined, ry, rx);
        for (const [lx, ly, lz] of wheels) f.iget("wheel", wheelGeo, tireMat, lx, ly, lz, 0, 0, 0, 0.6, 0.6, 0.4);
        f.collider(0.4, 0, 4.4, 1.8, 0, 3.2);
      }
    };

    // ---- arrival: forecourt, porte-cochère, heated lots, access road ----
    PAVED.forEach((p, i) => groundPatch(asphaltMat, p.x0, p.x1, p.z0, p.z1, () => true, 2, 0.06 + i * 0.012)); // distinct heights: no coplanar overlaps
    /* =================== Alpine Timber Compound: heated motor-court, Skyview + Spa wings, suites, Penthouse =================== */
    const COMPOUND = { tp: {} };
    const buildCompound = () => {
      const f = H1, FH = HFH, R17 = 0.175;
      const XO = 27.75, XI = 12.6, XC = 10.7, ZP = -12.0, ZE = -40.0, ZA = -22.0, ZB = -29.8; // hotel-local metres (local -z is the arrival side)
      const fr = [f]; for (let k = 1; k <= 4; k++) fr.push(f.sub(0, k * FH, 0, 0, 0.15)); COMPOUND.fr = fr;
      const xr = (s, a, b) => (s > 0 ? [a, b] : [-b, -a]);
      const dw = (c, w, fl, s0, t) => ({ c, w, holes: [{ s: fl * FH + s0, t: fl * FH + t }] });
      const dr = (c, w, fl, t) => ({ c, w, holes: [{ s: fl * FH, t: fl * FH + t, door: true }] });
      const WO = (fl, h) => ({ y0: fl === 0 ? 0 : fl * FH - 0.3, cy0: fl === 0 ? -1 : fl * FH - 0.05, noBeam: true, inY0: fl * FH, inY1: h, t: 0.4 });
      const outerO = (fl, h) => fl === 0 ? { ...WO(fl, h), outMat: stoneMat, outTint: 0x9a948a, inMat: panelMat, inTint: 0xc8a880, inY1: 1.8, frameMat: bronzeDark } : { ...WO(fl, h), outMat: timberMat, outTint: 0xc89868, inMat: stuccoMat, inTint: 0xeadcc4, frameMat: bronzeDark };
      const slab = (fl, x0, x1, z0, z1, mat = plankMat, tint = 0xffffff) => {
        if (x1 - x0 < 0.02 || z1 - z0 < 0.02) return;
        f.box(mat, x1 - x0, 0.3, z1 - z0, (x0 + x1) / 2, fl * FH - 0.15, (z0 + z1) / 2, 0, 0, 0, tint);
        f.collider((x0 + x1) / 2, (z0 + z1) / 2, (x1 - x0) / 2, (z1 - z0) / 2, fl * FH - 0.05, fl * FH);
      };
      const carve = (rects, h) => { const out = []; for (const r of rects) {
        if (h.x1 <= r.x0 || h.x0 >= r.x1 || h.z1 <= r.z0 || h.z0 >= r.z1) { out.push(r); continue; }
        if (h.z0 > r.z0) out.push({ x0: r.x0, x1: r.x1, z0: r.z0, z1: h.z0 }); if (h.z1 < r.z1) out.push({ x0: r.x0, x1: r.x1, z0: h.z1, z1: r.z1 });
        const a0 = Math.max(h.z0, r.z0), a1 = Math.min(h.z1, r.z1); if (h.x0 > r.x0) out.push({ x0: r.x0, x1: h.x0, z0: a0, z1: a1 }); if (h.x1 < r.x1) out.push({ x0: h.x1, x1: r.x1, z0: a0, z1: a1 });
      } return out; };
      const levelSlab = (s, fl, holes = []) => { // wing floor; holes are { x0, x1, z0, z1 } rectangles in positive-wing coordinates
        const xa = XC - 0.1, xb = XO + 0.1; // slab edges buried inside the wall volume: no slab face coplanar with a wall face
        let rects = [{ x0: xa, x1: xb, z0: ZB, z1: ZP }, { x0: XI - 0.1, x1: xb, z0: ZE - 0.1, z1: ZB }];
        for (const h of holes) rects = carve(rects, h);
        for (const r of rects) { const [lo, hi] = xr(s, r.x0, r.x1); slab(fl, lo, hi, r.z0, r.z1); }
      };

      /* ---------- foundation: stone pad under both wings, courtyard and drive, +0.15 curb so snow never clips inside ---------- */
      f.box(stoneMat, 2 * (XO + 0.5), 1.0, 28.8, 0, -0.55, (ZP + ZE) / 2, 0, 0, 0, 0x8a847a);   // under wings
      f.box(tilesMat, 2 * (XO + 0.1), 0.04, 28.0, 0, -0.04, (ZP + ZE) / 2, 0, 0, 0, 0xcfc8bc);   // wing floors (courtyard slab overlays the middle)

      /* ---------- heated stone motor-court, ring drive, firepit plaza ---------- */
      const CZ = -29.0, CZ1 = -48.5;
      {
        const slabC = (x0, x1, z0, z1) => { f.box(flagMat, x1 - x0, 0.3, z1 - z0, (x0 + x1) / 2, -0.1, (z0 + z1) / 2, 0, 0, 0, 0xb8b2a6); f.collider((x0 + x1) / 2, (z0 + z1) / 2, (x1 - x0) / 2, (z1 - z0) / 2, -1, 0.05); };
        slabC(-XC + 0.2, XC - 0.2, CZ1, ZP - 0.2);            // main court between the wings
        slabC(-XI + 0.2, -XC + 0.2, CZ1, ZB);                  // widens beyond the corridor strips
        slabC(XC - 0.2, XI - 0.2, CZ1, ZB);
        // granite curb ring (+0.15 above grade) along both wing flanks and the forecourt edge
        for (const sg of [-1, 1]) { f.box(stoneMat, 0.5, 0.3, 17.6, sg * (XC - 0.45), 0.0, (ZP + ZB) / 2 - 0.2, 0, 0, 0, 0xa09a8e); f.box(stoneMat, 0.5, 0.3, 19.0, sg * (XI - 0.45), 0.0, (ZB + CZ1) / 2, 0, 0, 0, 0xa09a8e); }
        f.box(stoneMat, 2 * XI - 0.2, 0.3, 0.6, 0, 0.0, CZ1 + 0.1, 0, 0, 0, 0xa09a8e);
        // cobble ring drive + lanes + inner plaza disc
        const ringG = (r0, r1, y, tint) => { const g = new THREE.RingGeometry(r0, r1, 56, 1).rotateX(-Math.PI / 2); const p = g.attributes.position, u = g.attributes.uv; for (let i = 0; i < p.count; i++) u.setXY(i, p.getX(i) / 2.4, p.getZ(i) / 2.4); return g; };
        f.geo(cobbleMat, ringG(5.4, 9.6), 0, 0.058, CZ, 0, 0, 0, 1, 1, 1, 0xb0a8a0);
        const lane = (x0, x1, z0, z1) => f.box(cobbleMat, x1 - x0, 0.02, z1 - z0, (x0 + x1) / 2, 0.052, (z0 + z1) / 2, 0, 0, 0, 0xb0a8a0);
        lane(-2.2, 2.2, CZ + 9.0, ZP - 0.2); lane(-2.2, 2.2, CZ1 + 0.3, CZ - 9.0);
        { const g = new THREE.CircleGeometry(5.4, 40).rotateX(-Math.PI / 2); const p = g.attributes.position, u = g.attributes.uv; for (let i = 0; i < p.count; i++) u.setXY(i, p.getX(i) / 3, p.getZ(i) / 3); f.geo(flagMat, g, 0, 0.064, CZ, 0, 0, 0, 1, 1, 1, 0xd4cec2); }
        // snow-melt steam rising off the warm stone
        for (const [x, z] of [[-9.0, CZ], [9.0, CZ], [0, CZ - 10.2], [-7, CZ - 6.6], [7, CZ - 6.6]]) { const w = f.world(x, 0.1, z); steamVents.push({ x: w.x, y: w.y, z: w.z, r: 1.3 }); }
        // firepit: low stone drum, flames, benches, planters, lamps
        f.iget("cyl", cylGeo, stoneMat, 0, 0.35, CZ, 0, 0, 0, 1.9, 0.7, 1.9, 0x7a7266);
        f.iget("cyl", cylGeo, stoneMat, 0, 0.72, CZ, 0, 0, 0, 1.75, 0.05, 1.75, 0x4a443c);
        f.iget("cyl", cylGeo, sootMat, 0, 0.745, CZ, 0, 0, 0, 1.45, 0.02, 1.45);
        { const fg = new THREE.Group(); fg.position.copy(f.world(0, 0.75, CZ)); const flames = [];
          for (let k = 0; k < 9; k++) { const m = new THREE.Mesh(fireGeo, fireMat); const a = (k / 9) * Math.PI * 2; m.position.set(Math.cos(a) * 0.5, 0, Math.sin(a) * 0.5); m.scale.setScalar(1.5); fg.add(m); flames.push(m); }
          const m0 = new THREE.Mesh(fireGeo, fireMat); m0.scale.setScalar(2.1); fg.add(m0); flames.push(m0);
          scene.add(fg); const gw = f.world(0, 1.4, CZ);
          firepits.push({ flames, glow: addGlow(gw.x, gw.y, gw.z, 9), phase: 2.3, pos: gw });
          lightSpots.push({ p: gw, i: 26, d: 22, flicker: 1 }); }
        f.collider(0, CZ, 1.95, 1.95, -0.5, 0.8);
        for (let k = 0; k < 8; k++) { // curved timber-and-stone benches facing the fire
          const a = (k / 8) * Math.PI * 2 + Math.PI / 8, bx = Math.cos(a) * 3.6, bz = CZ + Math.sin(a) * 3.6, ry = Math.atan2(-bx, -(bz - CZ)) + Math.PI;
          f.ibox(stoneMat, 1.7, 0.4, 0.5, bx, 0.27, bz, 0x8a8478, ry); f.ibox(woodMat, 1.7, 0.07, 0.55, bx, 0.5, bz, 0xb08a60, ry);
          f.ibox(fabricMat, 1.0, 0.07, 0.4, bx, 0.57, bz, 0x6a3a22, ry);
          f.collider(bx, bz, 0.9, 0.9, -0.5, 0.7, ry);
        }
        for (const [x, z, big] of [[-8.6, ZP - 3.0, 1], [8.6, ZP - 3.0, 1], [-10.5, CZ1 + 3.5, 1], [10.5, CZ1 + 3.5, 1]]) { // stone planters with conifers
          f.box(stoneMat, 2.0, 0.8, 2.0, x, 0.4, z, 0, 0, 0, 0x8a8478); f.box(roofSnowMat, 1.8, 0.08, 1.8, x, 0.82, z);
          const w = f.world(x, 0.8, z); addInst("tree|planter", treeGeo, foliageMat, M4(w.x, w.y, w.z, x * 3, 0, 0, 0.34, 0.38, 0.34));
          f.collider(x, z, 1.05, 1.05, -0.5, 4);
        }
        for (const [x, z] of [[-4.1, ZP - 1.0], [4.1, ZP - 1.0], [-9.0, CZ - 8.5], [9.0, CZ - 8.5], [-9.0, CZ + 8.5], [9.0, CZ + 8.5]]) { // gas lanterns on bronze posts
          f.iget("cyl", cylGeo, bronzeDark, x, 1.7, z, 0, 0, 0, 0.06, 3.4, 0.06); f.iget("cyl", cylGeo, bronzeDark, x, 0.2, z, 0, 0, 0, 0.16, 0.4, 0.16);
          f.ibox(lanternMat, 0.3, 0.46, 0.3, x, 3.65, z); f.iget("cone", coneGeo, bronzeDark, x, 3.98, z, 0, 0, 0, 0.3, 0.26, 0.3);
          const w = f.world(x, 3.65, z); addGlow(w.x, w.y, w.z, 2.3); lightSpots.push({ p: w, i: 9, d: 15, flicker: 0, night: true });
          f.collider(x, z, 0.2, 0.2, -0.5, 3.6);
        }
      }

      /* ---------- porte-cochère: cantilevered black steel + cedar butterfly roof on glulam rafters ---------- */
      {
        const zA = ZP - 0.25, zB = -23.6, zc = (zA + zB) / 2, dz = zA - zB, ang = 0.12, hw = 8.4, yv = 5.7;
        for (const sg of [-1, 1]) {
          f.box(timberMat, hw + 0.4, 0.28, dz, sg * hw / 2, yv + Math.sin(ang) * hw / 4 + 0.14, zc, 0, 0, sg * ang, 0xc89868);   // cedar soffit deck
          f.box(roofSnowMat, hw + 0.3, 0.22, dz - 0.2, sg * hw / 2, yv + Math.sin(ang) * hw / 4 + 0.42, zc, 0, 0, sg * ang);
          f.box(darkWoodMat, 0.22, 0.5, dz + 0.1, sg * (hw + 0.1), yv + Math.sin(ang) * hw + 0.1, zc);                              // edge fascia
          for (let z = zA - 0.8; z > zB + 0.3; z -= 1.9) f.ibox(darkWoodMat, hw, 0.34, 0.2, sg * hw / 2, yv + Math.sin(ang) * hw / 4 - 0.1, z, 0x7a4a2a, 0, 0, sg * ang); // glulam rafters
        }
        f.box(ironMat, 0.3, 0.3, dz + 0.1, 0, yv - 0.1, zc, 0, 0, 0, 0x2a2e32);                                                       // steel valley beam
        f.box(ironMat, 2 * hw + 0.5, 0.3, 0.3, 0, yv + 0.9, zB + 0.2, 0, 0, 0, 0x2a2e32);                                             // front I-beam
        for (const sx of [-1, 1]) {
          const px = sx * (hw - 0.5), pz = zB + 0.7;
          f.box(stoneMat, 1.3, 0.7, 1.3, px, 0.35, pz, 0, 0, 0, 0x8a8478); f.box(ironMat, 0.34, 6.2, 0.34, px, 3.8, pz, 0, 0, 0, 0x22262a);
          f.ibox(ironMat, 0.5, 0.08, 0.5, px, 0.72, pz); f.collider(px, pz, 0.7, 0.7, -0.5, 6.4);
          slopeBox(f, ironMat, px, 5.2, pz - 0.2, px, 6.1, zA - 6.0, 0.14, 0.14);                                                       // raking brace
          slopeBox(f, ironMat, sx * 4.2, 6.0, zA - 0.5, sx * 4.2, 5.2, zA - 5.0, 0.1, 0.1);
          f.ibox(lanternMat, 0.3, 0.45, 0.3, sx * 2.9, 3.5, ZP - 0.5); const w = f.world(sx * 2.9, 3.5, ZP - 0.5); addGlow(w.x, w.y, w.z, 1.8);
        }
        for (const [x, z] of [[-3.8, -14.2], [3.8, -14.2], [-3.8, -19.6], [3.8, -19.6]]) { f.iget("down", paneGeo, downMat, x, 5.55 + Math.abs(x) * ang, z, 0, Math.PI / 2, 0, 1.0, 1.0, 1, undefined, false); const w = f.world(x, 5.3, z); addGlow(w.x, w.y, w.z, 4.2); lightSpots.push({ p: w, i: 12, d: 15, flicker: 0, night: true }); }
        // valet cars under the roof, bus waiting out on the forecourt
        const s1 = f.world(-5.6, 0.0, -18.2), s2 = f.world(5.8, 0.0, -17.4);
        suv(s1.x, s1.z, f.rot + Math.PI); suv(s2.x, s2.z, f.rot);
      }

      /* ---------- the two wings: shells, floors, stair cores, roofs ---------- */
      const SKY = 1, SPA = -1;
      const NST = { [SKY]: 4, [SPA]: 4 };
      const STAIR_HOLE = { x0: 16.6, x1: 21.9, z0: -27.4, z1: -24.4 };
      const PITS = [{ x0: 14.0, x1: 20.0, z0: -38.6, z1: -34.0 }, { x0: 22.0, x1: 27.0, z0: -38.6, z1: -34.0 }];
      const KIND = { [SKY]: "sky", [SPA]: "spa" };
      const outerCols = (s, fl) => {
        const kind = KIND[s];
        if (fl === 0) return kind === "spa" ? [dw(-15.0, 2.6, 0, 0.5, 3.4), dw(-19.2, 2.6, 0, 0.5, 3.4), dw(-25.9, 5.2, 0, 0.3, 3.6), dw(-34.6, 8.4, 0, 0.15, 3.7)]
          : [dw(-15.0, 2.6, 0, 0.5, 3.4), dw(-19.2, 2.6, 0, 0.5, 3.4), dw(-25.9, 5.2, 0, 0.3, 3.6), dw(-33.6, 1.6, 0, 1.0, 3.3), dw(-37.2, 1.6, 0, 1.0, 3.3)];
        if (kind === "sky" && fl === 2) return [dw(-14.2, 3.8, 2, 0.15, 7.9), { c: -17.6, w: 3.0, holes: [{ s: 2 * FH, t: 2 * FH + 3.0, door: true }, { s: 2 * FH + 3.0, t: 2 * FH + 7.9 }] }, dw(-21.0, 3.2, 2, 0.15, 7.9), dw(-25.9, 5.2, 2, 0.15, 7.9), dw(-29.1, 0.8, 2, 0.15, 7.9), { c: -32.2, w: 3.0, holes: [{ s: 2 * FH, t: 2 * FH + 3.0, door: true }, { s: 2 * FH + 3.0, t: 2 * FH + 7.9 }] }, dw(-36.0, 3.6, 2, 0.15, 7.9), dw(-39.0, 1.6, 2, 0.15, 7.9)];
        return [dr(-19.1, 3.6, fl, 2.7), dw(-25.9, 5.2, fl, 0.2, 3.6), dr(-32.7, 3.6, fl, 2.7)];
      };
      const wingShell = (s) => {
        const kind = KIND[s], n = NST[s];
        for (let fl = 0; fl < n; fl++) {
          const lounge = kind === "sky" && fl === 2, top = lounge || fl === n - 1, h = lounge ? 4 * FH : top ? n * FH : (fl + 1) * FH - 0.3;
          if (kind === "sky" && fl === 3) continue; // part of the double-height lounge
          const oo = outerO(fl, h), nOut = -s;
          sWall(f, "z", s * XO, ZE - 0.2, ZP, h, outerCols(s, fl), { ...oo, n: nOut });
          // end wall (west): spa ground floor leaves a channel for the swim-through pool
          const [e0, e1] = xr(s, XI - 0.2, XO + 0.2);
          if (kind === "spa" && fl === 0) { sWall(f, "x", ZE, e0, -22.3, h, [dw(-26.0, 2.0, 0, 0.8, 3.3)], { ...oo, n: 1 }); sWall(f, "x", ZE, -16.7, e1, h, [dw(-14.4, 2.0, 0, 0.8, 3.3)], { ...oo, n: 1 }); }
          else if (lounge) { /* glass prow built separately */ }
          else sWall(f, "x", ZE, e0, e1, h, fl === 0 ? [dw(s * 18.5, 2.4, 0, 0.8, 3.3), dw(s * 24.6, 2.4, 0, 0.8, 3.3)] : [dw(s * 23.65, 2.6, fl, 2.35, 3.55)], { ...oo, n: 1 });
          // courtyard-side walls: glazed corridor strip, step, and the B-zone flank
          const corr = fl === 0 ? [dw(-13.9, 3.2, 0, 0.4, 3.4), dr(-17.4, 1.8, 0, 2.8), dw(-20.9, 3.2, 0, 0.4, 3.4), dr(-24.4, 1.8, 0, 2.8), dw(-27.9, 3.2, 0, 0.4, 3.4)] : [-13.9, -17.4, -20.9, -24.4, -27.9].map((c) => dw(c, 3.2, fl, 0.15, lounge ? 7.9 : 3.6));
          sWall(f, "z", s * XC, ZB, ZP, h, corr, { ...oo, n: s, outMat: fl === 0 ? stoneMat : timberMat });
          const [st0, st1] = xr(s, XC - 0.2, XI + 0.2);
          sWall(f, "x", ZB, st0, st1, h, [], { ...oo, n: 1 });
          const flank = lounge ? [dw(-34.8, 8.0, fl, 0.15, 7.9)] : fl === 0 ? (kind === "spa" ? [dw(-34.6, 8.4, 0, 0.15, 3.7)] : [dw(-33.8, 1.6, 0, 1.0, 3.3), dw(-37.0, 1.6, 0, 1.0, 3.3)]) : [dw(-34.7, 1.4, fl, 1.5, 2.7)];
          sWall(f, "z", s * XI, ZE - 0.2, ZB, h, flank, { ...oo, n: s });
        }
        // floors
        for (let fl = 1; fl < n; fl++) {
          if (kind === "sky" && fl === 3) continue;
          levelSlab(s, fl, [STAIR_HOLE].concat(kind === "sky" && fl === 2 ? PITS : []));
        }
        // ceiling over the top storey
        if (kind === "spa") levelSlab(s, n, []);
      };
      wingShell(SKY); wingShell(SPA);

      /* ---------- stair cores: oak treads on black steel stringers, switchback along the hall axis ---------- */
      const stairCore = (s, levels) => {
        const sx = (x) => s * x;
        for (let lv = 0; lv < levels; lv++) {
          const base = lv * FH;
          for (let i = 1; i <= 12; i++) {
            const xa = 16.6 + 0.3 * (i - 0.5), ta = base + R17 * i, xb = 20.2 - 0.3 * (i - 0.5), tb = base + 2.1 + R17 * i;
            for (const [x, top, z] of [[xa, ta, -26.65], [xb, tb, -25.15]]) {
              f.box(timberMat, 0.3, 0.26, 1.4, sx(x), top - 0.19, z, 0, 0, 0, 0x7a5030); f.box(plankMat, 0.34, 0.05, 1.46, sx(x), top - 0.025, z, 0, 0, 0, 0xc09060);
              f.collider(sx(x), z, 0.15, 0.7, top - 0.2, top);
            }
          }
          f.box(plankMat, 1.7, 0.3, 3.0, sx(21.0), base + 2.1 - 0.15, -25.9, 0, 0, 0, 0xc09060); f.collider(sx(21.0), -25.9, 0.85, 1.5, base + 1.9, base + 2.1);
          for (const z of [-27.4, -25.9, -24.4]) { slopeBox(f, ironMat, sx(16.6), base - 0.1, z, sx(20.2), base + 2.0, z, 0.06, 0.28, 0x1c1e20); slopeBox(f, ironMat, sx(20.2), base + 1.9, z, sx(16.6), base + 4.1, z, 0.06, 0.28, 0x1c1e20); }
          flightRail(f, sx(16.6), base, -27.4, sx(20.2), base + 2.1, -27.4, false); flightRail(f, sx(20.2), base + 2.1, -24.4, sx(16.6), base + 4.2, -24.4, false);
          ornRail(f, sx(20.2), -27.4, sx(21.8), -27.4, base + 2.1); ornRail(f, sx(20.2), -24.4, sx(21.8), -24.4, base + 2.1); ornRail(f, sx(21.8), -27.4, sx(21.8), -24.4, base + 2.1);
          const up = (lv + 1) * FH; // balustrade around the opening on the floor above
          ornRail(f, sx(16.6), -27.4, sx(21.9), -27.4, up); ornRail(f, sx(21.9), -27.4, sx(21.9), -24.4, up); ornRail(f, sx(16.6), -24.4, sx(21.9), -24.4, up); if (lv + 1 >= levels) ornRail(f, sx(16.6), -27.4, sx(16.6), -25.9, up); // no rail across the foot of the next flight
          const pg = f.world(sx(19.2), up + 3.4, -25.9); addGlow(pg.x, pg.y, pg.z, 3.0);
        }
        // hanging lantern cluster down the stair well
        for (let lv = 0; lv < levels; lv++) { f.iget("cyl", cylGeo, ironMat, sx(19.0), (lv + 1) * FH + 1.6, -25.9, 0, 0, 0, 0.012, 2.2, 0.012); f.ibox(lanternMat, 0.3, 0.4, 0.3, sx(19.0), (lv + 1) * FH + 0.45, -25.9); }
      };
      stairCore(SKY, 2); stairCore(SPA, 3);

      /* ---------- balcony off a bedroom: cantilevered cedar deck, ornate rail, uplit soffit ---------- */
      const balcony = (s, fl, zc) => {
        const xc = s * (XO + 0.2 + 0.95), xe = s * (XO + 0.2 + 1.9), y = fl * FH;
        f.box(plankMat, 1.9, 0.2, 3.9, xc, y - 0.1, zc, 0, 0, 0, 0xd0b090); f.box(darkWoodMat, 2.0, 0.16, 0.2, xc, y - 0.28, zc - 1.9, 0, 0, 0, 0x3a2414); f.box(darkWoodMat, 2.0, 0.16, 0.2, xc, y - 0.28, zc + 1.9, 0, 0, 0, 0x3a2414);
        for (const dz of [-1.9, 1.9]) slopeBox(f, ironMat, s * (XO + 0.15), y - 1.1, zc + dz, xe - s * 0.1, y - 0.3, zc + dz, 0.08, 0.1, 0x22262a);
        f.collider(xc, zc, 0.95, 1.95, y - 0.05, y);
        ornRail(fr[fl], xe, zc - 1.95, xe, zc + 1.95, 0); ornRail(fr[fl], s * (XO + 0.25), zc - 1.95, xe, zc - 1.95, 0); ornRail(fr[fl], s * (XO + 0.25), zc + 1.95, xe, zc + 1.95, 0);
        f.ibox(ledMat, 1.7, 0.03, 0.05, xc, y - 0.38, zc - 1.75); f.ibox(ledMat, 1.7, 0.03, 0.05, xc, y - 0.38, zc + 1.75);
        const w = f.world(xc, y - 0.55, zc); addGlow(w.x, w.y, w.z, 2.6);
        bistro(fr[fl], xc, zc + 0.9); plant(fr[fl], s * (XO + 0.6), zc - 1.5, 0.9); plant(fr[fl], s * (XO + 1.6), zc - 1.6, 0.9); // table off the door axis: 2 m of clear path to the rail
      };

      /* ---------- junior suite: platform king bed, fire, espresso wet-bar, spa bath, balcony ---------- */
      const junior = (s, fl, zone, num, top) => {
        const A = zone === "A", zo = A ? -23.6 : -28.2, S = fr[fl].sub(0, 0, zo, A ? Math.PI : 0, 0.15);
        const xh = (xs) => (s > 0 ? xs + 40.35 : -xs - 40.35), zh = (zs) => (A ? -23.6 - zs : -28.2 + zs);
        const X = (xs) => (A ? -xh(xs) : xh(xs)), R = (r) => (X(1) - X(0)) * r;
        const h = top ? 4 * FH : (fl + 1) * FH - 0.3, yF = fl * FH;
        const zr = (a, b) => [Math.min(zh(a), zh(b)), Math.max(zh(a), zh(b))], xrg = (a, b) => [Math.min(xh(a), xh(b)), Math.max(xh(a), xh(b))];
        const base = { ...WO(fl, h), t: 0.25, outMat: stuccoMat, outTint: 0xeadcc4 };
        const [za, zb] = zr(-11.75, -1.725);
        sWall(f, "z", xh(-20.5), za, zb, h, [{ c: zh(-6.8), w: 1.0, holes: [{ s: yF, t: yF + 2.3, door: true }] }], { ...base, n: 1 });
        const [xa, xb] = xrg(-27.75, -12.7);
        sWall(f, "x", zh(-1.6), xa, xb, h, [{ c: xh(-16.4), w: 1.1, holes: [{ s: yF, t: yF + 2.3, door: true }] }], { ...base, n: A ? -1 : 1, inMat: panelMat, inTint: 0xc8a880 });
        if (A) sWall(f, "z", s * XI, ZA, ZP, h, [], { ...base, n: -s, inMat: panelMat, inTint: 0xc8a880 });
        // door plaque on the hall side
        { const hallZ = zh(-1.6) + (A ? -0.14 : 0.14); label(fr[fl], num, xh(-15.15), 1.62, hallZ, A ? Math.PI : 0, 0.34, 0.12, false, 0); fr[fl].ibox(goldMat, 0.4, 0.2, 0.02, xh(-15.15), 1.62, hallZ - (A ? -0.01 : 0.01)); }
        // bedroom
        rugY(S, X(-16.7), -7.3, 5.0, 5.8, 0, rugMats[0], 0.006);
        bed(S, X(-16.7), -10.35, 0); nightstand(S, X(-18.75), -10.9); nightstand(S, X(-14.65), -10.9);
        S.ibox(leatherMat, 1.9, 0.18, 0.55, X(-16.7), 0.5, -8.75, 0x3a2418); S.ibox(darkWoodMat, 1.8, 0.3, 0.45, X(-16.7), 0.17, -8.75); S.collider(X(-16.7), -8.75, 0.95, 0.3, -0.5, 0.65);
        S.box(darkWoodMat, 4.2, 0.12, 0.1, X(-16.7), 1.62, -11.5, 0, 0, 0, 0x3a2414);
        poster(S, X(-16.7), 2.35, -11.56, 0, 1.8, 0.9);
        S.box(timberMat, 0.65, 2.9, 2.0, X(-13.2), 1.45, -9.4, 0, 0, 0, 0x6a4a30); S.ibox(goldMat, 0.04, 0.3, 0.04, X(-12.86), 1.2, -9.9); S.ibox(goldMat, 0.04, 0.3, 0.04, X(-12.86), 1.2, -8.9); S.collider(X(-13.2), -9.4, 0.4, 1.05, -0.5, 2.9);
        espressoBar(S, X(-20.3), -9.4, R(Math.PI / 2), 3.0);
        // linear gas fire on the bath wall with two lounge chairs
        { const s2 = S.sub(X(-20.36), 0, -3.9, R(Math.PI / 2)); s2.box(stoneMat, 3.0, 2.7, 0.22, 0, 1.35, 0.11, 0, 0, 0, 0x4a443c); s2.ibox(ironMat, 2.1, 0.55, 0.06, 0, 0.95, 0.24); s2.ibox(sootMat, 2.0, 0.45, 0.02, 0, 0.95, 0.27);
          const fg = new THREE.Group(); fg.position.copy(s2.world(0, 0.75, 0.3)); const flames = [];
          for (let k = 0; k < 5; k++) { const m = new THREE.Mesh(fireGeo, fireMat); m.position.set((k - 2) * 0.38, 0, 0); m.scale.set(0.8, 0.55, 0.8); fg.add(m); flames.push(m); } scene.add(fg);
          const gw = s2.world(0, 1.0, 0.7); firepits.push({ flames, glow: addGlow(gw.x, gw.y, gw.z, 2.6), phase: 3.1, pos: gw }); s2.collider(0, 0.25, 1.5, 0.3, -0.5, 2.7); }
        sofa(S, X(-18.2), -5.0, R(-Math.PI / 2), 1.15, 0x7a4a2a); sofa(S, X(-18.2), -2.9, R(-Math.PI / 2), 1.15, 0x6a3a22); coffeeTable(S, X(-19.15), -3.9, R(Math.PI / 2), 0.9, 0.6);
        S.ibox(darkWoodMat, 1.5, 0.78, 0.4, X(-14.4), 0.39, -2.0); S.ibox(stoneMat, 1.55, 0.04, 0.44, X(-14.4), 0.8, -2.0, 0xf0ece4); tableLamp(S, X(-14.9), -2.0); S.collider(X(-14.4), -2.0, 0.8, 0.22, -0.5, 0.85);
        S.iget("mirror", paneGeo, mirrorMat, X(-14.4), 1.75, -1.82, Math.PI, 0, 0, 1.1, 1.0, 1, undefined, false);
        sconce(S, X(-19.9), 2.0, -11.45, 0); sconce(S, X(-13.5), 2.0, -11.45, 0); sconce(S, X(-12.9), 2.1, -5.2, R(-Math.PI / 2)); 
        pendant(S, X(-16.7), 3.85, -6.5, 1.1); addSpot(S, X(-16.7), 3.1, -6.8, 24, 11); addSpot(S, X(-16.7), 1.5, -10.0, 14, 7); addSpot(S, X(-18.4), 1.8, -3.9, 14, 6, 1);
        plant(S, X(-13.3), -2.6, 1.0); plant(S, X(-13.3), -6.2, 0.9);
        bathroom2(S, X, R);
        // trim: baseboards + stepped crown on every bedroom face (door casings already frame the openings)
        const trimW = (axis, face, a, b, dir, gaps = []) => {
          let u = a; const segs = [];
          for (const [g0, g1] of [...gaps].sort((q, r) => q[0] - r[0])) { if (g0 > u) segs.push([u, g0]); u = Math.max(u, g1); } if (b > u) segs.push([u, b]);
          for (const [u0, u1] of segs) for (const [y, hh, th, tint] of [[0.12, 0.24, 0.034, 0x4a2c16], [0.255, 0.03, 0.054, 0x5e3c20], [3.865, 0.07, 0.07, 0x5a3a22], [3.8, 0.06, 0.05, 0x4a2e1a]]) {
            const len = u1 - u0, mid = (u0 + u1) / 2, o2 = face + dir * th / 2;
            if (axis === "x") S.ibox(darkWoodMat, len, hh, th, X(mid), y, o2, tint); else S.ibox(darkWoodMat, th, hh, len, X(o2), y, mid, tint);
          }
        };
        trimW("x", -11.6, -20.375, -12.825, 1); trimW("x", -1.725, -20.375, -12.825, -1, [[-17.1, -15.7]]);
        trimW("z", -20.375, -11.6, -1.725, 1, [[-7.5, -6.1]]);
        trimW("z", -12.825, -11.6, -1.725, -1, [[-6.6, -2.4]]);
        if (!(fl === 3 && false)) return { S, X, R };
      };

      /* ---------- suites + halls ---------- */
      for (const [s, fl, zone, num, top] of [[SPA, 1, "A", "203"], [SPA, 1, "B", "204"], [SPA, 2, "A", "303"], [SPA, 2, "B", "304"], [SPA, 3, "A", null, true], [SPA, 3, "B", null, true], [SKY, 1, "A", "205"], [SKY, 1, "B", "206"]]) {
        junior(s, fl, zone, num || "Penthouse 400", top);
        balcony(s, fl, zone === "A" ? -19.1 : -32.7);
      }
      const hallDecor = (s, fl) => {
        const F = fr[fl], sx = (x) => s * x, face = s > 0 ? -Math.PI / 2 : Math.PI / 2; // face = looking toward the hall centre line (x -> 0)
        rugY(F, sx(11.65), -20.4, 1.3, 16.2, 0, rugMats[2], 0.006); rugY(F, sx(24.8), -25.9, 5.4, 6.4, 0, rugMats[1], 0.006); rugY(F, sx(14.2), -26.0, 2.2, 4.2, 0, rugMats[0], 0.012);
        for (const z of [-14.5, -17.5, -20.5, -24.2, -27.6]) sconce(F, sx(12.35), 2.4, z, face);
        F.ibox(darkWoodMat, 0.5, 0.85, 1.6, sx(26.9), 0.425, -25.9, 0x3a2414); F.ibox(leatherMat, 0.7, 0.14, 4.6, sx(26.9), 0.5, -25.9, 0x7a4a2a); F.ibox(leatherMat, 0.16, 0.5, 4.6, sx(27.25), 0.8, -25.9, 0x7a4a2a); F.collider(sx(26.9), -25.9, 0.5, 2.3, -0.5, 0.7);
        plant(F, sx(26.9), -22.9, 1.2); plant(F, sx(26.9), -28.9, 1.2); plant(F, sx(13.2), -23.0, 1.0); plant(F, sx(13.2), -28.9, 1.0);
        tableLamp(F, sx(26.7), -23.7); tableLamp(F, sx(26.7), -28.1);
        poster(F, sx(18.0), 2.25, -22.2, Math.PI, 1.3, 1.8); poster(F, sx(18.0), 2.25, -29.6, 0, 1.3, 1.8); poster(F, sx(14.4), 2.25, -22.2, Math.PI, 0.9, 1.3);
        // (a console table used to stand here at x 12.9: it sat inside the suite wall and poked 0.4 m into the junior suite; removed, the 1.65 m corridor stays clear)
        chandelier(F, sx(24.2), 3.85, -25.9, 0.8); addSpot(F, sx(24.2), 3.2, -25.9, 22, 12); addSpot(F, sx(14.5), 3.2, -25.9, 18, 10); addSpot(F, sx(11.7), 3.0, -17.0, 14, 9); addSpot(F, sx(11.7), 3.0, -13.5, 12, 8);
      };
      hallDecor(SPA, 1); hallDecor(SPA, 2); hallDecor(SKY, 1);

      /* ---------- facade articulation: granite base piers, black steel I-columns, cedar slat screens ---------- */
      for (const s of [SKY, SPA]) {
        const n = 4, xp = s * (XO + 0.45);
        for (const z of [-12.9, ZA, ZB, -35.0, -39.6]) {
          f.box(stoneMat, 0.55, FH + 0.4, 0.95, xp, (FH + 0.4) / 2 - 0.15, z, 0, 0, 0, 0x8a8478); f.box(stoneMat, 0.7, 0.3, 1.1, xp, FH + 0.3, z, 0, 0, 0, 0xa09a8e);
          f.ibox(ironMat, 0.05, (n - 1) * FH - 0.4, 0.2, xp - s * 0.05, FH + 0.4 + ((n - 1) * FH - 0.4) / 2 + 0.1, z, 0x1c1e20); f.ibox(ironMat, 0.2, (n - 1) * FH - 0.4, 0.04, xp - s * 0.05, FH + 0.4 + ((n - 1) * FH - 0.4) / 2 + 0.1, z - 0.08, 0x1c1e20); f.ibox(ironMat, 0.2, (n - 1) * FH - 0.4, 0.04, xp - s * 0.05, FH + 0.4 + ((n - 1) * FH - 0.4) / 2 + 0.1, z + 0.08, 0x1c1e20);
        }
        for (const fl of (s === SKY ? [1] : [1, 2, 3])) for (let k = 0; k < 29; k++) { const z = -23.5 - k * 0.17; f.ibox(woodMat, 0.06, 3.4, 0.05, s * (XO + 0.5), fl * FH + 1.8, z, 0xb08a60); }
        for (let k = 0; k < 24; k++) { const z = ZE - 0.3, x = s * (XI + 1.0 + k * 0.62); f.ibox(woodMat, 0.05, 3.4, 0.06, x, FH + 1.8, z, 0xb08a60); } // slat screen on the end wall
        // cedar fascia bands at every storey line
        for (let fl = 1; fl <= n; fl++) f.box(darkWoodMat, 0.42, 0.28, 28.6, s * (XO + 0.12), fl * FH - 0.3, (ZP + ZE) / 2 - 0.1, 0, 0, 0, 0x4a2c18);
      }

      /* ---------- roofs ---------- */
      {
        // Spa wing: steep dark-zinc gable with projecting eaves
        const rf = f.sub(SPA * (XC + XO) / 2, 4 * FH, (ZE + ZP) / 2 - 0.1, Math.PI / 2);
        roofGable(rf, 28.6, 17.6, 0, 0.3, 1.0, timberMat, true, 0x4a5258, 0xc89868, 0.5);
        for (const z of [-13.0, -16.5, -20.0, -23.5, -27.0, -30.5, -34.0, -37.5]) f.ibox(darkWoodMat, 17.4, 0.3, 0.2, SPA * 19.2, 4 * FH - 0.3, z, 0x4a2c18);
        // Skyview lounge: mono-pitch roof rising toward the ski slopes, zinc inboard + a glass skylight band outboard
        const a = Math.atan(3.4 / 17.6), c = Math.cos(a), x0 = XC - 0.3, y0 = 4 * FH + 0.05;
        const planeY = (x) => y0 + (x - x0) * Math.tan(a);
        const cz = (ZP + ZE - 6.4) / 2 - 0.1, lenZ = ZP - ZE + 6.4 + 0.8;
        const piece = (xa, xb, glass) => {
          const xm = (xa + xb) / 2, ln = (xb - xa) / c;
          if (glass) f.iget("wglass", unitBox, winGlassMat, xm, planeY(xm) + 0.1, cz, 0, 0, a, ln, 0.06, lenZ, undefined, false);
          else { f.box(slateMat, ln, 0.32, lenZ, xm, planeY(xm) + 0.16, cz, 0, 0, a, 0x4a5258); f.box(roofSnowMat, ln - 0.2, 0.2, lenZ - 0.2, xm, planeY(xm) + 0.44, cz, 0, 0, a); }
        };
        piece(x0, 19.5, false); piece(19.5, XO + 0.5, true);
        for (let z = ZP - 0.6; z > ZE - 6.4; z -= 1.9) { f.ibox(darkWoodMat, (XO + 0.5 - x0) / c, 0.38, 0.22, (x0 + XO + 0.5) / 2, planeY((x0 + XO + 0.5) / 2) - 0.12, z, 0x7a4a2a, 0, 0, a); }
        f.box(darkWoodMat, 0.34, 0.4, lenZ, XO + 0.5, planeY(XO + 0.5) - 0.1, cz, 0, 0, 0, 0x3a2414); f.box(darkWoodMat, 0.34, 0.4, lenZ, x0, planeY(x0) - 0.1, cz, 0, 0, 0, 0x3a2414);
        // gable fill against the pavilion
        { const sh = new THREE.Shape([new V2(XC - 0.2, 0), new V2(XO + 0.2, 0), new V2(XO + 0.2, 3.4), new V2(XC - 0.2, 0.25)]); const g = new THREE.ExtrudeGeometry(sh, { depth: 0.3, bevelEnabled: false }); f.geo(timberMat, g, 0, 4 * FH, ZP - 0.3, 0, 0, 0, 1, 1, 1, 0xc89868); }
      }

      /* ---------- ground floors: Spa wing (sauna, steam, reception, swim-through pool) + Skyview wing (ski valet, wine cellar) ---------- */
      const gpart = (s, axis, pos, a, b, cols, nSide) => {
        const h = FH - 0.3, [lo, hi] = axis === "x" ? xr(s, a, b) : [a, b];
        sWall(f, axis, pos, lo, hi, h, cols, { ...WO(0, h), t: 0.25, outMat: stuccoMat, outTint: 0xeadcc4, inMat: panelMat, inTint: 0xc8a880, inY1: 2.4, n: nSide });
      };
      for (const s of [SKY, SPA]) {
        const sx = (x) => s * x;
        gpart(s, "x", ZA, XI, XO - 0.1, [dr(sx(24.0), 1.6, 0, 2.5)], -1);          // A | hall
        gpart(s, "x", ZB, XI, XO - 0.1, [dr(sx(24.0), 1.6, 0, 2.5)], 1);           // hall | B
        sWall(f, "z", sx(XI), ZA, ZP, FH - 0.3, [dr(-17.4, 1.2, 0, 2.5)], { ...WO(0, FH - 0.3), t: 0.25, outMat: stuccoMat, outTint: 0xeadcc4, inMat: panelMat, inTint: 0xc8a880, inY1: 2.4, n: s });
        hallDecor(s, 0);
        addZone(f, Math.min(sx(XC), sx(XO)), Math.max(sx(XC), sx(XO)), ZE - 0.2, ZP, -0.3, 4 * FH + 3);
      }
      { // ---------------- Spa wing ----------------
        const s = SPA, sx = (x) => s * x, tile = (x0, x1, z0, z1) => { const [a, b] = xr(s, x0, x1); f.box(tilesMat, b - a, 0.05, z1 - z0, (a + b) / 2, 0.005, (z0 + z1) / 2, 0, 0, 0, 0x8a8070); };
        // finnish cedar sauna (outer corner) + tiled steam room, both with working doors
        const cabin = (x0, x1, z0, z1, mat, tint, door, nm, ceilMat) => {
          const [a, b] = xr(s, x0, x1), h = 2.7, o = { ...WO(0, h), t: 0.12, outMat: mat, outTint: tint, y0: 0, cy0: -1 };
          sWall(f, "x", z1, a, b, h, [dr(sx(door), 0.9, 0, 2.1)], { ...o, n: 1, inMat: mat, inTint: tint }); sWall(f, "z", sx(x0), z1, z0, h, [], { ...o, n: -s, inMat: mat, inTint: tint });
          f.box(ceilMat, b - a, 0.1, z0 - z1 < 0 ? z1 - z0 : z0 - z1, (a + b) / 2, h, (z0 + z1) / 2, 0, 0, 0, tint);
          label(f, nm, sx(door), 2.4, z1 - 0.12, Math.PI, 1.6, 0.2, false, 0);
        };
        cabin(22.2, 27.4, ZP - 0.3, -16.6, timberMat, 0xd8a868, 24.0, "Finnish Sauna", timberMat);
        { const [a, b] = xr(s, 22.5, 27.2); f.ibox(woodMat, b - a - 0.3, 0.08, 0.6, (a + b) / 2, 0.5, ZP - 0.8, 0xe0b078); f.ibox(woodMat, b - a - 0.3, 0.08, 0.6, (a + b) / 2, 1.0, ZP - 0.5, 0xe0b078);
          f.ibox(ironMat, 0.6, 0.8, 0.6, sx(26.6), 0.4, -15.4, 0x2a2a2a); f.iget("sph", sphereGeo, stoneMat, sx(26.6), 0.9, -15.4, 0, 0, 0, 0.3, 0.2, 0.3, 0x6a6258); f.collider(sx(26.6), -15.4, 0.4, 0.4, -0.5, 1);
          const w = f.world(sx(25.0), 1.8, -14.2); addGlow(w.x, w.y, w.z, 2.8); lightSpots.push({ p: w, i: 10, d: 7, flicker: 1 }); }
        cabin(15.8, 21.4, ZP - 0.3, -16.6, tilesMat, 0xcfd8d6, 18.6, "Steam Room", tilesMat);
        { const w = f.world(sx(18.6), 0.5, -14.4); steamVents.push({ x: w.x, y: w.y, z: w.z, r: 1.4 }); f.ibox(tilesMat, 5.0, 0.5, 0.5, sx(18.6), 0.25, ZP - 0.7, 0xcfd8d6); }
        // relaxation terrace: heated stone loungers facing the glass
        tile(12.9, 27.4, -17.0, -21.8);
        for (let k = 0; k < 4; k++) { const x = sx(14.8 + k * 3.4); seatAt(f, x, -20.1, 0, 0.45); f.ibox(stoneMat, 0.8, 0.35, 2.0, x, 0.2, -20.2, 0x8a8478); f.ibox(fabricMat, 0.72, 0.1, 1.9, x, 0.43, -20.2, 0xe8dcc8); f.ibox(fabricMat, 0.72, 0.4, 0.1, x, 0.65, -21.0, 0xe8dcc8, 0, -0.5); f.collider(x, -20.2, 0.45, 1.05, -0.5, 0.5); }
        for (let k = 0; k < 3; k++) plant(f, sx(14.2 + k * 6.2), -17.9, 1.1);
        rugY(f, sx(21.0), -19.0, 12.0, 3.8, 0, rugMats[1], 0.006);
        // reception desk in the hall
        { const rs = f.sub(sx(25.5), 0, -25.9, -s * Math.PI / 2); reception(rs, 0, 0, 3.6); label(f, "Spa", sx(26.0), 2.6, -25.9, -s * Math.PI / 2, 1.2, 0.3, false, 0); }
        // swim-through pool: indoors, under the suspended glass wall, out onto the snow terrace
        tile(12.9, 27.4, ZB - 0.1, -39.8);
        const pw = 5.6, pz0 = -31.0, pz1 = -46.4, pcx = -19.5;
        { const g = new THREE.PlaneGeometry(pw, pz0 - pz1).rotateX(-Math.PI / 2); f.geo(tubWaterMat, g, pcx, -0.12, (pz0 + pz1) / 2); f.collider(pcx, (pz0 + pz1) / 2, pw / 2, (pz0 - pz1) / 2, -1.5, 0.6);
          for (const sg of [-1, 1]) f.box(stoneMat, 0.5, 0.16, pz0 - pz1 + 0.5, pcx + sg * (pw / 2 + 0.25), 0.02, (pz0 + pz1) / 2, 0, 0, 0, 0xcfc7b8);
          f.box(stoneMat, pw + 1.5, 0.16, 0.5, pcx, 0.02, pz0 + 0.25, 0, 0, 0, 0xcfc7b8); f.box(stoneMat, pw + 1.5, 0.16, 0.5, pcx, 0.02, pz1 - 0.25, 0, 0, 0, 0xcfc7b8);
          f.iget("wglass", unitBox, winGlassMat, pcx, 2.4, ZE, 0, 0, 0, pw, 2.6, 0.04, undefined, false); f.ibox(ironMat, pw + 0.4, 0.2, 0.25, pcx, 3.75, ZE, 0x22262a); for (const sg of [-1, 1]) f.ibox(ironMat, 0.06, 2.4, 0.06, pcx + sg * (pw / 2 - 0.1), 2.6, ZE);
          for (let k = 0; k < 6; k++) { const w = f.world(pcx + (k % 2 ? 1.3 : -1.3), -0.3, -33.5 - k * 2.4); addGlow(w.x, w.y, w.z, 3.2); steamVents.push({ x: w.x, y: w.y + 0.3, z: w.z, r: 1.6 }); }
          for (const [x, z] of [[-26.4, -33.5], [-26.4, -36.2], [-12.9, -34.8]]) { f.ibox(woodMat, 0.7, 0.08, 1.9, x, 0.36, z, 0xb08a60); f.ibox(fabricMat, 0.6, 0.1, 1.8, x, 0.44, z, 0xf0ece4); f.collider(x, z, 0.4, 1.0, -0.5, 0.5); }
          addSpot(f, pcx, 3.3, -35.0, 16, 12); addSpot(f, pcx, 3.3, -39.0, 14, 10); label(f, "Swim-Through Pool", pcx, 3.0, ZB + 0.25, 0, 2.6, 0.26, false, 0); }
        // snow terrace beyond the glass: warm stone, two cedar hot tubs, loungers
        { const tz0 = ZE - 0.2, tz1 = -50.5, tp = (x0, x1, z0, z1) => { const [a, b] = xr(s, x0, x1); f.box(flagMat, b - a, 0.3, z1 - z0, (a + b) / 2, -0.1, (z0 + z1) / 2, 0, 0, 0, 0xb8b2a6); f.collider((a + b) / 2, (z0 + z1) / 2, (b - a) / 2, (z1 - z0) / 2, -1, 0.05); };
          tp(12.0, 16.7, tz1, tz0); tp(22.3, 28.0, tz1, tz0); tp(16.7, 22.3, tz1, pz1 - 0.5);
          for (const tx of [-14.4, -25.2]) { f.geo(woodMat, new THREE.CylinderGeometry(1.3, 1.35, 0.95, 20, 1, true), tx, 0.5, -44.6); f.geo(darkWoodMat, new THREE.TorusGeometry(1.32, 0.08, 6, 24).rotateX(Math.PI / 2), tx, 0.97, -44.6); f.geo(tubWaterMat, new THREE.CircleGeometry(1.25, 24).rotateX(-Math.PI / 2), tx, 0.85, -44.6); const w = f.world(tx, 1.0, -44.6); steamVents.push({ x: w.x, y: w.y, z: w.z, r: 1.3 }); addGlow(w.x, w.y, w.z, 3); f.collider(tx, -44.6, 1.35, 1.35, -0.5, 1.0); }
          for (const [x, z] of [[-13.0, -41.7], [-27.0, -41.7], [-13.0, -48.6], [-27.0, -48.6]]) { f.box(stoneMat, 1.4, 0.8, 1.4, x, 0.4, z, 0, 0, 0, 0x8a8478); f.box(roofSnowMat, 1.2, 0.08, 1.2, x, 0.82, z); const w = f.world(x, 0.8, z); addInst("tree|planter", treeGeo, foliageMat, M4(w.x, w.y, w.z, x, 0, 0, 0.3, 0.34, 0.3)); f.collider(x, z, 0.75, 0.75, -0.5, 4); }
          for (const [x, z] of [[-26.6, -47.4], [-12.8, -47.4]]) { const w = f.world(x, 0, z); patioHeater(w.x, w.z); }
          for (let k = 0; k < 5; k++) { const x = sx(13.5 + k * 3.0); f.ibox(roofSnowMat, 1.9, 0.16, 0.3, x, 0.28, -50.2); }
        }
      }
      { // ---------------- Skyview wing ground: ski valet + wine cellar ----------------
        const s = SKY, sx = (x) => s * x;
        for (let k = 2; k < 9; k++) { const x = sx(13.4 + k * 1.15); f.ibox(woodMat, 0.62, 2.0, 0.5, x, 1.0, ZP - 0.45, 0x6a4a30); f.ibox(ironMat, 0.08, 0.2, 0.02, x, 1.1, ZP - 0.72, 0x1c1e20); f.ibox(goldMat, 0.05, 0.1, 0.02, x + 0.15, 1.3, ZP - 0.72); }
        f.collider(sx(19.15), ZP - 0.45, 3.76, 0.3, -0.5, 2); // lockers start 1 m clear of the wing door at x 14.6
        for (const sg of [0, 1]) { // ski racks with skis and boards along the outer wall
          for (let k = 0; k < 10; k++) { const z = -14.2 - k * 0.7 - sg * 0.0, col = [0xff5a1f, 0x1f8fff, 0xffd400, 0x1c1c1c, 0xd0206a][k % 5]; f.ibox(paintMat, 0.07, 1.7, 0.12, sx(26.9), 0.95, z, col, 0, 0.0, s * 0.16); }
          f.ibox(darkWoodMat, 0.3, 0.08, 7.4, sx(26.8), 0.3, -17.6); f.ibox(darkWoodMat, 0.3, 0.08, 7.4, sx(26.4), 1.45, -17.6); break;
        }
        f.collider(sx(26.8), -17.6, 0.4, 3.7, -0.5, 1.8);
        for (const z of [-15.2, -18.8]) { f.ibox(woodMat, 0.9, 0.08, 2.4, sx(19.5), 0.46, z, 0xb08a60); f.ibox(darkWoodMat, 0.06, 0.44, 2.3, sx(19.1), 0.22, z); f.ibox(darkWoodMat, 0.06, 0.44, 2.3, sx(19.9), 0.22, z); for (let k = 0; k < 3; k++) { f.ibox(leatherMat, 0.3, 0.2, 0.4, sx(19.5), 0.62, z - 0.7 + k * 0.7, [0x2a2a2a, 0x7a2a22, 0x203a6a][k]); } f.collider(sx(19.5), z, 0.5, 1.2, -0.5, 0.6); }
        rugY(f, sx(19.5), -17.0, 4.0, 8.0, 0, rugMats[2], 0.006); label(f, "Ski Valet", sx(24.0), 2.8, ZA + 0.2, 0, 1.4, 0.24, false, 0);
        addSpot(f, sx(19.5), 3.3, -15.2, 20, 12); addSpot(f, sx(19.5), 3.3, -19.4, 20, 12); plant(f, sx(13.4), -21.2, 1.1);
        // wine cellar (B)
        for (let j = 0; j < 4; j++) for (let k = 0; k < 14; k++) f.iget("cyl", cylGeo, paintMat, sx(13.7 + 0.24 * (k % 2)), 0.45 + j * 0.55, -30.6 - k * 0.62, 0, 0, Math.PI / 2, 0.06, 0.45, 0.06, [0x1c3a1c, 0x3a1c1c, 0x1c1c3a][(k + j) % 3], false);
        f.box(darkWoodMat, 0.7, 2.4, 9.4, sx(13.55), 1.2, -34.9, 0, 0, 0, 0x3a2414); f.collider(sx(13.55), -34.9, 0.45, 4.7, -0.5, 2.4);
        diningTable(f, sx(21.5), -34.8, 6); for (const [x, z] of [[-25.4, -32.0], [-25.4, -37.6]]) { f.iget("cyl", cylGeo, woodMat, sx(-x), 0.55, z, 0, 0, 0, 0.55, 1.1, 0.55); f.collider(sx(-x), z, 0.6, 0.6, -0.5, 1.1); }
        label(f, "Wine Cellar", sx(24.0), 2.8, ZB - 0.2, Math.PI, 1.4, 0.24, false, 0); pendant(f, sx(21.5), 3.85, -34.8, 1.3); addSpot(f, sx(21.5), 3.2, -34.8, 22, 12); addSpot(f, sx(16.0), 3.2, -35.0, 14, 9);
      }

      /* ---------- Penthouse 400: great room + stair vestibule (bedrooms are the two junior wings) ---------- */
      {
        const s = SPA, F = fr[3], sx = (x) => s * x;
        hallDecor(s, 3);
        fireplace(F, sx(14.6), -22.13, Math.PI, 2.8, 3.9, true);
        sofa(F, sx(25.0), -25.9, -s * Math.PI / 2, 3.2, 0x5a3220); coffeeTable(F, sx(23.4), -25.9, Math.PI / 2, 1.5, 0.8);
        sofa(F, sx(22.8), -23.2, s > 0 ? Math.PI : 0, 1.1, 0x6a3a22); sofa(F, sx(22.8), -28.4, s > 0 ? 0 : Math.PI, 1.1, 0x6a3a22);
        label(F, "Penthouse 400", sx(13.6), 2.0, -29.58, 0, 1.4, 0.2, false, 0);
        addSpot(F, sx(14.6), 2.6, -24.0, 28, 16, 1);
        const w1 = (lx, lz, yaw, pose, extra = {}) => { const w = f.world(lx, 0, lz); person({ x: w.x, z: w.z, y: f.y + 3 * FH, yaw: f.rot + yaw, pose, ...extra }); };
        w1(sx(25.0), -24.8, Math.PI / 2, "sit", { hipH: 0.5, jacket: 0x2a3a2a, hatKind: "hair" });
      }

      /* ---------- Skyview Lounge (levels 3-4): hanging hearth, sunken pits, glass prow, cantilevered sky deck ---------- */
      {
        const s = SKY, y2 = 2 * FH, F = fr[2], a = Math.atan(3.4 / 17.6), x0 = XC - 0.3, planeY = (x) => 4 * FH + 0.05 + (x - x0) * Math.tan(a);
        // suspended blackened-steel hearth
        { const hx = 20.5, hz = -17.0;
          f.iget("cyl", cylGeo, stoneMat, hx, y2 + 0.25, hz, 0, 0, 0, 1.25, 0.5, 1.25, 0x5a544c); f.iget("cyl", cylGeo, ironMat, hx, y2 + 0.56, hz, 0, 0, 0, 0.95, 0.12, 0.95, 0x1c1e20); f.iget("cyl", cylGeo, sootMat, hx, y2 + 0.63, hz, 0, 0, 0, 0.8, 0.03, 0.8);
          f.iget("cone", coneGeo, ironMat, hx, y2 + 3.3, hz, 0, 0, 0, 1.7, 1.3, 1.7, 0x1c1e20); f.iget("cyl", cylGeo, ironMat, hx, (y2 + 3.9 + planeY(hx)) / 2, hz, 0, 0, 0, 0.3, planeY(hx) - y2 - 3.9, 0.3, 0x1c1e20);
          for (let k = 0; k < 4; k++) { const an = k * Math.PI / 2 + Math.PI / 4; slopeBox(f, ironMat, hx + Math.cos(an) * 1.5, y2 + 2.75, hz + Math.sin(an) * 1.5, hx + Math.cos(an) * 0.3, y2 + 4.2, hz + Math.sin(an) * 0.3, 0.03, 0.03, 0x1c1e20); }
          const fg = new THREE.Group(); fg.position.copy(f.world(hx, y2 + 0.66, hz)); const flames = [];
          for (let k = 0; k < 8; k++) { const m = new THREE.Mesh(fireGeo, fireMat); const an = (k / 8) * Math.PI * 2; m.position.set(Math.cos(an) * 0.4, 0, Math.sin(an) * 0.4); m.scale.setScalar(1.4); fg.add(m); flames.push(m); } scene.add(fg);
          const gw = f.world(hx, y2 + 1.4, hz); firepits.push({ flames, glow: addGlow(gw.x, gw.y, gw.z, 8), phase: 4.2, pos: gw }); lightSpots.push({ p: gw, i: 28, d: 20, flicker: 1 });
          f.collider(hx, hz, 1.3, 1.3, y2 - 0.5, y2 + 0.7);
          rugY(F, hx, hz, 8.4, 8.4, 0, rugMats[1], 0.006);
          sofa(F, hx - 3.4, hz, Math.PI / 2, 3.0, 0x5a3220); sofa(F, hx + 3.4, hz, -Math.PI / 2, 3.0, 0x5a3220); sofa(F, hx, hz - 3.4, Math.PI, 2.6, 0x7a4a2a); sofa(F, hx, hz + 3.4, 0, 2.6, 0x7a4a2a);
          for (const [dx, dz] of [[-2.2, -2.2], [2.2, 2.2], [-2.2, 2.2], [2.2, -2.2]]) { F.iget("cyl", cylGeo, leatherMat, hx + dx, 0.3, hz + dz, 0, 0, 0, 0.32, 0.3, 0.32, 0x7a4a2a); F.collider(hx + dx, hz + dz, 0.34, 0.34, -0.5, 0.5); }
        }
        // credenza + serving bar along the pavilion wall
        F.box(panelMat, 9.0, 0.95, 0.6, 21.0, 0.475, ZP - 0.4, 0, 0, 0, 0xffffff); F.box(stoneMat, 9.2, 0.05, 0.7, 21.0, 0.97, ZP - 0.4, 0, 0, 0, 0x2a2826); F.collider(21.0, ZP - 0.4, 4.6, 0.35, -0.5, 1.0);
        for (let k = 0; k < 14; k++) F.iget("cyl", cylGeo, paintMat, 17.0 + k * 0.58, 1.2, ZP - 0.4, 0, 0, 0, 0.05, 0.4, 0.05, [0x1c3a1c, 0x3a1c1c, 0xd8c8a0][k % 3], false);
        espressoBar(F.sub(0, 0, 0, 0), 15.2, ZP - 0.1, Math.PI, 2.6);
        label(F, "Skyview Lounge", 24.0, 3.1, ZP - 0.12, 0, 2.4, 0.3, false, 0);
        // hall + west strip furniture
        hallDecor(SKY, 2);
        // sunken conversation pits: 0.5 m below the lounge floor, stone-lined, shearling + leather built-ins, two steps down
        for (const [pit, i] of PITS.map((p, i) => [p, i])) {
          const cx = (pit.x0 + pit.x1) / 2, cz = (pit.z0 + pit.z1) / 2, w = pit.x1 - pit.x0, d = pit.z1 - pit.z0, py = y2 - 0.5;
          f.box(plankMat, w, 0.3, d, cx, py - 0.15, cz, 0, 0, 0, 0xc09060); f.collider(cx, cz, w / 2, d / 2, py - 0.1, py);
          f.box(stoneMat, w + 0.2, 0.5, 0.1, cx, py + 0.25, pit.z0 - 0.05, 0, 0, 0, 0x8a8478);
          f.box(stoneMat, 0.1, 0.5, d, pit.x0 - 0.05, py + 0.25, cz, 0, 0, 0, 0x8a8478); f.box(stoneMat, 0.1, 0.5, d, pit.x1 + 0.05, py + 0.25, cz, 0, 0, 0, 0x8a8478);
          for (const [bx, bz, bw, bd] of [[pit.x0 + 0.35, cz, 0.7, d - 0.2], [pit.x1 - 0.35, cz, 0.7, d - 0.2], [cx, pit.z0 + 0.35, w - 1.4, 0.7]]) {
            f.ibox(darkWoodMat, bw, 0.4, bd, bx, py + 0.2, bz, 0x3a2414); f.ibox(fabricMat, bw - 0.05, 0.16, bd - 0.05, bx, py + 0.48, bz, i ? 0x7a4a2a : 0xe8dcc8); f.collider(bx, bz, bw / 2, bd / 2, py - 0.1, py + 0.6);
          }
          f.ibox(stoneMat, 1.4, 0.4, 1.4, cx, py + 0.2, cz + 0.2, 0x4a443c); f.ibox(sootMat, 1.0, 0.02, 1.0, cx, py + 0.41, cz + 0.2); f.collider(cx, cz + 0.2, 0.7, 0.7, py - 0.1, py + 0.45);
          const w2 = f.world(cx, py + 0.6, cz + 0.2); addGlow(w2.x, w2.y, w2.z, 2.2); lightSpots.push({ p: w2, i: 8, d: 10, flicker: 1 });
          for (let k = 0; k < 2; k++) { const st = 0.25 * (k + 1), zz = pit.z1 - 0.1 + k * 0.0; f.box(stoneMat, 2.0, 0.25 * (2 - k) * 0 + 0.25, 0.5, cx, y2 - 0.5 + st - 0.125 + 0.0, pit.z1 - 0.25 - k * 0.5, 0, 0, 0, 0xa09a8e); f.collider(cx, pit.z1 - 0.25 - k * 0.5, 1.0, 0.25, py - 0.1, y2 - 0.5 + st); }
          pendant(F, cx, 6.0, cz, 2.2); addSpot(F, cx, 4.2, cz, 24, 12, 1);
        }
        plant(F, 13.4, -39.4, 1.4); plant(F, 26.8, -39.4, 1.4); plant(F, 26.8, -13.0, 1.4); plant(F, 13.6, -13.0, 1.4);
        tierChandelier(f, 19.2, -25.9, planeY(19.2) - 0.45, y2 + 4.6, 1.5); chandelier(F, 14.0, 5.6, -31.5, 1.2); chandelier(F, 24.0, 5.6, -31.5, 1.2);
        // glass prow: faceted bay with a cantilevered floor, raked struts and a stone pier at the apex
        { const pts = [[XI - 0.2, ZE - 0.2], [XO + 0.2, ZE - 0.2], [XO + 0.2, -42.5], [20.2, -46.6], [XI - 0.2, -42.5]];
          const sh = new THREE.Shape(pts.map(([x, z]) => new V2(x, z))), g = new THREE.ExtrudeGeometry(sh, { depth: 0.3, bevelEnabled: false }).rotateX(Math.PI / 2);
          { const p = g.attributes.position, u = g.attributes.uv; for (let i = 0; i < p.count; i++) u.setXY(i, p.getX(i) / 3.2, p.getZ(i) / 3.2); }
          f.geo(plankMat, g, 0, y2, 0, 0, 0, 0, 1, 1, 1, 0xc09060);
          f.collider(20.0, (ZE - 0.2 - 42.5) / 2, 7.6, 1.15, y2 - 0.05, y2);
          for (let k = 0; k < 8; k++) { const zm = -42.5 - 0.25 - k * 0.5, hw = 7.5 * (1 - (-42.5 - zm) / 4.1); if (hw > 0.3) f.collider(20.0, zm, hw, 0.26, y2 - 0.05, y2); }
          const seg = (xa, za, xb, zb) => {
            const len = Math.hypot(xb - xa, zb - za), n = Math.max(1, Math.round(len / 1.5)), ry = Math.atan2(-(zb - za), xb - xa);
            for (let k = 0; k < n; k++) {
              const t0 = k / n, t1 = (k + 1) / n, xm = xa + (xb - xa) * (t0 + t1) / 2, zm = za + (zb - za) * (t0 + t1) / 2, top = planeY(xm) - 0.35, h = top - y2, l = len / n;
              f.iget("wglass", unitBox, winGlassMat, xm, y2 + h / 2, zm, ry, 0, 0, l, h, 0.03, undefined, false); f.ibox(darkWoodMat, 0.1, h, 0.14, xa + (xb - xa) * t1, y2 + h / 2, za + (zb - za) * t1, 0x2a1a10, ry);
              f.ibox(darkWoodMat, l, 0.12, 0.16, xm, top, zm, 0x3a2414, ry); f.ibox(darkWoodMat, l, 0.14, 0.16, xm, y2 + 0.07, zm, 0x3a2414, ry);
            }
            f.collider((xa + xb) / 2, (za + zb) / 2, len / 2, 0.12, y2 - 0.1, y2 + 3.5, ry);
          };
          seg(XI - 0.2, ZE - 0.2, XI - 0.2, -42.5); seg(XI - 0.2, -42.5, 20.2, -46.6); seg(20.2, -46.6, XO + 0.2, -42.5); seg(XO + 0.2, -42.5, XO + 0.2, ZE - 0.2);
          f.box(stoneMat, 2.2, y2 - 0.5, 2.2, 20.2, (y2 - 0.5) / 2 - 0.3, -45.2, 0, 0, 0, 0x8a8478); f.collider(20.2, -45.2, 1.15, 1.15, -1, y2);
          f.box(ironMat, 0.35, y2 - 0.3, 0.35, 20.2, (y2 - 0.3) / 2, -45.2, 0, 0, 0, 0x22262a);
          for (const sg of [-1, 1]) { slopeBox(f, ironMat, 20.2 + sg * 0.3, y2 - 0.9, -45.2, 20.2 + sg * 6.5, y2 - 0.5, -41.5, 0.14, 0.2, 0x1c1e20); slopeBox(f, ironMat, 20.2, y2 - 3.6, -45.2, 20.2 + sg * 5.5, y2 - 0.4, -41.5, 0.1, 0.16, 0x1c1e20); }
          for (let k = 0; k < 5; k++) f.ibox(darkWoodMat, 0.3, 0.38, 4.9, 15.0 + k * 2.6, y2 - 0.5, -43.2, 0x3a2414);
          sofa(F, 20.2, -43.4, 0, 3.6, 0x7a4a2a); coffeeTable(F, 20.2, -41.6, 0, 1.4, 0.7); tableLamp(F, 22.3, -43.6);
          addSpot(F, 20.2, 3.6, -42.0, 22, 12); }
        // wrap-around glass-railed sky deck cantilevered off the north side toward the ski runs
        { const xd = XO + 0.2, dw2 = 2.5, zc = (ZP + ZE - 0.4) / 2;
          f.box(plankMat, dw2, 0.22, ZP - ZE + 0.4, xd + dw2 / 2, y2 - 0.11, zc, 0, 0, 0, 0xd0b090); f.collider(xd + dw2 / 2, zc, dw2 / 2, (ZP - ZE + 0.4) / 2, y2 - 0.05, y2);
          for (let z = -13.0; z > ZE; z -= 3.5) { f.ibox(darkWoodMat, dw2 - 0.1, 0.36, 0.28, xd + dw2 / 2, y2 - 0.4, z, 0x3a2414); slopeBox(f, ironMat, xd + dw2 - 0.2, y2 - 0.5, z, xd + 0.1, y2 - 2.6, z, 0.1, 0.16, 0x1c1e20); }
          ornRail(F, xd + dw2, ZE - 0.2, xd + dw2, ZP, 0); ornRail(F, xd, ZE - 0.2, xd + dw2, ZE - 0.2, 0); ornRail(F, xd, ZP, xd + dw2, ZP, 0);
          for (const z of [-17.6, -32.2]) { bistro(F, xd + 1.2, z + 1.1); const w = f.world(xd + 1.2, 1.4, z + 1.1); addGlow(w.x, w.y, w.z, 2.0); }
          for (const z of [-24.0, -38.0]) plant(F, xd + 0.7, z, 1.0);
        }
        // glass clerestory above the outer wall under the high edge of the roof
        { const yb = 4 * FH, yt = planeY(XO + 0.1), hh = yt - yb; f.iget("wglass", unitBox, winGlassMat, XO, yb + hh / 2, (ZP + ZE) / 2 - 0.1, 0, 0, 0, 0.04, hh, ZP - ZE + 0.4, undefined, false);
          for (let z = ZP; z > ZE - 0.1; z -= 2.35) f.ibox(darkWoodMat, 0.14, hh, 0.14, XO, yb + hh / 2, z, 0x2a1a10); f.box(darkWoodMat, 0.2, 0.3, ZP - ZE + 0.4, XO, yb + 0.1, (ZP + ZE) / 2 - 0.1, 0, 0, 0, 0x3a2414); }
        const w1 = (lx, lz, yaw, pose, extra = {}) => { const w = f.world(lx, 0, lz); person({ x: w.x, z: w.z, y: f.y + y2, yaw: f.rot + yaw, pose, ...extra }); };
        w1(17.1, -17.0, -Math.PI / 2, "sit", { hipH: 0.5, jacket: 0x14223a, hatKind: "beanie" }); w1(16.6, -36.2, Math.PI / 2, "sit", { hipH: 0.5, jacket: 0x7a1e22, hatKind: "hair" }); w1(15.4, ZP - 1.1, Math.PI, "bar", { jacket: 0xf2f2f2, hatKind: "hair" });
        addZone(f, XC, XO + 2.8, ZE - 6.6, ZP, y2 - 0.6, 4 * FH + 6);
      }

      /* ---------- teleports for the quick-travel menu and trail map ---------- */
      const tpTo = (lx, ly, lz, lookX, lookZ) => { const p = f.world(lx, ly + 0.15, lz), l = f.world(lookX, ly, lookZ); return { x: p.x, y: p.y, z: p.z, yaw: Math.atan2(-(l.x - p.x), -(l.z - p.z)) }; };
      COMPOUND.tp.court = tpTo(0, 0, -15.5, 0, -29);
      COMPOUND.tp.skyview = tpTo(14.5, 2 * FH, -17.5, 22, -30);
      COMPOUND.tp.spa = tpTo(-24.0, 0, -26.0, -19.5, -38);
      COMPOUND.tp.penthouse = tpTo(-14.0, 3 * FH, -26.0, -24, -26);
    };
    buildCompound();
    { // heated parking lots: two double rows each side of a planted island
      const LOT = PAVED[1];
      const rows = [[-216, 0], [-204, Math.PI], [-176, 0], [-164, Math.PI]];
      for (const [rx, rot] of rows) {
        for (let z = 1064; z <= 1148; z += 2.9) {
          addInst("box|line", unitBox, lineMat, M4(rx, sampleHeight(rx, z - 1.45) + 0.11, z - 1.45, 0, 0, 0, 5.4, 0.02, 0.12), undefined, false);
          if (rnd() < 0.62 && Math.abs(z - 1106) > 4) suv(rx, z, rot + (rnd() - 0.5) * 0.04, rnd() < 0.35);
        }
      }
      for (let z = 1062; z <= 1150; z += 4) { // snow-covered island with small pines between lots
        const x = -190, y = sampleHeight(x, z);
        addInst("snowbank", sphereGeo, roofSnowMat, M4(x, y + 0.2, z, 0, 0, 0, 2.2, 0.9, 2.6));
        if (z % 12 === 2) addInst("tree|planter", treeGeo, foliageMat, M4(x, y + 0.3, z, rnd() * 6, 0, 0, 0.5, 0.55, 0.5));
      }
      addBoxObstacle(-190, 1106, 2, 45, 0, sampleHeight(-190, 1106) - 1, sampleHeight(-190, 1106) + 2);
      // plowed snowbanks ring the heated pavement
      const bank = (x, z) => { const y = sampleHeight(x, z); addInst("snowbank", sphereGeo, roofSnowMat, M4(x, y + 0.3, z, rnd() * 3, 0, 0, 3 + rnd() * 2, 1.2 + rnd() * 0.8, 2.2 + rnd())); addObstacle({ x, z, y, h: 1.6, r: 2.2 }); };
      for (let x = LOT.x0 + 3; x < LOT.x1; x += 5) { bank(x, LOT.z0 - 2.5); if (x < -205 || x > -183) bank(x, LOT.z1 + 2.5); }
      for (let z = LOT.z0; z < LOT.z1; z += 5) bank(LOT.x0 - 2.5, z);
      for (let x = -130; x < -78; x += 5) { bank(x, 1027.5); bank(x, 1104.5); }
      for (const [x, z] of [[-240, 1050], [-240, 1160], [-140, 1050], [-140, 1160], [-190, 1050], [-190, 1160]]) lamp(x, z, 7);
      bus(-127, 1046, 0);
      buildPlow(null, -238, 1171, 0);
      bus(-194, 1186, Math.PI / 2);
    }
    // moving snowplow loops the lot perimeter with flashing beacons
    const plow = new THREE.Group();
    buildPlow(plow);
    scene.add(plow);
    const plowObs = { box: true, cx: 0, cz: 0, hx: 4.6, hz: 1.9, c: 1, s: 0, y0: 0, y1: 0 };
    const plowState = { t: 0 };
    const plowAt = (t) => {
      const c = Math.cos(t), s = Math.sin(t);
      return [-190 + 52 * Math.sign(c) * Math.pow(Math.abs(c), 0.5), 1105 + 62 * Math.sign(s) * Math.pow(Math.abs(s), 0.5)];
    };

    // ---- dining lodges (mid-mountain + summit) ----
    const buildLodge = (o) => {
      const y0 = o.y, f = frame(o.x, y0, o.z, o.rot);
      const dk = 7, deckY = 1.2, H = 7.4, W = o.w + 2 * dk, D = o.d + 2 * dk;
      f.box(stoneMat, W, deckY + 2, D, 0, deckY / 2 - 1, 0);
      f.box(timberMat, W + 0.2, 0.14, D + 0.2, 0, deckY + 0.07, 0, 0, 0, 0);
      f.box(roofSnowMat, W - 0.3, 0.05, 1.2, 0, deckY + 0.175, -D / 2 + 0.7);
      for (let k = 0; k < 4; k++) { f.box(stoneMat, 5, (deckY * (k + 1)) / 4, 0.45, 0, (deckY * (k + 1)) / 8, D / 2 + 0.22 + (3 - k) * 0.45); f.collider(0, D / 2 + 0.22 + (3 - k) * 0.45, 2.5, 0.225, -1, (deckY * (k + 1)) / 4); }
      // body: stone sill, timber ends, glass curtain walls on both long sides
      const open = o.name === "mid"; // the mid-mountain lodge is a real, walk-in building
      const np = Math.floor((o.w - 1) / 2.6), y1 = deckY + 1;
      if (open) {
        const fi = f.sub(0, deckY + 0.14, 0, 0), Hw = H - 0.14;
        const sh = { outMat: timberMat, outTint: 0xa88868, baseMat: stoneMat, baseH: 0.9, inMat: timberMat, inTint: 0xd8c0a8, t: 0.4 };
        const glassCols = (front) => { const cs = []; for (let i = 0; i < np; i++) { const lx = -((np - 1) * 2.6) / 2 + i * 2.6; if (front && Math.abs(lx) < 1.4) continue; cs.push({ c: lx, w: 2.3, holes: [{ s: 0.5, t: Hw - 0.5 }] }); } if (front) cs.push({ c: 0, w: 2.6, holes: [{ s: 0, t: 3.0, door: true }, { s: 3.4, t: Hw - 0.5 }] }); return cs; };
        sWall(fi, "x", o.d / 2 - 0.2, -o.w / 2, o.w / 2, Hw, glassCols(true), { ...sh, n: -1 });
        sWall(fi, "x", -o.d / 2 + 0.2, -o.w / 2, o.w / 2, Hw, glassCols(false), { ...sh, n: 1 });
        for (const sx of [-1, 1]) sWall(fi, "z", sx * (o.w / 2 - 0.2), -o.d / 2 + 0.4, o.d / 2 - 0.4, Hw, [{ c: sx * 4.2, w: 2.2, holes: [{ s: 0.8, t: 3.2 }] }], { ...sh, n: -sx });
        fitLodgeInterior(fi, o, Hw);
      } else {
      f.box(stoneMat, o.w, 1.0, o.d, 0, deckY + 0.5, 0);
      f.box(darkWoodMat, o.w - 0.2, H - 1, o.d - 0.4, 0, deckY + 1 + (H - 1) / 2, 0);
      for (const sx of [-1, 1]) f.box(timberMat, 0.5, H - 1, o.d, sx * (o.w / 2 - 0.25), deckY + 1 + (H - 1) / 2, 0);
      for (const sz of [1, -1]) {
        for (let i = 0; i < np; i++) {
          const lx = -((np - 1) * 2.6) / 2 + i * 2.6;
          f.iget("glass", paneGeo, glassWallMat, lx, y1 + (H - 1.2) / 2, sz * (o.d / 2 - 0.12), sz > 0 ? 0 : Math.PI, 0, 0, 2.45, H - 1.2, 1, undefined, false);
          f.box(darkWoodMat, 0.28, H - 1, 0.45, lx + 1.3, y1 + (H - 1) / 2, sz * (o.d / 2 - 0.1));
        }
        f.box(darkWoodMat, o.w, 0.35, 0.5, 0, y1 + H - 1.1, sz * (o.d / 2 - 0.1));
      }
      }
      const ridge = roofGable(f, o.w, o.d, deckY + H, 0.55, 3.1, timberMat);
      // exposed log purlins and eave posts carrying the overhang over the deck
      for (const yy of [0.35, 0.7]) for (const sz of [1, -1]) f.geo(darkWoodMat, new THREE.CylinderGeometry(0.25, 0.25, o.w + 5, 10).rotateZ(Math.PI / 2), 0, deckY + H + (o.d / 2) * (1 - yy) * 0.55 - 0.3, sz * (o.d / 2) * yy);
      f.geo(darkWoodMat, new THREE.CylinderGeometry(0.3, 0.3, o.w + 5.5, 10).rotateZ(Math.PI / 2), 0, ridge - 0.35, 0);
      const eaveY = deckY + H - 3.1 * 0.55;
      for (const sz of [1, -1]) for (let lx = -o.w / 2; lx <= o.w / 2 + 0.1; lx += o.w / 4) {
        f.box(darkWoodMat, 0.4, eaveY - deckY - 0.2, 0.4, lx, deckY + (eaveY - deckY) / 2, sz * (o.d / 2 + 2.7));
        f.collider(lx, sz * (o.d / 2 + 2.7), 0.25, 0.25, 0, eaveY);
      }
      // massive stone chimney at the gable end
      f.box(stoneMat, 2.6, ridge - deckY + 2.5, 2.2, o.w / 2 + 0.6, deckY + (ridge - deckY + 2.5) / 2, 0);
      f.box(slateMat, 3, 0.2, 2.6, o.w / 2 + 0.6, ridge + 2.6, 0);
      f.box(roofSnowMat, 2.9, 0.15, 2.5, o.w / 2 + 0.6, ridge + 2.78, 0);
      // deck railing with a gap for the stairs
      const rail = (x0, z0, x1, z1) => {
        const len = Math.hypot(x1 - x0, z1 - z0), ry = Math.atan2(-(z1 - z0), x1 - x0);
        f.ibox(darkWoodMat, len, 0.12, 0.14, (x0 + x1) / 2, deckY + 1.05, (z0 + z1) / 2, undefined, ry);
        f.ibox(roofSnowMat, len, 0.06, 0.16, (x0 + x1) / 2, deckY + 1.14, (z0 + z1) / 2, undefined, ry);
        f.ibox(darkWoodMat, len, 0.08, 0.08, (x0 + x1) / 2, deckY + 0.55, (z0 + z1) / 2, undefined, ry);
        for (let t = 0; t <= 1.0001; t += 1.8 / len) f.ibox(darkWoodMat, 0.14, 1.05, 0.14, x0 + (x1 - x0) * t, deckY + 0.52, z0 + (z1 - z0) * t);
      };
      const hx = W / 2 - 0.1, hz = D / 2 - 0.1;
      rail(-hx, -hz, hx, -hz); rail(-hx, -hz, -hx, hz); rail(hx, -hz, hx, hz); rail(-hx, hz, -2.7, hz); rail(2.7, hz, hx, hz);
      // firepits with Adirondack chairs on the front deck
      for (const fx of [-o.w / 4 - 1, o.w / 4 + 1]) {
        const fz = o.d / 2 + dk / 2 + 0.3;
        f.geo(stoneMat, new THREE.CylinderGeometry(1.0, 1.1, 0.55, 16), fx, deckY + 0.42, fz);
        f.geo(ironMat, new THREE.CylinderGeometry(0.82, 0.82, 0.05, 16), fx, deckY + 0.68, fz);
        const fireGroup = new THREE.Group();
        fireGroup.position.copy(f.world(fx, deckY + 0.7, fz));
        const flames = [];
        for (let k = 0; k < 5; k++) {
          const m = new THREE.Mesh(fireGeo, fireMat);
          const a = (k / 5) * Math.PI * 2;
          m.position.set(Math.cos(a) * 0.3 * (k ? 1 : 0), 0, Math.sin(a) * 0.3 * (k ? 1 : 0));
          fireGroup.add(m); flames.push(m);
        }
        scene.add(fireGroup);
        const gw = f.world(fx, deckY + 1.4, fz);
        firepits.push({ flames, glow: addGlow(gw.x, gw.y, gw.z, 4.5), phase: rnd() * 10, pos: gw });
        for (let k = 0; k < 5; k++) {
          const a = (k / 5) * Math.PI * 2 + 0.3, cx = fx + Math.cos(a) * 2.2, cz = fz + Math.sin(a) * 2.2, ry = Math.atan2(Math.cos(a), Math.sin(a)) + Math.PI;
          f.ibox(woodMat, 0.75, 0.08, 0.7, cx, deckY + 0.42, cz, undefined, ry, -0.12);
          f.ibox(woodMat, 0.75, 0.85, 0.08, cx + Math.cos(a) * 0.4, deckY + 0.8, cz + Math.sin(a) * 0.4, undefined, ry, 0.35);
          for (const sg of [-1, 1]) f.ibox(woodMat, 0.1, 0.06, 0.8, cx + Math.cos(ry) * sg * 0.4, deckY + 0.62, cz - Math.sin(ry) * sg * 0.4, undefined, ry);
        }
      }
      // dining tables + patio umbrellas wrap the side and front decks
      const UMB = [0xf1ead8, 0x7a1e22, 0x1e2f4a, 0xf1ead8];
      const tableAt = (tx, tz) => {
        f.iget("cyl", cylGeo, metalMat, tx, deckY + 0.38, tz, 0, 0, 0, 0.05, 0.75, 0.05);
        f.iget("cyl", cylGeo, woodMat, tx, deckY + 0.77, tz, 0, 0, 0, 0.55, 0.05, 0.55);
        for (let k = 0; k < 4; k++) {
          const a = (k / 4) * Math.PI * 2 + 0.4, cx = tx + Math.cos(a) * 0.85, cz = tz + Math.sin(a) * 0.85, ry = Math.atan2(Math.cos(a), Math.sin(a));
          f.ibox(ironMat, 0.45, 0.05, 0.45, cx, deckY + 0.46, cz, undefined, ry);
          f.ibox(ironMat, 0.45, 0.45, 0.05, cx + Math.cos(a) * 0.22, deckY + 0.7, cz + Math.sin(a) * 0.22, undefined, ry);
        }
        f.iget("cyl", cylGeo, metalMat, tx, deckY + 1.3, tz, 0, 0, 0, 0.035, 2.4, 0.035);
        f.iget("umb", coneGeo, fabricMat, tx, deckY + 2.55, tz, rnd() * 3, 0, 0, 1.7, 0.6, 1.7, UMB[Math.floor(rnd() * UMB.length)]);
        f.iget("umb", coneGeo, roofSnowMat, tx, deckY + 2.72, tz, 0, 0, 0, 0.9, 0.32, 0.9);
      };
      for (const sx of [-1, 1]) for (let tz = -o.d / 2 + 1; tz <= o.d / 2 + 4; tz += 4.2) tableAt(sx * (o.w / 2 + dk / 2), tz);
      for (const tx of [-o.w / 2 + 1.5, o.w / 2 - 1.5]) tableAt(tx, o.d / 2 + dk / 2 + 0.3);
      // rows of ski racks in front of the stairs, loaded with skis
      const rackZ = D / 2 + 5;
      for (const rx0 of [-14, -5.5, 5.5, 14]) {
        const len = 7;
        for (const sx of [-len / 2, len / 2]) f.ibox(metalMat, 0.08, 1.3, 0.08, rx0 + sx, 0.65, rackZ);
        f.ibox(metalMat, len, 0.08, 0.08, rx0, 1.25, rackZ);
        f.ibox(metalMat, len, 0.06, 0.06, rx0, 0.35, rackZ + 0.35);
        f.ibox(roofSnowMat, len, 0.05, 0.12, rx0, 1.31, rackZ);
        for (let k = -len / 2 + 0.25; k < len / 2 - 0.1; k += 0.22) {
          if (rnd() < 0.3) continue;
          const sc = SKI_COLS[Math.floor(rnd() * SKI_COLS.length)];
          for (const sg of [-1, 1]) f.ibox(paintMat, 0.09, 1.75, 0.025, rx0 + k + sg * 0.05, 0.88, rackZ + 0.18, sc, 0, -0.2);
        }
        f.collider(rx0, rackZ, len / 2 + 0.2, 0.5, -1, 1.6);
      }
      f.collider(0, 0, W / 2, D / 2, -2, deckY + 0.14); // deck surface: walk up the stairs and stand on it
      if (!open) f.collider(0, 0, o.w / 2 + 0.2, o.d / 2 + 0.2, -2, ridge);
      f.collider(o.w / 2 + 0.6, 0, 1.4, 1.2, -2, ridge + 2.8);
      // lantern posts along the approach
      for (const sx of [-6, 6]) { const w = f.world(sx, 0, D / 2 + 9); lamp(w.x, w.z, 3.4); }
    };
    for (const l of LODGES) buildLodge(l);

    /* =================== LIFT NETWORK: lattice towers, sheave trains, terminals, haul rope, detachable carriers =================== */
    const liftSys = (() => {
      const galvMat = plain(0x9aa3ab, 0.42, 0.85), steelDark = plain(0x3a3f45, 0.45, 0.8), yellowMat = plain(0x5f808c, 0.5, 0.3), concreteMat = plain(0xa9a7a0, 0.92);
      const ropeMat = plain(0x2a2c30, 0.35, 0.9), rubberM = plain(0x161616, 0.85), stainless = plain(0xd4d9de, 0.18, 1), seatWood = plain(0x9a6a3a, 0.6);
      const roofMetal = plain(0x2f353c, 0.45, 0.6), deckYellow = plain(0xd8c27a, 0.6), floorDark = plain(0x2a2a2a, 0.8);
      const cabinPaint = plain(0xffffff, 0.22, 0.35, { envMapIntensity: 1.2 }), cabinGlass = plain(0x1c2a30, 0.04, 0.3, { transparent: true, opacity: 0.42, envMapIntensity: 2, depthWrite: false });
      const cushionMat = plain(0xffffff, 0.75), bubbleMat = plain(0xff7a14, 0.06, 0, { transparent: true, opacity: 0.42, side: THREE.DoubleSide, depthWrite: false, envMapIntensity: 1.5 });
      const hzC = makeCanvas(128, 128), hg = hzC.getContext("2d"); hg.fillStyle = "#26414b"; hg.fillRect(0, 0, 128, 128); hg.fillStyle = "#8fa9b0";
      for (let i = -128; i < 256; i += 32) { hg.beginPath(); hg.moveTo(i, 0); hg.lineTo(i + 16, 0); hg.lineTo(i + 16 + 128, 128); hg.lineTo(i + 128, 128); hg.fill(); }
      const hazardMat = new THREE.MeshStandardMaterial({ map: tex(hzC, true), roughness: 0.8 }); hazardMat.map.repeat.set(4, 1);
      const seamC = makeCanvas(64, 64), sg2 = seamC.getContext("2d"); sg2.fillStyle = "#59616a"; sg2.fillRect(0, 0, 64, 64); sg2.fillStyle = "#3e454c"; for (let x = 0; x < 64; x += 16) sg2.fillRect(x, 0, 3, 64);
      const seamMat = new THREE.MeshStandardMaterial({ map: tex(seamC, true), roughness: 0.5, metalness: 0.5 }); seamMat.map.repeat.set(8, 1);
      const Yv = new THREE.Vector3(0, 1, 0), _q2 = new THREE.Quaternion(), _m2 = new THREE.Matrix4(), _v2 = new THREE.Vector3(), _v3 = new THREE.Vector3(), _s1 = new THREE.Vector3(1, 1, 1);
      // a straight structural member between two points in a frame (world matrix = frame · member)
      const beam = (f, mat, p0, p1, w, d = w) => {
        _v2.set(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]); const len = _v2.length(); if (len < 1e-3) return;
        _q2.setFromUnitVectors(Yv, _v2.clone().normalize());
        _m2.compose(_v3.set((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, (p0[2] + p1[2]) / 2), _q2, _s1);
        kitAdd(mat, boxGeo(w, len, d, 2), f.L(0, 0, 0).multiply(_m2));
      };
      const tube = (f, mat, p0, p1, r, seg = 8) => {
        _v2.set(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]); const len = _v2.length(); if (len < 1e-3) return;
        _q2.setFromUnitVectors(Yv, _v2.clone().normalize());
        _m2.compose(_v3.set((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, (p0[2] + p1[2]) / 2), _q2, _s1);
        kitAdd(mat, new THREE.CylinderGeometry(r, r, len, seg), f.L(0, 0, 0).multiply(_m2));
      };
      const mergeG = (list) => { const g = mergeGeometries(list.map((x) => { const n = x.index ? x.toNonIndexed() : x; for (const k of Object.keys(n.attributes)) if (!["position", "normal", "uv"].includes(k)) n.deleteAttribute(k); if (!n.attributes.uv) n.setAttribute("uv", new THREE.Float32BufferAttribute(new Float32Array(n.attributes.position.count * 2), 2)); return n; }), false); return g; };
      const rbox = (w, h, d, r) => { // rounded box: no hard edges anywhere on the carriers
        r = Math.min(r, w / 2 - 0.001, h / 2 - 0.001, d / 2 - 0.001);
        const sh = new THREE.Shape(), x0 = -w / 2 + r, x1 = w / 2 - r, y0 = -h / 2 + r, y1 = h / 2 - r;
        sh.moveTo(x0, -h / 2); sh.lineTo(x1, -h / 2); sh.quadraticCurveTo(w / 2, -h / 2, w / 2, y0); sh.lineTo(w / 2, y1); sh.quadraticCurveTo(w / 2, h / 2, x1, h / 2); sh.lineTo(x0, h / 2); sh.quadraticCurveTo(-w / 2, h / 2, -w / 2, y1); sh.lineTo(-w / 2, y0); sh.quadraticCurveTo(-w / 2, -h / 2, x0, -h / 2);
        const g = new THREE.ExtrudeGeometry(sh, { depth: Math.max(0.001, d - 2 * r), bevelEnabled: true, bevelSize: r * 0.98, bevelThickness: r, bevelSegments: 3, curveSegments: 5 });
        g.translate(0, 0, -(d - 2 * r) / 2); return g;
      };
      const ring = (w, d, r, t, h) => { // hollow rounded-rect wall (cabin sides you can see from inside), y from 0 to h
        const rr = (W2, D2, R2) => { const s2 = new THREE.Shape(), x0 = -W2 / 2 + R2, x1 = W2 / 2 - R2, y0 = -D2 / 2 + R2, y1 = D2 / 2 - R2; s2.moveTo(x0, -D2 / 2); s2.lineTo(x1, -D2 / 2); s2.quadraticCurveTo(W2 / 2, -D2 / 2, W2 / 2, y0); s2.lineTo(W2 / 2, y1); s2.quadraticCurveTo(W2 / 2, D2 / 2, x1, D2 / 2); s2.lineTo(x0, D2 / 2); s2.quadraticCurveTo(-W2 / 2, D2 / 2, -W2 / 2, y1); s2.lineTo(-W2 / 2, y0); s2.quadraticCurveTo(-W2 / 2, -D2 / 2, x0, -D2 / 2); return s2; };
        const o = rr(w, d, r), hole = rr(w - 2 * t, d - 2 * t, Math.max(0.02, r - t));
        o.holes.push(new THREE.Path(hole.getPoints(8).reverse()));
        const gg = new THREE.ExtrudeGeometry(o, { depth: h, bevelEnabled: false, curveSegments: 8 }); gg.rotateX(-Math.PI / 2); return gg;
      };
      const tubeAlong = (pts, r, seg = 24) => new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts.map((p) => new THREE.Vector3(...p))), seg, r, 8, false);
      const tx = (g, x, y, z, rx = 0, ry = 0, rz = 0, sx = 1, sy = 1, sz = 1) => { g.applyMatrix4(new THREE.Matrix4().compose(new THREE.Vector3(x, y, z), new THREE.Quaternion().setFromEuler(new THREE.Euler(rx, ry, rz)), new THREE.Vector3(sx, sy, sz))); return g; };

      // ---------- carrier models (local: grip at origin, travel +z, hanging toward -y, outward side = -x) ----------
      const gondolaParts = (() => {
        const H = 3.65, top = -1.32, bot = -H, side = -1;
        const shell = [tx(ring(1.98, 1.92, 0.22, 0.06, 0.92), 0, bot + 0.06, 0), tx(rbox(1.98, 0.14, 1.92, 0.065), 0, bot + 0.07, 0), tx(rbox(1.98, 0.26, 1.92, 0.13), 0, top - 0.13, 0), tx(new THREE.SphereGeometry(0.62, 18, 10, 0, Math.PI * 2, 0, Math.PI / 2), 0, top - 0.02, 0, 0, 0, 0, 1.35, 0.32, 1.25)];
        for (const sx of [-1, 1]) for (const sz of [-1, 1]) shell.push(tx(rbox(0.09, 1.05, 0.09, 0.03), sx * 0.93, top - 0.75, sz * 0.9));
        shell.push(tx(rbox(0.06, 1.0, 0.06, 0.02), side * 0.985, top - 0.76, 0)); // door split
        const glass = [tx(ring(1.95, 1.89, 0.21, 0.02, 1.08), 0, bot + 0.96, 0)];
        const steel = [];
        for (const sz of [-1, 1]) { // stainless ski-holder baskets fore and aft
          steel.push(tx(new THREE.BoxGeometry(1.2, 0.05, 0.05), 0, bot + 0.25, sz * 1.08), tx(new THREE.BoxGeometry(1.2, 0.05, 0.05), 0, bot + 0.95, sz * 1.08));
          for (let k = 0; k < 9; k++) steel.push(tx(new THREE.CylinderGeometry(0.014, 0.014, 0.72, 6), -0.56 + k * 0.14, bot + 0.6, sz * 1.08));
          for (const sx of [-0.6, 0.6]) steel.push(tx(new THREE.BoxGeometry(0.05, 0.05, 0.14), sx, bot + 0.25, sz * 1.02), tx(new THREE.BoxGeometry(0.05, 0.05, 0.14), sx, bot + 0.95, sz * 1.02));
        }
        steel.push(tx(new THREE.BoxGeometry(0.04, 0.04, 1.7), side * 1.02, bot + 1.02, 0)); // door rail
        const wood = [];
        for (const sz of [-1, 1]) { for (let k = 0; k < 4; k++) wood.push(tx(new THREE.BoxGeometry(1.7, 0.03, 0.09), 0, bot + 0.48, sz * (0.62 + k * 0.1))); for (let k = 0; k < 3; k++) wood.push(tx(new THREE.BoxGeometry(1.7, 0.08, 0.025), 0, bot + 0.65 + k * 0.12, sz * 0.88)); }
        wood.push(tx(new THREE.BoxGeometry(1.84, 0.03, 1.78), 0, bot + 0.155, 0));
        const hanger = [tubeAlong([[0, 0.05, 0], [side * 0.32, 0.16, 0], [side * 0.72, -0.18, 0], [side * 0.74, -0.75, 0], [side * 0.36, -1.12, 0], [0, -1.22, 0]], 0.07, 28), tx(new THREE.CylinderGeometry(0.12, 0.14, 0.14, 12), 0, -1.25, 0)];
        const grip = [tx(rbox(0.36, 0.24, 0.62, 0.05), 0, 0.04, 0), tx(new THREE.CylinderGeometry(0.05, 0.05, 0.34, 10), 0.12, 0.2, 0, 0, 0, Math.PI / 2), tx(new THREE.CylinderGeometry(0.05, 0.05, 0.34, 10), -0.12, 0.2, 0, 0, 0, Math.PI / 2)];
        for (const sz of [-0.22, 0.22]) grip.push(tx(new THREE.CylinderGeometry(0.06, 0.06, 0.16, 10), side * 0.22, 0.12, sz, 0, 0, Math.PI / 2));
        for (const sz of [-0.15, 0.15]) grip.push(tx(new THREE.CylinderGeometry(0.035, 0.035, 0.2, 8), 0, 0.2, sz)); // springs
        // sliding doors: two panels hanging on the door rail that part along the cabin side (open in the stations)
        const dGlass = (za, zb) => tx(new THREE.BoxGeometry(0.022, 1.0, zb - za - 0.05), side * 1.035, bot + 1.5, (za + zb) / 2);
        const dFrame = (za, zb) => [tx(new THREE.BoxGeometry(0.034, 0.05, zb - za), side * 1.035, bot + 2.03, (za + zb) / 2), tx(new THREE.BoxGeometry(0.034, 0.05, zb - za), side * 1.035, bot + 0.98, (za + zb) / 2), tx(new THREE.BoxGeometry(0.034, 1.1, 0.05), side * 1.035, bot + 1.5, za + 0.025), tx(new THREE.BoxGeometry(0.034, 1.1, 0.05), side * 1.035, bot + 1.5, zb - 0.025)];
        return [[mergeG(shell), cabinPaint, true], [mergeG(glass), cabinGlass, false], [mergeG(steel), stainless, false], [mergeG(wood), seatWood, false], [mergeG(hanger), steelDark, false], [mergeG(grip), steelDark, false],
          [mergeG([dGlass(-0.88, -0.02)]), cabinGlass, false, "doorA"], [mergeG(dFrame(-0.88, -0.02)), stainless, false, "doorA"], [mergeG([dGlass(0.02, 0.88)]), cabinGlass, false, "doorB"], [mergeG(dFrame(0.02, 0.88)), stainless, false, "doorB"]];
      })();
      const chairParts = (nSeat, withBubble) => {
        const side = -1, sy = -2.75, HW = nSeat === 4 ? 1.18 : 0.92, SX = nSeat === 4 ? [-0.84, -0.28, 0.28, 0.84] : [-0.58, 0, 0.58];
        const frame = [tubeAlong([[0, 0.05, 0], [side * 0.34, 0.12, 0], [side * 0.6, -0.3, 0], [side * 0.55, -1.0, -0.15], [side * 0.15, -1.55, -0.42], [0, -1.95, -0.5]], 0.065, 28)];
        frame.push(tubeAlong([[-HW, sy + 0.72, -0.5], [-HW * 0.5, sy + 0.78, -0.5], [HW * 0.5, sy + 0.78, -0.5], [HW, sy + 0.72, -0.5]], 0.055, 16));
        for (const sx of [-HW, HW]) { frame.push(tubeAlong([[sx, sy + 0.72, -0.5], [sx * 1.02, sy + 0.2, -0.38], [sx, sy - 0.02, -0.05], [sx, sy - 0.02, 0.32]], 0.045, 12)); frame.push(tx(new THREE.BoxGeometry(0.08, 0.04, 0.45), sx * 0.98, sy + 0.25, 0.08)); }
                frame.push(tx(rbox(HW * 2, 0.07, 0.62, 0.03), 0, sy - 0.06, 0.04));
        frame.push(tx(rbox(HW * 2, 0.62, 0.05, 0.02), 0, sy + 0.32, -0.36, -0.2));
        // restraint bar with footrest + stirrups (lowered); its own mesh so it can swing up in the stations
        const barP = [];
        barP.push(tubeAlong([[-(HW - 0.06), sy + 0.62, -0.32], [-(HW - 0.08), sy + 0.66, 0.35], [-HW * 0.5, sy + 0.4, 0.62], [HW * 0.5, sy + 0.4, 0.62], [HW - 0.08, sy + 0.66, 0.35], [HW - 0.06, sy + 0.62, -0.32]], 0.03, 24));
        for (const sx of [-HW * 0.52, HW * 0.52]) barP.push(tubeAlong([[sx, sy + 0.4, 0.62], [sx, sy - 0.2, 0.66], [sx, sy - 0.42, 0.6]], 0.026, 8));
        barP.push(tubeAlong([[-(HW - 0.18), sy - 0.42, 0.6], [HW - 0.18, sy - 0.42, 0.6]], 0.025, 4));
        for (const sx of SX) barP.push(tx(new THREE.TorusGeometry(0.08, 0.012, 4, 10, Math.PI), sx, sy - 0.42, 0.6, Math.PI, 0, 0));
        const cushions = [];
        for (const sx of SX) { cushions.push(tx(rbox(0.52, 0.13, 0.54, 0.055), sx, sy + 0.04, 0.06)); cushions.push(tx(rbox(0.52, 0.56, 0.12, 0.05), sx, sy + 0.38, -0.3, -0.2)); }
        const grip = [tx(rbox(0.34, 0.24, 0.58, 0.05), 0, 0.04, 0)];
        for (const sz of [-0.2, 0.2]) grip.push(tx(new THREE.CylinderGeometry(0.06, 0.06, 0.16, 10), side * 0.2, 0.12, sz, 0, 0, Math.PI / 2));
        for (const sz of [-0.14, 0.14]) grip.push(tx(new THREE.CylinderGeometry(0.035, 0.035, 0.2, 8), 0, 0.2, sz));
        const bubble = new THREE.SphereGeometry(1, 30, 14, -Math.PI / 2 - 1.2, 2.4, 0.15, 1.55); // polycarbonate hood, front + top
        tx(bubble, 0, 0, 0, 0, 0, 0, 1.3, 0.92, 1.0); tx(bubble, 0, sy + 0.25, -0.05, 0, Math.PI, 0);
        const out = [[mergeG(frame), steelDark, false], [mergeG(cushions), cushionMat, true], [mergeG(grip), steelDark, false], [mergeG(barP), steelDark, false, "bar", [0, sy + 0.62, -0.32]]];
        if (withBubble) out.push([bubble, bubbleMat, false, "bubble"]);
        return out;
      };
      const quadParts = chairParts(4, true), quadOpenParts = chairParts(4, false), tripleParts = chairParts(3, false);

      // ---------- base-terminal loading plaza kit: shared materials + painted signs (canvas textures) ----------
      const rrect = (g, x, y, w, h, r) => { g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r); g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath(); };
      const cvMat = (w, h, draw, extra = {}) => { const c = makeCanvas(w, h), g = c.getContext("2d"); draw(g, w, h); return new THREE.MeshStandardMaterial({ map: tex(c, true), roughness: 0.55, ...extra }); };
      const fitText = (g, text, maxW, px, weight = "bold") => { let fs = px; g.font = `${weight} ${fs}px Helvetica, Arial, sans-serif`; while (g.measureText(text).width > maxW && fs > 14) { fs -= 2; g.font = `${weight} ${fs}px Helvetica, Arial, sans-serif`; } return fs; };
      const person2 = (g, x, y, s, col) => { g.fillStyle = col; g.beginPath(); g.arc(x, y - s * 0.55, s * 0.22, 0, 7); g.fill(); rrect(g, x - s * 0.3, y - s * 0.28, s * 0.6, s * 0.62, s * 0.16); g.fill(); };
      const laneSign = (text, bg, icons) => cvMat(512, 160, (g, w, h) => {
        g.fillStyle = "#1c2a36"; rrect(g, 0, 0, w, h, 16); g.fill();
        g.fillStyle = bg; rrect(g, 8, 8, w - 16, 44, 10); g.fill();
        for (let i = 0; i < icons; i++) person2(g, w / 2 + (i - (icons - 1) / 2) * 34, 44, 38, "#ffffff");
        g.fillStyle = "#f4f1e8"; g.textAlign = "center"; g.textBaseline = "middle"; const fs = fitText(g, text, w - 44, 76); g.fillText(text, w / 2, 104 + (76 - fs) / 4);
        g.strokeStyle = "#e8e2d0"; g.lineWidth = 4; rrect(g, 4, 4, w - 8, h - 8, 14); g.stroke();
      }, { roughness: 0.5 });
      const warnSign = (l1, l2, arrow) => cvMat(512, 256, (g, w, h) => {
        g.fillStyle = "#17324a"; rrect(g, 0, 0, w, h, 20); g.fill(); g.strokeStyle = "#f4f1e8"; g.lineWidth = 8; rrect(g, 10, 10, w - 20, h - 20, 14); g.stroke();
        g.fillStyle = "#f4f1e8"; g.textAlign = "center"; g.textBaseline = "middle";
        const fs = fitText(g, l1, w - 70, 104); g.fillText(l1, w / 2, l2 ? 88 : h / 2 + 6);
        if (l2) { fitText(g, l2, w - 70, 64); g.fillText(l2, w / 2, 176); }
        if (arrow === "up") { g.fillStyle = "#6fd0a0"; g.beginPath(); g.moveTo(w - 62, 40); g.lineTo(w - 36, 78); g.lineTo(w - 88, 78); g.closePath(); g.fill(); g.beginPath(); g.moveTo(34, 40); g.lineTo(60, 78); g.lineTo(8 + 18, 78); g.closePath(); g.fill(); }
      }, { roughness: 0.5 });
      const paintBlock = (text, col, sub, w = 512, h = 256) => cvMat(w, h, (g, W2, H2) => {
        g.fillStyle = col; g.fillRect(0, 0, W2, H2);
        g.strokeStyle = "#f4f1e8"; g.lineWidth = 14; g.strokeRect(12, 12, W2 - 24, H2 - 24);
        g.fillStyle = "#f4f1e8"; g.textAlign = "center"; g.textBaseline = "middle"; fitText(g, text, W2 - 90, 110); g.fillText(text, W2 / 2, sub ? H2 * 0.42 : H2 / 2 + 4);
        if (sub === "arrows") { g.beginPath(); for (let i = -1; i <= 1; i++) { const cx = W2 / 2 + i * 70; g.moveTo(cx, H2 - 82); g.lineTo(cx + 34, H2 - 38); g.lineTo(cx - 34, H2 - 38); g.closePath(); } g.fill(); }
        if (sub === "stop") { g.font = "bold 44px Helvetica, Arial, sans-serif"; g.fillText("UNTIL CHAIR PASSES", W2 / 2, H2 - 54); }
      }, { roughness: 0.75 });
      const rfidIdle = cvMat(128, 192, (g, w, h) => {
        g.fillStyle = "#04120a"; g.fillRect(0, 0, w, h); g.strokeStyle = "#1fd35a"; g.lineWidth = 4; g.strokeRect(5, 5, w - 10, h - 10);
        g.fillStyle = "#39ff7a"; g.textAlign = "center"; g.textBaseline = "middle"; g.font = "bold 34px Helvetica, Arial, sans-serif"; g.fillText("SCAN", w / 2, 58); g.fillText("PASS", w / 2, 98);
        g.strokeStyle = "#39ff7a"; g.lineWidth = 5; for (let i = 0; i < 3; i++) { g.beginPath(); g.arc(w / 2, 168, 12 + i * 11, Math.PI * 1.2, Math.PI * 1.8); g.stroke(); }
      }, { emissive: new THREE.Color(0x30ff70), emissiveIntensity: 0.9, roughness: 0.3 });
      rfidIdle.emissiveMap = rfidIdle.map;
      const rfidOk = cvMat(128, 192, (g, w, h) => {
        g.fillStyle = "#0f9a3c"; g.fillRect(0, 0, w, h); g.strokeStyle = "#d8ffe4"; g.lineWidth = 4; g.strokeRect(5, 5, w - 10, h - 10);
        g.strokeStyle = "#ffffff"; g.lineWidth = 14; g.lineCap = "round"; g.lineJoin = "round"; g.beginPath(); g.moveTo(32, 86); g.lineTo(55, 112); g.lineTo(98, 56); g.stroke();
        g.fillStyle = "#ffffff"; g.textAlign = "center"; g.font = "bold 40px Helvetica, Arial, sans-serif"; g.fillText("GO", w / 2, 160);
      }, { emissive: new THREE.Color(0xffffff), emissiveIntensity: 1.2, roughness: 0.3 });
      rfidOk.emissiveMap = rfidOk.map;
      // ---- Wasatch queue-maze kit: packed ski-grooved snow tracks, orange / blue safety-mesh fence, ribbons along curves, green reader LEDs ----
      const snowTrackMat = (() => {
        const c = makeCanvas(256, 256), g = c.getContext("2d");
        g.fillStyle = "#e4ebf3"; g.fillRect(0, 0, 256, 256);
        for (let i = 0; i < 2600; i++) { g.fillStyle = `rgba(${150 + Math.random() * 60 | 0},${170 + Math.random() * 60 | 0},${195 + Math.random() * 50 | 0},${0.05 + Math.random() * 0.08})`; g.fillRect(Math.random() * 256, Math.random() * 256, 1 + Math.random() * 3, 1 + Math.random() * 3); }
        for (const cx of [72, 184]) { // twin parallel ski ruts
          const gr = g.createLinearGradient(cx - 26, 0, cx + 26, 0); gr.addColorStop(0, "rgba(120,140,170,0)"); gr.addColorStop(0.2, "rgba(150,170,198,0.55)"); gr.addColorStop(0.5, "rgba(98,118,152,0.85)"); gr.addColorStop(0.8, "rgba(150,170,198,0.55)"); gr.addColorStop(1, "rgba(120,140,170,0)");
          g.fillStyle = gr; g.fillRect(cx - 26, 0, 52, 256);
          g.fillStyle = "rgba(255,255,255,0.4)"; g.fillRect(cx - 31, 0, 3, 256); g.fillRect(cx + 28, 0, 3, 256);
          for (let k = 0; k < 5; k++) { g.fillStyle = "rgba(88,106,140,0.2)"; g.fillRect(cx - 18 + k * 9, 0, 1.5, 256); }
        }
        g.globalCompositeOperation = "destination-in"; const m = g.createLinearGradient(0, 0, 256, 0); m.addColorStop(0, "rgba(0,0,0,0)"); m.addColorStop(0.12, "rgba(0,0,0,1)"); m.addColorStop(0.88, "rgba(0,0,0,1)"); m.addColorStop(1, "rgba(0,0,0,0)"); g.fillStyle = m; g.fillRect(0, 0, 256, 256);
        const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = maxAniso;
        return new THREE.MeshStandardMaterial({ map: t, roughness: 0.93, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -3, polygonOffsetUnits: -3, side: THREE.DoubleSide });
      })();
      const meshFenceMat = (hex) => {
        const c = makeCanvas(128, 128), g = c.getContext("2d"); g.strokeStyle = hex; g.lineWidth = 9; g.lineCap = "round";
        for (let k = -2; k < 4; k++) { g.beginPath(); g.moveTo(k * 64, 0); g.lineTo(k * 64 + 128, 128); g.stroke(); g.beginPath(); g.moveTo(k * 64 + 128, 0); g.lineTo(k * 64, 128); g.stroke(); }
        const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = maxAniso;
        return new THREE.MeshStandardMaterial({ map: t, roughness: 0.6, transparent: true, alphaTest: 0.4, side: THREE.DoubleSide });
      };
      const fenceOrange = meshFenceMat("#ff7a14"), fenceBlue = meshFenceMat("#1f6fe0"), capOrange = plain(0xff7a14, 0.5), capBlue = plain(0x1f6fe0, 0.5);
      const ribbonGeo = (pts, wid, y, vScale = 3) => { // flat strip along a polyline of local [x, z] points: u across, v along
        const pos = [], uv = [], nor = [], idx = []; let acc = 0;
        for (let i = 0; i < pts.length; i++) {
          const a = pts[Math.max(0, i - 1)], b = pts[Math.min(pts.length - 1, i + 1)]; let tx = b[0] - a[0], tz = b[1] - a[1]; const tl = Math.hypot(tx, tz) || 1; tx /= tl; tz /= tl;
          if (i) acc += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
          pos.push(pts[i][0] + tz * wid / 2, y, pts[i][1] - tx * wid / 2, pts[i][0] - tz * wid / 2, y, pts[i][1] + tx * wid / 2); uv.push(0, acc / vScale, 1, acc / vScale); nor.push(0, 1, 0, 0, 1, 0);
          if (i) { const k = (i - 1) * 2; idx.push(k, k + 1, k + 2, k + 1, k + 3, k + 2); }
        }
        const gg = new THREE.BufferGeometry(); gg.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); gg.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3)); gg.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2)); gg.setIndex(idx); return gg;
      };
      const fenceGeo = (pts, y0, y1) => { // vertical mesh panel along a polyline
        const pos = [], uv = [], nor = [], idx = []; let acc = 0;
        for (let i = 0; i < pts.length; i++) {
          const a = pts[Math.max(0, i - 1)], b = pts[Math.min(pts.length - 1, i + 1)]; let tx = b[0] - a[0], tz = b[1] - a[1]; const tl = Math.hypot(tx, tz) || 1; nor.push(-tz / tl, 0, tx / tl, -tz / tl, 0, tx / tl);
          if (i) acc += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
          pos.push(pts[i][0], y0, pts[i][1], pts[i][0], y1, pts[i][1]); uv.push(acc / 0.9, 0, acc / 0.9, (y1 - y0) / 0.9);
          if (i) { const k = (i - 1) * 2; idx.push(k, k + 2, k + 1, k + 1, k + 2, k + 3); }
        }
        const gg = new THREE.BufferGeometry(); gg.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3)); gg.setAttribute("normal", new THREE.Float32BufferAttribute(nor, 3)); gg.setAttribute("uv", new THREE.Float32BufferAttribute(uv, 2)); gg.setIndex(idx); return gg;
      };
      const ledCore = new THREE.MeshBasicMaterial({ color: 0x5bff8a, toneMapped: false }), ledHalo = new THREE.MeshBasicMaterial({ color: 0x28ff6a, transparent: true, opacity: 0.3, blending: THREE.AdditiveBlending, depthWrite: false, toneMapped: false });
      const plasticM = new THREE.MeshStandardMaterial({ color: 0xaee0ff, roughness: 0.12, transparent: true, opacity: 0.34, side: THREE.DoubleSide, depthWrite: false, envMapIntensity: 1.6 });
      const plasticEdge = plain(0x2a74c8, 0.4);
      const pedM = plain(0x34414c, 0.45, 0.5), pedCap = plain(0x151c22, 0.4, 0.5), ringBlue = plain(0x1ea8ff, 0.3, 0, glow(0x20b8ff, 1.8));
      const beaconG = plain(0x1aa84a, 0.3, 0, glow(0x2aff6a, 2.2)), beaconR = plain(0xc02a22, 0.3, 0, glow(0xff3a2a, 2.2)), beaconGeo = new THREE.SphereGeometry(0.075, 10, 8);
      const gateBar = plain(0x8ea2ac, 0.35, 0.8), gatePanel = plain(0xc8d0d4, 0.5, 0.3, { transparent: true, opacity: 0.0 });
      const rubberBlk = plain(0x17181a, 0.9), matGrey = plain(0x2c2f33, 0.95), deckRed = plain(0xa8252a, 0.8);
      const arch1 = plain(0x8a979f, 0.35, 0.8), ropeBlue = plain(0x2a6cc0, 0.7), ropeGreen = plain(0x2c8a52, 0.7), ropeRed = plain(0xc23a2e, 0.7);
      const carpetC = (() => { const c = makeCanvas(128, 128), g = c.getContext("2d"); g.fillStyle = "#1f2124"; g.fillRect(0, 0, 128, 128); for (let y = 0; y < 128; y += 16) { g.fillStyle = "#34373c"; g.fillRect(0, y, 128, 5); g.fillStyle = "#15171a"; g.fillRect(0, y + 5, 128, 2); for (let x = 4; x < 128; x += 8) { g.fillStyle = "#2a2d31"; g.fillRect(x, y + 8, 4, 6); } } g.fillStyle = "#3d4046"; g.fillRect(0, 0, 6, 128); g.fillRect(122, 0, 6, 128); return c; })();
      const mkCarpet = () => { const m = tex(carpetC, true), b = tex(carpetC, false); return { m, b, mat: new THREE.MeshStandardMaterial({ map: m, bumpMap: b, bumpScale: 1.6, roughness: 0.9 }) }; };
      const hornGeo = (() => { const g1 = new THREE.CylinderGeometry(0.2, 0.06, 0.4, 18).rotateX(Math.PI / 2); const g2 = new THREE.CylinderGeometry(0.075, 0.075, 0.22, 12).rotateX(Math.PI / 2).translate(0, 0, -0.3); return mergeG([g1, g2]); })();
      const eStopCap = plain(0xd01818, 0.3, 0, glow(0xff2020, 0.8)), eStopBase = plain(0xf0c020, 0.5), btnG = plain(0x1a8a2a, 0.4, 0, glow(0x2aff4a, 1.6)), btnA = plain(0xb87a10, 0.4, 0, glow(0xffb020, 1.6)), btnR = plain(0x8a1a1a, 0.4, 0, glow(0xff3a2a, 1.6)), btnW = plain(0xcfd8e0, 0.4, 0, glow(0xffffff, 1.2));
      const trailBoard = cvMat(512, 320, (g, w, h) => {
        g.fillStyle = "#f2f4f4"; g.fillRect(0, 0, w, h); g.strokeStyle = "#8a949a"; g.lineWidth = 12; g.strokeRect(6, 6, w - 12, h - 12);
        g.fillStyle = "#15324f"; g.textAlign = "left"; g.textBaseline = "middle"; g.font = "bold 40px Helvetica, Arial, sans-serif"; g.fillText("TRAIL STATUS", 26, 44);
        g.strokeStyle = "#15324f"; g.lineWidth = 3; g.beginPath(); g.moveTo(26, 72); g.lineTo(w - 26, 72); g.stroke();
        const rows = [["Eagle Run", "#1a9a3a", "OPEN"], ["Powder Alley", "#1a9a3a", "OPEN"], ["Summit Bowl", "#1a5adc", "OPEN"], ["Cliff Chute", "#c0281c", "CLOSED"], ["Gondola Cat Track", "#1a9a3a", "OPEN"]];
        rows.forEach(([n, col, st], i) => { const y = 106 + i * 36; g.fillStyle = col; g.beginPath(); g.arc(42, y, 11, 0, 7); g.fill(); g.fillStyle = "#1c2a36"; g.font = "bold 27px Helvetica, Arial, sans-serif"; g.fillText(n, 64, y + 1); g.fillStyle = col; g.textAlign = "right"; g.fillText(st, w - 30, y + 1); g.textAlign = "left"; });
        g.fillStyle = "#4a5a66"; g.font = "bold 22px Helvetica, Arial, sans-serif"; g.fillText("Base 112\"  ·  24 hr 8\"  ·  Wind 12 mph", 26, 296);
      }, { roughness: 0.4 });
      const thermoMat = cvMat(128, 384, (g, w, h) => {
        g.fillStyle = "#ecece6"; rrect(g, 0, 0, w, h, 16); g.fill(); g.strokeStyle = "#556068"; g.lineWidth = 6; rrect(g, 3, 3, w - 6, h - 6, 14); g.stroke();
        g.fillStyle = "#c8ced2"; rrect(g, 52, 34, 24, 270, 12); g.fill(); g.beginPath(); g.arc(64, 322, 22, 0, 7); g.fill();
        g.fillStyle = "#d02a2a"; rrect(g, 58, 150, 12, 154, 6); g.fill(); g.beginPath(); g.arc(64, 322, 16, 0, 7); g.fill();
        g.fillStyle = "#2a3238"; g.font = "bold 20px Helvetica, Arial, sans-serif"; g.textAlign = "center"; g.fillText("°F", 28, 26); g.fillText("°C", 100, 26);
        for (let i = 0; i <= 12; i++) { const y = 46 + i * 21; g.fillRect(36, y, i % 2 ? 10 : 16, 2); g.fillRect(w - 52 + (i % 2 ? 6 : 0), y, i % 2 ? 10 : 16, 2); }
        g.font = "bold 26px Helvetica, Arial, sans-serif"; g.fillStyle = "#b01818"; g.fillText("14°F", 64, 354 + 18 - 22);
      }, { roughness: 0.35 });

      const lifts = LIFTS.map((D, li) => {
        const A = new THREE.Vector3(D.a[0], 0, D.a[1]), B = new THREE.Vector3(D.b[0], 0, D.b[1]);
        A.y = sampleHeight(A.x, A.z); B.y = sampleHeight(B.x, B.z);
        const u = new THREE.Vector3(B.x - A.x, 0, B.z - A.z), L = u.length(); u.normalize();
        const lat = new THREE.Vector3(-u.z, 0, u.x), g = D.g, TL = 21, hb = D.hb, yawUp = Math.atan2(u.x, u.z);
        const yA = A.y + hb, yB = B.y + hb;
        const groundAt = (s) => Math.max(sampleHeight(A.x + u.x * s + lat.x * g, A.z + u.z * s + lat.z * g), sampleHeight(A.x + u.x * s - lat.x * g, A.z + u.z * s - lat.z * g));
        // ---- tower layout + heights: the rope profile is solved so carriers clear the snow, with gentle grades and no kinks ----
        const s0 = TL + 14, s1 = L - TL - 14, ts = [s0]; // shorter spans near the stations where the terrain changes fast, longer ones out on the open line
        while (ts[ts.length - 1] < s1 - 1) { const c = ts[ts.length - 1]; ts.push(Math.min(s1, c + (Math.min(c - s0, s1 - c) < 190 ? 60 : 100))); }
        if (ts.length > 3 && ts[ts.length - 1] - ts[ts.length - 2] < 32) ts.splice(ts.length - 2, 1);
        const towers = ts.map((s) => ({ s, gy: sampleHeight(A.x + u.x * s, A.z + u.z * s), h: 4.5 }));
        const supports = () => [{ s: 0, y: yA }, { s: TL, y: yA }, ...towers.map((t) => ({ s: t.s, y: t.gy + t.h + 0.9, t })), { s: L - TL, y: yB }, { s: L, y: yB }];
        const sagOf = (span) => span * 0.014;
        // carriers may sit low near the stations and need the full clearance only out on the line
        const reqRope = (s) => groundAt(s) + D.hang + 0.35 + 0.9 + (D.clear - 0.9) * smoothstep(TL + 6, TL + 100, Math.min(s, L - s));
        for (let it = 0; it < 40; it++) {
          const sp = supports(); let moved = 0;
          for (let i = 0; i < sp.length - 1; i++) {
            const a = sp[i], b = sp[i + 1], span = b.s - a.s; if (span < 1) continue;
            let worst = 0;
            for (let s = a.s + 2; s < b.s - 1; s += 3) { const uu = (s - a.s) / span, ry = lerp(a.y, b.y, uu) - 4 * sagOf(span) * uu * (1 - uu); worst = Math.max(worst, reqRope(s) - ry); }
            if (worst > 0.02) { moved++; const k = a.t && b.t ? 0.75 : 1.4; if (a.t) a.t.h = Math.min(34, a.t.h + worst * k * 0.5 + 0.02); if (b.t) b.t.h = Math.min(34, b.t.h + worst * k * 0.5 + 0.02); }
          }
          if (!moved) break;
        }
        // relax sharp changes of grade at towers (a tower may only rise to what its neighbours already allow plus a little)
        for (let it = 0; it < 6; it++) {
          const sp = supports();
          for (let i = 1; i < sp.length - 1; i++) { const t = sp[i].t; if (!t) continue; const p = sp[i - 1], n = sp[i + 1], w = (sp[i].s - p.s) / (n.s - p.s), ln = lerp(p.y, n.y, w); if (sp[i].y > ln + 6) t.h = Math.max(4.5, t.h - (sp[i].y - ln - 6) * 0.5); }
          for (let i = 0; i < 6; i++) { /* re-satisfy clearance after trimming */ const sp2 = supports(); for (let j = 0; j < sp2.length - 1; j++) { const a2 = sp2[j], b2 = sp2[j + 1], span = b2.s - a2.s; if (span < 1) continue; let worst = 0; for (let s = a2.s + 2; s < b2.s - 1; s += 3) { const uu = (s - a2.s) / span, ry = lerp(a2.y, b2.y, uu) - 4 * sagOf(span) * uu * (1 - uu); worst = Math.max(worst, reqRope(s) - ry); } if (worst > 0.02) { if (a2.t) a2.t.h = Math.min(34, a2.t.h + worst * 0.7 + 0.02); if (b2.t) b2.t.h = Math.min(34, b2.t.h + worst * 0.7 + 0.02); } } }
        }
        const SP = supports();
        const ropeY = (s) => { for (let i = 0; i < SP.length - 1; i++) { const a = SP[i], b = SP[i + 1]; if (s <= b.s) { const span = b.s - a.s, uu = span > 0 ? (s - a.s) / span : 0; return lerp(a.y, b.y, uu) - 4 * sagOf(span) * uu * (1 - uu); } } return yB; };
        // ---- the closed loop the carriers travel: up line (+lat), around the top bullwheel, down line, around the bottom ----
        const C = Math.PI * g, LOOP = 2 * L + 2 * C;
        const path = (d, out) => {
          d = ((d % LOOP) + LOOP) % LOOP;
          if (d < L) { const s = d; out.p.set(A.x + u.x * s + lat.x * g, ropeY(s), A.z + u.z * s + lat.z * g); out.yaw = yawUp; out.s = s; out.up = true; out.dist = Math.min(s, L - s); return out; }
          if (d < L + C) { const th = (d - L) / g; out.p.set(B.x + lat.x * g * Math.cos(th) + u.x * g * Math.sin(th), yB, B.z + lat.z * g * Math.cos(th) + u.z * g * Math.sin(th)); out.yaw = yawUp - th; out.s = L; out.up = null; out.dist = 0; return out; }
          if (d < 2 * L + C) { const s = L - (d - L - C); out.p.set(A.x + u.x * s - lat.x * g, ropeY(s), A.z + u.z * s - lat.z * g); out.yaw = yawUp + Math.PI; out.s = s; out.up = false; out.dist = Math.min(s, L - s); return out; }
          const th = (d - 2 * L - C) / g; out.p.set(A.x - lat.x * g * Math.cos(th) - u.x * g * Math.sin(th), yA, A.z - lat.z * g * Math.cos(th) - u.z * g * Math.sin(th)); out.yaw = yawUp + Math.PI - th; out.s = 0; out.up = null; out.dist = 0; return out;
        };
        const speedAt = (dist) => lerp(D.vs, D.v, smoothstep(TL - 12, TL - 1, dist));
        // carriers spaced evenly in time → they bunch up on the slow tire conveyors, like the real thing
        const tbl = []; let T = 0; const tmp = { p: new THREE.Vector3() };
        for (let d = 0; d < LOOP; d += 0.5) { tbl.push([d, T]); T += 0.5 / speedAt(path(d, tmp).dist); }
        const N = Math.max(8, Math.round(T / D.gap)), carriers = [];
        for (let i = 0; i < N; i++) { const tt = (i / N) * T; let j = 0; while (j < tbl.length - 1 && tbl[j + 1][1] < tt) j++; carriers.push({ d: tbl[j][0], v: D.v, pitch: 0, pw: 0, roll: 0, rw: 0, bubble: 0, col: i, lastS: -1 }); }
        const loadD = TL * 0.42, unloadD = L - TL * 0.5;
        const lift = { D, li, A, B, u, lat, g, L, TL, hb, yA, yB, towers, ropeY, path, speedAt, LOOP, carriers, loadD, unloadD, yawUp, gapT: T / N, phase: 0, wheels: [], tires: [], gates: [], bull: [], hum: [] };
        lift.loadPt = path(loadD, { p: new THREE.Vector3() }).p.clone(); lift.loadPt.y = A.y;
        // ---------- static kit: towers ----------
        towers.forEach((t, k) => {
          const c = new THREE.Vector3(A.x + u.x * t.s, t.gy, A.z + u.z * t.s), f = frame(c.x, t.gy, c.z, yawUp), h = t.h;
          f.box(concreteMat, 3.4, 3.2, 3.4, 0, -1.1, 0); f.geo(concreteMat, new THREE.CylinderGeometry(1.15, 1.9, 0.5, 4).rotateY(Math.PI / 4), 0, 0.6, 0);
          const b0 = 1.25, b1 = 0.42, P = (sx, sz, y) => { const w = lerp(b0, b1, y / h); return [sx * w, y, sz * w]; };
          for (const sx of [-1, 1]) for (const sz of [-1, 1]) beam(f, galvMat, P(sx, sz, 0.85), P(sx, sz, h), 0.16);
          const rings = Math.max(3, Math.round(h / 2.6));
          for (let r = 0; r <= rings; r++) {
            const y = 0.85 + ((h - 0.85) * r) / rings, y2 = 0.85 + ((h - 0.85) * (r + 1)) / rings;
            for (const [a, b] of [[[-1, -1], [1, -1]], [[1, -1], [1, 1]], [[1, 1], [-1, 1]], [[-1, 1], [-1, -1]]]) {
              beam(f, galvMat, P(a[0], a[1], y), P(b[0], b[1], y), 0.08);
              if (r < rings) { beam(f, galvMat, P(a[0], a[1], y), P(b[0], b[1], y2), 0.06); beam(f, galvMat, P(b[0], b[1], y), P(a[0], a[1], y2), 0.06); }
            }
          }
          for (let y = 1.2; y < h - 0.4; y += 0.32) f.ibox(galvMat, 0.44, 0.03, 0.03, 0, y, -lerp(b0, b1, y / h) - 0.18); // ladder rungs
          for (const sx of [-0.22, 0.22]) beam(f, galvMat, [sx, 1.0, -b0 - 0.18], [sx, h - 0.3, -b1 - 0.18], 0.04);
          // crossarm, catwalk grating + handrails
          const ca = g + 1.1;
          f.box(galvMat, ca * 2, 0.34, 0.34, 0, h, 0);
          f.box(steelDark, ca * 2, 0.04, 0.7, 0, h - 0.19, 0.55);
          for (const rz of [0.9]) { f.box(galvMat, ca * 2, 0.04, 0.04, 0, h + 0.85, rz); f.box(galvMat, ca * 2, 0.04, 0.04, 0, h + 0.45, rz); for (let x = -ca; x <= ca + 0.01; x += ca / 3) f.box(galvMat, 0.04, 1.05, 0.04, x, h + 0.33, rz); }
          // hazard padding wrapped round the base
          f.geo(hazardMat, new THREE.CylinderGeometry(1.25, 1.45, 2.3, 20, 1, true), 0, 2.0, 0);
          f.geo(yellowMat, new THREE.TorusGeometry(1.35, 0.08, 6, 20).rotateX(Math.PI / 2), 0, 3.15, 0);
          addObstacle({ x: c.x, z: c.z, y: t.gy, h: 3.2, r: 1.55 });
          // sheave trains: a rocker beam with two 4-wheel bogies under each rope
          const ry = t.gy + h + 0.9;
          for (const sd of [1, -1]) { // +1 = up line side (world +lat). In this frame local x = -lat
            const lx = -sd * g;
            f.box(steelDark, 0.16, 0.7, 0.16, lx, h + 0.18, 0);
            f.box(steelDark, 0.12, 0.16, 2.7, lx + 0.14, h + 0.55, 0); f.box(steelDark, 0.12, 0.16, 2.7, lx - 0.14, h + 0.55, 0);
            for (let w = 0; w < 8; w++) { const lz = -1.05 + w * 0.3; const wp = f.world(lx, h + 0.66, lz); lift.wheels.push({ x: wp.x, y: wp.y, z: wp.z, yaw: yawUp, sd }); }
          }
          t.ry = ry;
        });
        // ---------- BASE TERMINAL LOADING PLAZA: corral lanes, RFID gates, auto loading gates, conveyor carpet, load deck, liftie hut ----------
        const plaza = (f) => {
          const XL = -g, lz = TL * 0.42, rot = f.rot, LW = 3.6, LN = [XL - LW, XL, XL + LW], DX = [XL - 1.5 * LW, XL - 0.5 * LW, XL + 0.5 * LW, XL + 1.5 * LW]; // wide 3.6 m ski-through lanes
          const zG = -13.5, zL = -6.4, zA = -35.4, slotZ = (i) => zG - 1.7 - 1.3 * i;
          const W = (lx, lz2, ly = 0) => f.world(lx, ly, lz2);
          const pz = { rfid: [], lgates: [], carpet: null, lanes: [[], [], []], f, XL, lz, LN, zG, zL, zA, slotZ, W, tw: 10.6, assigned: new Set(), hidden: [[], [], []] };
          lift.plaza = pz;
          const planeAt = (mat, w, d, lx, lz2, ly, ryExtra = 0, flat = true) => { const geo = new THREE.PlaneGeometry(w, d); if (flat) geo.rotateX(-Math.PI / 2); const m = new THREE.Mesh(geo, mat); m.position.copy(W(lx, lz2, ly)); m.rotation.y = rot + ryExtra; m.receiveShadow = true; scene.add(m); return m; };
          // ---- rubber mats + corral floor
          f.box(matGrey, 12.4, 0.03, 3.4, XL, 0.012, zG);
          f.box(matGrey, 9.2, 0.03, 2.6, XL, 0.012, zL - 1.2);
          // ---- rope-and-post queuing lanes (colour-coded) ----
          const ropeMats = [ropeBlue, ropeGreen, ropeRed, ropeRed];
          const stanchion = (x, z) => { f.iget("cyl", cylGeo, steelDark, x, 0.5, z, 0, 0, 0, 0.032, 1.0, 0.032); f.iget("sphere", sphereGeo, steelDark, x, 1.03, z, 0, 0, 0, 0.055, 0.055, 0.055); f.iget("cyl", cylGeo, rubberBlk, x, 0.03, z, 0, 0, 0, 0.15, 0.06, 0.15); };
          const ropeSeg = (mat, x0, z0, x1, z1, y) => { const a = new THREE.Vector3(x0, y, z0), b = new THREE.Vector3(x1, y, z1), m = a.clone().add(b).multiplyScalar(0.5); m.y -= 0.1; kitAdd(mat, new THREE.TubeGeometry(new THREE.QuadraticBezierCurve3(a, m, b), 6, 0.022, 5), f.L(0, 0, 0)); };
          // ---- wide Wasatch-style queue: three 3.6 m ski-through lanes in orange + blue safety mesh. Straight-in where the lift sits at the foot of a runout;
          //      a 90-degree L-turn bay (wide entry chute along the slope edge, one broad sweep into the lanes) where a ridge / bank / drop-off flanks the plaza ----
          const laneX = (k, z) => XL + (k - 1) * LW; pz.laneX = laneX; pz.bndX = (j) => XL + (j - 1.5) * LW;
          { const o0 = W(0, 0, 0), ex = W(1, 0, 0), ez = W(0, 0, 1); const exx = ex.x - o0.x, exz = ex.z - o0.z, ezx = ez.x - o0.x, ezz = ez.z - o0.z; pz.toLocal = (wx, wz) => { const dx = wx - o0.x, dz = wz - o0.z; return { x: dx * exx + dz * exz, z: dx * ezx + dz * ezz }; }; }
          const hProbe = (lx, lz2) => { const w = W(lx, 0, lz2); return sampleHeight(w.x, w.z); };
          const flank = hProbe(XL + 30, zA + 6) - hProbe(XL - 30, zA + 6); // terrain tilt across the plaza: a ridge / cliff on one side
          const lMode = Math.abs(flank) > 6.5, es = flank > 0 ? 1 : -1; // entry chute opens toward the higher (run) side; the drop-off / bank side gets the wall
          pz.mode = lMode ? "L" : "straight"; pz.flank = flank;
          const cap0 = [capOrange, capBlue];
          const fenceRun = (x0, z0, x1, z1, outer) => { // a straight run of mesh fence with top / bottom rails, posts every 2 m and colliders
            const len = Math.hypot(x1 - x0, z1 - z0), n = Math.max(2, Math.ceil(len)), fm = outer ? fenceOrange : fenceBlue, cap = outer ? capOrange : capBlue, pts = [];
            for (let k = 0; k <= n; k++) pts.push([x0 + (x1 - x0) * k / n, z0 + (z1 - z0) * k / n]);
            kitAdd(fm, fenceGeo(pts, 0.16, 1.08), f.L(0, 0, 0));
            kitAdd(cap, new THREE.TubeGeometry(new THREE.LineCurve3(new THREE.Vector3(x0, 1.1, z0), new THREE.Vector3(x1, 1.1, z1)), n, 0.026, 6), f.L(0, 0, 0));
            kitAdd(cap, new THREE.TubeGeometry(new THREE.LineCurve3(new THREE.Vector3(x0, 0.17, z0), new THREE.Vector3(x1, 0.17, z1)), n, 0.02, 5), f.L(0, 0, 0));
            const alongX = Math.abs(x1 - x0) > Math.abs(z1 - z0);
            pts.forEach((q, k) => {
              if (k % 2 === 0 || k === n) { f.iget("cyl", cylGeo, steelDark, q[0], 0.58, q[1], 0, 0, 0, 0.034, 1.16, 0.034); f.iget("sphere", sphereGeo, cap, q[0], 1.18, q[1], 0, 0, 0, 0.06, 0.06, 0.06); f.iget("cyl", cylGeo, rubberBlk, q[0], 0.03, q[1], 0, 0, 0, 0.16, 0.06, 0.16); }
              if (k % 2 === 0) f.collider(q[0], q[1], alongX ? 0.55 : 0.12, alongX ? 0.12 : 0.55, 0, 1.1);
              if (outer && k % 3 === 1) f.iget("sphere", sphereGeo, roofSnowMat, q[0] + (alongX ? 0 : (q[0] < XL ? -0.55 : 0.55)), 0.1, q[1] + (alongX ? (z0 < zA ? -0.55 : 0.55) : 0), 0, 0, 0, 0.5 + Math.random() * 0.3, 0.2 + Math.random() * 0.08, 0.75 + Math.random() * 0.4, undefined, false); // plowed snow outside
            });
          };
          const zTo = zG - 0.9, xe = (j) => XL + (j - 1.5) * LW, W4 = 1.5 * LW;
          if (!lMode) {
            const zFrom = zA + 0.8;
            [0, 1, 2, 3].forEach((j) => fenceRun(xe(j), zFrom, xe(j), zTo, j === 0 || j === 3));
            [0, 1, 2].forEach((k) => kitAdd(snowTrackMat, ribbonGeo([[laneX(k), zFrom - 2], [laneX(k), zG + 1.4]], 3.0, 0.05, 3.2), f.L(0, 0, 0)));
          } else {
            const zBack = zA - 2 * W4 - 0.6, xc = XL - es * W4, xo = XL + es * W4, chute = 10; // closed side (cliff / bank), open entry side
            fenceRun(xc, zBack, xc, zTo, true);                          // closed-side wall running the full length
            fenceRun(xc, zBack, xo + es * chute, zBack, true);           // back wall, continued out along the slope edge as the straight entry chute
            fenceRun(xo, zA, xo, zTo, true);                             // entry-side outer fence starts after the bay opening
            fenceRun(xo, zA, xo + es * chute, zA, true);                 // chute wing: a wide 10 m straight run parallel to the slope edge
            fenceRun(XL - 0.5 * LW, zA, XL - 0.5 * LW, zTo, false); fenceRun(XL + 0.5 * LW, zA, XL + 0.5 * LW, zTo, false);
            const zm = (zBack + zA) / 2; // snow tracks: straight along the chute, one broad 90-degree sweep, then down each lane
            kitAdd(snowTrackMat, ribbonGeo([[xo + es * chute, zm], [xo, zm], [XL + es * 1.2, zm - 0.5], [laneX(es > 0 ? 2 : 0), zA - 3.5], [laneX(es > 0 ? 2 : 0), zA + 1]], 3.0, 0.05, 3.2), f.L(0, 0, 0));
            [0, 1, 2].forEach((k) => kitAdd(snowTrackMat, ribbonGeo([[laneX(k), zA - 1], [laneX(k), zG + 1.4]], 3.0, 0.05, 3.2), f.L(0, 0, 0)));
          }
          // funnel from the RFID row to the loading-gate posts (angled mesh panels)
          for (const sx of [-1, 1]) {
            const x0 = XL + sx * W4, x1 = XL + sx * 1.95, zf = [zG + 0.9, zG + 2.8, zG + 4.9, zL - 0.2], xf = [x0, x0 - sx * 1.0, x0 - sx * 2.4, x1], fp = zf.map((z, k) => [xf[k], z]);
            kitAdd(sx < 0 ? fenceOrange : fenceBlue, fenceGeo(fp, 0.16, 1.08), f.L(0, 0, 0)); kitAdd(sx < 0 ? capOrange : capBlue, new THREE.TubeGeometry(new THREE.CatmullRomCurve3(fp.map((q) => new THREE.Vector3(q[0], 1.1, q[1]))), 12, 0.026, 6), f.L(0, 0, 0));
            fp.forEach((q) => { f.iget("cyl", cylGeo, steelDark, q[0], 0.58, q[1], 0, 0, 0, 0.034, 1.16, 0.034); f.iget("sphere", sphereGeo, sx < 0 ? capOrange : capBlue, q[0], 1.18, q[1], 0, 0, 0, 0.06, 0.06, 0.06); });
            f.collider(x0 - sx * 1.2, zG + 3.4, 0.1, 2.6, 0, 1.0);
          }
          // ---- timber-and-steel arch signs over each lane: SINGLES / DOUBLES / QUAD / GONDOLA ----
          const laneNames = ["SINGLES", "DOUBLES", "QUAD / GONDOLA"], laneBg = ["#2468b4", "#2a8a4a", "#c23a2e"], laneIcons = [1, 2, 4];
          LN.forEach((c, k) => {
            const xa = c - 1.68, xb = c + 1.68, tint = 0x9a7650;
            for (const x of [xa, xb]) { f.box(timberMat, 0.18, 3.25, 0.18, x, 1.62, zA, 0, 0, 0, tint); f.box(arch1, 0.26, 0.12, 0.26, x, 0.06, zA); f.collider(x, zA, 0.12, 0.12, 0, 3.3); }
            f.box(timberMat, 3.5, 0.2, 0.2, c, 3.0, zA, 0, 0, 0, tint);
            // steel arch + king posts
            const pts = []; for (let i = 0; i <= 12; i++) { const a = (i / 12) * Math.PI; pts.push(new THREE.Vector3(c - Math.cos(a) * 1.76, 3.1 + Math.sin(a) * 0.82, zA)); }
            kitAdd(arch1, new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 24, 0.032, 6), f.L(0, 0, 0));
            for (const dx of [-0.9, 0.9]) f.box(arch1, 0.04, 0.55, 0.04, c + dx, 3.3, zA);
            f.box(timberMat, 3.2, 0.8, 0.08, c, 3.66, zA, 0, 0, 0, 0x4a3426);
            const lm = laneSign(laneNames[k], laneBg[k], laneIcons[k]);
            for (const sg2 of [-1, 1]) planeAt(lm, 3.0, 0.75, c, zA + sg2 * 0.045, 3.66, sg2 < 0 ? Math.PI : 0, false);
          });
          // ---- RFID ticket scanner gates ----
          const screens = [];
          const arm = (px, dir, lane) => { // clear plastic paddle on a pivot beside the pedestal; swings along the lane when open
            const pv = new THREE.Group(); pv.position.copy(W(px + dir * 0.15, 0.8, zG)); pv.rotation.y = rot; scene.add(pv);
            const pl = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.4, 0.014), plasticM); pl.position.set(dir * 0.77, 0, 0); pv.add(pl);
            const ed = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.035, 0.03), plasticEdge); ed.position.set(dir * 0.77, -0.2, 0); pv.add(ed);
            return { pv, dir, lane };
          };
          const rfCells = [[], [], []], leds = [];
          DX.forEach((px, i) => {
            f.box(pedM, 0.26, 1.08, 0.5, px, 0.54, zG); f.box(pedCap, 0.28, 0.06, 0.52, px, 1.1, zG);
            f.iget("cyl", cylGeo, ringBlue, px, 1.145, zG - 0.05, 0, 0, 0, 0.1, 0.03, 0.1);
            f.collider(px, zG, 0.14, 0.27, 0, 1.2);
            for (const side of [1, -1]) {
              const lane = side > 0 ? i : i - 1; if (lane < 0 || lane > 2) continue;
              const sm = new THREE.Mesh(new THREE.PlaneGeometry(0.2, 0.3), rfidIdle); sm.position.copy(W(px + side * 0.135, 0.86, zG)); sm.rotation.y = rot + side * Math.PI / 2; scene.add(sm); screens.push({ lane, sm });
              rfCells[lane].push(arm(px, side, lane));
            }
            const ld = new THREE.Mesh(new THREE.SphereGeometry(0.045, 10, 8), ledCore), hl = new THREE.Mesh(new THREE.SphereGeometry(0.13, 12, 8), ledHalo);
            ld.position.copy(W(px, 1.18, zG - 0.05)); hl.position.copy(ld.position); ld.visible = hl.visible = false; scene.add(ld, hl); leds.push({ i, ld, hl });
          });
          LN.forEach((c, k) => { const o = { k, leds: leds.filter((q) => q.i === k || q.i === k + 1), arms: rfCells[k], scr: screens.filter((s2) => s2.lane === k).map((s2) => s2.sm), open: 0, hold: 0, beepCool: 0, pos: W(c, zG) }; pz.rfid.push(o); });
          // ---- mechanical automatic loading gates (swing open after each chair / cabin passes) ----
          for (const sx of [-1, 1]) {
            const px = XL + sx * 1.95, pv = new THREE.Group(); pv.position.copy(W(px - sx * 0.1, 0, zL)); pv.rotation.y = rot; scene.add(pv);
            f.box(gateBar, 0.12, 1.25, 0.12, px, 0.62, zL); f.collider(px, zL, 0.1, 0.1, 0, 1.3);
            const bc = new THREE.Mesh(beaconGeo, beaconR); bc.position.copy(W(px, 1.34, zL)); scene.add(bc);
            const gm = new THREE.Group(); gm.position.y = 0; pv.add(gm);
            for (const y of [0.38, 0.72, 1.06]) { const bar = new THREE.Mesh(new THREE.BoxGeometry(1.76, 0.05, 0.05), gateBar); bar.position.set(-sx * 0.88, y, 0); gm.add(bar); }
            const st = new THREE.Mesh(new THREE.BoxGeometry(0.05, 0.75, 0.05), gateBar); st.position.set(-sx * 1.76, 0.72, 0); gm.add(st);
            const dg = new THREE.Mesh(new THREE.BoxGeometry(1.76, 0.03, 0.03), rubberBlk); dg.position.set(-sx * 0.88, 0.2, 0); gm.add(dg);
            const flag = new THREE.Mesh(new THREE.BoxGeometry(0.5, 0.28, 0.02), plain(0xc2362a, 0.7)); flag.position.set(-sx * 0.5, 0.88, 0); gm.add(flag);
            pz.lgates.push({ gm, sx, bc, open: 0 });
          }
          // ---- moving rubber conveyor carpet + load deck ----
          const cLen = 11.0, cz0 = zL + 0.6, cp = mkCarpet(); cp.m.repeat.set(1, cLen / 0.8); cp.b.repeat.set(1, cLen / 0.8); pz.carpet = cp;
          planeAt(cp.mat, 2.7, cLen, XL, cz0 + cLen / 2, 0.075, 0);
          f.box(rubberBlk, 0.14, 0.12, cLen, XL - 1.46, 0.08, cz0 + cLen / 2); f.box(rubberBlk, 0.14, 0.12, cLen, XL + 1.46, 0.08, cz0 + cLen / 2);
          f.box(matGrey, 3.3, 0.06, cLen + 0.2, XL, 0.03, cz0 + cLen / 2);
          const dz0 = lz - 3.6, dz1 = lz + 3.3, dzc = (dz0 + dz1) / 2;
          f.box(plankMat, 4.6, 0.1, dz1 - dz0, XL, 0.07, dzc, 0, 0, 0, 0xb09070);
          for (const sx of [-1, 1]) f.box(rubberBlk, 0.18, 0.17, dz1 - dz0, XL + sx * 2.4, 0.11, dzc);
          f.box(rubberBlk, 4.98, 0.17, 0.18, XL, 0.11, dz1 + 0.05);
          planeAt(paintBlock("WAIT HERE", "#a8252a", "arrows"), 3.7, 1.55, XL, lz - 2.75, 0.126, Math.PI);
          planeAt(paintBlock("LOAD HERE", "#1f8a3e", "stop"), 3.7, 2.2, XL, lz - 0.1, 0.126, Math.PI);
          // ---- overhead sign boards: TIPS UP / LOWER RESTRAINT BAR ----
          const sgz = lz - 3.9;
          for (const sx of [-1, 1]) {
            const px = XL + sx * 2.85;
            f.box(steelDark, 0.14, 3.9, 0.14, px, 1.95, sgz); f.collider(px, sgz, 0.1, 0.1, 0, 3.9);
            f.box(steelDark, 1.35, 0.08, 0.08, XL + sx * 2.15, 3.75, sgz);
            f.box(steelDark, 0.05, 0.5, 0.05, XL + sx * 1.55, 3.5, sgz); f.box(steelDark, 0.05, 0.5, 0.05, XL + sx * 2.75, 3.5, sgz);
          }
          const sm1 = warnSign("TIPS UP", "", "up"), sm2 = D.kind === "gondola" ? warnSign("SKIS IN RACK", "PACKS OFF", "") : warnSign("LOWER", "RESTRAINT BAR", "");
          for (const [mm, sx] of [[sm1, -1], [sm2, 1]]) for (const o2 of [0, Math.PI]) planeAt(mm, 1.34, 0.67, XL + sx * 2.15, sgz + (o2 ? -0.05 : 0.05), 3.16, o2, false);
          for (const sx of [-1, 1]) f.box(timberMat, 1.4, 0.74, 0.07, XL + sx * 2.15, 3.16, sgz, 0, 0, 0, 0x4a3426);
          // ---- heated glass-walled lift operator shack (liftie hut) ----
          const hx = XL - 6.5, hz = lz + 1.6, hf = f.sub(hx, 0, hz, 0);
          const gw = { outMat: timberMat, outTint: 0x6a4a34, baseMat: stoneMat, baseH: 0.55, t: 0.2 }, gcol = (c, w) => ({ c, w, holes: [{ s: 0.45, t: 2.35 }] });
          sWall(hf, "z", 1.95, -1.95, 1.95, 2.7, [gcol(-1.1, 1.3), gcol(0, 0.9), gcol(1.1, 1.3)], { ...gw, n: -1 });
          sWall(hf, "z", -1.95, -1.95, 1.95, 2.7, [gcol(0, 2.6)], { ...gw, n: 1 });
          sWall(hf, "x", 1.95, -1.95, 1.95, 2.7, [gcol(0, 2.9)], { ...gw, n: -1 });
          sWall(hf, "x", -1.95, -1.95, 1.95, 2.7, [{ c: -1.15, w: 0.95, holes: [{ s: 0, t: 2.15, door: true }] }], { ...gw, n: 1 });
          hf.box(seamMat, 4.5, 0.14, 4.5, 0, 2.77, 0); hf.box(roofSnowMat, 4.3, 0.16, 4.3, 0, 2.93, 0);
          hf.box(plankMat, 3.8, 0.04, 3.8, 0, 0.04, 0);
          for (const sx of [-1, 1]) for (let q = 0; q < 6; q++) hf.iget("icicle", icicleGeo, iceMat, sx * 2.2, 2.7, -1.8 + q * 0.7, 0, 0, 0, 0.6, 0.3 + Math.random() * 0.7, 0.6, undefined, false);
          // console + monitors + glowing buttons + e-stops against the back wall, facing the deck windows
          const con = hf.sub(-1.5, 0, 0, Math.PI / 2);
          con.box(steelDark, 3.0, 0.95, 0.7, 0, 0.475, 0); con.ibox(ironMat, 3.0, 0.05, 0.78, 0, 0.99, 0.1, undefined, 0, 0.28);
          for (let i = 0; i < 3; i++) { con.ibox(ironMat, 0.62, 0.42, 0.06, -0.85 + i * 0.85, 1.5, -0.1, undefined, 0, -0.18); con.iget("screen", paneGeo, screenMat, -0.85 + i * 0.85, 1.5, -0.067, 0, -0.18, 0, 0.54, 0.34, 1, undefined, false); con.ibox(ironMat, 0.06, 0.4, 0.06, -0.85 + i * 0.85, 1.1, -0.14); }
          const btnMats = [btnG, btnA, btnW, btnG, btnR, btnA];
          for (let r2 = 0; r2 < 3; r2++) for (let i = 0; i < 10; i++) { const bz = -0.1 + r2 * 0.14; con.iget("cyl", cylGeo, btnMats[(i + r2 * 2) % 6], -1.2 + i * 0.2, 1.045 - (bz - 0.1) * 0.288, bz, 0, 0.28, 0, 0.032, 0.025, 0.032); }
          for (const ex of [-1.38, 1.38]) { con.iget("cyl", cylGeo, eStopBase, ex, 0.99, 0.32, 0, 0.28, 0, 0.11, 0.025, 0.11); con.iget("cyl", cylGeo, eStopCap, ex, 1.03, 0.31, 0, 0.28, 0, 0.065, 0.06, 0.065); }
          con.box(plain(0x1d1f22, 0.5), 0.5, 0.06, 0.28, 0.45, 0.99, 0.35); // radio handset dock
          hf.ibox(stoneMat, 0.42, 0.55, 0.42, 0.7, 0.28, 1.2, 0x3a3a3a);
          addSpot(hf, 0, 2.3, 0, 10, 8, 0);
          { const lamp = plain(0xfff2d0, 0.3, 0, glow(0xfff0c8, 2.2)); hf.iget("sphere", sphereGeo, lamp, 0, 2.62, 0, 0, 0, 0, 0.12, 0.05, 0.12); }
          // outside: trail-status whiteboard, thermometer, loudspeaker horn, "Lift Ops" board, exhaust flue
          planeAt(trailBoard, 1.3, 0.82, hx + 0.35, hz - 2.115, 1.65, Math.PI, false); hf.box(darkWoodMat, 1.42, 0.94, 0.05, 0.35, 1.65, -2.08);
          planeAt(thermoMat, 0.26, 0.78, hx + 1.5, hz - 2.115, 1.55, Math.PI, false); hf.box(darkWoodMat, 0.34, 0.86, 0.05, 1.5, 1.55, -2.08);
          label(hf, "Lift Ops", 0, 2.45, -2.07, Math.PI, 1.5, 0.3, false, 0.04);
          hf.box(steelDark, 0.07, 1.3, 0.07, -1.7, 3.55, -1.7);
          hf.geo(gateBar, hornGeo, -1.7, 4.12, -1.7, Math.PI / 2); hf.geo(gateBar, hornGeo, -1.7, 3.78, -1.7, 0);
          hf.box(steelDark, 0.16, 0.12, 0.3, -1.7, 4.0, -1.7);
          hf.iget("cyl", cylGeo, steelDark, 1.4, 3.35, 1.4, 0, 0, 0, 0.1, 1.0, 0.1); hf.iget("cyl", cylGeo, steelDark, 1.4, 3.9, 1.4, 0, 0, 0, 0.14, 0.12, 0.14);
          chimneys.push(hf.world(1.4, 4.0, 1.4));
          // the lift operator in uniform, watching the chairs through the deck-side glass
          const lw = hf.world(-0.2, 0, 0.1);
          pz.liftie = person({ x: lw.x, z: lw.z, y: f.y + 0.06, yaw: Math.atan2(Math.cos(rot), -Math.sin(rot)), pose: "stand", jacket: 0x15324f, pants: 0x15171a, hatKind: "helmet", hat: 0xf2f2f2, boot: 0x111111, scale: 1.0 });
          // ---- queue guests gliding forward in the lanes ----
          const rq = mulberry32(900 + li * 31), SKI = [0xff5a1f, 0x1f8fff, 0xffd400, 0xe8e8e8, 0x00b36b, 0xd0206a];
          const counts = [2, 3, 4];
          counts.forEach((n, k) => { for (let i = 0; i < n; i++) { const w = W(LN[k] + (rq() - 0.5) * 0.3, slotZ(i)); const p = person({ x: w.x, z: w.z, y: f.y + 0.05, yaw: rot, pose: "glide", skiCol: SKI[Math.floor(rq() * 6)], hatKind: rq() < 0.5 ? "helmet" : "beanie", q: { lane: k, state: "wait", t: 0, wp: 0 } }); pz.lanes[k].push(p); } });
          pz.screens = screens;
          return pz;
        };

        // ---------- terminals ----------
        const terminal = (E, top) => {
          const rot = top ? yawUp + Math.PI : yawUp, f = frame(E.x, E.y, E.z, rot), sideUp = top ? 1 : -1; // local x of the up line
          const W = 2 * g + 8, z0 = -g - 4.5, z1 = TL + 1, Hc = hb + 2.6;
          f.box(concreteMat, W, 1.6, z1 - z0, 0, -0.78, (z0 + z1) / 2);
          f.box(floorDark, W - 0.4, 0.04, z1 - z0 - 0.4, 0, 0.02, (z0 + z1) / 2);
          { // packed ski-grooved snow tracks run the full length of both rope lines (twin ruts under the moving chairs); snow is piled along the terminal edges
            const L0 = z0 + 0.6, L1 = z1 - 0.6;
            for (const sd of [-1, 1]) kitAdd(snowTrackMat, ribbonGeo([[sd * g, L0], [sd * g, (L0 + L1) / 2], [sd * g, L1]], 2.0, 0.052, 3.4), f.L(0, 0, 0));
            for (let z = z0 + 0.8; z < z1 - 0.5; z += 0.9 + Math.random() * 0.5) for (const sx of [-1, 1]) f.iget("sphere", sphereGeo, roofSnowMat, sx * (W / 2 - 0.5 + Math.random() * 0.25), 0.1, z, 0, 0, 0, 0.5 + Math.random() * 0.35, 0.2 + Math.random() * 0.1, 0.6 + Math.random() * 0.4, undefined, false);
          }
          for (let z = z0 + 0.5; z < z1; z += 0.8) f.ibox(roofSnowMat, 0.6 + Math.random(), 0.02, 0.3, (Math.random() - 0.5) * (W - 2), 0.045, z);
          // load / unload line + the lift-ops shack
          const lz = top ? TL * 0.5 : TL * 0.42;
          if (top) {
            f.box(deckYellow, 2.6, 0.012, 0.18, sideUp * g, 0.05, lz);
            const post = f.sub(sideUp * (g + 2.3), 0, lz, 0);
            post.iget("cyl", cylGeo, steelDark, 0, 1.3, 0, 0, 0, 0, 0.05, 2.6, 0.05); post.box(timberMat, 1.9, 0.42, 0.06, 0, 2.5, 0, 0, 0, 0, 0x3a2414); label(post, "Unload Here", 0, 2.5, 0, 0, 1.8, 0.38, true, 0.08);
          }
          // ---------- enclosed station hull: a glazed Doppelmayr-style house on concrete piers, one design per lift, in the resort's colours ----------
          {
            const ST = [
              { kind: "arch", fas: 0x2d353d, str: 0xb01c2c, glass: 0x182733, roof: 0x2d353d, txt: "#f3efe6" },   // Snowli Valley Gondola: charcoal + resort red, arched glass
              { kind: "facet", fas: 0xeef1f3, str: 0x1d3a6b, glass: 0x12243d, roof: 0x1d3a6b, txt: "#1d3a6b" }, // Eagle Express: white skirt + navy, faceted
              { kind: "pitch", fas: 0x7a1e22, str: 0xe9e1cf, glass: 0x1c2626, roof: 0x3b3a3d, txt: "#f1e9d8" }, // Summit Express: burgundy + cream, gabled
              { kind: "pitch", fas: 0x2f5a46, str: 0xf0d9a0, glass: 0x1c2a26, roof: 0x2a2a2c, txt: "#f6efd8" },   // Bunny Hill Triple: forest green + straw, low gable
              { kind: "facet", fas: 0x2a2f36, str: 0xe07a1f, glass: 0x141c26, roof: 0x2a2f36, txt: "#f6efe2" },   // Cirque & Ridge Express: charcoal + blaze orange, faceted
              { kind: "arch", fas: 0xe9eef2, str: 0x1f6f8b, glass: 0x12303a, roof: 0x1f6f8b, txt: "#1f4d60" },    // West Peak Express: white + glacier teal, arched
              { kind: "facet", fas: 0x4a4f57, str: 0xc9a24a, glass: 0x1a1e24, roof: 0x3a3d42, txt: "#f4ecd6" },  // Canyon Connector: slate + brass, faceted
            ][li];
            const hw = W / 2 + 0.8, yb = hb - 0.7, yf = hb + 0.9, y2 = hb + 2.7, zA = -g - 1.2, zB = TL + 0.5, len = zB - zA, zc = (zA + zB) / 2;
            const fasM = plain(ST.fas, 0.5, 0.15), strM = plain(ST.str, 0.45, 0.1), roofM = plain(ST.roof, 0.55, 0.2), soffM = plain(0x252a2f, 0.7, 0.3), ribM = plain(ST.kind === "facet" ? 0x20262c : ST.fas, 0.5, 0.3);
            const glassM = new THREE.MeshStandardMaterial({ color: ST.glass, roughness: 0.1, metalness: 0.65, transparent: true, opacity: 0.6, depthWrite: false });
            const slab = (m, w, h, d, x, y, z, rz = 0) => kitAdd(m, new THREE.BoxGeometry(w, h, d), f.L(x, y, z, 0, 0, rz));
            // fascia: chamfered skirt + vertical band, closed nose, uphill end with notches where the rope and carriers leave
            for (const sx of [-1, 1]) {
              slab(fasM, 0.1, 1.13, len, sx * (hw - 0.4), yb + 0.4, zc, -sx * 0.785);
              slab(fasM, 0.1, yf - yb - 0.8, len, sx * hw, (yb + 0.8 + yf) / 2, zc);
              slab(strM, 0.14, 0.14, len + 0.04, sx * (hw + 0.03), yf - 0.08, zc);
              for (let z = zA + 0.7; z < zB - 0.3; z += 1.35) slab(ribM, 0.13, y2 - yf, 0.1, sx * (hw - 0.15 - (ST.kind === "arch" ? 0.1 : ST.kind === "facet" ? 0.4 : 0.1)), (yf + y2) / 2, z, sx * (ST.kind === "facet" ? 0.36 : ST.kind === "arch" ? 0.16 : 0.1));
              slab(ribM, 0.1, 0.1, len, sx * (hw - 0.15), yf + 0.05, zc);
              for (const [a, b] of [[-hw, -g - 0.5], [g + 0.5, hw]]) { const [x0, x1] = sx < 0 ? [a, b] : [a, b]; if ((sx < 0) === (a < 0)) slab(fasM, x1 - x0, yf - yb, 0.12, (x0 + x1) / 2, (yb + yf) / 2, zB); }
            }
            slab(fasM, 2 * g - 1, yf - yb, 0.12, 0, (yb + yf) / 2, zB); // between the two rope lines
            slab(fasM, 2 * hw - 1.6, yf - yb, 0.12, 0, (yb + yf) / 2, zA);
            slab(strM, 2 * hw - 0.8, 0.14, 0.16, 0, yf - 0.08, zA - 0.02);
            // soffit: closed under the bullwheel, slotted along each rope line so hangers pass through
            slab(soffM, 2 * hw - 1.6, 0.08, -zA, 0, yb, zA / 2);
            for (const [a, b] of [[-(hw - 0.8), -g - 0.4], [-g + 0.4, g - 0.4], [g + 0.4, hw - 0.8]]) slab(soffM, b - a, 0.08, zB, (a + b) / 2, yb, zB / 2);
            // glass house + roof profiles
            const glassPts = [], roofPts = [];
            const inset = ST.kind === "facet" ? 0.9 : ST.kind === "arch" ? 0.6 : 0.25;
            for (let k = 0; k <= 6; k++) { const t = k / 6; glassPts.push([hw - inset * (ST.kind === "arch" ? t * t : t), yf + (y2 - yf) * t]); }
            for (let k = 6; k >= 0; k--) { const t = k / 6; glassPts.push([-(hw - inset * (ST.kind === "arch" ? t * t : t)), yf + (y2 - yf) * t]); }
            const xm = hw - inset;
            if (ST.kind === "arch") for (let k = 0; k <= 14; k++) { const x = xm - (2 * xm * k) / 14; roofPts.push([x, y2 - 0.04 + 1.0 * Math.pow(1 - (x / xm) ** 2, 0.6) + 0.1]); }
            else if (ST.kind === "facet") roofPts.push([xm + 0.3, y2 - 0.05], [xm - 0.5, y2 + 0.5], [-(xm - 0.5), y2 + 0.5], [-(xm + 0.3), y2 - 0.05]);
            else roofPts.push([xm + 0.6, y2 - 0.1], [0, y2 + 1.05], [-(xm + 0.6), y2 - 0.1]);
            const mkExt = (pts, closeLow) => { const sh = new THREE.Shape(); sh.moveTo(pts[0][0], pts[0][1]); for (let i = 1; i < pts.length; i++) sh.lineTo(pts[i][0], pts[i][1]); if (closeLow) { sh.lineTo(pts[pts.length - 1][0], closeLow); sh.lineTo(pts[0][0], closeLow); } sh.closePath(); const gg = new THREE.ExtrudeGeometry(sh, { depth: len, bevelEnabled: false }); gg.translate(0, 0, zA); return gg; };
            kitAdd(glassM, mkExt(glassPts), f.L(0, 0, 0));
            const roofG = mkExt(roofPts, y2 - 0.12);
            kitAdd(roofM, roofG, f.L(0, 0, 0));
            kitAdd(roofSnowMat, roofG.clone().scale(0.93, 1, 0.995).translate(0, 0.09, 0), f.L(0, 0, 0));
            // concrete piers under the hull
            // Doppelmayr / Leitner-style centre-column terminal: two spine columns on the centreline carry the cantilevered canopy, both flanks stay open.
            // Column 1 stands under the bullwheel axle housing, column 2 under the rear drive / tension frame; each sits on a 12 m concrete foundation pier.
            const zSp = [0, Math.max(3.5, zB - 2.6)], spineM = plain(0x5b636c, 0.42, 0.55);
            zSp.forEach((z, k) => {
              f.box(concreteMat, 2.6, 12, 2.6, 0, -6.02, z);                      // foundation pier, 12 m into the ground
              f.box(concreteMat, 3.4, 0.5, 3.4, 0, -0.2, z);                      // footing cap flush with the deck
              if (k === 0) f.geo(spineM, new THREE.CylinderGeometry(0.46, 0.56, yb + 0.3, 20), 0, (yb + 0.3) / 2 - 0.15, z); // cylindrical spine under the axle housing
              else f.box(spineM, 1.0, yb + 0.3, 1.5, 0, (yb + 0.3) / 2 - 0.15, z);                                             // box-beam spine at the rear frame
              f.geo(spineM, new THREE.CylinderGeometry(0.9, 0.9, 0.12, 20), 0, 0.06, z);     // base plate
              f.box(spineM, 2 * hw - 2.2, 0.34, 0.9, 0, yb - 0.17, z);            // cantilever head beam under the canopy
              for (const sx of [-1, 1]) beam(f, spineM, [0, yb - 2.0, z], [sx * (hw - 1.6), yb - 0.3, z], 0.26, 0.5); // knee braces out to the canopy edges
              f.collider(0, z, k === 0 ? 0.6 : 0.6, k === 0 ? 0.6 : 0.85, -1, yb);
            });
            // downhill / exit retaining base so no station ever floats over a drop
            f.box(concreteMat, W + 1.2, 4.2, 1.4, 0, -2.0, z0 - 0.7);
            f.box(concreteMat, W + 1.2, 4.2, 1.4, 0, -2.0, z1 + 0.7);
            f.box(concreteMat, 1.4, 4.2, z1 - z0 + 1.4, -(W + 1.2) / 2 + 0.7, -2.0, (z0 + z1) / 2);
            f.box(concreteMat, 1.4, 4.2, z1 - z0 + 1.4, (W + 1.2) / 2 - 0.7, -2.0, (z0 + z1) / 2);
            for (let z = zA; z < zB; z += 0.4 + Math.random() * 0.5) for (const sx of [-1, 1]) f.iget("icicle", icicleGeo, iceMat, sx * (hw - 0.55), yb + 0.05, z, 0, 0, 0, 0.5, 0.2 + Math.random() * 0.6, 0.5, undefined, false);
            // lift name on both skirts
            const nm = cvMat(1024, 128, (g2, w2, h2) => { g2.fillStyle = ST.txt; const fs = fitText(g2, D.name, w2 - 40, 92, "bold"); g2.font = `bold ${fs}px Helvetica, Arial, sans-serif`; g2.textAlign = "center"; g2.textBaseline = "middle"; g2.fillText(D.name, w2 / 2, h2 / 2 + 4); }, { transparent: true, roughness: 0.6 });
            for (const sx of [-1, 1]) { const m2 = new THREE.Mesh(new THREE.PlaneGeometry(4.4, 0.55), nm); m2.position.copy(f.world(sx * (hw + 0.08), yb + 1.08, zc + 1)); m2.rotation.y = rot + sx * Math.PI / 2; m2.scale.set(1, 1, 1); scene.add(m2); }
          }
          // bullwheel (spinning) + yellow spoke guard + drive/return machinery
          const bw = new THREE.Group(); bw.position.copy(f.world(0, hb, 0)); bw.rotation.y = rot; scene.add(bw);
          const wm = (geo, m) => { const k = new THREE.Mesh(geo, m); k.castShadow = true; bw.add(k); return k; };
          wm(new THREE.TorusGeometry(g, 0.16, 10, 48).rotateX(Math.PI / 2), steelDark);
          wm(new THREE.TorusGeometry(g + 0.05, 0.07, 6, 48).rotateX(Math.PI / 2), rubberM);
          wm(new THREE.CylinderGeometry(0.5, 0.5, 0.5, 18), steelDark);
          for (let k = 0; k < 10; k++) { const a = (k / 10) * Math.PI * 2, sp = wm(new THREE.BoxGeometry(g, 0.12, 0.16), yellowMat); sp.position.set(Math.cos(a) * g / 2, 0, Math.sin(a) * g / 2); sp.rotation.y = -a; }
          lift.bull.push(bw);
          f.geo(yellowMat, new THREE.RingGeometry(g * 0.3, g + 0.5, 40, 1).rotateX(-Math.PI / 2), 0, hb - 0.45, 0);
          f.geo(new THREE.MeshStandardMaterial({ color: 0x7f9aa6, roughness: 0.5, side: THREE.DoubleSide, wireframe: true }), new THREE.CylinderGeometry(g + 0.55, g + 0.55, 0.5, 40, 2, true), 0, hb - 0.2, 0);
          f.iget("cyl", cylGeo, steelDark, 0, hb + 1.1, 0, 0, 0, 0, 0.18, 2.2, 0.18);
          if (top || D.kind === "gondola") { f.box(galvMat, 1.8, 1.2, 1.4, 0, hb + 1.9, -0.6); f.geo(galvMat, new THREE.CylinderGeometry(0.42, 0.42, 1.6, 16).rotateZ(Math.PI / 2), 1.5, hb + 1.9, -0.6);
            f.iget("sphere", sphereGeo, roofSnowMat, 0, hb + 2.52, -0.6, 0, 0, 0, 1.0, 0.2, 0.8, undefined, false); f.iget("sphere", sphereGeo, roofSnowMat, 1.5, hb + 2.3, -0.6, 0, 0, 0, 0.9, 0.16, 0.42, undefined, false); } // snow dusting on the drive cowlings
          // tire conveyor rails along the carrier path through the station
          for (const sd of [1, -1]) { const lx = sd * g; f.box(steelDark, 0.14, 0.12, TL + 2, lx, hb + 0.62, TL / 2); f.box(steelDark, 0.06, 0.6, 0.06, lx, hb + 0.95, TL / 2); }
          if (top) { // (bottom stations get the full loading plaza + liftie hut instead)
          // glass-walled lift operator shack with a control console
          const sx0 = sideUp * (g + 6.2), sf = f.sub(sx0, 0, lz + 1.5, 0);
          const gw = { outMat: timberMat, outTint: 0x8a5a3a, baseMat: stoneMat, baseH: 0.8, t: 0.2 };
          const wcol = (c, w) => ({ c, w, holes: [{ s: 0.95, t: 2.2 }] });
          sWall(sf, "x", 1.5, -1.6, 1.6, 2.6, [wcol(-0.7, 1.2), wcol(0.7, 1.2)], { ...gw, n: -1 });
          sWall(sf, "x", -1.5, -1.6, 1.6, 2.6, [wcol(0, 2.2)], { ...gw, n: 1 });
          sWall(sf, "z", 1.6 * sideUp, -1.3, 1.3, 2.6, [wcol(0, 1.8)], { ...gw, n: -sideUp });
          sWall(sf, "z", -1.6 * sideUp, -1.3, 1.3, 2.6, [{ c: 0.4, w: 0.95, holes: [{ s: 0, t: 2.1, door: true }] }], { ...gw, n: sideUp });
          sf.box(seamMat, 3.8, 0.12, 3.6, 0, 2.7, 0); sf.box(roofSnowMat, 3.6, 0.12, 3.4, 0, 2.8, 0);
          sf.box(plankMat, 3.0, 0.03, 2.8, 0, 0.06, 0);
          const con = sf.sub(sideUp * 0.9, 0, 0, sideUp * Math.PI / 2);
          con.box(steelDark, 2.2, 0.95, 0.6, 0, 0.47, 0); con.ibox(steelDark, 2.2, 0.05, 0.75, 0, 0.98, 0.05, undefined, 0, -0.3);
          for (let i = 0; i < 3; i++) { con.ibox(ironMat, 0.5, 0.34, 0.04, -0.7 + i * 0.7, 1.3, -0.22, undefined, 0, -0.15); con.iget("screen", paneGeo, screenMat, -0.7 + i * 0.7, 1.3, -0.195, 0, -0.15, 0, 0.46, 0.3, 1, undefined, false); }
          for (let i = 0; i < 12; i++) con.iget("sphere", sphereGeo, i % 3 ? plain(0x1a8a2a, 0.4, 0, glow(0x2aff4a, 1.5)) : plain(0x8a1a1a, 0.4, 0, glow(0xff3a2a, 1.5)), -0.9 + (i % 6) * 0.36, 1.02, 0.12 + Math.floor(i / 6) * 0.12, 0, 0, 0, 0.03, 0.02, 0.03);
          con.ibox(stoneMat, 0.4, 0.45, 0.4, 0.2, 0.22, 0.6); // stool
          label(sf, "Lift Ops", 0, 2.35, 1.6, 0, 1.4, 0.28, false, 0);
          }
          lift.hum.push({ p: f.world(0, hb, 0), node: null });
          if (!top) plaza(f);
          return f;
        };
        terminal(A, false); terminal(B, true);
        // ---------- haul rope: up line, top bullwheel, down line, bottom bullwheel ----------
        const rp = [];
        const seg = 3;
        for (let s = 0; s <= L; s += seg) rp.push(new THREE.Vector3(A.x + u.x * s + lat.x * g, ropeY(s) + 0.05, A.z + u.z * s + lat.z * g));
        for (let k = 1; k < 16; k++) { const th = (k / 16) * Math.PI; rp.push(new THREE.Vector3(B.x + lat.x * g * Math.cos(th) + u.x * g * Math.sin(th), yB + 0.05, B.z + lat.z * g * Math.cos(th) + u.z * g * Math.sin(th))); }
        for (let s = L; s >= 0; s -= seg) rp.push(new THREE.Vector3(A.x + u.x * s - lat.x * g, ropeY(s) + 0.05, A.z + u.z * s - lat.z * g));
        for (let k = 1; k < 16; k++) { const th = (k / 16) * Math.PI; rp.push(new THREE.Vector3(A.x - lat.x * g * Math.cos(th) - u.x * g * Math.sin(th), yA + 0.05, A.z - lat.z * g * Math.cos(th) - u.z * g * Math.sin(th))); }
        const rope = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(rp, true, "catmullrom", 0.1), rp.length * 2, 0.03, 5, true), ropeMat);
        rope.castShadow = true; scene.add(rope);
        // tire conveyors (spinning, instanced later) along the slow stretches
        for (const [d0, d1] of [[0, TL - 1], [L - TL + 1, L + C + TL - 1], [2 * L + C - TL + 1, LOOP + TL - 1]]) for (let d = d0; d < d1; d += 0.6) { path(d, tmp); lift.tires.push({ p: tmp.p.clone().setY(tmp.p.y + 0.42), yaw: tmp.yaw, d, a: Math.random() * 6 }); }
        // ---------- carriers: instanced parts ----------
        const parts = (D.kind === "gondola" ? gondolaParts : D.kind === "triple" ? tripleParts : D.bubble === false ? quadOpenParts : quadParts).map(([geo, mat, colored, tag, pivot]) => {
          const im = new THREE.InstancedMesh(geo, mat, N); im.castShadow = mat !== cabinGlass && mat !== bubbleMat; im.receiveShadow = true; im.frustumCulled = false; im.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
          if (colored) { const PAL = D.pal || (D.kind === "gondola" ? [0xc8102e, 0xd8dde2, 0x111214, 0xc8102e] : [0x1d3a6b, 0x2a2e36, 0x1d3a6b, 0x7a1e22]); for (let i = 0; i < N; i++) im.setColorAt(i, new THREE.Color(PAL[i % PAL.length])); }
          scene.add(im); return { im, tag, pivot };
        });
        lift.parts = parts;
        return lift;
      });
      // spinning sheave wheels + conveyor tires, all instanced
      const wheelG = new THREE.CylinderGeometry(0.22, 0.22, 0.09, 16).rotateZ(Math.PI / 2), linerG = new THREE.TorusGeometry(0.2, 0.035, 6, 16).rotateY(Math.PI / 2), tireG = new THREE.CylinderGeometry(0.19, 0.19, 0.13, 14).rotateZ(Math.PI / 2);
      const allW = lifts.flatMap((l) => l.wheels.map((w) => ({ ...w, l }))), allT = lifts.flatMap((l) => l.tires.map((t) => ({ ...t, l })));
      const wheelIM = new THREE.InstancedMesh(wheelG, galvMat, allW.length), linerIM = new THREE.InstancedMesh(linerG, rubberM, allW.length), tireIM = new THREE.InstancedMesh(tireG, rubberM, allT.length);
      for (const im of [wheelIM, linerIM, tireIM]) { im.castShadow = true; im.frustumCulled = false; im.instanceMatrix.setUsage(THREE.DynamicDrawUsage); scene.add(im); }
      const M = new THREE.Matrix4(), Mq = new THREE.Matrix4(), e1 = new THREE.Euler(0, 0, 0, "YXZ"), qq = new THREE.Quaternion(), pp = new THREE.Vector3(), one = new THREE.Vector3(1, 1, 1);
      const out = { p: new THREE.Vector3() }, prevOut = { p: new THREE.Vector3() }, Mb1 = new THREE.Matrix4(), Mb2 = new THREE.Matrix4(), Mb3 = new THREE.Matrix4().makeTranslation(0, 2.0, 0.5), Mb4 = new THREE.Matrix4();
      let acc = 0, clickQ = [];
      // ---------- plaza animation: scanner gates, loading gates, carpet, queue guests ----------
      const beep = (pos, hi) => {
        const ctx = audio.ctx; if (!ctx) return;
        const d = pos.distanceTo(P.pos), amp = 0.15 / (1 + (d * d) / 45); if (amp < 0.004) return;
        const t0 = ctx.currentTime;
        // Axess / SKIDATA gate chime: a crisp two-tone beep, ~1046 Hz then ~1318 Hz (C6 -> E6), with a faint octave shimmer
        [[1046.5, 0], [1318.5, 0.12]].forEach(([fr, dl]) => { for (const [mul, gk] of [[1, 1], [2, 0.16]]) { const o = ctx.createOscillator(), gn = ctx.createGain(); o.type = "sine"; o.frequency.value = fr * mul; gn.gain.setValueAtTime(0.0001, t0 + dl); gn.gain.linearRampToValueAtTime(amp * 1.5 * gk, t0 + dl + 0.006); gn.gain.setValueAtTime(amp * 1.5 * gk, t0 + dl + 0.085); gn.gain.exponentialRampToValueAtTime(0.0005, t0 + dl + 0.13); o.connect(gn).connect(ctx.destination); o.start(t0 + dl); o.stop(t0 + dl + 0.15); } });
      };
      const clack = (pos) => { // soft mechanical thunk when a loading gate swings
        const ctx = audio.ctx; if (!ctx) return; const d = pos.distanceTo(P.pos), amp = 0.12 / (1 + (d * d) / 60); if (amp < 0.004) return;
        const b = ctx.createBufferSource(), f2 = ctx.createBiquadFilter(), gg = ctx.createGain(), buf = ctx.createBuffer(1, 1400, ctx.sampleRate), dd = buf.getChannelData(0);
        for (let i = 0; i < 1400; i++) dd[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / 1400, 4); b.buffer = buf; f2.type = "lowpass"; f2.frequency.value = 900; gg.gain.value = amp; b.connect(f2).connect(gg).connect(ctx.destination); b.start();
      };
      const latchSnd = (pos) => { // chair safety bar / cabin door latch: a dry metallic clack and a soft thunk
        const ctx = audio.ctx; if (!ctx) return; const d = pos ? pos.distanceTo(P.pos) : 0, amp = 0.2 / (1 + (d * d) / 40); if (amp < 0.004) return;
        const t0 = ctx.currentTime;
        [[2300, 0, 0.05], [980, 0.045, 0.09]].forEach(([fr, dl, du]) => { const o = ctx.createOscillator(), gn = ctx.createGain(); o.type = "triangle"; o.frequency.setValueAtTime(fr, t0 + dl); o.frequency.exponentialRampToValueAtTime(fr * 0.6, t0 + dl + du); gn.gain.setValueAtTime(amp, t0 + dl); gn.gain.exponentialRampToValueAtTime(0.0005, t0 + dl + du); o.connect(gn).connect(ctx.destination); o.start(t0 + dl); o.stop(t0 + dl + du + 0.02); });
      };
      const scrapeSnd = (amp = 0.16, dur = 1.3) => { // skis touching the unloading ramp: filtered noise that fades as the glide settles
        const ctx = audio.ctx; if (!ctx) return;
        const n = Math.floor(ctx.sampleRate * dur), buf = ctx.createBuffer(1, n, ctx.sampleRate), dd = buf.getChannelData(0); let lp = 0;
        for (let i = 0; i < n; i++) { const t = i / n; lp += ((Math.random() * 2 - 1) - lp) * 0.45; dd[i] = lp * Math.min(1, t * 14) * Math.pow(1 - t, 1.6); }
        const b = ctx.createBufferSource(), f2 = ctx.createBiquadFilter(), gg = ctx.createGain(); b.buffer = buf; f2.type = "bandpass"; f2.frequency.setValueAtTime(2600, ctx.currentTime); f2.frequency.linearRampToValueAtTime(1500, ctx.currentTime + dur); f2.Q.value = 0.8; gg.gain.value = amp; b.connect(f2).connect(gg).connect(ctx.destination); b.start();
      };
      const stepTo = (p, tx, tz, spd, dt) => {
        const dx = tx - p.x, dz = tz - p.z, d = Math.hypot(dx, dz);
        if (d > 0.02) { const m = Math.min(d, spd * dt); p.x += (dx / d) * m; p.z += (dz / d) * m; let dy = Math.atan2(dx, dz) - p.yaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy)); p.yaw += dy * Math.min(1, dt * 7); }
        return d - Math.min(d, spd * dt) < 0.04;
      };
      const _pw = new THREE.Vector3();
      const plazaUpdate = (l, dt) => {
        const pz = l.plaza, D2 = l.D, f = pz.f, rot = f.rot;
        if (Math.hypot(P.pos.x - f.x, P.pos.z - f.z) > 320) return;
        const cm = pz.carpet.m; cm.offset.y = (cm.offset.y + (dt * 0.95) / 0.8) % 1; pz.carpet.b.offset.y = cm.offset.y;
        // where is the nearest chair / cabin relative to the load line?
        let past = 1e9;
        const eta = [];
        for (const c of l.carriers) { const a = (l.loadD - c.d + l.LOOP) % l.LOOP, b = (c.d - l.loadD + l.LOOP) % l.LOOP; if (b < past) past = b; if (a < 60) eta.push([c, a / Math.max(D2.vs, c.v)]); }
        for (const c of [...pz.assigned]) if ((l.loadD - c.d + l.LOOP) % l.LOOP > l.LOOP * 0.5) pz.assigned.delete(c);
        const spacing = D2.gap * D2.vs, openWin = past > 1.4 && past < spacing * 0.62;
        const guests = [].concat(pz.lanes[0], pz.lanes[1], pz.lanes[2]).filter((p) => p.q.state === "go");
        const nearAny = (wx, wz, r) => { if (Math.hypot(P.pos.x - wx, P.pos.z - wz) < r && Math.abs(P.pos.y - f.y) < 3.2 && !P.riding) return true; return guests.some((p) => Math.hypot(p.x - wx, p.z - wz) < r); };
        // RFID scanners: green LED, beep, paddles swing open as you or a guest glides through
        for (const o of pz.rfid) {
          const trig = nearAny(o.pos.x, o.pos.z, 1.7);
          if (trig) { if (o.hold <= 0 && o.beepCool <= 0) { beep(o.pos, true); o.beepCool = 0.8; for (const s2 of o.scr) s2.material = rfidOk; } o.hold = 1.3; }
          else o.hold -= dt; o.beepCool -= dt;
          const tgt = o.hold > 0 ? 1 : 0; o.open = damp(o.open, tgt, 9, dt);
          if (o.hold <= 0 && o.scr[0].material !== rfidIdle) for (const s2 of o.scr) s2.material = rfidIdle;
          { const on = o.hold > 0, pulse = 1 + 0.25 * Math.sin(o.hold * 24); for (const q of o.leds) { q.ld.visible = q.hl.visible = on; if (on) { q.ld.scale.setScalar(pulse); q.hl.scale.setScalar(pulse * (0.8 + 0.6 * clamp(o.hold / 1.3, 0, 1))); } } }
          for (const a of o.arms) a.pv.rotation.y = rot - a.dir * 1.45 * o.open;
        }
        // loading gates: open in step with the chairs, or for anyone walking up to them
        for (const gt of pz.lgates) {
          const wp = pz.W(pz.XL, pz.zL), want = openWin || nearAny(wp.x, wp.z, 2.4), was = gt.open > 0.5;
          gt.open = damp(gt.open, want ? 1 : 0, 5, dt); gt.gm.parent.rotation.y = rot + gt.sx * 1.4 * gt.open;
          const now = gt.open > 0.5; if (now !== was) { gt.bc.material = now ? beaconG : beaconR; _pw.copy(wp); clack(_pw); }
        }
        // queue guests
        const wp0 = (lane) => [pz.W(pz.LN[lane], pz.zG + 0.2), pz.W(pz.LN[lane], pz.zG + 3.2), pz.W(pz.XL, pz.zL - 0.4), pz.W(pz.XL, pz.lz - 0.7)];
        pz.lanes.forEach((arr, lane) => {
          let idx = 0;
          for (const p of arr) {
            const q = p.q;
            if (q.state === "wait") {
              const sz = pz.slotZ(idx), jx = idx % 2 ? 0.12 : -0.12; idx++; p.y = f.y + 0.05;
              if (q.lz === undefined) q.lz = pz.toLocal(p.x, p.z).z;
              // walk the S-bends of the corral: advance along the lane centre-line toward the slot, never cutting through the mesh
              if (q.lz < sz) q.lz = Math.min(sz, q.lz + 1.0 * dt);
              const lx = pz.laneX(lane, q.lz) + jx, w = pz.W(lx, q.lz), w2 = pz.W(pz.laneX(lane, q.lz + 0.6) + jx, q.lz + 0.6);
              p.x = w.x; p.z = w.z; { const ty = Math.atan2(w2.x - w.x, w2.z - w.z); let dy = ty - p.yaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy)); p.yaw += dy * Math.min(1, dt * 5); }
            } else if (q.state === "go") {
              const w = q.wps[q.wp]; if (stepTo(p, w.x, w.z, 2.3, dt)) { q.wp++; if (q.wp >= q.wps.length) { q.state = "gone"; q.t = 4 + Math.random() * 5; q.s0 = p.scale || 1; p.scale = 0.001; } }
              if (q.wp >= 2) p.y = f.y + 0.1;
            }
          }
        });
        for (let lane = 0; lane < 3; lane++) { // boarded guests leave the lane; later, new ones queue up at the back
          const arr = pz.lanes[lane], hold = pz.hidden[lane];
          for (let i = arr.length - 1; i >= 0; i--) if (arr[i].q.state === "gone") { hold.push(arr[i]); arr.splice(i, 1); }
          for (let i = hold.length - 1; i >= 0; i--) { const p = hold[i]; p.q.t -= dt; if (p.q.t <= 0) { const zr = pz.zA - 2.5 - Math.random() * 2, w = pz.W(pz.laneX(lane, zr) + (Math.random() - 0.5) * 0.3, zr); p.q.lz = zr; p.x = w.x; p.z = w.z; p.y = f.y + 0.05; p.yaw = rot; p.scale = p.q.s0; p.q.state = "wait"; p.q.wp = 0; hold.splice(i, 1); arr.push(p); } }
        }
        // send the head of a lane forward so it reaches the load line as the next chair arrives
        for (const [c, e] of eta) {
          if (pz.assigned.has(c) || e > pz.tw) continue;
          const head = (k) => pz.lanes[k].find((p2) => p2.q.state === "wait");
          const lanes = [0, 1, 2].filter((k) => { const h = head(k); if (!h) return false; const sw = pz.W(pz.LN[k], pz.slotZ(0)); return Math.hypot(h.x - sw.x, h.z - sw.z) < 0.9; });
          if (!lanes.length) break;
          const k = lanes[Math.floor(Math.random() * lanes.length)], p = head(k); p.q.state = "go"; p.q.wp = 0; p.q.wps = wp0(k); pz.assigned.add(c);
        }
      };
      const update = (dt, now) => {
        for (const l of lifts) {
          l.phase += l.D.v * dt; // rope travel
          l.bull.forEach((b, i) => { b.rotation.y = (l.yawUp + (i ? Math.PI : 0)) + (i ? -1 : 1) * l.phase / l.g; });
          // carriers
          const near = Math.hypot(P.pos.x - (l.A.x + l.B.x) / 2, P.pos.z - (l.A.z + l.B.z) / 2) < l.L / 2 + 400;
          l.carriers.forEach((c, i) => {
            l.path(c.d, prevOut); const vOld = c.v;
            c.v = l.speedAt(prevOut.dist); c.d = (c.d + c.v * dt) % l.LOOP;
            l.path(c.d, out);
            // pendulum: deceleration/acceleration pitches the carrier, crosswind + sheave trains rock it
            const acc2 = (c.v - vOld) / Math.max(dt, 1e-4), Lh = l.D.hang, w2 = 9.81 / Lh;
            c.pw += (-w2 * c.pitch - 1.1 * c.pw - acc2 / Lh) * dt; c.pitch += c.pw * dt;
            const wind = 0.035 * Math.sin(now * 0.37 + i * 1.7) + 0.02 * Math.sin(now * 1.3 + i) * Math.sin(now * 0.21);
            c.rw += (-w2 * (c.roll - (out.up === null ? 0 : wind)) - 0.9 * c.rw) * dt; c.roll += c.rw * dt;
            if (out.up !== null) for (const t of l.towers) if ((c.lastS - t.s) * (out.s - t.s) < 0) { c.pw += (out.up ? -0.22 : 0.22); c.rw += (Math.random() - 0.5) * 0.12; if (Math.hypot(out.p.x - P.pos.x, out.p.z - P.pos.z) < 70) clickQ.push(Math.hypot(out.p.x - P.pos.x, out.p.y - P.pos.y, out.p.z - P.pos.z)); }
            c.lastS = out.up === null ? -1 : out.s;
            c.bubble = damp(c.bubble, (c.hold || out.dist > l.TL + 4) ? 1 : 0, c.fast ? 3.4 : 1.2, dt); // hoods come down on the line, go up in the station
            c.yaw = out.yaw; c.pos = c.pos || new THREE.Vector3(); c.pos.copy(out.p);
            if (!near) return;
            e1.set(c.pitch, out.yaw, c.roll); qq.setFromEuler(e1); M.compose(out.p, qq, one);
            for (const pt of l.parts) {
              if (pt.tag === "bubble") { Mq.copy(M).multiply(Mb1.makeTranslation(0, -2.0, -0.5)).multiply(Mb2.makeRotationX(-(1 - c.bubble) * 1.35)).multiply(Mb3); pt.im.setMatrixAt(i, Mq); }
              else if (pt.tag === "doorA" || pt.tag === "doorB") { Mq.copy(M).multiply(Mb1.makeTranslation(0, 0, (pt.tag === "doorA" ? -1 : 1) * (1 - c.bubble) * 0.8)); pt.im.setMatrixAt(i, Mq); }
              else if (pt.tag === "bar") { const pv2 = pt.pivot; Mq.copy(M).multiply(Mb1.makeTranslation(pv2[0], pv2[1], pv2[2])).multiply(Mb2.makeRotationX(-(1 - c.bubble) * 1.25)).multiply(Mb4.makeTranslation(-pv2[0], -pv2[1], -pv2[2])); pt.im.setMatrixAt(i, Mq); }
              else pt.im.setMatrixAt(i, M);
            }
          });
          if (near) for (const pt of l.parts) pt.im.instanceMatrix.needsUpdate = true;
          // gates swing open as a chair/cabin arrives at the load line
          const arriving = l.carriers.some((c) => c.d > l.loadD - 5 && c.d < l.loadD + 1.5);
          for (const gt of l.gates) gt.pv.rotation.z = damp(gt.pv.rotation.z, arriving ? gt.k * 1.45 : 0, 4, dt);
          if (l.plaza) plazaUpdate(l, dt);
        }
        acc += dt; if (acc < 1 / 30) return; const st2 = acc; acc = 0;
        allW.forEach((w, i) => { const a = (w.l.phase / 0.22) * (w.sd > 0 ? 1 : -1); e1.set(a, w.yaw, 0); qq.setFromEuler(e1); pp.set(w.x, w.y, w.z); M.compose(pp, qq, one); wheelIM.setMatrixAt(i, M); linerIM.setMatrixAt(i, M); });
        allT.forEach((t, i) => { t.a += (t.l.speedAt(Math.min(t.d, Math.abs(t.l.LOOP - t.d), Math.abs(t.l.L - t.d))) / 0.19) * st2; e1.set(t.a, t.yaw, 0); qq.setFromEuler(e1); M.compose(t.p, qq, one); tireIM.setMatrixAt(i, M); });
        wheelIM.instanceMatrix.needsUpdate = linerIM.instanceMatrix.needsUpdate = tireIM.instanceMatrix.needsUpdate = true;
        liftAudio(st2);
      };
      // ---- Web Audio: positional gear hum at the terminals + metallic click-clack as carriers roll over the sheaves ----
      const liftAudio = () => {
        const ctx = audio.ctx; if (!ctx) { clickQ = []; return; }
        for (const l of lifts) for (const h of l.hum) {
          if (!h.node) { const o = ctx.createOscillator(), o2 = ctx.createOscillator(), lp = ctx.createBiquadFilter(), gn = ctx.createGain(); o.type = "sawtooth"; o.frequency.value = 48 + l.li * 3; o2.type = "triangle"; o2.frequency.value = 96 + l.li * 5; lp.type = "lowpass"; lp.frequency.value = 220; gn.gain.value = 0; o.connect(lp); o2.connect(lp); lp.connect(gn).connect(ctx.destination); o.start(); o2.start(); h.node = gn; }
          const d = h.p.distanceTo(P.pos); h.node.gain.setTargetAtTime(0.09 / (1 + (d * d) / 120), ctx.currentTime, 0.3);
        }
        for (const dist of clickQ.slice(0, 4)) {
          const t = ctx.currentTime, amp = 0.25 / (1 + (dist * dist) / 200);
          for (let k = 0; k < 2; k++) { const b = ctx.createBufferSource(), f2 = ctx.createBiquadFilter(), gg = ctx.createGain(); const buf = ctx.createBuffer(1, 900, ctx.sampleRate), dd = buf.getChannelData(0); for (let i = 0; i < 900; i++) dd[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / 900, 5); b.buffer = buf; f2.type = "bandpass"; f2.frequency.value = 2200 + k * 900; f2.Q.value = 6; gg.gain.value = amp; b.connect(f2).connect(gg).connect(ctx.destination); b.start(t + k * 0.11); }
        }
        clickQ = [];
      };
      // ---- riding ----
      const nearLoad = (R = 6.5) => { if (P.riding) return null; for (const l of lifts) if (Math.hypot(P.pos.x - l.loadPt.x, P.pos.z - l.loadPt.z) < R && Math.abs(P.pos.y - l.loadPt.y) < 3.2) return l; return null; };
      let boardDwell = 0, boardCool = 0;
      const autoBoard = (dt) => { // skiing or walking into the loading zone is enough: a short dwell picks you up
        boardCool -= dt;
        if (P.riding || P.inside || boardCool > 0 || P.airborne) { boardDwell = 0; return; }
        const l = nearLoad(3.4), spd = Math.hypot(P.vel.x, P.vel.z);
        if (l && (P.onFoot || spd < 8)) { boardDwell += dt; if (boardDwell > 0.4) { boardDwell = 0; board(l); } } else boardDwell = 0;
      };
      const hopOff = () => { // instant exit: allowed while the chair is low (stations + gentle sections)
        const r = P.riding; if (!r) return false;
        const gy = sampleHeight(P.pos.x, P.pos.z), clr = P.pos.y + 1.2 - gy;
        if (clr > 7.5) { popup("Too high to jump", "Stay seated: you can hop off near the stations or low sections (E)", "#ffb86b"); return true; }
        P.pos.y = gy; P.riding = null; P.onFoot = r.wasFoot; P.airborne = false; boardCool = 4; r.c.hold = false; r.c.fast = false;
        P.vel.set(0, 0, 0); popup("Hopped off", clr > 2.5 ? "Soft landing" : "Easy exit", "#ffffff");
        return true;
      };
      const board = (l) => {
        let best = null, bd = 1e9;
        for (const c of l.carriers) { const ahead = (l.loadD - c.d + l.LOOP) % l.LOOP; if (ahead < bd) { bd = ahead; best = c; } }
        best.hold = true; best.fast = false; // the bar comes down / the doors close behind you
        P.riding = { l, c: best, seat: l.D.kind === "gondola" ? new THREE.Vector3(0.45, -2.42, -0.68) : new THREE.Vector3(-0.28, -1.84, 0.16), wasFoot: P.onFoot, t0: performance.now(), fromP: camera.position.clone(), fromQ: camera.quaternion.clone() };
        P.vel.set(0, 0, 0); P.airborne = false; P.yaw = 0; P.lookPitch = -0.12; P.camPitch = -0.12;
        popup(`Riding the ${l.D.name}`, "Drag / click + mouse to look around · unloads automatically at the top", "#ffffff");
      };
      const camQ = new THREE.Quaternion(), camE = new THREE.Euler(0, 0, 0, "YXZ"), seatW = new THREE.Vector3();
      // where the unloading ramp meets the nearest connected groomer: landing point + glide heading (cached per lift)
      const exitInfo = (l) => {
        if (l._exit) return l._exit;
        const off = l.lat.clone().multiplyScalar(l.g + 2.2), pnt = l.path(l.unloadD, { p: new THREE.Vector3() }).p.clone().add(off);
        let gx = l.u.x, gz = l.u.z, bd = 1e9;
        for (const ru of RUNS) { const q0 = ru.pts[0], d0 = Math.hypot(q0[0] - pnt.x, q0[1] - pnt.z); if (d0 < 120 && d0 < bd && ru.groomed) { const q1 = ru.pts[Math.min(2, ru.pts.length - 1)]; const dx = q1[0] - pnt.x, dz = q1[1] - pnt.z, dl = Math.hypot(dx, dz) || 1; bd = d0; gx = dx / dl; gz = dz / dl; } }
        const gy = sampleHeight(pnt.x, pnt.z), dk = sampleHeight(l.B.x, l.B.z) + 0.05, hang = dk - gy > 1.5; // a station perched on a ledge: unload onto the deck level, then drop naturally under gravity
        return (l._exit = { pnt: new THREE.Vector3(pnt.x, hang ? dk : gy, pnt.z), gx, gz, hang });
      };
      const UNLOAD_T = 1.5, ease01 = (t) => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); };
      const finishUnload = (r) => { // released onto the ramp at ~6 mph: the pose, position and heading already match the normal on-snow view, so nothing snaps
        const ex = exitInfo(r.l);
        r.c.hold = false; r.c.fast = false;
        P.pos.copy(ex.pnt); P.riding = null; P.onFoot = r.wasFoot; P.airborne = !!ex.hang; P.vel.set(0, 0, 0); boardCool = 5;
        P.yaw = Math.atan2(-ex.gx, -ex.gz); P.lookPitch = -0.05; P.camPitch = -0.1;
        if (!r.wasFoot) P.vel.set(ex.gx * 2.7, 0, ex.gz * 2.7); // ~6 mph
        popup("Unload", r.wasFoot ? "Walk off the ramp" : "Gliding off the ramp to the trailhead", "#ffffff");
      };
      const unloadNow = (r) => {
        const l = r.l, c = r.c; c.hold = false; c.fast = false;
        const off = l.lat.clone().multiplyScalar(l.g + 2.2), pnt = l.path(Math.max(c.d, l.unloadD), { p: new THREE.Vector3() }).p.clone().add(off);
        P.pos.set(pnt.x, sampleHeight(pnt.x, pnt.z), pnt.z); P.riding = null; P.onFoot = r.wasFoot; P.vel.set(0, 0, 0); boardCool = 5;
        let gx = l.u.x, gz = l.u.z, bd = 1e9;
        for (const ru of RUNS) { const q0 = ru.pts[0], d0 = Math.hypot(q0[0] - pnt.x, q0[1] - pnt.z); if (d0 < 120 && d0 < bd && ru.groomed) { const q1 = ru.pts[Math.min(2, ru.pts.length - 1)]; const dx = q1[0] - pnt.x, dz = q1[1] - pnt.z, dl = Math.hypot(dx, dz) || 1; bd = d0; gx = dx / dl; gz = dz / dl; } }
        P.yaw = Math.atan2(-gx, -gz); P.lookPitch = -0.05; P.camPitch = -0.1;
        if (!r.wasFoot) P.vel.set(gx * 2.3, 0, gz * 2.3);
        popup("Unload", r.wasFoot ? "Walk off the ramp" : "Ski off the ramp, gliding to the trailhead", "#ffffff");
      };
      const skipToTop = () => { const r = P.riding; if (!r) return false; unloadNow(r); return true; };
      const rideUpdate = (dt = 1 / 60) => { // keep the player on the chair; staged unload at the top
        const r = P.riding; if (!r) return false;
        const c = r.c, l = r.l;
        if (!r.un && c.d >= l.unloadD - 8 && c.d < l.L + 2) { // ~8 m before the top bullwheel: safety bar swings up / cabin doors slide open, latch click
          r.un = { st: 0, t: 0 }; c.hold = false; c.fast = true; latchSnd(c.pos);
          popup(l.D.kind === "gondola" ? "Doors opening" : "Bar up", "Skis down: get ready to unload", "#ffffff");
        }
        if (r.un && r.un.st === 0 && c.d >= l.unloadD) { r.un.st = 1; r.un.t = 0; scrapeSnd(0.16, 1.5); } // skis touch the snowy unloading ramp
        if (r.un && r.un.st === 1) { r.un.t += dt; if (r.un.t >= UNLOAD_T) { finishUnload(r); return false; } }
        if (!r.un && c.d >= l.unloadD && c.d < l.L + 2) { unloadNow(r); return false; }
        if (false) {
          const off = l.lat.clone().multiplyScalar(l.g + 2.2), pnt = l.path(c.d, { p: new THREE.Vector3() }).p.clone().add(off);
          P.pos.set(pnt.x, sampleHeight(pnt.x, pnt.z), pnt.z); P.riding = null; P.onFoot = r.wasFoot; P.vel.set(0, 0, 0); boardCool = 5;
          // the gate lifts you off the chair and you glide (about 5 mph) down the exit ramp toward the nearest connected trailhead
          let gx = l.u.x, gz = l.u.z, bd = 1e9;
          for (const ru of RUNS) { const q0 = ru.pts[0], d0 = Math.hypot(q0[0] - pnt.x, q0[1] - pnt.z); if (d0 < 120 && d0 < bd && ru.groomed) { const q1 = ru.pts[Math.min(2, ru.pts.length - 1)]; const dx = q1[0] - pnt.x, dz = q1[1] - pnt.z, dl = Math.hypot(dx, dz) || 1; bd = d0; gx = dx / dl; gz = dz / dl; } }
          P.yaw = Math.atan2(-gx, -gz); P.lookPitch = -0.05; P.camPitch = -0.1;
          if (!r.wasFoot) { P.vel.set(gx * 2.3, 0, gz * 2.3); P.exitGlide = 2.2; }
          popup("Unload", r.wasFoot ? "Walk off the ramp" : "Ski off the ramp, gliding to the trailhead", "#ffffff");
          return false;
        }
        e1.set(c.pitch, c.yaw, c.roll); qq.setFromEuler(e1);
        seatW.copy(r.seat).applyQuaternion(qq).add(c.pos);
        P.pos.set(seatW.x, seatW.y - 1.2, seatW.z);
        if (r.un && r.un.st === 1) { const e = ease01(r.un.t / UNLOAD_T), ex = exitInfo(l); P.pos.set(lerp(seatW.x, ex.pnt.x, e), lerp(seatW.y - 1.2, ex.pnt.y, e), lerp(seatW.z, ex.pnt.z, e)); }
        return true;
      };
      const _sq = new THREE.Quaternion(), _stq = new THREE.Quaternion(), _stE = new THREE.Euler(0, 0, 0, "YXZ"), _sp = new THREE.Vector3(), _stp = new THREE.Vector3();
      const rigState = () => { const r = P.riding; if (!r) return null; const e = r.un && r.un.st === 1 ? ease01(r.un.t / UNLOAD_T) : 0; return { k: 1 - e, e, barUp: !!r.un }; };
      const applyCamera = () => {
        const r = P.riding; if (!r) return false;
        const c = r.c;
        e1.set(c.pitch, c.yaw, c.roll); qq.setFromEuler(e1);
        seatW.copy(r.seat).applyQuaternion(qq).add(c.pos);
        camera.position.copy(seatW);
        camE.set(P.lookPitch, Math.PI + P.yaw, 0); camQ.setFromEuler(camE); // look around relative to the seat
        camera.quaternion.copy(qq).multiply(camQ);
        if (r.un && r.un.st === 1) { // zero-snap stand-up: eye eases from the chair seat down onto the ramp and turns toward the glide heading
          const ex = exitInfo(r.l), e = ease01(r.un.t / UNLOAD_T);
          _sp.copy(camera.position); _sq.copy(camera.quaternion);
          _stp.set(ex.pnt.x, ex.pnt.y + (r.wasFoot ? 1.74 : 1.68) - 0.05 * Math.sin(Math.PI * Math.min(1, r.un.t / 0.55)) * (1 - e), ex.pnt.z);
          _stq.setFromEuler(_stE.set(-0.1, Math.atan2(-ex.gx, -ex.gz), 0));
          camera.position.lerpVectors(_sp, _stp, e); camera.quaternion.slerpQuaternions(_sq, _stq, e);
          return true;
        }
        const k = clamp((performance.now() - r.t0) / 700, 0, 1);
        if (k < 1) { const ek = 1 - Math.pow(1 - k, 3); camera.position.lerpVectors(r.fromP, seatW, ek); camera.quaternion.slerpQuaternions(r.fromQ, camera.quaternion.clone(), ek); } // carried up onto the chair, no snap
        return true;
      };
      const _spo = { p: new THREE.Vector3() };
      const syncPhase = (li, hp) => { // multiplayer: line the chairs up with the room host's (chairs are identical, so only the phase modulo the chair gap matters)
        const l = lifts[li]; if (!l || (P.riding && P.riding.l === l)) return false;
        const gap = l.gapT, v = l.D.v; let dt = (((hp - l.phase) / v) % gap + gap) % gap;
        if (dt < 0.35 || dt > gap - 0.35) return false;
        for (let t = 0; t < dt; t += 0.1) { const h2 = Math.min(0.1, dt - t); for (const c of l.carriers) { l.path(c.d, _spo); c.v = l.speedAt(_spo.dist); c.d = (c.d + c.v * h2) % l.LOOP; } }
        return true;
      };
      return { lifts, update, nearLoad, board, rideUpdate, applyCamera, autoBoard, hopOff, skipToTop, exitInfo, rigState, syncPhase };
    })();

    const patrolMat = plain(0xc8102e, 0.6), whiteM = plain(0xf2f2f2, 0.6), bambooMat = plain(0xd8b46a, 0.6), orangeM = plain(0xff6a00, 0.5), snowcatRed = plain(0xd0181e, 0.35, 0.3);
    /* =================== Expert chutes: patrol gates, closure ropes, bamboo, cornices, cliff boulders =================== */
    {
      const rng = mulberry32(9137);
      const wood = new THREE.MeshStandardMaterial({ color: 0x4a2f1a, roughness: 0.85 }), darkM = new THREE.MeshStandardMaterial({ color: 0x1a1c1f, roughness: 0.6, metalness: 0.3 });
      const bamM = new THREE.MeshStandardMaterial({ color: 0xcfae5f, roughness: 0.6 }), orM = new THREE.MeshStandardMaterial({ color: 0xff6a00, roughness: 0.55 });
      const snowM = new THREE.MeshStandardMaterial({ color: 0xf4f8ff, roughness: 0.95 }), rockM = new THREE.MeshStandardMaterial({ color: 0x555a60, roughness: 0.95, flatShading: true });
      const sign = (w, h, draw, extra = {}) => { const c = makeCanvas(w, h), g = c.getContext("2d"); draw(g, w, h); return new THREE.MeshStandardMaterial({ map: tex(c, true), roughness: 0.6, ...extra }); };
      const stripes = (g, x, y, w, h) => { g.save(); g.beginPath(); g.rect(x, y, w, h); g.clip(); g.fillStyle = "#f2c200"; g.fillRect(x, y, w, h); g.fillStyle = "#111"; for (let k = -h; k < w + h; k += 44) { g.beginPath(); g.moveTo(x + k, y + h); g.lineTo(x + k + 22, y + h); g.lineTo(x + k + 22 + h, y); g.lineTo(x + k + h, y); g.fill(); } g.restore(); };
      const diamond = (g, cx, cy, r) => { g.fillStyle = "#0b0b0b"; g.beginPath(); g.moveTo(cx, cy - r); g.lineTo(cx + r, cy); g.lineTo(cx, cy + r); g.lineTo(cx - r, cy); g.closePath(); g.fill(); };
      const add = (geo, mat, x, y, z, rx = 0, ry = 0, rz = 0, sx = 1, sy = 1, sz = 1) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.rotation.set(rx, ry, rz); m.scale.set(sx, sy, sz); m.castShadow = true; scene.add(m); return m; };
      const box = new THREE.BoxGeometry(1, 1, 1), cyl = new THREE.CylinderGeometry(1, 1, 1, 8);
      const bamboo = [], ropes = [], boulders = [];
      const post = (x, z, h) => { const y = sampleHeight(x, z); add(box, wood, x, y + h / 2, z, 0, 0, 0, 0.32, h, 0.32); return y; };
      CHUTES.forEach((c, ci) => {
        const dx = c.dx, dz = c.dz, ax = dz, az = -dx; // lateral axis (matches macroHeight's l)
        const at = (s, l) => [c.tx + dx * s + ax * l, c.tz + dz * s + az * l];
        const ang = Math.atan2(dx, dz);
        // ---- timber Ski Patrol expert gate on the catwalk side of the entrance ----
        const gs = -11, gw = c.w + 5.5; // gate sits north of the cornice lip, spanning the mouth
        const [lx0, lz0] = at(gs, -gw), [lx1, lz1] = at(gs, gw), [mx, mz] = at(gs, 0);
        const h = 4.3, yL = post(lx0, lz0, h), yR = post(lx1, lz1, h), yM = (yL + yR) / 2;
        const beam = add(box, wood, mx, yM + h - 0.2, mz, 0, ang, 0, gw * 2 + 0.7, 0.34, 0.34);
        add(box, wood, mx, yM + h - 1.1, mz, 0, ang, 0, gw * 2 + 0.3, 0.16, 0.2);
        // name board (both faces) + black-diamond / warning plates
        const nameM = sign(1024, 256, (g, w, hh) => { g.fillStyle = "#17191c"; g.fillRect(0, 0, w, hh); g.fillStyle = "#f2c200"; g.fillRect(0, 0, w, 16); g.fillRect(0, hh - 16, w, 16); diamond(g, 120, 128, 70); diamond(g, 218, 128, 70); g.fillStyle = "#fff"; g.textAlign = "left"; g.textBaseline = "middle"; g.font = "bold 74px Helvetica, Arial, sans-serif"; let fs = 74; while (g.measureText(c.name.toUpperCase()).width > w - 330 && fs > 30) { fs -= 4; g.font = `bold ${fs}px Helvetica, Arial, sans-serif`; } g.fillText(c.name.toUpperCase(), 310, 112); g.fillStyle = "#f2c200"; g.font = "bold 40px Helvetica, Arial, sans-serif"; g.fillText("DOUBLE BLACK · EXPERTS ONLY", 310, 182); });
        for (const fl of [0, Math.PI]) { const p = new THREE.Mesh(new THREE.PlaneGeometry(5.2, 1.3), nameM); p.position.set(mx + Math.sin(ang + fl) * 0.2, yM + h - 1.05 + 0.0, mz + Math.cos(ang + fl) * 0.2); p.position.y = yM + h - 1.1 - 0.62; p.rotation.y = ang + fl; scene.add(p); }
        const warnM = sign(512, 640, (g, w, hh) => { g.fillStyle = "#f2c200"; g.fillRect(0, 0, w, hh); stripes(g, 0, 0, w, 70); stripes(g, 0, hh - 70, w, 70); g.fillStyle = "#111"; g.textAlign = "center"; g.font = "bold 78px Helvetica, Arial, sans-serif"; g.fillText("STOP", w / 2, 170); g.font = "bold 44px Helvetica, Arial, sans-serif"; ["EXTREME TERRAIN", "CLIFFS · CORNICES", "AVALANCHE AREA", "CHECK BEACON", "NO PATROL CONTROL", "ENTER AT OWN RISK"].forEach((t, i) => g.fillText(t, w / 2, 250 + i * 58)); });
        for (const fl of [0, Math.PI]) { const [px, pz] = at(gs, -gw + 1.7); const p = new THREE.Mesh(new THREE.PlaneGeometry(1.5, 1.9), warnM); p.position.set(px + Math.sin(ang + fl) * 0.2, sampleHeight(px, pz) + 2.0, pz + Math.cos(ang + fl) * 0.2); p.rotation.y = ang + fl; scene.add(p); const sg = sampleHeight(px, pz); add(cyl, darkM, px, sg + 1.0, pz, 0, 0, 0, 0.05, 2.0, 0.05); }
        // avalanche-beacon checker post: little green LED
        { const [bx, bz] = at(gs - 1.5, gw + 2.4), by = sampleHeight(bx, bz); add(box, wood, bx, by + 0.7, bz, 0, 0, 0, 0.18, 1.4, 0.18); add(box, darkM, bx, by + 1.55, bz, 0, ang, 0, 0.42, 0.5, 0.2); add(new THREE.SphereGeometry(0.06, 8, 6), new THREE.MeshStandardMaterial({ color: 0x22ff55, emissive: 0x22ff55, emissiveIntensity: 2.5 }), bx - Math.sin(ang) * 0.12, by + 1.62, bz - Math.cos(ang) * 0.12);
          const bs = sign(256, 128, (g, w, hh) => { g.fillStyle = "#0e3a1f"; g.fillRect(0, 0, w, hh); g.fillStyle = "#fff"; g.textAlign = "center"; g.font = "bold 30px Helvetica, Arial, sans-serif"; g.fillText("BEACON", w / 2, 50); g.fillText("CHECK", w / 2, 90); }); const q = new THREE.Mesh(new THREE.PlaneGeometry(0.7, 0.35), bs); q.position.set(bx + Math.sin(ang) * 0.12, by + 1.15, bz + Math.cos(ang) * 0.12); q.rotation.y = ang; scene.add(q); }
        // ---- orange closure rope + bamboo boundary poles along both edges of the couloir ----
        for (const sd of [-1, 1]) {
          let prev = null;
          for (let s = gs - 2; s < Math.min(c.L * 0.8, 120); s += 7) {
            const wl = sd * (c.w + 4 + 5 * smoothstep(0, 80, Math.max(s, 0)));
            const [x, z] = at(s, wl), y = sampleHeight(x, z);
            bamboo.push([x, y, z, 2.1 + rng() * 0.6, (rng() - 0.5) * 0.12, rng() * 6]);
            if (s < 70 && prev) ropes.push([prev[0], prev[1] + 1.6, prev[2], x, y + 1.6, z]);
            prev = [x, y, z];
          }
        }
        // ---- rocky crest boulders: half-buried, solid, with a wind-drift mound on the lee side (the cornice lips themselves live in the heightmap) ----
        for (let k = 0; k < 70; k++) {
          const s = -50 + rng() * (c.L * 0.8 + 50), sd = rng() < 0.5 ? -1 : 1, l = sd * (c.w + 4 + rng() * 22), [x, z] = at(s, l), y = sampleHeight(x, z);
          if (catwalkNearest(x, z)[0] < CATWALK.hw + 7 || (Math.abs(l) < c.w + 6 && s > -2) || nearLift(x, z, 14) || PADS.some((p) => Math.hypot(x - p.x, z - p.z) < p.r + (p.blend || 0) + 10)) continue;
          const bs = 2.2 + rng() * 5.5;
          boulders.push([x, y - bs * 0.45, z, bs, rng() * 6, rng() * 6]);
          addObstacle({ x, z, y, h: bs * 0.9, r: bs * 0.95, rock: true });
          driftList.push({ x: x + WIND.x * bs * 0.9, z: z + WIND.z * bs * 0.9, a: bs * 1.5, b: bs * 0.32, c: bs * 0.9 });
        }
      });
      // ---- High Traverse: bamboo edging + avalanche control signs along the catwalk ----
      { const P = CATWALK.pts, tex2 = (t1, t2) => sign(512, 256, (g, w, h) => { g.fillStyle = "#f2c200"; g.fillRect(0, 0, w, h); stripes(g, 0, 0, w, 36); g.fillStyle = "#111"; g.textAlign = "center"; g.font = "bold 50px Helvetica, Arial, sans-serif"; g.fillText(t1, w / 2, 112); g.font = "bold 28px Helvetica, Arial, sans-serif"; t2.forEach((t, i) => g.fillText(t, w / 2, 160 + i * 36)); });
        const sMats = [tex2("HIGH TRAVERSE", ["EXPERT TERRAIN AHEAD", "NO STOPPING · KEEP MOVING"]), tex2("AVALANCHE CONTROL", ["ROUTES MAY CLOSE WITHOUT NOTICE", "OBEY ALL CLOSURES"]), tex2("CIRQUE TRAVERSE", ["CHUTE GATES AHEAD", "BEACON CHECK REQUIRED"])];
        let acc = 0, si = 0;
        for (let i = 0; i < P.length - 1; i++) { const ax = P[i][0], az = P[i][1], bx = P[i + 1][0], bz = P[i + 1][1], len = Math.hypot(bx - ax, bz - az), ux = (bx - ax) / len, uz = (bz - az) / len;
          for (let t = 0; t < len; t += 8) { const x = ax + ux * t, z = az + uz * t; for (const sd of [-1, 1]) { const px = x - uz * sd * (CATWALK.hw + 1.4), pz = z + ux * sd * (CATWALK.hw + 1.4); bamboo.push([px, sampleHeight(px, pz), pz, 2.2 + rng() * 0.5, (rng() - 0.5) * 0.1, rng() * 6]); }
            acc += 8; if (acc > 150 && si < 3) { acc = 0; const sx = x + uz * (CATWALK.hw + 1.8), sz = z - ux * (CATWALK.hw + 1.8), sy = sampleHeight(sx, sz), yaw = Math.atan2(-uz, ux) + Math.PI / 2; add(cyl, darkM, sx, sy + 1.2, sz, 0, 0, 0, 0.05, 2.4, 0.05); for (const fl of [0, Math.PI]) { const pl = new THREE.Mesh(new THREE.PlaneGeometry(1.6, 0.8), sMats[si % 3]); pl.position.set(sx, sy + 2.3, sz); pl.rotation.y = Math.atan2(ux, uz) + fl; scene.add(pl); } si++; } } } }
      // instanced bamboo / rope / cornices / rocks
      const mk = (geo, mat, n) => { const im = new THREE.InstancedMesh(geo, mat, Math.max(1, n)); im.castShadow = true; im.frustumCulled = false; scene.add(im); return im; };
      const M4 = new THREE.Matrix4(), Q = new THREE.Quaternion(), E = new THREE.Euler(), V = new THREE.Vector3(), S = new THREE.Vector3();
      const bIM = mk(new THREE.CylinderGeometry(0.03, 0.035, 1, 6), bamM, bamboo.length), fIM = mk(new THREE.PlaneGeometry(0.34, 0.22), orM, bamboo.length);
      orM.side = THREE.DoubleSide;
      bamboo.forEach(([x, y, z, h, tilt, r], i) => { E.set(tilt, r, tilt * 0.6); Q.setFromEuler(E); M4.compose(V.set(x, y + h / 2 - 0.1, z), Q, S.set(1, h, 1)); bIM.setMatrixAt(i, M4); E.set(0, r, 0); Q.setFromEuler(E); M4.compose(V.set(x + 0.17, y + h - 0.2, z), Q, S.set(1, 1, 1)); fIM.setMatrixAt(i, M4); });
      const rIM = mk(new THREE.CylinderGeometry(0.018, 0.018, 1, 5), orM, ropes.length), up = new THREE.Vector3(0, 1, 0), dv = new THREE.Vector3();
      ropes.forEach(([x0, y0, z0, x1, y1, z1], i) => { dv.set(x1 - x0, y1 - y0, z1 - z0); const len = dv.length(); Q.setFromUnitVectors(up, dv.normalize()); M4.compose(V.set((x0 + x1) / 2, (y0 + y1) / 2 - 0.05, (z0 + z1) / 2), Q, S.set(1, len, 1)); rIM.setMatrixAt(i, M4); });
      const rkIM = mk(mkRockGeo(2, 0.3, 5.3), rockMat, boulders.length);
      boulders.forEach(([x, y, z, sc, r1, r2], i) => { E.set(r1, r2, r1 * 0.5); Q.setFromEuler(E); M4.compose(V.set(x, y, z), Q, S.set(sc * 1.1, sc * 1.4, sc)); rkIM.setMatrixAt(i, M4); });
    }
    /* =================== Alpine ground cover: deadfall, brush, talus, sastrugi, patrol markers, wind drifts =================== */
    {
      const rng = mulberry32(5150);
      const tmpN = new THREE.Vector3(), q = new THREE.Quaternion(), e = new THREE.Euler(0, 0, 0, "YXZ"), pv = new THREE.Vector3(), sv = new THREE.Vector3(), cc = new THREE.Color();
      const offPiste = (x, z) => trailMaskAt(x, z) < 0.08 && !nearFeature(x, z, 3) && !inResort(x, z, 12) && !nearLift(x, z, 6) && !inCirque(x, z, -40) && !PADS.some((p) => Math.hypot(x - p.x, z - p.z) < p.r + 6);
      const windYaw = Math.atan2(-WIND.z, WIND.x);
      // ---- fallen snow-dusted deadfall logs lying across the slope near the trees ----
      {
        const logG = (() => {
          const r0 = mulberry32(8), main = new THREE.CylinderGeometry(0.15, 0.2, 3.4, 6, 1).rotateX(Math.PI / 2);
          const parts = [colorize(main, new THREE.Color(0.1, 0.065, 0.045), 1.3, r0)];
          for (let k = 0; k < 3; k++) { const L = 0.5 + r0() * 0.5, g = new THREE.CylinderGeometry(0.02, 0.05, L, 4).translate(0, L / 2, 0).rotateZ((r0() < 0.5 ? -1 : 1) * (0.9 + r0() * 0.4)).rotateY(r0() * 6).translate((r0() - 0.5) * 2.2, 0.1, 0); parts.push(colorize(g, new THREE.Color(0.16, 0.1, 0.07), 0.8, r0)); }
          return mergeGeometries(parts);
        })();
        const logs = [];
        for (const t of treeAll) {
          if (logs.length >= 3500) break;
          if (t.sp === 4 || rng() > 0.3) continue;
          const ang = rng() * 6.28, d = 2.5 + rng() * 4, x = t.x + Math.cos(ang) * d, z = t.z + Math.sin(ang) * d;
          if (!offPiste(x, z)) continue;
          const yaw = rng() * 3.14, dx = Math.sin(yaw) * 1.7, dz = Math.cos(yaw) * 1.7;
          const y0 = sampleHeight(x - dx, z - dz), y1 = sampleHeight(x + dx, z + dz);
          logs.push({ x, z, y: (y0 + y1) / 2 + 0.05, yaw, pitch: -Math.atan2(y1 - y0, 3.4), sc: 0.7 + rng() * 0.9 });
        }
        chunkedIM(logG, foliageMat, logs, (o, m) => { q.setFromEuler(e.set(o.pitch, o.yaw, 0)); m.compose(pv.set(o.x, o.y, o.z), q, sv.set(o.sc, o.sc, o.sc)); }, { cast: false, far: 500 });
      }
      // ---- avenue dressing: cut stumps, deadfall logs and wooden trail signs lining every run through the timber ----
      {
        const r0 = mulberry32(31), paint = (g, c) => { const n = g.attributes.position.count, a = new Float32Array(n * 3); for (let i = 0; i < n; i++) { a[i * 3] = c[0]; a[i * 3 + 1] = c[1]; a[i * 3 + 2] = c[2]; } g.setAttribute("color", new THREE.BufferAttribute(a, 3)); return g; };
        const stumpG = mergeGeometries([colorize(new THREE.CylinderGeometry(0.2, 0.3, 0.55, 8).translate(0, 0.27, 0), new THREE.Color(0.12, 0.075, 0.05), 0.5, r0), paint(new THREE.CylinderGeometry(0.19, 0.19, 0.04, 8).translate(0, 0.56, 0), [0.62, 0.46, 0.3]), paint(new THREE.SphereGeometry(0.2, 8, 3, 0, Math.PI * 2, 0, Math.PI / 2).scale(1, 0.5, 1).translate(0, 0.575, 0), [0.96, 0.98, 1])]);
        const logG2 = colorize(new THREE.CylinderGeometry(0.16, 0.2, 3, 6, 1).rotateX(Math.PI / 2), new THREE.Color(0.1, 0.065, 0.045), 1.3, r0);
        const signG = (col) => mergeGeometries([paint(new THREE.CylinderGeometry(0.06, 0.07, 2.3, 6).translate(0, 1.15, 0), [0.2, 0.12, 0.07]), paint(new THREE.BoxGeometry(1.0, 0.5, 0.07).translate(0, 2.1, 0), [0.62, 0.45, 0.28]), paint(new THREE.BoxGeometry(0.3, 0.3, 0.04).translate(-0.3, 2.1, 0.05), col), paint(new THREE.BoxGeometry(1.06, 0.1, 0.1).translate(0, 2.4, 0), [0.95, 0.97, 1])]);
        const signGs = { green: signG([0.1, 0.55, 0.22]), blue: signG([0.12, 0.34, 0.85]), black: signG([0.05, 0.05, 0.06]), dbl: signG([0.75, 0.06, 0.06]) };
        const stumps = [], elogs = [], signs = { green: [], blue: [], black: [], dbl: [] };
        const walkRun = (r, step, fn) => { let carry = 0; for (let q = 0; q < r.pts.length - 1; q++) { const a = r.pts[q], b = r.pts[q + 1], L = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, dx = (b[0] - a[0]) / L, dz = (b[1] - a[1]) / L; for (let d = carry; d < L; d += step()) { fn(a[0] + dx * d, a[1] + dz * d, dx, dz); carry = d + 0 - L; } carry = Math.max(0, carry + step() * 0); } };
        for (const r of RUNS) {
          if (r.kind === "bowl" || r.kind === "chute") continue;
          const edge = clamp(r.hw, 9, 14) + 2.5;
          let signDone = 0;
          walkRun(r, () => 3 + r0() * 7, (x, z, dx, dz) => {
            const side = r0() < 0.5 ? -1 : 1, off = Math.max(edge, r.hw + 1.2) + 0.8 + r0() * 3.5, px2 = x - dz * side * off, pz2 = z + dx * side * off;
            const y = sampleHeight(px2, pz2); if (eFt(y) > 9500 || trailMaskAt(px2, pz2) > 0.35 || inResort(px2, pz2, 12) || nearLift(px2, pz2, 6)) return;
            const roll = r0();
            if (roll < 0.5 && stumps.length < 2600) stumps.push({ x: px2, z: pz2, y: y - 0.05, s: 0.8 + r0() * 0.8, sy: 0.7 + r0() * 1.0 });
            else if (roll < 0.8 && elogs.length < 1500) { const yaw = Math.atan2(dx, dz) + (r0() - 0.5) * 1.4, ddx = Math.sin(yaw) * 1.5, ddz = Math.cos(yaw) * 1.5, y0 = sampleHeight(px2 - ddx, pz2 - ddz), y1 = sampleHeight(px2 + ddx, pz2 + ddz); elogs.push({ x: px2, z: pz2, y: (y0 + y1) / 2 + 0.1, yaw, pitch: -Math.atan2(y1 - y0, 3), sc: 0.7 + r0() * 0.9 }); }
          });
          if (r.groomed) walkRun(r, () => 170 + r0() * 60, (x, z, dx, dz) => {
            const off = Math.max(edge, r.hw + 1.2) + 1.2, px2 = x + dz * off, pz2 = z - dx * off, y = sampleHeight(px2, pz2); // right-hand edge, board turned toward the run
            if (eFt(y) > 9500 || trailMaskAt(px2, pz2) > 0.35 || inResort(px2, pz2, 12) || nearLift(px2, pz2, 6) || signDone > 6) return; signDone++;
            signs[r.diff].push({ x: px2, z: pz2, y: y - 0.1, yaw: Math.atan2(-dz, dx) });
          });
        }
        chunkedIM(stumpG, foliageMat, stumps, (o, m) => { q.setFromEuler(e.set(0, o.x * 7.3, 0)); m.compose(pv.set(o.x, o.y, o.z), q, sv.set(o.s, o.sy, o.s)); }, { cast: false, cell: 300, far: 450 });
        chunkedIM(logG2, foliageMat, elogs, (o, m) => { q.setFromEuler(e.set(o.pitch, o.yaw, 0)); m.compose(pv.set(o.x, o.y, o.z), q, sv.set(o.sc, o.sc, o.sc)); }, { cast: false, cell: 300, far: 450 });
        for (const k of Object.keys(signs)) if (signs[k].length) chunkedIM(signGs[k], foliageMat, signs[k], (o, m) => { q.setFromEuler(e.set(0, o.yaw, 0)); m.compose(pv.set(o.x, o.y, o.z), q, sv.set(1, 1, 1)); }, { cast: true, cell: 400 });
        window.__forest = { trees: treeAll.length, zone1: treeAll.filter((t) => t.ft > 10200).length, zone2: treeAll.filter((t) => t.ft > 9000 && t.ft <= 10200).length, zone3: treeAll.filter((t) => t.ft <= 9000).length, aspen: treeAll.filter((t) => t.sp === 3).length, krum: treeAll.filter((t) => t.sp === 4).length, stumps: stumps.length, logs: elogs.length, signs: Object.values(signs).reduce((n, a) => n + a.length, 0) };
      }
      // ---- brush and twigs poking through the snowpack ----
      {
        const r0 = mulberry32(21), parts = [];
        for (let k = 0; k < 9; k++) { const L = 0.45 + r0() * 0.7, g = new THREE.CylinderGeometry(0.006, 0.016, L, 4).translate(0, L / 2, 0).rotateZ((r0() - 0.5) * 1.1).rotateY(r0() * 6.3).translate((r0() - 0.5) * 0.25, -0.05, (r0() - 0.5) * 0.25); parts.push(colorize(g, new THREE.Color(0.2 + r0() * 0.08, 0.1 + r0() * 0.05, 0.07), 0.5, r0)); }
        const brushG = mergeGeometries(parts), brush = [];
        for (let a = 0; a < 40000 && brush.length < 7000; a++) {
          let x, z;
          if (rng() < 0.6 && treeAll.length) { const t = treeAll[Math.floor(rng() * treeAll.length)], an = rng() * 6.28, d = (t.sp === 4 ? 1.0 : 1.4) + rng() * 2.6; x = t.x + Math.cos(an) * d; z = t.z + Math.sin(an) * d; }
          else { x = (rng() * 2 - 1) * 1000; z = lerp(-760, 900, rng()); }
          if (!offPiste(x, z) || sampleNormal(x, z, tmpN).y < 0.6 || eFt(sampleHeight(x, z)) > 10100) continue;
          brush.push({ x, z, y: sampleHeight(x, z), yaw: rng() * 6.3, sc: 0.7 + rng() * 0.9 });
        }
        chunkedIM(brushG, foliageMat, brush, (o, m) => { q.setFromEuler(e.set(0, o.yaw, 0)); m.compose(pv.set(o.x, o.y, o.z), q, sv.set(o.sc, o.sc, o.sc)); }, { cast: false, cell: 300, far: 420 });
      }
      // ---- fractured granite talus / scree fans resting at the foot of the cliff bands ----
      const markers = [];
      {
        const talG = new THREE.IcosahedronGeometry(1, 0), tp = talG.attributes.position;
        for (let i = 0; i < tp.count; i++) { const k = 0.8 + 0.4 * hash2(Math.round(tp.getX(i) * 100), Math.round(tp.getY(i) * 100) * 7 + Math.round(tp.getZ(i) * 100), 9); tp.setXYZ(i, tp.getX(i) * k, tp.getY(i) * k * 0.7, tp.getZ(i) * k); }
        talG.computeVertexNormals();
        const tc = new Float32Array(tp.count * 3); for (let i = 0; i < tp.count; i++) { const sn = smoothstep(0.35, 0.8, talG.attributes.normal.getY(i)) * 0.8; tc[i * 3] = lerp(0.62, 1, sn); tc[i * 3 + 1] = lerp(0.6, 1, sn); tc[i * 3 + 2] = lerp(0.57, 1.02, sn); }
        talG.setAttribute("color", new THREE.BufferAttribute(tc, 3));
        const talMat = new THREE.MeshStandardMaterial({ map: rockT.map, bumpMap: rockT.bump, bumpScale: 3, roughnessMap: rockT.rough, roughness: 1, vertexColors: true, flatShading: true });
        const stones = []; let fans = 0;
        const dn = new THREE.Vector3();
        for (let a = 0; a < 120000 && stones.length < 3400 && fans < 260; a++) {
          const x = (rng() < 0.55 ? CIRQUE.cx + (rng() * 2 - 1) * 280 : (rng() * 2 - 1) * 1000), z = rng() < 0.55 ? CIRQUE.cz + (rng() * 2 - 1) * 280 : lerp(-1100, 700, rng());
          if (Math.abs(x) > 1100 || z < -1180) continue;
          sampleNormal(x, z, dn);
          if (dn.y < 0.62 || dn.y > 0.93) continue;
          const l = Math.hypot(dn.x, dn.z) || 1, ux = x - (dn.x / l) * 14, uz = z - (dn.z / l) * 14; // 14 m uphill
          if (sampleNormal(ux, uz, tmpN).y > 0.55) continue; // needs a steep wall right above
          if (!offPiste(x, z)) continue;
          fans++;
          const n = 7 + Math.floor(rng() * 10);
          for (let k = 0; k < n; k++) {
            const an = rng() * 6.28, d = rng() * rng() * 8, sx = x + Math.cos(an) * d + (dn.x / l) * d * 0.6, sz = z + Math.sin(an) * d + (dn.z / l) * d * 0.6;
            if (!offPiste(sx, sz)) continue;
            const sz0 = 0.22 + Math.pow(rng(), 3) * 1.15;
            const o = { x: sx, z: sz, y: sampleHeight(sx, sz) - sz0 * 0.25, s: sz0, rx: rng() * 3, ry: rng() * 6.3, rz: rng() * 3 };
            stones.push(o);
            if (sz0 > 0.55) addObstacle({ x: sx, z: sz, y: o.y, h: sz0 * 0.55, r: sz0 * 0.85, rock: true });
            if (sz0 > 0.7 && rng() < 0.5) driftList.push({ x: sx + WIND.x * sz0 * 1.2, z: sz + WIND.z * sz0 * 1.2, a: sz0 * 2.2, b: sz0 * 0.4, c: sz0 * 1.1 });
          }
          if (rng() < 0.45) markers.push([x - (dn.x / l) * 4, z - (dn.z / l) * 4]);
        }
        chunkedIM(talG, talMat, stones, (o, m) => { q.setFromEuler(e.set(o.rx, o.ry, o.rz)); m.compose(pv.set(o.x, o.y, o.z), q, sv.set(o.s * 1.2, o.s, o.s)); }, { cast: false, cell: 300, far: 420 });
      }
      // ---- sastrugi: wind-sculpted snow ripples on exposed upper slopes ----
      {
        const sG = new THREE.SphereGeometry(1, 8, 4);
        const sMat = new THREE.MeshStandardMaterial({ map: powder.map, bumpMap: powder.bump, bumpScale: 0.8, color: 0xe9f0fb, roughness: 0.85, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 });
        const rip = [];
        for (let a = 0; a < 6000 && rip.length < 2600; a++) {
          const x = (rng() * 2 - 1) * 900, z = lerp(-1120, -150, rng());
          if (!offPiste(x, z) || sampleNormal(x, z, tmpN).y < 0.78) continue;
          const exposed = smoothstep(-100, -700, z);
          if (rng() > 0.25 + 0.75 * exposed) continue;
          const n = 4 + Math.floor(rng() * 6), cw = windYaw + (rng() - 0.5) * 0.3;
          for (let k = 0; k < n; k++) {
            const px = x + (rng() - 0.5) * 6, pz = z + (rng() - 0.5) * 6;
            if (!offPiste(px, pz)) continue;
            rip.push({ x: px, z: pz, y: sampleHeight(px, pz) - 0.01, yaw: cw + (rng() - 0.5) * 0.18, len: 0.8 + rng() * 1.6, h: 0.045 + rng() * 0.05, w: 0.13 + rng() * 0.12 });
          }
        }
        chunkedIM(sG, sMat, rip, (o, m) => { q.setFromEuler(e.set(0, o.yaw, 0)); m.compose(pv.set(o.x, o.y, o.z), q, sv.set(o.len, o.h, o.w)); }, { cast: false, cell: 300, far: 420 });
      }
      // ---- ski-patrol bamboo hazard markers at talus fans and big boulders ----
      {
        for (let i = 0; i < 2000 && markers.length < 300; i++) { const x = (rng() * 2 - 1) * 900, z = lerp(-1100, 600, rng()); if (sampleNormal(x, z, tmpN).y < 0.65 && offPiste(x, z) && rng() < 0.02) markers.push([x, z]); }
        const poleG = new THREE.CylinderGeometry(0.028, 0.034, 1, 5).translate(0, 0.5, 0), flagG = new THREE.PlaneGeometry(0.32, 0.2).translate(0.16, 0, 0);
        const bam = new THREE.MeshStandardMaterial({ color: 0xcfae5f, roughness: 0.6 }), flg = new THREE.MeshStandardMaterial({ color: 0xff6a00, roughness: 0.55, side: THREE.DoubleSide });
        const items = [];
        for (const [mx, mz] of markers) for (let k = 0; k < 3; k++) { const x = mx + (k - 1) * 3.2 + (rng() - 0.5), z = mz + (rng() - 0.5) * 2; if (offPiste(x, z)) items.push({ x, z, y: sampleHeight(x, z), h: 2.0 + rng() * 0.7, tilt: (rng() - 0.5) * 0.12, r: rng() * 6 }); }
        const mkI = (geo, mat) => { const im = new THREE.InstancedMesh(geo, mat, Math.max(1, items.length)); im.frustumCulled = false; im.count = items.length; scene.add(im); return im; };
        const pI = mkI(poleG, bam), fI = mkI(flagG, flg), mm = new THREE.Matrix4();
        items.forEach((o, i) => { q.setFromEuler(e.set(o.tilt, o.r, o.tilt * 0.6)); mm.compose(pv.set(o.x, o.y - 0.1, o.z), q, sv.set(1, o.h, 1)); pI.setMatrixAt(i, mm); q.setFromEuler(e.set(0, o.r, 0)); mm.compose(pv.set(o.x, o.y + o.h - 0.35, o.z), q, sv.set(1, 1, 1)); fI.setMatrixAt(i, mm); });
      }
      // ---- wind drifts: sculpted teardrop snow mounds piled on the downwind side of boulders and trunks ----
      {
        const dG = new THREE.SphereGeometry(1, 14, 8), dp = dG.attributes.position;
        for (let i = 0; i < dp.count; i++) { const x = dp.getX(i), y = dp.getY(i), z = dp.getZ(i), t = Math.max(0, x), k = 1 - 0.65 * t; dp.setXYZ(i, x * (1 + 1.4 * t), Math.max(y, -0.2) * k, z * k); }
        dG.computeVertexNormals();
        const dMat = new THREE.MeshStandardMaterial({ map: powder.map, bumpMap: powder.bump, bumpScale: 1.0, color: 0xf3f7ff, roughness: 1 });
        chunkedIM(dG, dMat, [].filter((o) => sampleNormal(o.x, o.z, tmpN).y > 0.84 && trailMaskAt(o.x, o.z) < 0.02 && trailMaskAt(o.x + o.a, o.z) < 0.02 && trailMaskAt(o.x - o.a, o.z) < 0.02).map((o) => ({ x: o.x, z: o.z, a: Math.min(o.a, 4.2), b: Math.min(o.b, 1.0), c: Math.min(o.c, 2.4) })), (o, m) => { q.setFromEuler(e.set(0, windYaw, 0)); m.compose(pv.set(o.x, sampleHeight(o.x, o.z) - o.b * 0.25, o.z), q, sv.set(o.a, o.b, o.c)); }, { cast: false, cell: 300 });
      }
    }
    /* =================== Summit Observation & Warming Hut (walk-in espresso + hot cocoa bar) =================== */
    {
      const H = SUMMIT_HUT, gy = sampleHeight(H.x, H.z), f = frame(H.x, gy + 0.3, H.z, H.rot), W = 14, D = 9, Hh = 4.2;
      f.box(stoneMat, W + 0.6, 2.4, D + 0.6, 0, -1.2, 0, 0, 0, 0, 0x9a948a);
      f.box(plankMat, W - 0.4, 0.03, D - 0.4, 0, 0.015, 0);
      f.collider(0, 0, W / 2 + 0.3, D / 2 + 0.3, -2.4, 0);
      const st = { outMat: stoneMat, outTint: 0xb8b0a4, inMat: timberMat, inTint: 0xd8b890, t: 0.55, baseH: 0 };
      const pano = (c, w) => ({ c, w, holes: [{ s: 0.6, t: 3.6 }] });
      sWall(f, "x", D / 2, -W / 2, W / 2, Hh, [pano(-4.4, 3.4), { c: 0, w: 2.2, holes: [{ s: 0, t: 2.6, door: true }] }, pano(4.4, 3.4)], { ...st, n: -1 });
      sWall(f, "x", -D / 2, -W / 2, W / 2, Hh, [pano(-3.5, 4.4), pano(3.5, 4.4)], { ...st, n: 1 });
      sWall(f, "z", -W / 2, -D / 2 + 0.28, D / 2 - 0.28, Hh, [pano(0, 5)], { ...st, n: 1 });
      sWall(f, "z", W / 2, -D / 2 + 0.28, D / 2 - 0.28, Hh, [pano(1.2, 2.6)], { ...st, n: -1 });
      // low-pitched slate roof with deep snow load + a stone chimney
      const ridgeH = roofGable(f, W, D, Hh, 0.38, 1.4, stoneMat, true, undefined, 0xb8b0a4);
      for (let x = -W / 2 + 2; x < W / 2 - 1; x += 2.4) f.box(darkWoodMat, 0.3, 0.35, D - 0.4, x, Hh - 0.2, 0);
      f.box(stoneMat, 1.6, ridgeH - Hh + 4, 1.6, W / 2 - 2, Hh + (ridgeH - Hh + 4) / 2 - 1.5, -2.2, 0, 0, 0, 0xa8a094);
      // panoramic deck: railings, brass binoculars, altitude sign, anemometer, wind sock
      f.box(timberMat, W + 6, 0.12, 5, 0, -0.06, D / 2 + 2.8, 0, 0, 0, 0x9a7a5a);
      f.box(stoneMat, W + 6, 2.2, 5, 0, -1.25, D / 2 + 2.8, 0, 0, 0, 0x9a948a);
      f.collider(0, D / 2 + 2.8, W / 2 + 3, 2.5, -2.4, 0);
      archRail(f, -W / 2 - 2.9, D / 2 + 5.2, W / 2 + 2.9, D / 2 + 5.2); archRail(f, -W / 2 - 2.9, D / 2 + 0.4, -W / 2 - 2.9, D / 2 + 5.2); archRail(f, W / 2 + 2.9, D / 2 + 0.4, W / 2 + 2.9, D / 2 + 5.2);
      const brassM = plain(0xc9a04a, 0.25, 1);
      for (const bx of [-5, 0.5, 5.5]) { // coin-op brass binoculars on pedestals
        const b = f.sub(bx, 0, D / 2 + 4.6, 0);
        b.iget("cyl", cylGeo, steelMat, 0, 0.55, 0, 0, 0, 0, 0.07, 1.1, 0.07); b.iget("cyl", cylGeo, steelMat, 0, 0.04, 0, 0, 0, 0, 0.25, 0.08, 0.25);
        b.ibox(brassM, 0.32, 0.22, 0.2, 0, 1.25, 0); for (const sx of [-0.09, 0.09]) b.iget("cyl", cylGeo, brassM, sx, 1.27, 0.18, 0, Math.PI / 2, 0, 0.065, 0.32, 0.065);
        b.iget("cyl", cylGeo, plain(0x0a0a0a, 0.1), 0, 1.27, 0.35, 0, Math.PI / 2, 0, 0.05, 0.01, 0.05);
        b.collider(0, 0, 0.3, 0.3, -0.5, 1.4);
      }
      const sg = f.sub(-W / 2 - 1.8, 0, D / 2 + 2.6, 0.5);
      for (const sx of [-1.1, 1.1]) sg.geo(darkWoodMat, new THREE.CylinderGeometry(0.14, 0.16, 3.0, 10), sx, 1.5, 0);
      sg.box(timberMat, 2.8, 1.1, 0.14, 0, 2.3, 0, 0, 0, 0, 0x3a2414); label(sg, "11,500 FT", 0, 2.45, 0, 0, 2.5, 0.55, true, 0.16); label(sg, "Summit Hut", 0, 1.95, 0, 0, 2.2, 0.3, true, 0.16);
      sg.collider(0, 0, 1.4, 0.3, -0.5, 3);
      // spinning cup anemometer + wind vane on a mast
      const mast = f.world(W / 2 + 2.2, 0, -D / 2 + 1);
      f.iget("cyl", cylGeo, steelMat, W / 2 + 2.2, 3.5, -D / 2 + 1, 0, 0, 0, 0.06, 7, 0.06);
      const anemo = new THREE.Group(); anemo.position.set(mast.x, mast.y + 7.2, mast.z); scene.add(anemo);
      for (let k = 0; k < 3; k++) { const a = (k / 3) * Math.PI * 2, arm = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.015, 0.5, 6).rotateZ(Math.PI / 2), steelMat); arm.position.set(Math.cos(a) * 0.25, 0, Math.sin(a) * 0.25); arm.rotation.y = -a; anemo.add(arm); const cup = new THREE.Mesh(new THREE.SphereGeometry(0.09, 10, 6, 0, Math.PI * 2, 0, Math.PI / 2).rotateZ(Math.PI / 2), plain(0xe8e8e8, 0.4)); cup.position.set(Math.cos(a) * 0.5, 0, Math.sin(a) * 0.5); cup.rotation.y = -a; anemo.add(cup); }
      opsAnim.spinners.push({ g: anemo, rate: 6 });
      windSock(W / 2 + 2.2, 6.4, -D / 2 + 1, f);
      // interior: espresso + hot cocoa bar, stools, a stone stove, tall tables at the glass
      espressoBar(f, -2.0, -D / 2 + 0.3, 0, 4.6);
      pastryCase(f, -2.0, -D / 2 + 2.1, Math.PI, 3.6);
      label(f, "Hot Cocoa", 1.2, 3.1, -D / 2 + 0.31, 0, 1.6, 0.34, false, 0);
      label(f, "Espresso", -4.0, 3.1, -D / 2 + 0.31, 0, 1.6, 0.34, false, 0);
      for (let k = 0; k < 3; k++) f.iget("cyl", cylGeo, chromeMat, 2.6 + k * 0.5, 1.2, -D / 2 + 0.5, 0, 0, 0, 0.17, 0.42, 0.17); // cocoa urns
      for (const [x, z] of [[-4.6, 2.6], [-1.4, 3.0], [1.8, 2.6], [5.0, 1.0]]) highTable(f, x, z);
      fireplace(f, W / 2 - 0.3, -2.2, -Math.PI / 2, 2.6, Hh);
      for (const x of [-4, -0.5, 3]) pendant(f, x, Hh, 0, 1.4);
      addSpot(f, -1, 3, -1.5, 18, 10); addSpot(f, W / 2 - 1.5, 1.2, -2.2, 16, 9, 1);
      addZone(f, -W / 2, W / 2, -D / 2, D / 2, -0.5, Hh + 2);
      chimneys.push(f.world(W / 2 - 2, ridgeH + 2.6, -2.2));
      const inH = (lx, lz, yaw, pose, extra = {}) => { const w = f.world(lx, 0, lz); person({ x: w.x, z: w.z, y: f.y, yaw: H.rot + yaw, pose, ...extra }); };
      inH(-2.0, -D / 2 + 1.1, 0, "bar", { jacket: 0x7a1e22, hatKind: "hair" }); inH(-1.4 + 0.7, 3.0, -Math.PI / 2, "stool", { hipH: 0.84 }); inH(1.8, 3.3, Math.PI, "talk", { hatKind: "helmet" });
      const dk = (lx, lz, yaw, pose, extra = {}) => { const w = f.world(lx, 0, lz); person({ x: w.x, z: w.z, y: f.y, yaw: H.rot + yaw, pose, ...extra }); };
      dk(-5, D / 2 + 3.9, 0, "browse", { hatKind: "helmet" }); dk(3.2, D / 2 + 3.4, 0.4, "talk", { hatKind: "helmet" });
    }

    /* =================== Mid-mountain lodge: Wasatch dining hall + market servery =================== */
    const lodgeWoodMat = plain(0xffffff, 0.74);
    const trailMapMats = [0, 1, 2].map((v) => { // aged, folded Wasatch trail maps painted on canvas
      const cv = document.createElement("canvas"); cv.width = 512; cv.height = 360; const g = cv.getContext("2d"), r = mulberry32(5100 + v * 17);
      g.fillStyle = ["#e6d3a6", "#dccb9c", "#eadcb8"][v]; g.fillRect(0, 0, 512, 360);
      const vg = g.createRadialGradient(256, 180, 70, 256, 180, 340); vg.addColorStop(0, "rgba(255,240,200,0)"); vg.addColorStop(1, "rgba(120,78,30,0.5)"); g.fillStyle = vg; g.fillRect(0, 0, 512, 360);
      const peaks = [[110 + r() * 60, 130 + r() * 40], [260 + r() * 60, 190 + r() * 40], [400 + r() * 50, 120 + r() * 50]];
      g.lineWidth = 1; for (const [px, py] of peaks) for (let k = 1; k < 10; k++) { g.beginPath(); const ph = r() * 6; for (let i = 0; i <= 48; i++) { const a = (i / 48) * Math.PI * 2, rr = k * 15 * (1 + 0.22 * Math.sin(a * 3 + ph) + 0.12 * Math.sin(a * 5 + ph * 2)); const x = px + Math.cos(a) * rr * 1.25, y = py + Math.sin(a) * rr * 0.85; i ? g.lineTo(x, y) : g.moveTo(x, y); } g.strokeStyle = k % 4 === 0 ? "rgba(110,70,34,0.55)" : "rgba(120,84,44,0.28)"; g.stroke(); }
      const cols = ["#2f7a3a", "#2a5fa8", "#1b1b1b", "#b02a2a"];
      for (let t = 0; t < 14; t++) { const [px, py] = peaks[t % 3]; g.beginPath(); let x = px, y = py; g.moveTo(x, y); for (let s = 0; s < 6; s++) { x += (r() - 0.4) * 40; y += 14 + r() * 24; g.lineTo(x, y); } g.lineWidth = 2.2; g.strokeStyle = cols[t % 4]; g.stroke(); }
      g.setLineDash([6, 4]); g.lineWidth = 2; g.strokeStyle = "#222"; for (let t = 0; t < 3; t++) { g.beginPath(); g.moveTo(40 + t * 150, 330); g.lineTo(peaks[t][0], peaks[t][1] + 20); g.stroke(); } g.setLineDash([]);
      g.fillStyle = "rgba(60,36,14,0.9)"; g.font = "bold 30px Georgia, serif"; g.textAlign = "center"; g.fillText(["THE WASATCH FRONT", "ALTA · SNOWBIRD", "BRIGHTON · SOLITUDE"][v], 256, 44);
      g.font = "italic 15px Georgia, serif"; g.fillText(["Official Trail Map · Season of 1962", "Little Cottonwood Canyon · 1958", "Big Cottonwood Canyon · 1965"][v], 256, 66);
      g.strokeStyle = "rgba(70,44,18,0.85)"; g.lineWidth = 4; g.strokeRect(10, 10, 492, 340); g.lineWidth = 1; g.strokeRect(18, 18, 476, 324);
      g.fillStyle = "rgba(255,248,224,0.55)"; g.fillRect(28, 290, 150, 44); g.font = "11px Georgia, serif"; g.fillStyle = "#2a2018"; g.textAlign = "left";
      [["#2f7a3a", "Easiest"], ["#2a5fa8", "More Difficult"], ["#1b1b1b", "Most Difficult"]].forEach(([c, t], i) => { g.fillStyle = c; g.fillRect(34, 298 + i * 11, 18, 3); g.fillStyle = "#2a2018"; g.fillText(t, 58, 302 + i * 11); });
      g.fillStyle = "rgba(90,50,10,0.13)"; for (let s = 0; s < 6; s++) { g.beginPath(); g.arc(r() * 512, r() * 360, 14 + r() * 26, 0, 7); g.fill(); }
      g.strokeStyle = "rgba(80,50,20,0.28)"; g.lineWidth = 2; for (const x of [170, 341]) { g.beginPath(); g.moveTo(x, 0); g.lineTo(x, 360); g.stroke(); } g.beginPath(); g.moveTo(0, 180); g.lineTo(512, 180); g.stroke();
      const t = tex(cv, true); t.wrapS = t.wrapT = THREE.ClampToEdgeWrapping; return new THREE.MeshStandardMaterial({ map: t, roughness: 0.78 });
    });
    const buildServeryHall = (f, o, hw, hd, Hw) => {
      const steam = (lx, ly, lz, r = 0.2) => { const w = f.world(lx, ly, lz); steamPots.push({ x: w.x, y: w.y, z: w.z, r }); };
      const station = (lx, lz, kind, text, variant) => { const w = f.world(lx, 0, lz); stations.push({ x: w.x, y: w.y, z: w.z, kind, text, variant, r: 1.7 }); };
      const mapFrame = (x, y, z, ry, w, h, v) => { const nx = Math.sin(ry), nz = Math.cos(ry); f.ibox(darkWoodMat, w + 0.14, h + 0.14, 0.06, x + nx * 0.03, y, z + nz * 0.03, undefined, ry); f.iget("tmap" + v, paneGeo, trailMapMats[v], x + nx * 0.065, y, z + nz * 0.065, ry, 0, 0, w, h, 1, undefined, false); };
      // ---------- servery wing: tiled floor, timber-faced counter run, stainless tray rail ----------
      f.box(tilesMat, 19.6, 0.04, 4.95, 2.0, 0.04, -5.12, 0, 0, 0, 0xe8e0d0);
      const cx0 = -1.95, cl = 10.5;
      f.box(panelMat, cl, 0.92, 1.0, cx0, 0.46, -5.0, 0, 0, 0, 0xc8b090);
      f.box(darkWoodMat, cl + 0.1, 0.14, 1.04, cx0, 0.07, -5.0);
      f.box(stoneMat, cl + 0.12, 0.05, 1.12, cx0, 0.945, -5.0, 0, 0, 0, 0x2a2826);
      for (const dy of [0.9, 0.7]) f.ibox(chromeMat, 13.9, 0.035, 0.035, -0.25, dy, -4.2);
      for (let x = -7.0; x <= 6.6; x += 1.6) { f.ibox(chromeMat, 0.035, 0.035, 0.34, x, 0.9, -4.35); f.ibox(chromeMat, 0.035, 0.035, 0.34, x, 0.7, -4.35); f.ibox(chromeMat, 0.04, 0.82, 0.04, x, 0.41, -4.19); }
      for (let k = 0; k < 7; k++) f.ibox(paintMat, 0.42, 0.018, 0.32, -7.0 + k * 0.5, 0.936 + 0.0, -4.2, 0x3a2a1e);
      for (let k = 0; k < 9; k++) f.ibox(paintMat, 0.42, 0.018, 0.32, -7.0, 0.99 + k * 0.02, -4.9 + 0.0, 0x3a2a1e); // tray stack at the head of the line
      // header beam, hanging rods, heat lamps, menu boards
      f.box(darkWoodMat, 14.2, 0.26, 0.5, -0.25, 3.05, -5.0);
      for (const x of [-7.0, -3.5, 0, 3.5, 6.8]) f.iget("cyl", cylGeo, chromeMat, x, 5.15, -5.0, 0, 0, 0, 0.02, 4.0, 0.02, undefined, false);
      for (let x = -6.8; x <= 6.5; x += 0.8) {
        f.iget("cone", coneGeo, chromeMat, x, 2.86, -4.82, 0, 0, 0, 0.14, 0.16, 0.14, undefined, false);
        f.iget("sphere", sphereGeo, heaterMat, x, 2.76, -4.82, 0, 0, 0, 0.055, 0.055, 0.055, undefined, false);
      }
      for (const x of [-6.2, -3.2, -0.2, 2.8, 5.8]) { const w = f.world(x, 2.62, -4.82); addGlow(w.x, w.y, w.z, 1.5); }
      addSpot(f, -4.2, 2.5, -4.1, 20, 7); addSpot(f, 0.8, 2.5, -4.1, 20, 7); addSpot(f, 5.0, 2.5, -4.1, 18, 7);
      for (const [x, nm] of [[-5.45, "Soup & Chili"], [-1.95, "Wood-Fired Pizza"], [1.55, "Grill · Burgers"], [5.0, "Grab & Go"]]) { f.box(darkWoodMat, 3.1, 0.62, 0.06, x, 3.72, -5.0); label(f, nm, x, 3.72, -4.96, 0, 2.7, 0.4, false, 0); }
      // ---------- station 1: cast-iron soup & chili kettles ----------
      for (let k = 0; k < 4; k++) {
        const x = -6.65 + k * 0.95; f.ibox(chromeMat, 0.62, 0.14, 0.62, x, 1.04, -5.0);
        f.iget("cyl", cylGeo, ironMat, x, 1.27, -5.0, 0, 0, 0, 0.27, 0.32, 0.27);
        f.iget("cyl", cylGeo, paintMat, x, 1.44, -5.0, 0, 0, 0, 0.235, 0.012, 0.235, [0xa8431e, 0x8a2e18, 0xc8902a, 0x9a6a2a][k], false);
        f.iget("cyl", cylGeo, ironMat, x + 0.2, 1.47, -5.0, 0, 0, 0, 0.012, 0.3, 0.012, undefined, false); f.ibox(ironMat, 0.34, 0.025, 0.025, x + 0.13, 1.64, -5.0);
        steam(x, 1.5, -5.0, 0.18);
      }
      for (let k = 0; k < 8; k++) f.iget("cyl", cylGeo, ceramicMat, -3.95, 0.99 + k * 0.065, -4.72, 0, 0, 0, 0.1, 0.034, 0.1, undefined, false); // bread bowls
      station(-5.5, -3.7, "tray", "a bowl of green-chili stew", "chili");
      // staff-side prep: stainless shelving with stock pots
      f.box(chromeMat, 3.6, 0.9, 0.7, -5.4, 0.45, -7.2); for (const y of [1.45, 1.95]) f.ibox(chromeMat, 3.6, 0.04, 0.5, -5.4, y, -7.3);
      for (let k = 0; k < 5; k++) { f.iget("cyl", cylGeo, chromeMat, -6.8 + k * 0.7, 1.05, -7.2, 0, 0, 0, 0.2, 0.2, 0.2); f.iget("cyl", cylGeo, ironMat, -6.8 + k * 0.7, 1.62, -7.3, 0, 0, 0, 0.17, 0.2, 0.17); }
      // ---------- station 2: stacked-stone wood-fired pizza oven ----------
      const ox = -1.95, oz = -6.7;
      f.box(stoneMat, 3.0, 1.0, 1.8, ox, 0.5, oz, 0, 0, 0, 0xcfc6b6);
      f.box(stoneMat, 3.1, 0.12, 1.9, ox, 1.06, oz, 0, 0, 0, 0x9a9488);
      f.geo(stoneMat, new THREE.SphereGeometry(1, 20, 12, 0, Math.PI * 2, 0, Math.PI / 2).scale(1.4, 1.15, 0.9), ox, 1.12, oz);
      f.box(stoneMat, 0.9, Hw + 0.3, 0.9, ox, (Hw + 0.3) / 2, -7.1, 0, 0, 0, 0xcfc6b6); // flue stack to the rafters
      f.box(sootMat, 0.95, 0.62, 0.1, ox, 1.42, oz + 0.74); f.box(stoneMat, 1.25, 0.16, 0.22, ox, 1.8, oz + 0.74, 0, 0, 0, 0x8a8478);
      for (const sx of [-1, 1]) f.box(stoneMat, 0.16, 0.7, 0.22, ox + sx * 0.56, 1.4, oz + 0.74, 0, 0, 0, 0x8a8478);
      const fg = new THREE.Group(); fg.position.copy(f.world(ox, 1.18, oz + 0.55)); fg.scale.setScalar(0.42); const flames = [];
      for (let k = 0; k < 5; k++) { const m = new THREE.Mesh(fireGeo, fireMat); const a = (k / 5) * Math.PI * 2; m.position.set(Math.cos(a) * 0.3 * (k ? 1 : 0), 0, Math.sin(a) * 0.3 * (k ? 1 : 0)); fg.add(m); flames.push(m); }
      scene.add(fg); { const gw = f.world(ox, 1.5, oz + 0.8); firepits.push({ flames, glow: addGlow(gw.x, gw.y, gw.z, 2.6), phase: rnd() * 10, pos: gw }); }
      addSpot(f, ox, 1.6, oz + 1.1, 26, 6, 1);
      for (let k = 0; k < 5; k++) f.iget("cyl", cylGeo, woodMat, ox + 1.1 + k * 0.001, 0.12 + (k % 3) * 0.2, oz + 0.6 + (k > 2 ? 0.2 : 0), 0, 0, Math.PI / 2, 0.1, 0.5, 0.1); // log stack at the oven's flank
      f.ibox(woodMat, 0.05, 1.2, 0.5, ox + 1.35, 1.6, oz + 0.1, undefined, 0, 0, 0.12); f.ibox(chromeMat, 0.04, 1.0, 0.04, ox + 1.35, 2.5, oz + 0.1); // pizza peel
      for (let k = 0; k < 4; k++) { const x = -3.3 + k * 0.78; f.iget("cyl", cylGeo, woodMat, x, 0.985, -4.95, 0, 0, 0, 0.3, 0.025, 0.3); f.iget("cyl", cylGeo, paintMat, x, 1.01, -4.95, 0, 0, 0, 0.26, 0.012, 0.26, [0xc8902a, 0xb8421e, 0xd8a838, 0xc8782a][k], false); for (let j = 0; j < 5; j++) f.iget("sphere", sphereGeo, paintMat, x + Math.cos(j * 1.3) * 0.14, 1.026, -4.95 + Math.sin(j * 1.3) * 0.14, 0, 0, 0, 0.034, 0.012, 0.034, 0x8a1e14, false); }
      station(-1.95, -3.7, "tray", "a fresh pizza slice", "pizza");
      // ---------- station 3: grill + burger pass with plated baskets ----------
      f.box(chromeMat, 2.4, 0.9, 0.95, 1.55, 0.45, -6.8); f.box(sootMat, 2.3, 0.05, 0.85, 1.55, 0.93, -6.8); f.box(heaterMat, 2.0, 0.02, 0.06, 1.55, 0.82, -6.34);
      f.box(chromeMat, 2.6, 0.55, 1.1, 1.55, 2.35, -6.9); f.box(chromeMat, 0.7, Hw - 2.6, 0.5, 1.55, 2.6 + (Hw - 2.6) / 2, -7.2); f.box(sootMat, 2.4, 0.04, 0.95, 1.55, 2.05, -6.82);
      for (let k = 0; k < 6; k++) f.iget("cyl", cylGeo, paintMat, 0.7 + k * 0.34, 0.97, -6.7, 0, 0, 0, 0.1, 0.02, 0.1, 0x4a2418, false);
      steam(1.2, 1.1, -6.7, 0.3); steam(2.0, 1.1, -6.7, 0.3);
      f.box(darkWoodMat, 3.3, 0.06, 0.4, 1.55, 1.38, -5.2); for (const sx of [-1.5, 1.5]) f.ibox(darkWoodMat, 0.08, 0.5, 0.08, 1.55 + sx, 1.15, -5.2); // pass shelf
      for (let k = 0; k < 6; k++) {
        const x = 0.3 + k * 0.52, z = -5.2;
        f.ibox(paintMat, 0.34, 0.07, 0.26, x, 1.445, z, k % 2 ? 0xd8d0c0 : 0xb42a22);
        f.iget("sphere", sphereGeo, foodMat, x, 1.52, z, 0, 0, 0, 0.115, 0.05, 0.115); f.iget("cyl", cylGeo, paintMat, x, 1.505, z, 0, 0, 0, 0.1, 0.022, 0.1, 0x4a2418, false); f.iget("sphere", sphereGeo, foodMat, x, 1.47, z, 0, 0, 0, 0.115, 0.03, 0.115);
        for (let j = 0; j < 5; j++) f.ibox(paintMat, 0.02, 0.02, 0.12, x + 0.14 + (j - 2) * 0.012, 1.5 + j * 0.004, z + 0.02, 0xe8c040, 0, 0, 0.2 * (j - 2));
        const hw2 = f.world(x, 1.65, z); if (k % 2 === 0) addGlow(hw2.x, hw2.y, hw2.z, 0.8);
      }
      station(1.55, -3.7, "tray", "a burger & fries basket", "burger");
      // ---------- station 4: glass grab-and-go coolers ----------
      for (let k = 0; k < 3; k++) {
        const x = 4.0 + k * 1.1;
        f.box(plain(0x1d2024, 0.5, 0.3), 1.06, 2.05, 0.9, x, 1.025, -5.0); f.box(chromeMat, 1.1, 0.06, 0.94, x, 2.08, -5.0);
        f.iget("wglass", unitBox, winGlassMat, x, 1.05, -4.53, 0, 0, 0, 0.94, 1.75, 0.03, undefined, false);
        f.ibox(backlitMat, 0.96, 1.76, 0.02, x, 1.05, -5.4); f.ibox(chromeMat, 0.04, 1.78, 0.04, x + 0.5, 1.05, -4.51);
        for (let sh = 0; sh < 4; sh++) {
          const y = 0.34 + sh * 0.43; f.ibox(chromeMat, 0.92, 0.02, 0.76, x, y, -4.98);
          if (sh < 2) for (let b = 0; b < 6; b++) f.iget("cyl", cylGeo, paintMat, x - 0.36 + b * 0.145, y + 0.115, -4.8 - (b % 2) * 0.2, 0, 0, 0, 0.034, 0.2, 0.034, pick([0xd02a2a, 0x1f6fd1, 0x2a8a3a, 0xf2b800, 0xe8e8e8, 0x6a2a8a]), false);
          else for (let b = 0; b < 4; b++) { f.iget("sphere", sphereGeo, foodMat, x - 0.3 + b * 0.2, y + 0.06, -4.85, b, 0, 0, 0.085, 0.045, 0.06, pick([0xc8902a, 0xd8a050, 0x9a5a22]), false); f.ibox(paintMat, 0.18, 0.06, 0.12, x - 0.3 + b * 0.2, y + 0.04, -5.15, pick([0xe8e0d0, 0xc8d8b0, 0xe8c0a0]), 0.1 * b); }
        }
        const gw = f.world(x, 1.9, -4.4); addGlow(gw.x, gw.y, gw.z, 0.9);
      }
      f.box(darkWoodMat, 3.5, 0.18, 1.0, 5.1, 2.25, -5.0);
      station(5.1, -3.7, "tray", "a pastry & a cold drink", "pastry");
      // ---------- checkout counters with glowing POS screens ----------
      for (const cx of [8.1, 10.1]) {
        f.box(panelMat, 1.8, 0.92, 0.9, cx, 0.46, -5.65, 0, 0, 0, 0xc8b090); f.box(stoneMat, 1.9, 0.05, 1.0, cx, 0.945, -5.65, 0, 0, 0, 0x4a3426); f.box(darkWoodMat, 1.84, 0.1, 0.94, cx, 0.06, -5.65);
        f.ibox(plain(0x0a0a0a, 0.3), 0.34, 0.25, 0.03, cx - 0.1, 1.2, -5.4, undefined, 0, -0.3); f.ibox(screenMat, 0.3, 0.21, 0.012, cx - 0.1, 1.2, -5.375, undefined, 0, -0.3); f.ibox(ironMat, 0.05, 0.22, 0.05, cx - 0.1, 1.08, -5.46);
        f.ibox(ironMat, 0.16, 0.05, 0.1, cx + 0.45, 1.0, -5.4); f.ibox(screenMat, 0.14, 0.02, 0.07, cx + 0.45, 1.03, -5.4); f.ibox(ceramicMat, 0.22, 0.12, 0.2, cx + 0.7, 1.04, -5.8);
        f.iget("cyl", cylGeo, crystalMat, cx - 0.65, 1.07, -5.4, 0, 0, 0, 0.07, 0.12, 0.07, undefined, false); f.ibox(paintMat, 0.12, 0.02, 0.2, cx - 0.65, 1.01, -5.2, 0x1f6fd1);
        const pw = f.world(cx - 0.1, 1.35, -5.3); addGlow(pw.x, pw.y, pw.z, 0.7);
        f.collider(cx, -5.65, 0.97, 0.52, -0.5, 1.5);
      }
      label(f, "Cashier", 9.1, 2.6, -6.15, 0, 1.6, 0.34, false, 0); f.box(darkWoodMat, 1.9, 0.5, 0.05, 9.1, 2.6, -6.2);
      // ---------- condiment / napkin / utensil island + hot-cocoa & espresso island ----------
      const island = (cx, cz, len) => { f.box(panelMat, len, 0.9, 0.84, cx, 0.45, cz, 0, 0, 0, 0xb89a74); f.box(stoneMat, len + 0.1, 0.05, 0.94, cx, 0.925, cz, 0, 0, 0, 0x4a3426); f.box(darkWoodMat, len - 0.04, 0.1, 0.88, cx, 0.06, cz); f.collider(cx, cz, len / 2 + 0.05, 0.5, -0.5, 1.1); };
      island(8.6, -1.2, 2.6); label(f, "Condiments · Napkins · Utensils", 8.6, 2.0, -1.2, 0, 2.4, 0.3, true, 0.1);
      f.ibox(darkWoodMat, 0.05, 1.05, 0.05, 7.5, 1.45, -1.2); f.ibox(darkWoodMat, 0.05, 1.05, 0.05, 9.7, 1.45, -1.2); f.box(darkWoodMat, 2.4, 0.28, 0.05, 8.6, 2.0, -1.2);
      for (let k = 0; k < 6; k++) { const x = 7.5 + k * 0.17, c = k % 2 ? 0xe6c020 : 0xc02a1e; f.iget("cyl", cylGeo, paintMat, x, 1.04, -1.4, 0, 0, 0, 0.032, 0.17, 0.032, c, false); f.iget("cone", coneGeo, paintMat, x, 1.16, -1.4, 0, 0, 0, 0.03, 0.06, 0.03, c, false); }
      for (let k = 0; k < 3; k++) f.ibox(chromeMat, 0.2, 0.15, 0.1, 8.7 + k * 0.28, 1.0, -1.0), f.ibox(paintMat, 0.17, 0.02, 0.09, 8.7 + k * 0.28, 1.085, -1.0, 0xf6f2e8);
      for (let k = 0; k < 3; k++) { f.iget("cyl", cylGeo, chromeMat, 7.7 + k * 0.28, 1.04, -0.95, 0, 0, 0, 0.09, 0.16, 0.09); for (let j = 0; j < 6; j++) f.ibox(chromeMat, 0.012, 0.18, 0.012, 7.7 + k * 0.28 + (j - 2.5) * 0.02, 1.2, -0.95, undefined, 0, 0.1 * (j - 2.5)); }
      for (let k = 0; k < 4; k++) f.iget("cyl", cylGeo, paintMat, 9.3 + (k % 2) * 0.12, 0.99, -1.4 + (k > 1 ? 0.26 : 0), 0, 0, 0, 0.04, 0.1, 0.04, k % 2 ? 0xffffff : 0xd8d0c0, false);
      island(9.0, 2.6, 2.6); label(f, "Hot Cocoa · Coffee · Espresso", 9.0, 2.0, 2.6, 0, 2.4, 0.3, true, 0.1);
      f.ibox(darkWoodMat, 0.05, 1.05, 0.05, 7.9, 1.45, 2.6); f.ibox(darkWoodMat, 0.05, 1.05, 0.05, 10.1, 1.45, 2.6); f.box(darkWoodMat, 2.4, 0.28, 0.05, 9.0, 2.0, 2.6);
      f.box(chromeMat, 0.9, 0.5, 0.5, 8.3, 1.2, 2.5); for (const dx of [-0.25, 0.25]) f.iget("cyl", cylGeo, chromeMat, 8.3 + dx, 1.08, 2.78, 0, 0, 0, 0.03, 0.14, 0.03); f.ibox(sootMat, 0.8, 0.08, 0.3, 8.3, 0.99, 2.7); steam(8.3, 1.6, 2.5, 0.12);
      for (const dx of [0, 0.62]) { f.iget("cyl", cylGeo, crystalMat, 9.2 + dx, 1.3, 2.5, 0, 0, 0, 0.17, 0.52, 0.17, undefined, false); f.iget("cyl", cylGeo, paintMat, 9.2 + dx, 1.2, 2.5, 0, 0, 0, 0.15, 0.3, 0.15, 0x5a2e1a, false); f.iget("cyl", cylGeo, chromeMat, 9.2 + dx, 1.6, 2.5, 0, 0, 0, 0.12, 0.05, 0.12); f.iget("cyl", cylGeo, chromeMat, 9.2 + dx, 1.02, 2.78, 0, 0, 0, 0.025, 0.1, 0.025); steam(9.2 + dx, 1.7, 2.5, 0.15); }
      for (let k = 0; k < 10; k++) f.iget("cyl", cylGeo, mugMat, 10.0 + (k % 5) * 0.08, 1.0 + Math.floor(k / 5) * 0.1, 2.9 - (k % 2) * 0.16, 0, 0, 0, 0.042, 0.095, 0.042, pick([0xffffff, 0x2a3a5a, 0x8a2a1a]), false);
      f.iget("cyl", cylGeo, crystalMat, 10.35, 1.08, 2.5, 0, 0, 0, 0.07, 0.14, 0.07, undefined, false); for (let k = 0; k < 6; k++) f.iget("sphere", sphereGeo, ceramicMat, 10.35 + Math.sin(k) * 0.03, 1.04 + k * 0.012, 2.5 + Math.cos(k) * 0.03, 0, 0, 0, 0.03, 0.02, 0.03, undefined, false);
      station(8.8, 3.55, "mug", "a steaming hot cocoa", "cocoa");
      { const w = f.world(9.0, 1.6, 2.6); addGlow(w.x, w.y, w.z, 1.0); }
      // staff behind the line
      const stf = (lx, lz, yaw, jacket, hat) => { const w = f.world(lx, 0, lz); person({ x: w.x, z: w.z, y: f.y, yaw: o.rot + yaw, pose: "stand", jacket, pants: 0x1d2430, hatKind: hat || "hair" }); };
      stf(-5.0, -5.95, Math.PI, 0xf2f2f2); stf(-3.95, -6.2, Math.PI, 0xf2f2f2, "beanie"); stf(1.4, -5.95, Math.PI, 0xf2f2f2); stf(8.1, -6.5, Math.PI, 0x2a4a6a); stf(10.1, -6.5, Math.PI, 0x2a4a6a);
      // ---------- heavy-timber communal trestle tables (all InstancedMesh) ----------
      const trestle = (x, z, len = 3.2) => {
        f.ibox(lodgeWoodMat, len, 0.09, 0.95, x, 0.76, z, 0xa8793a);
        for (const sx of [-1, 1]) { const ex = x + sx * (len / 2 - 0.5); f.ibox(lodgeWoodMat, 0.1, 0.72, 0.12, ex, 0.36, z - 0.28, 0x6a4422, 0, 0.18, 0); f.ibox(lodgeWoodMat, 0.1, 0.72, 0.12, ex, 0.36, z + 0.28, 0x6a4422, 0, -0.18, 0); f.ibox(lodgeWoodMat, 0.12, 0.1, 0.9, ex, 0.07, z, 0x5a3a1c); }
        f.ibox(lodgeWoodMat, len - 1.0, 0.09, 0.1, x, 0.3, z, 0x5a3a1c);
        for (const sg of [-1, 1]) { f.ibox(lodgeWoodMat, len - 0.2, 0.06, 0.34, x, 0.46, z + sg * 0.78, 0xb88a4a); for (const sx of [-1, 1]) f.ibox(lodgeWoodMat, 0.08, 0.44, 0.3, x + sx * (len / 2 - 0.4), 0.22, z + sg * 0.78, 0x6a4422); }
        for (let k = 0; k < 3; k++) { const px = x - len / 2 + 0.6 + k * 0.95, sg = (k + Math.round(x)) % 2 ? 1 : -1; if (vrand() < 0.8) { f.ibox(paintMat, 0.4, 0.018, 0.3, px, 0.815, z + sg * 0.22, 0x3a2a1e); f.iget("cyl", cylGeo, ceramicMat, px, 0.84, z + sg * 0.22, 0, 0, 0, 0.1, 0.014, 0.1, undefined, false); if (vrand() < 0.6) f.iget("sphere", sphereGeo, foodMat, px, 0.865, z + sg * 0.22, 0, 0, 0, 0.07, 0.03, 0.07, undefined, false); } if (vrand() < 0.6) f.iget("cyl", cylGeo, mugMat, px + 0.18, 0.86, z - sg * 0.3, 0, 0, 0, 0.04, 0.09, 0.04, pick([0xffffff, 0x2a3a5a, 0x8a2a1a, 0xd8c8a0]), false); }
        f.collider(x, z, len / 2 + 0.08, 0.98, -0.5, 0.95);
      };
      for (const z of [-0.8, 1.9]) for (const x of [-5.9, -2.5, 2.4, 5.6]) trestle(x, z);
      // ---------- upholstered window booths along the front glass ----------
      const banquette = (x, len = 3.0) => {
        f.ibox(lodgeWoodMat, len, 0.3, 0.55, x, 0.15, 7.22, 0x4a2e1a); f.ibox(leatherMat, len - 0.04, 0.16, 0.54, x, 0.38, 7.22, 0x6a2a1e); f.ibox(leatherMat, len - 0.04, 0.7, 0.12, x, 0.85, 7.47, 0x6a2a1e, 0, -0.08);
        for (let k = 1; k < Math.floor(len / 0.75); k++) f.iget("sphere", sphereGeo, ironMat, x - len / 2 + k * 0.75, 0.88, 7.4, 0, 0, 0, 0.022, 0.022, 0.022, undefined, false);
        f.ibox(lodgeWoodMat, len - 0.4, 0.06, 0.8, x, 0.74, 6.2, 0xa8793a); f.ibox(ironMat, 0.1, 0.7, 0.1, x - len / 4, 0.36, 6.2); f.ibox(ironMat, 0.1, 0.7, 0.1, x + len / 4, 0.36, 6.2);
        f.ibox(lodgeWoodMat, len - 0.3, 0.3, 0.45, x, 0.15, 5.4, 0x4a2e1a); f.ibox(leatherMat, len - 0.34, 0.16, 0.44, x, 0.38, 5.4, 0x6a2a1e); f.ibox(leatherMat, len - 0.34, 0.6, 0.1, x, 0.78, 5.14, 0x6a2a1e, 0, 0.08);
        candle(f, x, 0.77, 6.2); f.ibox(paintMat, 0.4, 0.018, 0.3, x - 0.5, 0.775, 6.3, 0x3a2a1e);
        f.collider(x, 6.2, len / 2 + 0.02, 1.25, -0.5, 1.2);
      };
      banquette(-4.2); banquette(4.2); banquette(9.2, 2.6);
      // ---------- ski-helmet / glove cubbies along the walls ----------
      const cubbies = (cx, cz, ry, len) => {
        const s = f.sub(cx, 0, cz, ry), cols = Math.floor(len / 0.5), rows = 3, cw = len / cols;
        s.box(lodgeWoodMat, len + 0.1, 0.12, 0.5, 0, 0.06, 0, 0, 0, 0, 0x3a2412);
        s.ibox(lodgeWoodMat, len + 0.1, 0.05, 0.5, 0, 1.78 + 0.0, 0, 0x4a2e1a);
        for (let c = 0; c <= cols; c++) s.ibox(lodgeWoodMat, 0.045, 1.66, 0.5, -len / 2 + c * cw, 0.95, 0, 0x4a2e1a);
        for (let r = 0; r <= rows; r++) s.ibox(lodgeWoodMat, len, 0.04, 0.5, 0, 0.14 + r * 0.55, 0, 0x4a2e1a);
        for (let c = 0; c < cols; c++) for (let r = 0; r < rows; r++) {
          const x = -len / 2 + (c + 0.5) * cw, y = 0.14 + r * 0.55 + 0.02;
          if ((c + r) % 3 !== 2) s.iget("helmet", helmetGeo, paintMat, x, y, 0.02, vrand() * 6, 0, 0, 0.14, 0.15, 0.15, pick([0x111111, 0xf2f2f2, 0xd02a2a, 0x1f6fd1, 0x2a8a5a, 0xffb000, 0x7a3aa0]), false);
          if ((c + r) % 2 === 0) { const gc = pick(SKI_COLS); s.ibox(paintMat, 0.11, 0.05, 0.2, x - 0.1, y + 0.03, 0.12, gc, 0.2); s.ibox(paintMat, 0.11, 0.05, 0.2, x + 0.1, y + 0.03, 0.12, gc, -0.2); }
        }
        s.iget("cyl", cylGeo, ironMat, 0, 1.94, 0.1, 0, 0, Math.PI / 2, 0.02, len / 2, 0.02, undefined, false);
        for (let c = 0; c < cols; c += 2) s.ibox(ironMat, 0.03, 0.12, 0.06, -len / 2 + (c + 0.5) * cw, 1.9, 0.12);
        f.collider(cx, cz, ry ? 0.3 : len / 2 + 0.05, ry ? len / 2 + 0.05 : 0.3, -0.5, 1.9);
        label(s, "Gear Cubbies", 0, 2.12, 0.1, 0, 1.4, 0.2, false, 0);
      };
      cubbies(hw - 0.4, -6.3, -Math.PI / 2, 2.0); cubbies(hw - 0.4, 6.35, -Math.PI / 2, 2.0); cubbies(-hw + 0.4, 1.7, Math.PI / 2, 2.4);
      // ---------- alpine decor: antler + wrought-iron chandeliers, vintage skis, trail maps ----------
      const antlerChandelier = (x, y, z, R = 0.85) => {
        f.iget("cyl", cylGeo, ironMat, x, y + 0.9, z, 0, 0, 0, 0.018, 1.8, 0.018, undefined, false);
        f.geo(ironMat, new THREE.TorusGeometry(R * 0.82, 0.045, 6, 28).rotateX(Math.PI / 2), x, y, z);
        for (let k = 0; k < 8; k++) {
          const a = (k / 8) * Math.PI * 2, c = Math.cos(a), s = Math.sin(a), bx = x + c * R * 0.82, bz = z - s * R * 0.82;
          f.iget("cyl", cylGeo, woodMat, bx + c * 0.18, y + 0.34, bz - s * 0.18, a, 0, -0.5, 0.034, 0.62, 0.034, 0xcfc2a2, false); // main beam
          for (const t of [0.2, 0.42]) f.iget("cyl", cylGeo, woodMat, bx + c * (0.3 + t * 0.5), y + 0.5 + t * 0.55, bz - s * (0.3 + t * 0.5), a, 0, -0.1, 0.022, 0.3, 0.022, 0xcfc2a2, false); // tines
          f.iget("cyl", cylGeo, candleMat, bx, y + 0.1, bz, 0, 0, 0, 0.022, 0.16, 0.022, undefined, false);
        }
        const w = f.world(x, y + 0.2, z); addGlow(w.x, w.y, w.z, R * 3.2);
      };
      antlerChandelier(-1.8, 4.1, 0.55, 0.8); antlerChandelier(1.8, 4.1, 0.55, 0.8); antlerChandelier(0, 4.4, 4.6, 0.7);
      wagonWheel(f, -5.9, Hw - 0.3, 0.55, 1.35, 3.1); wagonWheel(f, 4.0, Hw - 0.3, 0.55, 1.35, 3.1); wagonWheel(f, 9.0, Hw - 0.3, 4.4, 1.0, 3.2);
      addSpot(f, -5.9, 3.6, 0.5, 26, 11); addSpot(f, 4.0, 3.6, 0.5, 26, 11); addSpot(f, 0, 3.8, 4.5, 20, 9);
      const ski = (x, y, z, ry, len, col, rx = 0, rz = 0) => { f.ibox(lodgeWoodMat, len, 0.022, 0.08, x, y, z, col, ry, rx, rz); const c = Math.cos(ry), s = Math.sin(ry); f.ibox(lodgeWoodMat, 0.34, 0.02, 0.075, x + c * (len / 2 + 0.12), y + 0.05, z - s * (len / 2 + 0.12), col, ry, rx, rz + 0.3); f.ibox(ironMat, 0.16, 0.045, 0.06, x, y + 0.03, z, undefined, ry, rx, rz); };
      for (const [x, z] of [[-4.6, -2.8], [-0.2, -2.8], [4.4, -2.8], [-3.3, 3.8], [3.3, 3.8]]) { // old skis on cords from the tie beams, with bamboo poles
        for (const dz of [-0.14, 0.14]) { ski(x, 5.25, z + dz, 0, 1.95, dz < 0 ? 0xb88a4a : 0x8a5a2a); }
        for (const dx of [-0.7, 0.7]) f.iget("cyl", cylGeo, ironMat, x + dx, 6.18, z, 0, 0, 0, 0.008, 1.9, 0.008, undefined, false);
      }
      for (const [z, ry0] of [[-4.6, 0], [1.2, 0], [5.6, 0]]) { // crossed pairs on the end walls
        for (const sg of [-1, 1]) { f.ibox(lodgeWoodMat, 0.035, 1.9, 0.085, hw - 0.25, 4.7, z, sg > 0 ? 0xb88a4a : 0x8a5a2a, 0, 0.5 * sg, 0); f.ibox(ironMat, 0.05, 0.05, 0.06, hw - 0.25, 4.7, z); }
        f.iget("cyl", cylGeo, woodMat, hw - 0.27, 4.7, z + 0.6, 0, 0, 0, 0.012, 1.6, 0.012, 0xcfc2a2, false); f.iget("cyl", cylGeo, woodMat, hw - 0.27, 4.7, z - 0.6, 0, 0, 0, 0.012, 1.6, 0.012, 0xcfc2a2, false);
      }
      for (const z of [1.7, 5.4]) { f.ibox(lodgeWoodMat, 0.035, 1.9, 0.085, -hw + 0.25, 4.9, z, 0xc8a060, 0, 0.55, 0); f.ibox(lodgeWoodMat, 0.035, 1.9, 0.085, -hw + 0.25, 4.9, z, 0x8a5a2a, 0, -0.55, 0); f.ibox(ironMat, 0.05, 0.05, 0.06, -hw + 0.25, 4.9, z); }
      mapFrame(hw - 0.18, 3.5, -2.9, -Math.PI / 2, 1.4, 1.0, 0); mapFrame(hw - 0.18, 3.5, 2.9, -Math.PI / 2, 1.4, 1.0, 2); mapFrame(-hw + 0.18, 2.8, -6.3, Math.PI / 2, 1.3, 0.95, 1);
      mapFrame(-hw + 0.18, 4.6, -2.6, Math.PI / 2, 1.0, 0.7, 0);
      plant(f, 0.0, hd - 0.7, 1.15); plant(f, -7.0, hd - 0.7, 1.0);
      // ---------- register every counter / island / table in the collision grid ----------
      f.collider(-1.95, -5.0, 5.3, 0.52, -0.5, 1.6); // counter run (soup, pizza, grill)
      f.collider(5.6, -5.0, 1.75, 0.5, -0.5, 2.3);   // glass coolers
      f.collider(-1.9, -6.7, 5.5, 1.0, -0.5, 3.0);   // kitchen: pizza oven, grill, prep line
      f.collider(7.3, -6.75, 0.6, 1.0, -0.5, 2.5); f.collider(9.1, -7.2, 2.6, 0.6, -0.5, 2.5); // staff pocket behind the checkouts
      addZone(f, -o.w / 2, o.w / 2, -o.d / 2, o.d / 2, -0.5, Hw + 4);
    };
    /* =================== Mid-mountain lodge: servery + soup/chili stations + restrooms =================== */
    {
      const o = LODGES[1], deckY = 1.2, H = 7.4, f = frame(o.x, o.y + deckY + 0.14, o.z, o.rot), hw = o.w / 2 - 0.25, hd = o.d / 2 - 0.25;
      buildServeryHall(f, o, hw, hd, H - 0.14);
      // restrooms in the front corner (where the boot room was): two rooms with doors, stalls, vanities
      const R0 = f.sub(-hw + 2.65, 0, hd - 2.2, 0), Rw = 5.3, Rd = 4.4;
      const wallM = { outMat: panelMat, outTint: 0xffffff, inMat: tilesMat, t: 0.16 };
      sWall(R0, "x", -Rd / 2, -Rw / 2, Rw / 2, 3.2, [{ c: -1.3, w: 0.95, holes: [{ s: 0, t: 2.1, door: true }] }, { c: 1.3, w: 0.95, holes: [{ s: 0, t: 2.1, door: true }] }], { ...wallM, n: 1 });
      sWall(R0, "z", Rw / 2, -Rd / 2 + 0.08, Rd / 2 - 0.1, 3.2, [], { ...wallM, n: -1 });
      sWall(R0, "z", 0, -Rd / 2 + 0.08, Rd / 2 - 0.1, 3.2, [], { outMat: tilesMat, inMat: tilesMat, t: 0.12, n: 1 });
      R0.box(tilesMat, Rw - 0.2, 0.02, Rd - 0.2, 0, 0.04, 0);
      for (const sd of [-1, 1]) {
        const cx = sd * 1.3;
        R0.ibox(paintMat, 0.3, 0.3, 0.02, cx, 2.45, -Rd / 2 - 0.1, sd < 0 ? 0x1f6fd1 : 0xd02a5a);
        R0.box(stoneMat, 1.9, 0.08, 0.55, cx, 0.86, Rd / 2 - 0.38, 0, 0, 0, 0x2a2826); R0.box(darkWoodMat, 1.9, 0.8, 0.5, cx, 0.42, Rd / 2 - 0.4);
        for (const ox of [-0.45, 0.45]) { R0.iget("cyl", cylGeo, ceramicMat, cx + ox, 0.92, Rd / 2 - 0.4, 0, 0, 0, 0.18, 0.04, 0.14); R0.iget("cyl", cylGeo, chromeMat, cx + ox, 1.02, Rd / 2 - 0.62, 0, 0, 0, 0.02, 0.16, 0.02); }
        R0.iget("mirror", paneGeo, mirrorMat, cx, 1.6, Rd / 2 - 0.12, Math.PI, 0, 0, 1.7, 0.9, 1, undefined, false);
        // toilet stall: partition, door, bowl
        R0.box(panelMat, 0.05, 1.9, 1.5, cx + sd * 0.25, 1.05, -0.6, 0, 0, 0, 0xc8b8a0); R0.box(panelMat, 0.8, 1.9, 0.05, cx + sd * 0.7, 1.05, 0.15, 0, 0.5 * sd, 0, 0xc8b8a0);
        R0.iget("cyl", cylGeo, ceramicMat, cx + sd * 0.75, 0.22, -0.9, 0, 0, 0, 0.2, 0.42, 0.24); R0.ibox(ceramicMat, 0.42, 0.45, 0.18, cx + sd * 0.75, 0.6, -1.25);
        R0.collider(cx + sd * 0.25, -0.6, 0.05, 0.75, -0.5, 2); R0.collider(cx + sd * 0.75, -0.95, 0.25, 0.35, -0.5, 0.45);
        R0.collider(cx, Rd / 2 - 0.4, 0.95, 0.3, -0.5, 0.9);
        const w = R0.world(cx, 2.8, 0.3); addGlow(w.x, w.y, w.z, 0.9);
      }
      label(R0, "Restrooms", 0, 2.75, -Rd / 2 - 0.1, Math.PI, 1.8, 0.32, false, 0);
      chimneys.push(f.world(o.w / 2 + 0.6, 12.5, 0));
    }

    /* =================== Ski patrol + mountain operations =================== */
    function windSock(x, y, z, f) { // pole-top sock that swings + ripples in the wind
      const p = f ? f.world(x, y, z) : new THREE.Vector3(x, y, z);
      const g = new THREE.Group(); g.position.copy(p); scene.add(g);
      const segs = [];
      for (let k = 0; k < 5; k++) { const m = new THREE.Mesh(new THREE.CylinderGeometry(0.22 - k * 0.03, 0.19 - k * 0.03, 0.3, 12, 1, true).rotateZ(Math.PI / 2), k % 2 ? whiteM : orangeM); m.material.side = THREE.DoubleSide; m.position.x = 0.15 + k * 0.3; g.add(m); segs.push(m); }
      opsAnim.socks.push({ g, segs, ph: Math.random() * 9 });
    }
    const crossFlag = (f, x, z, h = 4.5) => {
      f.iget("cyl", cylGeo, steelMat, x, h / 2, z, 0, 0, 0, 0.04, h, 0.04);
      const fl = f.sub(x + 0.6, h - 0.45, z, 0);
      fl.ibox(whiteM, 1.15, 0.75, 0.02, 0, 0, 0); fl.ibox(patrolMat, 0.75, 0.2, 0.025, 0, 0, 0); fl.ibox(patrolMat, 0.2, 0.55, 0.025, 0, 0, 0);
    };
    const toboggan = (f, x, z, ry) => { // rescue sled: red shell, handles, blanket, tie-downs
      const s = f.sub(x, 0, z, ry);
      s.geo(patrolMat, new THREE.CylinderGeometry(0.42, 0.42, 2.4, 16, 1, true, Math.PI / 2, Math.PI).rotateX(Math.PI / 2), 0, 0.42, 0, 0, 0, 0, 1, 0.45, 1);
      s.ibox(patrolMat, 0.84, 0.03, 2.4, 0, 0.23, 0);
      for (const sx of [-0.4, 0.4]) s.ibox(steelMat, 0.04, 0.04, 2.3, sx, 0.5, 0);
      for (const sz of [-1, 1]) { s.ibox(steelMat, 0.05, 0.05, 1.3, sz * 0.28, 0.5, sz * 1.8); }
      s.ibox(blanketMat, 0.7, 0.08, 1.6, 0, 0.3, 0.1, 0xc8a050);
      for (const sz of [-0.5, 0.3]) s.ibox(paintMat, 0.88, 0.02, 0.05, 0, 0.36, sz, 0x111111);
      s.collider(0, 0, 0.5, 1.4, -0.5, 0.6);
    };
    const patrolShack = (o, i) => {
      const gy = sampleHeight(o.x, o.z), f = frame(o.x, gy + 0.1, o.z, o.rot), W = 4.4, D = 3.4, Hs = 2.7;
      f.box(stoneMat, W + 0.4, 1.2, D + 0.4, 0, -0.55, 0, 0, 0, 0, 0x9a948a);
      f.box(plankMat, W - 0.3, 0.03, D - 0.3, 0, 0.02, 0); f.collider(0, 0, W / 2 + 0.2, D / 2 + 0.2, -1.2, 0);
      const sw = { outMat: timberMat, outTint: 0x7a3a22, inMat: timberMat, inTint: 0xc8a888, t: 0.22 };
      sWall(f, "x", D / 2, -W / 2, W / 2, Hs, [{ c: -0.9, w: 1.0, holes: [{ s: 0, t: 2.1, door: true }] }, { c: 1.0, w: 1.1, holes: [{ s: 1.0, t: 2.0 }] }], { ...sw, n: -1 });
      sWall(f, "x", -D / 2, -W / 2, W / 2, Hs, [{ c: 0, w: 1.4, holes: [{ s: 1.0, t: 2.0 }] }], { ...sw, n: 1 });
      for (const sx of [-1, 1]) sWall(f, "z", sx * W / 2, -D / 2 + 0.11, D / 2 - 0.11, Hs, [{ c: 0, w: 1.0, holes: [{ s: 1.0, t: 2.0 }] }], { ...sw, n: -sx });
      roofGable(f, W, D, Hs, 0.6, 0.6, timberMat, true, undefined, 0x7a3a22);
      f.box(whiteM, 1.6, 0.5, 0.06, 0.3, Hs - 0.15, D / 2 + 0.16); label(f, "Ski Patrol", 0.3, Hs - 0.15, D / 2 + 0.2, 0, 1.5, 0.4, false, 0);
      f.ibox(patrolMat, 0.5, 0.14, 0.02, -1.6, 2.2, D / 2 + 0.13); f.ibox(patrolMat, 0.14, 0.5, 0.02, -1.6, 2.2, D / 2 + 0.13);
      // inside: radio desk, first-aid cabinet, cot, backboard on the wall
      f.box(timberMat, 1.6, 0.8, 0.6, 1.2, 0.4, -D / 2 + 0.45, 0, 0, 0, 0x8a6a50); f.ibox(ironMat, 0.35, 0.22, 0.25, 0.8, 0.92, -D / 2 + 0.45); f.ibox(screenMat, 0.3, 0.2, 0.01, 1.5, 1.0, -D / 2 + 0.3);
      f.ibox(whiteM, 0.7, 1.0, 0.3, -1.6, 1.4, -D / 2 + 0.3); f.ibox(patrolMat, 0.2, 0.06, 0.01, -1.6, 1.5, -D / 2 + 0.46); f.ibox(patrolMat, 0.06, 0.2, 0.01, -1.6, 1.5, -D / 2 + 0.46);
      f.ibox(orangeM, 0.45, 1.8, 0.04, W / 2 - 0.25, 1.1, 0.4, undefined, Math.PI / 2);
      f.collider(1.2, -D / 2 + 0.45, 0.8, 0.3, -0.5, 0.9);
      crossFlag(f, -W / 2 - 0.8, D / 2 + 0.8, 5);
      for (const [x, z, r] of [[2.8, 2.6, 0.2], [-2.8, 3.2, -0.3]]) toboggan(f, x, z, r);
      windSock(-W / 2 - 0.8, 5.2, -D / 2 - 0.6, f); f.iget("cyl", cylGeo, steelMat, -W / 2 - 0.8, 2.6, -D / 2 - 0.6, 0, 0, 0, 0.04, 5.2, 0.04);
      const sgn = f.sub(W / 2 + 1.4, 0, D / 2 + 1.0, -0.3); // avalanche danger sign
      sgn.iget("cyl", cylGeo, steelMat, 0, 1.0, 0, 0, 0, 0, 0.04, 2.0, 0.04); sgn.ibox(paintMat, 0.9, 0.9, 0.03, 0, 2.2, 0, 0xffd400, 0, 0, Math.PI / 4); sgn.ibox(paintMat, 0.7, 0.7, 0.035, 0, 2.2, 0, 0x111111, 0, 0, Math.PI / 4);
      sgn.box(timberMat, 1.9, 0.36, 0.05, 0, 1.45, 0, 0, 0, 0, 0x2a1a10); label(sgn, "Avalanche Danger", 0, 1.45, 0, 0, 1.8, 0.3, true, 0.06);
      addObstacle({ x: sgn.x, z: sgn.z, y: gy, h: 2.6, r: 0.25 });
      person({ x: f.world(1.2, 0, D / 2 + 1.4).x, z: f.world(1.2, 0, D / 2 + 1.4).z, yaw: o.rot, pose: "talk", jacket: 0xc8102e, pants: 0x111111, hatKind: "helmet", hat: 0xc8102e, solid: true });
      chimneys.push(f.world(-1.2, Hs + 2.0, -0.6));
    };
    PATROL_SPOTS.forEach(patrolShack);
    // bamboo boundary poles + rope lines along the outer trail edges, with "Area Boundary" signs
    {
      const rq = mulberry32(919);
      for (const [ti, side] of [[0, -1], [1, 1], [2, -1], [2, 1], [3, -1], [3, 1], [4, -1], [4, 1]]) {
        const t = TRAILS[ti];
        for (let z = t.z0 + 60; z < 860; z += 14) {
          const x = t.x(z) + side * (t.hw + 9);
          if (nearLift(x, z, 6) || inResort(x, z, 15)) continue;
          const y = sampleHeight(x, z), f = frame(x, y, z, 0);
          f.iget("bamboo", cylGeo, bambooMat, 0, 0.9, 0, 0, 0, (rq() - 0.5) * 0.1, 0.022, 1.8, 0.022);
          if (rq() < 0.5) f.ibox(paintMat, 0.22, 0.04, 0.01, 0.12, 1.6, 0, rq() < 0.5 ? 0xff6a00 : 0xffd400);
          const x2 = t.x(z + 14) + side * (t.hw + 9), y2 = sampleHeight(x2, z + 14), len = Math.hypot(x2 - x, 14, y2 - y);
          f.iget("ropeL", cylGeo, orangeM, (x2 - x) / 2, 1.3 + (y2 - y) / 2, 7, Math.atan2(x2 - x, 14), Math.PI / 2 - Math.atan2(y2 - y, Math.hypot(x2 - x, 14)), 0, 0.012, len, 0.012, undefined, false);
          if (Math.floor(z) % 210 < 14) { f.box(timberMat, 1.6, 0.4, 0.05, 0, 1.15, 0.05, side * 0.5, 0, 0, 0x2a1a10); label(f.sub(0, 0, 0.05, side * 0.5), "Area Boundary", 0, 1.15, 0, 0, 1.5, 0.32, true, 0.06); }
          addObstacle({ x, z, y, h: 1.8, r: 0.12 });
        }
      }
    }
    /* =================== Wasatch-style trailhead signs, lift-top directories and the pristine-bowl markers =================== */
    {
      const dcol = { green: "#1fa341", blue: "#1f5fe0", black: "#15171a", dbl: "#15171a" };
      const badge = (g, d, cx, cy, r) => { // standard trail-difficulty marks on a white plate
        g.fillStyle = "#ffffff"; g.beginPath(); g.roundRect(cx - r * 1.15, cy - r * 1.15, r * 2.3, r * 2.3, r * 0.3); g.fill();
        g.fillStyle = dcol[d];
        if (d === "green") { g.beginPath(); g.arc(cx, cy, r * 0.8, 0, 7); g.fill(); }
        else if (d === "blue") g.fillRect(cx - r * 0.74, cy - r * 0.74, r * 1.48, r * 1.48);
        else { const dm = (x, k) => { g.beginPath(); g.moveTo(x, cy - r * k); g.lineTo(x + r * k, cy); g.lineTo(x, cy + r * k); g.lineTo(x - r * k, cy); g.closePath(); g.fill(); }; if (d === "dbl") { dm(cx - r * 0.46, 0.62); dm(cx + r * 0.46, 0.62); } else dm(cx, 0.92); }
      };
      const wood = (g, w, h) => { const gr = g.createLinearGradient(0, 0, 0, h); gr.addColorStop(0, "#5c3d22"); gr.addColorStop(1, "#46301b"); g.fillStyle = gr; g.fillRect(0, 0, w, h); g.strokeStyle = "rgba(20,10,0,0.18)"; for (let y = 6; y < h; y += 9) { g.beginPath(); g.moveTo(0, y); g.bezierCurveTo(w * 0.3, y + 2, w * 0.6, y - 2, w, y + 1); g.stroke(); } g.strokeStyle = "#e3c27a"; g.lineWidth = 6; g.strokeRect(8, 8, w - 16, h - 16); };
      const fit = (g, txt, font, maxW, size) => { let fs = size; g.font = `bold ${fs}px ${font}`; while (g.measureText(txt).width > maxW && fs > 18) { fs -= 3; g.font = `bold ${fs}px ${font}`; } };
      const groomTag = (r) => r.groomed ? "GROOMED CORDUROY" : "UNGROOMED / NATURAL TERRAIN";
      const FONT = "Helvetica, Arial, sans-serif";
      const runSignMat = (r) => {
        const c = makeCanvas(640, 280), g = c.getContext("2d"); wood(g, 640, 280);
        badge(g, r.diff, 92, 112, 52);
        g.fillStyle = "#fbf1d6"; g.textAlign = "left"; g.textBaseline = "middle"; fit(g, r.name.toUpperCase(), FONT, 425, 58); g.fillText(r.name.toUpperCase(), 170, 92);
        g.fillStyle = "#e3c27a"; g.font = `bold 24px ${FONT}`; g.fillText(r.diff === "green" ? "EASIEST" : r.diff === "blue" ? "MORE DIFFICULT" : r.diff === "black" ? "MOST DIFFICULT" : "EXPERTS ONLY · DOUBLE BLACK", 170, 142);
        g.fillStyle = r.groomed ? "#1d5c2a" : "#8a3d0c"; g.fillRect(24, 196, 592, 58); g.fillStyle = "#ffffff"; g.textAlign = "center"; fit(g, groomTag(r), FONT, 560, 34); g.fillText(groomTag(r), 320, 226);
        return new THREE.MeshStandardMaterial({ map: tex(c, true), roughness: 0.7 });
      };
      const dirSignMat = (title, runs) => {
        const rowH = 64, h = 96 + rowH * runs.length, c = makeCanvas(768, h), g = c.getContext("2d"); wood(g, 768, h);
        g.fillStyle = "#fbf1d6"; g.textAlign = "left"; g.textBaseline = "middle"; fit(g, title.toUpperCase() + " · TOP", FONT, 700, 38); g.fillText(title.toUpperCase() + " · TOP", 28, 48);
        runs.forEach((r, i) => { const y = 96 + i * rowH + rowH / 2 - 4; badge(g, r.diff, 62, y, 22); g.fillStyle = "#fbf1d6"; fit(g, r.name.toUpperCase(), FONT, 400, 36); g.fillText(r.name.toUpperCase(), 108, y); g.fillStyle = r.groomed ? "#7fd18b" : "#f0a560"; g.font = `bold 20px ${FONT}`; g.textAlign = "right"; g.fillText(r.groomed ? "GROOMED" : "NATURAL", 732, y); g.textAlign = "left"; });
        return { mat: new THREE.MeshStandardMaterial({ map: tex(c, true), roughness: 0.7 }), aspect: h / 768 };
      };
      const postM = new THREE.MeshStandardMaterial({ color: 0x4a3320, roughness: 0.85 }), boardM = new THREE.MeshStandardMaterial({ color: 0x3a2716, roughness: 0.85 });
      const postG = new THREE.BoxGeometry(1, 1, 1), plane = new THREE.PlaneGeometry(1, 1);
      const signSet = [];
      const putSign = (x, z, faceYaw, W, Hs, mat, postH = 2.5) => {
        const y = sampleHeight(x, z), grp = new THREE.Group(); grp.position.set(x, y, z); grp.rotation.y = faceYaw;
        for (const sx of [-1, 1]) { const p = new THREE.Mesh(postG, postM); p.scale.set(0.16, postH, 0.06); p.position.set(sx * (W / 2 - 0.15), postH / 2 - 0.2, 0); p.castShadow = true; grp.add(p); }
        const top = postH - 0.1 - Hs / 2, bd = new THREE.Mesh(postG, boardM); bd.scale.set(W + 0.1, Hs + 0.1, 0.09); bd.position.set(0, top, 0); bd.castShadow = true; grp.add(bd);
        for (const fl of [1, -1]) { const pl = new THREE.Mesh(plane, mat); pl.scale.set(W, Hs, 1); pl.position.set(0, top, 0.052 * fl); if (fl < 0) pl.rotation.y = Math.PI; grp.add(pl); }
        scene.add(grp); signSet.push({ x, z }); addObstacle({ x, z, y, h: postH, r: 0.5 }); return grp;
      };
      // a marked sign at the head of every run, on the right-hand edge looking up the mountain
      for (const r of RUNS) {
        if (r.kind === "chute") continue; // the three double-black chutes already have their patrol gates and name boards
        const p0 = r.pts[0], p1 = r.pts[1], dx = p1[0] - p0[0], dz = p1[1] - p0[1], l = Math.hypot(dx, dz) || 1, ux = dx / l, uz = dz / l;
        const off = r.hw * (r.kind === "bowl" ? 0.4 : 1) + 3.2, x = p0[0] - uz * off * -1 + ux * 14, z = p0[1] + ux * off * -1 + uz * 14; // 14 m down-run of the start, beside it
        if (nearLift(x, z, 5)) continue;
        putSign(x, z, Math.atan2(-ux, -uz), 2.5, 1.1, runSignMat(r));
      }
      // lift-top directories: every lift top shows its 3–5 choices
      for (const L of LIFTS) {
        const runs = RUNS.filter((r) => r.lift === L.name && r.kind !== "gully").slice(0, 5);
        if (!runs.length) continue;
        const dm = dirSignMat(L.name, runs), W = 2.9, Hs = W * dm.aspect, ux = L.b[0] - L.a[0], uz = L.b[1] - L.a[1], ul = Math.hypot(ux, uz), px = -uz / ul, pz = ux / ul;
        const x = L.b[0] + px * (L.g + 15) + (ux / ul) * 2, z = L.b[1] + pz * (L.g + 15) + (uz / ul) * 2;
        putSign(x, z, Math.atan2(-ux / ul, -uz / ul) + 0.35, W, Hs, dm.mat, Hs + 1.4);
      }
      // pristine alpine bowls: bamboo + paint markers ring the basin and line the natural runs (no trees grow in here)
      const ringBam = [];
      for (let a = 0; a < 140; a++) { const t = (a / 140) * Math.PI * 2, u = Math.cos(t) * 1.28, v = Math.sin(t) * 1.28; if (v > 0.55) continue; const x = CIRQUE.cx + u * CIRQUE.rx, z = CIRQUE.cz + v * CIRQUE.rz; ringBam.push([x, z]); }
      for (const n of NATURAL) if (n.kind === "bowl" || n.kind === "bumps" || n.kind === "gully") for (let i = 0; i < n.pts.length - 1; i++) { const [ax, az] = n.pts[i], [bx, bz] = n.pts[i + 1], l = Math.hypot(bx - ax, bz - az); for (let u = 0; u < l; u += 26) { const t = u / l, x = lerp(ax, bx, t), z = lerp(az, bz, t), nx = -(bz - az) / l, nz = (bx - ax) / l; for (const sd of [-1, 1]) ringBam.push([x + nx * sd * (n.hw + 3), z + nz * sd * (n.hw + 3)]); } }
      const bam = ringBam.filter(([x, z]) => !nearLift(x, z, 8) && sampleNormal(x, z, new THREE.Vector3()).y > 0.6);
      const bamI = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.022, 0.028, 1, 5).translate(0, 0.5, 0), new THREE.MeshStandardMaterial({ color: 0xcfae5f, roughness: 0.6 }), Math.max(1, bam.length)), fl2 = new THREE.InstancedMesh(new THREE.PlaneGeometry(0.28, 0.17).translate(0.14, 0, 0), new THREE.MeshStandardMaterial({ color: 0xff6a00, roughness: 0.55, side: THREE.DoubleSide }), Math.max(1, bam.length));
      const mm = new THREE.Matrix4(), qq = new THREE.Quaternion(), ee = new THREE.Euler(), pp = new THREE.Vector3(), ss = new THREE.Vector3();
      bam.forEach(([x, z], i) => { const y = sampleHeight(x, z), hh = 2.0 + ((i * 37) % 7) * 0.08; qq.setFromEuler(ee.set(((i * 13) % 9 - 4) * 0.012, i, 0)); mm.compose(pp.set(x, y - 0.1, z), qq, ss.set(1, hh, 1)); bamI.setMatrixAt(i, mm); mm.compose(pp.set(x, y + hh - 0.45, z), qq.setFromEuler(ee.set(0, i * 1.7, 0)), ss.set(1, 1, 1)); fl2.setMatrixAt(i, mm); });
      bamI.count = fl2.count = bam.length; bamI.frustumCulled = fl2.frustumCulled = false; scene.add(bamI, fl2);
      window.__runs = RUNS; window.__signs = signSet; // registered network for the trail map
    }
    // snowmaking fan guns misting the groomers + a parked PistenBully
    const snowGuns = [];
    {
      for (const [ti, zz] of [[0, 120], [0, 420], [1, 60], [1, 520], [2, 260], [2, 640], [3, 200], [3, 560], [4, 240], [4, 600]]) {
        const t = TRAILS[ti], x = t.x(zz) + t.hw - 2, y = sampleHeight(x, zz), f = frame(x, y, zz, 0);
        const towerH = 4.2, aim = -Math.PI / 2 + (ti === 1 ? -0.2 : 0.2);
        f.iget("cyl", cylGeo, steelMat, 0, towerH / 2, 0, 0, 0, 0, 0.12, towerH, 0.12);
        f.box(concreteM2, 1.2, 0.4, 1.2, 0, 0.1, 0);
        const head = f.sub(0, towerH + 0.4, 0, aim);
        head.geo(yellowGun, new THREE.CylinderGeometry(0.62, 0.55, 1.5, 22, 1, true).rotateX(Math.PI / 2), 0, 0, 0, 0, -0.25, 0);
        head.geo(yellowGun, new THREE.TorusGeometry(0.62, 0.06, 6, 22), 0, 0.37, 0.75, 0, -0.25, 0);
        head.geo(plain(0x333333, 0.5, 0.6), new THREE.CylinderGeometry(0.5, 0.5, 0.05, 22).rotateX(Math.PI / 2), 0, 0, -0.5, 0, -0.25, 0);
        for (let k = 0; k < 10; k++) { const a = (k / 10) * Math.PI * 2; head.ibox(steelMat, 0.04, 0.04, 0.05, Math.cos(a) * 0.62, Math.sin(a) * 0.62 + 0.18, 0.8); }
        f.ibox(yellowGun, 0.5, 0.6, 0.4, 0, 0.6, 0.5);
        addObstacle({ x, z: zz, y, h: towerH + 1, r: 0.8 });
        const nz = head.world(0, 0.3, 0.9), dir = new THREE.Vector3(Math.sin(aim + 0) * 1, 0.35, Math.cos(aim)).normalize();
        snowGuns.push({ p: nz, dir });
      }
      // PistenBully snowcat parked by the mid-mountain lodge
      const sx = -160, sz = 40, sy = sampleHeight(sx, sz), f = frame(sx, sy, sz, 0.6);
      for (const sd of [-1, 1]) { f.geo(rubberMat, rbox2(0.9, 1.0, 5.0, 0.45), sd * 1.75, 0.5, 0); for (let k = 0; k < 18; k++) f.ibox(steelMat, 0.95, 0.04, 0.08, sd * 1.75, 1.02, -2.3 + k * 0.27); for (let k = 0; k < 5; k++) f.iget("wheel", wheelGeo, steelMat, sd * 1.75, 0.45, -1.8 + k * 0.9, 0, 0, Math.PI / 2, 0.38, 0.38, 0.95); }
      f.geo(snowcatRed, rbox2(2.6, 1.0, 4.2, 0.15), 0, 1.45, -0.2);
      f.geo(snowcatRed, rbox2(2.2, 1.35, 1.9, 0.18), 0, 2.6, 0.6);
      f.iget("wglass", unitBox, winGlassMat, 0, 2.75, 1.56, 0, -0.3, 0, 2.0, 0.95, 0.03, undefined, false);
      for (const sd of [-1, 1]) f.iget("wglass", unitBox, winGlassMat, sd * 1.11, 2.75, 0.6, 0, 0, 0, 0.03, 0.8, 1.6, undefined, false);
      f.box(steelMat, 4.6, 1.0, 0.25, 0, 0.9, 2.8, 0, -0.35, 0); for (const sd of [-1, 1]) f.box(steelMat, 0.2, 0.2, 1.0, sd * 1.2, 1.2, 2.3);
      f.box(steelMat, 4.2, 0.3, 1.6, 0, 0.5, -3.1); f.geo(cordMat, new THREE.BoxGeometry(4.2, 0.02, 1.2), 0, 0.37, -3.6);
      f.iget("cyl", cylGeo, plain(0xffaa00, 0.3, 0, glow(0xff8800, 2)), 0, 3.35, 0.4, 0, 0, 0, 0.1, 0.12, 0.1); f.iget("cyl", cylGeo, plain(0xffffff, 0.2, 0, glow(0xfff4d0, 2)), -0.7, 3.32, 1.5, 0, Math.PI / 2, 0, 0.09, 0.06, 0.09); f.iget("cyl", cylGeo, plain(0xffffff, 0.2, 0, glow(0xfff4d0, 2)), 0.7, 3.32, 1.5, 0, Math.PI / 2, 0, 0.09, 0.06, 0.09);
      f.collider(0, 0, 2.5, 3.8, -0.5, 3.4);
    }

    // autonomous skiers, snowboarders and red-jacketed patrollers carving the groomers
    {
      const rs = mulberry32(4242);
      for (let i = 0; i < 40; i++) {
        const ti = i % TRAILS0_N, t = TRAILS[ti], kind = i < 30 ? "ski" : i < 36 ? "board" : "ski", patrol = i >= 36;
        person({ pose: kind, trail: ti, zz: t.z0 + 70 + rs() * (850 - t.z0 - 70), lane: (rs() - 0.5) * t.hw * 1.1, amp: 4 + rs() * 7, wave: 6 + rs() * 6, ph: rs() * 6, speed: kind === "board" ? 8 + rs() * 4 : 9 + rs() * 6, x: t.x(0), z: 0, y: 0,
          jacket: patrol ? 0xc8102e : undefined, pants: patrol ? 0x111111 : undefined, hatKind: "helmet", hat: patrol ? 0xc8102e : undefined, patrol, skiCol: [0xff5a1f, 0x1f8fff, 0xffd400, 0xe8e8e8, 0x00b36b, 0xd0206a][Math.floor(rs() * 6)] });
      }
    }
    /* =================== resort guests + staff: instanced, jointed, animated =================== */
    // ---- seated NPC riders on every lift: board at the bottom, ride up, ski off the top ----
    {
      const rg = mulberry32(777);
      for (const l of liftSys.lifts) {
        const kind = l.D.kind, cap = kind === "gondola" ? 6 : kind === "triple" ? 3 : 4;
        l.carriers.forEach((c, ci) => {
          const occ = rg() < 0.62 ? 1 + Math.floor(rg() * Math.min(cap, kind === "gondola" ? 5 : cap)) : 0;
          const seats = []; for (let k = 0; k < cap; k++) seats.push(k);
          for (let k = seats.length - 1; k > 0; k--) { const j = Math.floor(rg() * (k + 1)); [seats[k], seats[j]] = [seats[j], seats[k]]; }
          for (let k = 0; k < occ; k++) {
            const sk = seats[k]; let sx, sz = 0, face = 0;
            if (kind === "gondola") { const row = sk < 3 ? 0 : 1, col = sk % 3; sx = (col - 1) * 0.45; sz = row ? 0.68 : -0.68; face = row ? Math.PI : 0; }
            else sx = (sk - (cap - 1) / 2) * 0.56;
            const sy = -l.D.hang + (kind === "gondola" ? 0.5 : 0.2) + 0.14;
            person({ x: 0, z: 0, y: -500, pose: "sit", rider: { l, c, sx, sy, sz, face, st: 0, t: 0 }, scale: 0.95 + rg() * 0.1, hatKind: rg() < 0.4 ? "helmet" : undefined });
          }
        });
      }
    }

    for (let k = 0; k < 8; k++) netPeople.push(person({ net: true, x: 0, z: 0, y: -500, yaw: 0, pose: "stand", jacket: [0xe8452a, 0x2f7de1, 0x2fb36b, 0xf2c21a, 0xb15be0, 0x14b8c4, 0xe85a9a, 0xf2f2f2][k], pants: 0x1d2430, hat: [0x111111, 0xf2f2f2, 0xe8452a, 0x2f7de1, 0x2fb36b, 0xf2c21a, 0xb15be0, 0x14b8c4][k], hatKind: "helmet", scale: 1, hipH: 0.93 }));
    const selfAv = person({ net: true, self: true, x: 0, z: 0, y: -500, yaw: 0, pose: "stand", jacket: 0xf4c542, pants: 0x1d2430, hat: 0x111111, hatKind: "helmet", scale: 1, hipH: 0.93 }); // you, as others see you (shown in photo mode)
    const crowd = (() => {
      const JACKETS = [0xb0262c, 0x1d3a6b, 0x111214, 0xf2f2f2, 0xe86a1a, 0x2d5a3a, 0x6a2a6a, 0xd8b048, 0x3a7ab8, 0x8a1a2a, 0xc8c0b0, 0x14a0a0];
      const PANTS = [0x15171a, 0x1d2430, 0x2a2a2a, 0x3a3a40, 0xf2f2f2, 0x4a3a2a, 0x1d3a2a];
      const HATS = [0xb0262c, 0xf2f2f2, 0x1d3a6b, 0xe8b84a, 0x2d5a3a, 0x111111, 0xd85a8a, 0x8a6a4a];
      const HAIR = [0x2a1a10, 0x4a2a14, 0x8a6a3a, 0xd8b878, 0x111111, 0x6a3a1a];
      const SKINS = [0xf1c8a8, 0xd9a47e, 0xa8714f, 0x7a4a32, 0xe8b894, 0xc89070];
      const rr = mulberry32(5150), rp = (a) => a[Math.floor(rr() * a.length)];
      const N = people.length;
      for (const p of people) {
        p.jacket ??= rp(JACKETS); p.pants ??= rp(PANTS); p.boot ??= rp([0x111111, 0xf2f2f2, 0x1f6fd1, 0xd02a2a, 0x2a2a2a]);
        p.skin ??= rp(SKINS); p.hatKind ??= rr() < 0.75 ? "beanie" : "hair"; p.hat ??= p.hatKind === "hair" ? rp(HAIR) : p.hatKind === "helmet" ? rp([0x111111, 0xf2f2f2, 0xd02a2a, 0x1f6fd1]) : rp(HATS);
        p.scale ??= 0.92 + rr() * 0.16; p.phase = rr() * 100; p.hipH ??= 0.93; p.yaw ??= 0;
        if (p.y === undefined && !p.path && p.trail === undefined) p.y = sampleHeight(p.x, p.z) + 0.04;
        if (p.solid) addObstacle({ x: p.x, z: p.z, y: p.y - 0.1, h: 1.9, r: 0.3 });
        if (p.pose === "stand" || p.pose === "talk" || p.pose === "warm" || p.pose === "browse" || p.pose === "carry") addObstacle({ x: p.x, z: p.z, y: p.y - 0.1, h: 1.9, r: 0.28 });
      }
      const puffMat = plain(0xffffff, 0.48, 0.02), clothM = plain(0xffffff, 0.85), skinMat = plain(0xffffff, 0.6), bootM = plain(0xffffff, 0.35, 0.1), knitMat = plain(0xffffff, 0.95);
      const parts = {};
      const mk = (name, geo, mat, count) => {
        const m = new THREE.InstancedMesh(geo, mat, count);
        m.castShadow = true; m.receiveShadow = true; m.frustumCulled = false;
        m.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
        m.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(count * 3), 3);
        scene.add(m); parts[name] = m; return m;
      };
      const torsoG = new THREE.CapsuleGeometry(0.17, 0.3, 4, 10); torsoG.scale(1.08, 1, 0.78);
      const hipG = new THREE.CapsuleGeometry(0.15, 0.08, 4, 10); hipG.scale(1.05, 1, 0.8);
      const headG = new THREE.SphereGeometry(0.105, 14, 10); headG.scale(1, 1.13, 1.04);
      const beanieG = new THREE.SphereGeometry(0.117, 14, 8, 0, Math.PI * 2, 0, Math.PI * 0.55);
      const helmetG = new THREE.SphereGeometry(0.135, 14, 8, 0, Math.PI * 2, 0, Math.PI * 0.58);
      const pomG = new THREE.SphereGeometry(0.045, 8, 6);
      const scarfG = new THREE.TorusGeometry(0.085, 0.04, 6, 14).rotateX(Math.PI / 2);
      const uArmG = new THREE.CapsuleGeometry(0.06, 0.2, 3, 8).translate(0, -0.15, 0);
      const fArmG = new THREE.CapsuleGeometry(0.05, 0.18, 3, 8).translate(0, -0.13, 0);
      const handG = new THREE.SphereGeometry(0.048, 8, 6).translate(0, -0.03, 0);
      const thighG = new THREE.CapsuleGeometry(0.078, 0.3, 3, 8).translate(0, -0.22, 0);
      const shinG = new THREE.CapsuleGeometry(0.066, 0.28, 3, 8).translate(0, -0.21, 0);
      const bootG = new THREE.BoxGeometry(0.12, 0.15, 0.28).translate(0, -0.045, 0.045);
      mk("torso", torsoG, puffMat, N); mk("hip", hipG, clothM, N); mk("head", headG, skinMat, N);
      mk("hat", beanieG, knitMat, N); mk("helm", helmetG, bootM, N); mk("pom", pomG, knitMat, N); mk("scarf", scarfG, knitMat, N);
      mk("uArm", uArmG, puffMat, N * 2); mk("fArm", fArmG, puffMat, N * 2); mk("hand", handG, skinMat, N * 2);
      mk("thigh", thighG, clothM, N * 2); mk("shin", shinG, clothM, N * 2); mk("boot", bootG, bootM, N * 2);
      const skiG = new THREE.BoxGeometry(0.09, 0.025, 1.7); { const pa = skiG.attributes.position; for (let k = 0; k < pa.count; k++) { const zz = pa.getZ(k); if (zz > 0.7) pa.setY(k, pa.getY(k) + (zz - 0.7) * 0.12); } skiG.computeVertexNormals(); }
      const boardG = new THREE.BoxGeometry(1.5, 0.03, 0.27); { const pa = boardG.attributes.position; for (let k = 0; k < pa.count; k++) { const xx = Math.abs(pa.getX(k)); if (xx > 0.62) pa.setY(k, pa.getY(k) + (xx - 0.62) * 0.18); } boardG.computeVertexNormals(); }
      const poleG = new THREE.CylinderGeometry(0.009, 0.009, 1.15, 5).translate(0, -0.575, 0);
      mk("ski", skiG, bootM, N * 2); mk("board", boardG, bootM, N); mk("pole", poleG, puffMat, N * 2);
      const skiers = people.filter((p) => p.trail !== undefined);
      skiers.forEach((p, k) => { p.fin = k % 3 === 0; });
      const col = new THREE.Color(), zero = new THREE.Matrix4().makeScale(0, 0, 0);
      const SC = ["#c33", "#fff", "#c90", "#246", "#2a5"].map((h) => new THREE.Color(h));
      people.forEach((p, i) => {
        const set = (n, k, hex) => parts[n].setColorAt(k, col.set(hex));
        set("torso", i, p.jacket); set("hip", i, p.pants); set("head", i, p.skin); set("hat", i, p.hat); set("helm", i, p.hat); set("pom", i, rp([0xffffff, 0xf2f2f2, 0xd02a2a, 0x111111]));
        parts.scarf.setColorAt(i, SC[i % SC.length]);
        for (const s of [0, 1]) { set("uArm", i * 2 + s, p.jacket); set("fArm", i * 2 + s, p.jacket); set("hand", i * 2 + s, rr() < 0.5 ? p.skin : rp([0x111111, 0x2a2a2a, 0x7a2a1a])); set("thigh", i * 2 + s, p.pants); set("shin", i * 2 + s, p.pants); set("boot", i * 2 + s, p.boot); }
      });
      people.forEach((p, i) => {
        parts.board.setColorAt(i, col.set(p.skiCol || 0xffffff)); for (const s of [0, 1]) { parts.ski.setColorAt(i * 2 + s, col.set(p.skiCol || 0xffffff)); parts.pole.setColorAt(i * 2 + s, col.set(0x222222)); }
        if (p.pose !== "ski" && p.pose !== "glide") { parts.ski.setMatrixAt(i * 2, zero); parts.ski.setMatrixAt(i * 2 + 1, zero); parts.pole.setMatrixAt(i * 2, zero); parts.pole.setMatrixAt(i * 2 + 1, zero); }
        if (p.pose !== "board") parts.board.setMatrixAt(i, zero);
      });
      for (const k in parts) parts[k].instanceColor.needsUpdate = true;
      const R0 = new THREE.Matrix4(), P0 = new THREE.Matrix4(), S0 = new THREE.Matrix4(), A = new THREE.Matrix4(), B = new THREE.Matrix4(), t = new THREE.Matrix4();
      const tr = (m, x, y, z) => m.multiply(t.makeTranslation(x, y, z));
      const rx = (m, a) => m.multiply(t.makeRotationX(a)), ry2 = (m, a) => m.multiply(t.makeRotationY(a)), rz = (m, a) => m.multiply(t.makeRotationZ(a));
      let acc = 0, tickN = 0, crowdCast = true;
      const e1c = new THREE.Euler(), qc = new THREE.Quaternion(), vtmp = new THREE.Vector3();
      /* ---- base-plaza routine for finishing skiers: glide to a rack, unclip, hang the skis, then wander / warm up at a firepit / pop into the lodge, and come back for the skis ---- */
      const PL = { door: null, deck: null };
      const plazaFire = () => firepits.filter((fp) => Math.hypot(fp.pos.x + 25, fp.pos.z - 955) < 70);
      const zeroM = zero;
      const slotMat = (x, z, sg, lean) => { const m = new THREE.Matrix4(); m.makeTranslation(x, sampleHeight(x, z) + 0.83, z + sg * 0.43); m.multiply(t.makeRotationX(-Math.PI / 2 + 0.05 * sg)); m.multiply(t.makeRotationZ(0)); return m; };
      const walkTo = (p, tx, tz, sp, dtv) => { const dx = tx - p.x, dz = tz - p.z, d = Math.hypot(dx, dz); if (d < 0.25) return true; const ty = Math.atan2(dx, dz); let dy = ty - p.yaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy)); p.yaw += dy * Math.min(1, dtv * 7); const m = Math.min(d, sp * dtv); p.x += (dx / d) * m; p.z += (dz / d) * m; p.y = sampleHeight(p.x, p.z) + 0.04; p.wph = (p.wph || 0) + dtv * sp * 1.75; return false; };
      const plazaStep = (p, i, dtv, now) => {
        const M = p.mode; p.mt = (p.mt || 0) + dtv; p.lean = 0;
        if (M === "toRack") { // glide in, braking
          const dd = Math.hypot(p.rx - p.x, p.rz + p.rside - p.z), sp = Math.min(9, 0.8 + dd * 0.5);
          const arrived = walkTo(p, p.rx, p.rz + p.rside * 1.0, sp, dtv);
          p.pose = "glide"; p.lean = 0;
          if (arrived || p.mt > 16) { p.mode = "unclip"; p.mt = 0; p.yaw = p.rside > 0 ? Math.PI : 0; }
        } else if (M === "unclip") { // step out of the bindings and rack the skis
          p.pose = "unclip";
          if (p.mt > 0.9 && !p.racked) {
            p.racked = true;
            for (const sd of [0, 1]) { parts.pole.setMatrixAt(i * 2 + sd, zeroM); }
            const sx = p.rx, sg = p.rside; // stand the skis in the rack slot
            for (const sd of [0, 1]) { const mm = new THREE.Matrix4().makeTranslation(sx + (sd ? 0.09 : -0.09), sampleHeight(sx, p.rz) + 0.84, p.rz + sg * 0.43); mm.multiply(t.makeRotationX(-Math.PI / 2 + 0.2 * -sg)); parts.ski.setMatrixAt(i * 2 + sd, mm); }
          }
          if (p.mt > 1.9) {
            p.mode = "stroll"; p.mt = 0;
            const r = Math.random(), fires = plazaFire(), lodge = ML;
            const door = { x: lodge.x + 10, z: lodge.z - 11 };
            if (r < 0.34 && fires.length) { const fp = fires[Math.floor(Math.random() * fires.length)], a = Math.random() * 6.28; p.route = [[fp.pos.x + Math.cos(a) * 2.3, fp.pos.z + Math.sin(a) * 2.3]]; p.then = "warm"; p.dwell = 12 + Math.random() * 14; p.faceT = [fp.pos.x, fp.pos.z]; }
            else if (r < 0.62) { p.route = [[door.x, door.z - 5.5], [door.x, door.z - 0.8], [door.x, door.z + 1.8]]; p.then = "inside"; p.dwell = 18 + Math.random() * 25; }
            else { p.route = []; for (let k = 0; k < 3; k++) p.route.push([-62 + Math.random() * 62, 951.5 + Math.random() * 3.5]); p.then = "back"; p.dwell = 0; }
            p.ri = 0;
          }
        } else if (M === "stroll") {
          p.pose = "walk";
          if (p.ri < p.route.length) { if (walkTo(p, p.route[p.ri][0], p.route[p.ri][1], 1.35, dtv)) p.ri++; }
          else if (p.then === "warm") { p.mode = "warm"; p.mt = 0; }
          else if (p.then === "inside") { p.mode = "inside"; p.mt = 0; }
          else { p.mode = "return"; p.mt = 0; }
        } else if (M === "warm") {
          p.pose = "warm"; if (p.faceT) { const ty = Math.atan2(p.faceT[0] - p.x, p.faceT[1] - p.z); let dy = ty - p.yaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy)); p.yaw += dy * Math.min(1, dtv * 4); }
          if (p.mt > p.dwell) { p.mode = "return"; p.mt = 0; }
        } else if (M === "inside") { // through the lodge doors, out of sight for a while
          p.y = -500; p.pose = "walk"; if (p.mt > p.dwell) { p.mode = "return"; p.mt = 0; p.y = sampleHeight(p.x, p.z) + 0.04; }
        } else if (M === "return") { // back to the rack, clip in, ski away
          p.pose = "walk"; p.y = p.y < -100 ? sampleHeight(p.x, p.z) + 0.04 : p.y;
          if (walkTo(p, p.rx, p.rz + p.rside * 1.0, 1.5, dtv)) { p.mode = "clip"; p.mt = 0; p.yaw = p.rside > 0 ? Math.PI : 0; }
        } else if (M === "clip") {
          p.pose = "unclip";
          if (p.mt > 1.6) { p.mode = undefined; p.racked = false; p.pose = p.pose0; p.zz = TRAILS[p.trail].z0 + 60 + Math.random() * 120; p.trail = Math.floor(Math.random() * TRAILS0_N); p.lane = (Math.random() - 0.5) * TRAILS[p.trail].hw * 1.1; }
        }
      };
      const update = (dt, now) => {
        acc += dt;
        if (acc < 1 / 40) return; // 40 Hz is plenty for background people
        const step = acc; acc = 0;
        tickN++;
        { // the 580 guests only join the shadow pass while one of them is actually inside the sun's shadow frustum (+/-75 m around the player)
          let nearC = false; for (let i = 0; i < people.length; i++) { const q0 = people[i]; if (q0.y > -100 && Math.abs(q0.x - P.pos.x) < 90 && Math.abs(q0.z - P.pos.z) < 90) { nearC = true; break; } }
          if (nearC !== crowdCast) { crowdCast = nearC; for (const k in parts) parts[k].castShadow = nearC; SH.force = true; }
        }
        people.forEach((p, i) => {
          const T = now + p.phase;
          if (p.net) { // another player (multiplayer): position / pose are driven by the net layer; chair riders are pinned to the local copy of their chair
            p.drawn = false;
            const sk = p.pose === "ski" || p.pose === "glide";
            if (p._sk !== sk) { p._sk = sk; if (!sk) for (const sd of [0, 1]) { parts.ski.setMatrixAt(i * 2 + sd, zero); parts.pole.setMatrixAt(i * 2 + sd, zero); } }
            if (p.nr && p.nr.c.pos) { const R = p.nr; e1c.set(R.c.pitch, R.c.yaw, R.c.roll); qc.setFromEuler(e1c); vtmp.set(R.sx, R.sy - p.hipH * p.scale, R.sz).applyQuaternion(qc).add(R.c.pos); p.x = vtmp.x; p.y = vtmp.y; p.z = vtmp.z; p.yaw = R.c.yaw + R.face; p.lean = 0; p.pose = "sit"; }
            if (((tickN + i) & 3) && (p.x - P.pos.x) * (p.x - P.pos.x) + (p.z - P.pos.z) * (p.z - P.pos.z) > 10000) return; // other players beyond 100 m: limbs and skis update on every 4th tick
          }
          if (p.rider) { // ---- lift passenger state machine ----
            const R = p.rider, c = R.c, l = R.l;
            const onLine = c.pos && c.d >= l.loadD - 3 && c.d < l.unloadD && !(P.riding && P.riding.c === c) && !c.netOcc;
            if (R.st === 0 && onLine) { R.st = 1; p.pose = "sit"; parts.ski.setMatrixAt(i * 2, zero); parts.ski.setMatrixAt(i * 2 + 1, zero); parts.pole.setMatrixAt(i * 2, zero); parts.pole.setMatrixAt(i * 2 + 1, zero); }
            else if (R.st === 1 && !onLine) {
              if (c.d >= l.unloadD && c.d < l.L + 2 && !(P.riding && P.riding.c === c)) { // ski off the top ramp
                R.st = 3; R.t = 0; p.pose = "standup"; p.suK = 0; R.ex = liftSys.exitInfo(l); p.lean = 0; R.jx = (Math.random() - 0.5) * 1.3; R.jz = (Math.random() - 0.5) * 1.3; R.dur = 1.0 + Math.random() * 0.3;
              } else { R.st = 0; p.y = -500; }
            }
            if (R.st === 3) { // stand-up: bar up, skis dip toward the ramp, knees extend, poles swing forward, then the glide-off
              R.t += step; const u = Math.min(1, R.t / R.dur), e = u * u * (3 - 2 * u); p.suK = e;
              e1c.set(c.pitch, c.yaw, c.roll); qc.setFromEuler(e1c); vtmp.set(R.sx, R.sy - p.hipH * p.scale, R.sz).applyQuaternion(qc).add(c.pos);
              p.x = vtmp.x + (R.ex.gx * 0.8 + R.jx) * e; p.z = vtmp.z + (R.ex.gz * 0.8 + R.jz) * e;
              p.y = lerp(vtmp.y, sampleHeight(p.x, p.z) + 0.03, Math.min(1, u * 2.2));
              let dy = Math.atan2(R.ex.gx, R.ex.gz) - p.yaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy)); p.yaw += dy * Math.min(1, step * 3.5); p.lean = 0;
              if (u >= 1) { R.st = 2; R.t = 0; p.pose = "glide"; R.vx = R.ex.gx * 2.7; R.vz = R.ex.gz * 2.7; R.px = p.x; R.pz = p.z; } // ~6 mph
            } else if (R.st === 2) {
              R.t += step; R.px += R.vx * step; R.pz += R.vz * step; R.vx *= 1 - 0.15 * step; R.vz *= 1 - 0.15 * step;
              p.x = R.px; p.z = R.pz; p.y = sampleHeight(p.x, p.z) + 0.03; p.lean = 0;
              if (R.t > 9) { R.st = 0; p.y = -500; p.pose = "sit"; parts.ski.setMatrixAt(i * 2, zero); parts.ski.setMatrixAt(i * 2 + 1, zero); parts.pole.setMatrixAt(i * 2, zero); parts.pole.setMatrixAt(i * 2 + 1, zero); }
            } else if (R.st === 1) {
              e1c.set(c.pitch, c.yaw, c.roll); qc.setFromEuler(e1c); vtmp.set(R.sx, R.sy - p.hipH * p.scale, R.sz).applyQuaternion(qc).add(c.pos);
              p.x = vtmp.x; p.y = vtmp.y; p.z = vtmp.z; p.yaw = c.yaw + R.face; p.lean = 0;
              p.pose = "sit";
            } else { p.y = -500; p.drawn = false; return; }
            // distant riders update at a quarter rate (position only moves at lift speed, so it is invisible at range)
            if (Math.hypot(p.x - P.pos.x, p.z - P.pos.z) > 150 && ((tickN + i) & 3)) return;
          } else if (p.trail !== undefined && p.mode) plazaStep(p, i, step, now);
          if (p.path) { // walk the route back and forth
            const pts = p.path, L = pts.length - 1;
            p.t += (p.dir * p.speed * step);
            if (p.t >= L) { p.t = L; p.dir = -1; } else if (p.t <= 0) { p.t = 0; p.dir = 1; }
            const k = Math.min(L - 1, Math.floor(p.t)), u = p.t - k, a = pts[k], b = pts[k + 1];
            p.x = a[0] + (b[0] - a[0]) * u; p.z = a[1] + (b[1] - a[1]) * u; p.y = sampleHeight(p.x, p.z) + 0.04;
            const ty = Math.atan2((b[0] - a[0]) * p.dir, (b[1] - a[1]) * p.dir);
            let dy = ty - p.yaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy)); p.yaw += dy * Math.min(1, step * 6);
            p.wph = (p.wph || 0) + step * p.speed * 1.75;
          }
          if (p.trail !== undefined && !p.mode) { // carve down the groomer, then catch a lift back up (respawn at the top)
            const t = TRAILS[p.trail];
            const fallen = p.hitT > 0; if (fallen) p.hitT -= step;
            if (!fallen) p.zz += p.speed * step;
            if (p.zz > 880 && p.fin && racks.length && (p.pose === "ski" || p.pose === "glide")) {
              const rk = racks[Math.floor(Math.random() * racks.length)];
              p.mode = "toRack"; p.mt = 0; p.pose0 = p.pose; p.rx = rk.x + (Math.random() - 0.5) * (rk.len - 1.4); p.rz = rk.z; p.rside = p.z > rk.z ? 1 : -1; p.racked = false;
            } else if (p.zz > 880) { p.zz = t.z0 + 60 + Math.random() * 120; p.trail = Math.floor(Math.random() * TRAILS0_N); p.lane = (Math.random() - 0.5) * TRAILS[p.trail].hw * 1.1; }
            const tt = TRAILS[p.trail]; if (!fallen) p.ph += (p.speed * step) / p.wave;
            const nx = tt.x(p.zz) + p.lane + Math.sin(p.ph) * p.amp, dxv = nx - p.x, dzv = p.zz - p.z;
            if (Math.abs(dzv) < 50 && (dxv || dzv)) p.yaw = Math.atan2(dxv, dzv);
            p.x = nx; p.z = p.zz; p.y = sampleHeight(p.x, p.z) + 0.03;
            p.lean = fallen ? 1.45 : -Math.cos(p.ph) * (p.pose === "board" ? 0.5 : 0.38);
            if (Math.abs(Math.cos(p.ph)) > 0.92 && Math.random() < step * 18) { const d2 = Math.hypot(p.x - P.pos.x, p.z - P.pos.z); if (d2 < 140) for (let k = 0; k < 3; k++) emit(p.x, p.y + 0.15, p.z, (Math.random() - 0.5) * 2 - Math.sin(p.yaw + Math.PI / 2 * Math.sign(p.lean)) * 2, 0.8 + Math.random(), (Math.random() - 0.5) * 2, 0.35 + Math.random() * 0.3, 0.9, 0.6, 0.6); }
          }
          const far = Math.hypot(p.x - P.pos.x, p.z - P.pos.z) > 260;
          if (far && p.drawn && !p.rider && !p.mode) return;
          p.drawn = true;
          let hip = p.hipH, lean = 0.04, tilt = 0, thL = 0, thR = 0, knL = 0.05, knR = 0.05, arL = 0.08, arR = 0.08, abL = 0.12, abR = 0.12, elL = 0.25, elR = 0.25, headY = 0, headP = 0, sway = 0;
          const br = Math.sin(T * 1.6) * 0.012; // breathing
          switch (p.pose) {
            case "walk": { const ph = p.wph * Math.PI, s = Math.sin(ph); thL = -0.42 * s; thR = 0.42 * s; knL = 0.08 + 0.55 * Math.max(0, -Math.sin(ph - 0.6)); knR = 0.08 + 0.55 * Math.max(0, Math.sin(ph - 0.6)); arL = 0.38 * s; arR = -0.38 * s; elL = elR = 0.35; hip += 0.025 * Math.abs(Math.cos(ph)) - 0.02; lean = 0.08; headY = Math.sin(T * 0.3) * 0.25; break; }
            case "sit": thL = thR = -1.5; knL = knR = 1.5; hip = p.hipH; arL = arR = -0.55; elL = elR = 0.9; lean = 0.05 + Math.sin(T * 0.4) * 0.04; headY = Math.sin(T * 0.23) * 0.35; elR += Math.max(0, Math.sin(T * 0.5)) * 0.6; break;
            case "stool": thL = thR = -1.35; knL = 1.05; knR = 1.25; hip = p.hipH; arL = arR = -0.7; elL = elR = 1.1; lean = 0.12; headY = Math.sin(T * 0.3) * 0.4; arR -= Math.max(0, Math.sin(T * 0.45)) * 0.5; break;
            case "lounge": thL = thR = -1.15; knL = 0.85; knR = 0.95; hip = p.hipH; tilt = -0.42; lean = -0.05; arL = arR = -0.2; abL = abR = 0.45; elL = elR = 0.7; headY = Math.sin(T * 0.2) * 0.3; headP = 0.25; break;
            case "warm": arL = arR = -1.05; elL = elR = 0.55; abL = abR = 0.05; lean = 0.1; sway = Math.sin(T * 0.7) * 0.03; break;
            case "talk": { const g = Math.sin(T * 1.9) * Math.sin(T * 0.7); arR = -0.5 - 0.45 * Math.max(0, g); elR = 1.0 + 0.4 * g; arL = 0.1 + 0.1 * Math.sin(T); elL = 0.3; headY = Math.sin(T * 0.8) * 0.18; sway = Math.sin(T * 0.5) * 0.04; break; }
            case "bar": arL = arR = -0.9 + Math.sin(T * 3) * 0.12; elL = elR = 0.9; abL = abR = 0.05; lean = 0.18; headP = 0.25; sway = Math.sin(T * 1.5) * 0.08; break;
            case "browse": arR = -0.85 - 0.35 * Math.max(0, Math.sin(T * 0.6)); elR = 0.4; headP = 0.32 + 0.1 * Math.sin(T * 0.4); headY = Math.sin(T * 0.35) * 0.4; lean = 0.08; break;
            case "standup": { const e = p.suK || 0; hip = lerp(p.hipH || 0.5, 0.9, e); thL = thR = lerp(-1.5, -0.2, e); knL = knR = lerp(1.5, 0.4, e); lean = lerp(0.05, 0.14, e); arL = arR = lerp(-0.55, -0.5, e); abL = abR = 0.26 * e; elL = elR = lerp(0.9, 0.75, e); break; }
            case "glide": hip = 0.9; thL = thR = -0.2; knL = knR = 0.4; lean = 0.14; arL = arR = -0.5; abL = abR = 0.26; elL = elR = 0.75; headY = Math.sin(T * 0.3) * 0.25; sway = Math.sin(T * 0.5) * 0.02; break;
            case "ski": hip = 0.8; thL = thR = -0.55; knL = knR = 0.95; lean = 0.32; arL = arR = -0.55; abL = abR = 0.32; elL = elR = 0.75; headP = -0.1; tilt = 0; break;
            case "board": hip = 0.82; thL = thR = -0.5; knL = knR = 0.85; lean = 0.18; arL = -0.2; arR = 0.25; abL = abR = 0.7; elL = elR = 0.4; headY = 1.3; break;
            case "unclip": hip = 0.62; thL = thR = -0.9; knL = knR = 1.5; lean = 0.95; arL = arR = -0.4; abL = abR = 0.15; elL = elR = 0.5; headP = 0.4; break;
            case "carry": arR = -2.6; elR = 1.9; abR = 0.1; arL = 0.15 + 0.08 * Math.sin(T); sway = Math.sin(T * 0.6) * 0.03; break;
            default: arL = 0.06 + Math.sin(T * 0.5) * 0.03; arR = 0.06 - Math.sin(T * 0.5) * 0.03; sway = Math.sin(T * 0.35) * 0.035; headY = Math.sin(T * 0.27) * 0.3;
          }
          const sc = p.scale;
          R0.makeTranslation(p.x, p.y, p.z); ry2(R0, p.yaw + (p.pose === "board" ? Math.PI / 2 : 0)); if (p.lean) rz(R0, p.pose === "board" ? 0 : p.lean); if (p.lean && p.pose === "board") rx(R0, -p.lean); R0.multiply(t.makeScale(sc, sc, sc));
          if (p.pose === "ski" || p.pose === "glide" || p.pose === "standup") {
            const su = p.pose === "standup", ek = su ? (p.suK || 0) : 1;
            for (const sd of [0, 1]) { const sg = sd ? 1 : -1; A.copy(R0); tr(A, sg * 0.13, 0.025, 0.05); if (su) rx(A, 0.35 * (1 - ek) + 0.14 * Math.sin(Math.PI * ek)); parts.ski.setMatrixAt(i * 2 + sd, A); B.copy(R0); tr(B, sg * 0.36, 0.95, 0.28); rx(B, 0.55 + (su ? 0.8 * (1 - ek) : 0)); rz(B, sg * 0.12); parts.pole.setMatrixAt(i * 2 + sd, B); }
          } else if (p.pose === "board") { A.copy(R0); tr(A, 0, 0.03, 0); parts.board.setMatrixAt(i, A); }
          P0.copy(R0); tr(P0, sway, hip, 0); rx(P0, tilt);
          parts.hip.setMatrixAt(i, A.copy(P0).multiply(t.makeTranslation(0, 0.02, 0)));
          S0.copy(P0); rx(S0, lean); rz(S0, sway * 0.8);
          parts.torso.setMatrixAt(i, A.copy(S0).multiply(t.makeTranslation(0, 0.3 + br, 0)));
          const sh = A.copy(S0); tr(sh, 0, 0.6 + br, 0);
          parts.scarf.setMatrixAt(i, B.copy(sh));
          const hd = B.copy(sh); tr(hd, 0, 0.16, 0); ry2(hd, headY); rx(hd, headP);
          parts.head.setMatrixAt(i, hd);
          const hk = p.hatKind;
          parts.hat.setMatrixAt(i, hk === "helmet" ? zero : A.copy(hd).multiply(t.makeTranslation(0, hk === "hair" ? 0.012 : 0.03, -0.008)).multiply(t.makeScale(hk === "hair" ? 0.98 : 1, hk === "hair" ? 0.75 : 1, 1.02)));
          parts.helm.setMatrixAt(i, hk === "helmet" ? A.copy(hd).multiply(t.makeTranslation(0, 0.015, 0)) : zero);
          parts.pom.setMatrixAt(i, hk === "beanie" ? A.copy(hd).multiply(t.makeTranslation(0, 0.15, -0.01)) : zero);
          for (const sd of [0, 1]) {
            const sg = sd ? 1 : -1, j = i * 2 + sd;
            const ar = sd ? arR : arL, ab = sd ? abR : abL, el = sd ? elR : elL, th = sd ? thR : thL, kn = sd ? knR : knL;
            A.copy(S0); tr(A, sg * 0.215, 0.55 + br, 0); rz(A, sg * ab); rx(A, ar);
            parts.uArm.setMatrixAt(j, A);
            tr(A, 0, -0.3, 0); rx(A, -el);
            parts.fArm.setMatrixAt(j, A);
            tr(A, 0, -0.27, 0);
            parts.hand.setMatrixAt(j, A);
            B.copy(P0); tr(B, sg * (p.pose === "board" ? 0.24 : 0.1), -0.02, 0); rx(B, th);
            parts.thigh.setMatrixAt(j, B);
            tr(B, 0, -0.45, 0); rx(B, kn);
            parts.shin.setMatrixAt(j, B);
            tr(B, 0, -0.43, 0); rx(B, -th - kn - tilt);
            parts.boot.setMatrixAt(j, B);
          }
        });
        for (const k in parts) parts[k].instanceMatrix.needsUpdate = true;
      };
      return { update, count: N };
    })();

    // ---- finalize: merge kit + build instanced meshes ----
    for (const [mat, list] of kit) {
      const g = mergeGeometries(list, false);
      list.forEach((x) => x.dispose());
      if (!g) continue;
      const mesh = new THREE.Mesh(g, mat);
      mesh.castShadow = mesh.receiveShadow = true;
      scene.add(mesh);
    }
    const _offMats = new Map(); // detail pieces are nudged toward the camera so they win every tie against the merged shell surface they sit on
    const offMat = (m) => {
      if (m.polygonOffset || m.transparent || m.depthWrite === false) return m;
      let c = _offMats.get(m);
      if (!c) { c = m.clone(); c.onBeforeCompile = m.onBeforeCompile; c.customProgramCacheKey = m.customProgramCacheKey; c.userData = m.userData; c.polygonOffset = true; c.polygonOffsetFactor = -1; c.polygonOffsetUnits = -1; _offMats.set(m, c); }
      return c;
    };
    for (const e of inst.values()) {
      const im = new THREE.InstancedMesh(e.geo, offMat(e.mat), e.ms.length);
      const c = new THREE.Color();
      e.ms.forEach((m, i) => { im.setMatrixAt(i, m); if (e.colored) im.setColorAt(i, c.setHex(e.cs[i])); });
      im.castShadow = e.shadow; im.receiveShadow = true;
      im.computeBoundingSphere();
      scene.add(im);
    }

    /* ---------- first-person skis (camera-attached) ---------- */
    const deckTex = tex(genSkiTopsheet(), true);
    deckTex.wrapS = deckTex.wrapT = THREE.ClampToEdgeWrapping;
    const deckMat = new THREE.MeshStandardMaterial({ map: deckTex, roughness: 0.32, metalness: 0.15, envMapIntensity: 1.2 });
    const edgeMat = new THREE.MeshStandardMaterial({ color: 0xd4d9de, metalness: 1, roughness: 0.2, envMapIntensity: 1.5 });
    const bindMat = new THREE.MeshStandardMaterial({ color: 0x23262b, metalness: 0.7, roughness: 0.35 });
    const SKI_L = 1.75;
    const RB = (w, h, d, r, seg = 3) => new RoundedBoxGeometry(w, h, d, seg, r);
    const gear = (parent, geo, mat, x = 0, y = 0, z = 0, rx = 0, ry = 0, rz = 0) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.rotation.set(rx, ry, rz); m.frustumCulled = false; m.castShadow = false; parent.add(m); return m; };
    const baseMat = new THREE.MeshStandardMaterial({ color: 0x0b0c0e, roughness: 0.5, metalness: 0.1 });
    const makeSkiPart = (w, hgt, xOff, yOff, isEdge, side, wseg = 1, round = false) => {
      const g = new THREE.BoxGeometry(w, hgt, SKI_L, wseg, 1, 72);
      const p = g.attributes.position;
      for (let i = 0; i < p.count; i++) {
        let x = p.getX(i), y = p.getY(i);
        const z = p.getZ(i);
        const s = -z / SKI_L + 0.5; // 0 tail .. 1 tip
        const c = 2 * s - 1;
        const widen = 0.11 * c * c; // sidecut
        if (round && y > 0) { const xn = x / (w / 2); y += 0.0075 * (1 - xn * xn) - (Math.abs(xn) > 0.98 ? 0.0035 : 0); } // domed topsheet with chamfered shoulders
        if (isEdge) x += xOff + side * widen * 0.0475;
        else x *= 1 + widen;
        if (s > 0.9) { const k = (s - 0.9) / 0.1; x *= Math.sqrt(Math.max(0.0, 1 - 0.88 * k * k)); } // rounded shovel
        else if (s < 0.045) { const k = (0.045 - s) / 0.045; x *= Math.sqrt(Math.max(0.0, 1 - 0.7 * k * k)); } // rounded tail
        const tip = smoothstep(0.84, 1, s), tail = smoothstep(0.1, 0, s);
        y += yOff + 0.11 * tip * tip + 0.035 * tail * tail;
        p.setXYZ(i, x, y, z);
      }
      g.computeVertexNormals();
      g.userData.base = Float32Array.from(p.array);
      return g;
    };
    const skiGeos = [];
    const bindPlate = new THREE.MeshPhysicalMaterial({ color: 0x15171b, roughness: 0.38, metalness: 0.3, clearcoat: 0.5 });
    const bindAccent = new THREE.MeshStandardMaterial({ color: 0xff5a1f, roughness: 0.38, metalness: 0.25 });
    const bindSteel = new THREE.MeshStandardMaterial({ color: 0xc4cad0, roughness: 0.22, metalness: 1, envMapIntensity: 1.6 });
    const buildSki = (sd = 0) => {
      const grp = new THREE.Group();
      grp.rotation.order = "YXZ";
      const deck = makeSkiPart(0.095, 0.02, 0, 0, false, 0, 10, true);
      const base = makeSkiPart(0.09, 0.008, 0, -0.0135, false, 0, 1, false);
      const eL = makeSkiPart(0.006, 0.011, -0.0475, -0.0085, true, -1);
      const eR = makeSkiPart(0.006, 0.011, 0.0475, -0.0085, true, 1);
      [[deck, deckMat], [base, baseMat], [eL, edgeMat], [eR, edgeMat]].forEach(([g, m]) => { gear(grp, g, m); skiGeos.push(g); });
      // alpine binding: riser plate, toe piece with wings and DIN dial, heel piece with a spring tower and retracted brake arms
      const binding = new THREE.Group(); binding.position.y = 0.035; grp.add(binding);
      gear(binding, RB(0.074, 0.044, 0.31, 0.014), bindPlate, 0, 0.0, 0.0);
      gear(binding, RB(0.075, 0.006, 0.2, 0.003), bindAccent, 0, 0.021, 0.0);
      gear(binding, RB(0.084, 0.04, 0.062, 0.016), bindPlate, 0, 0.012, -0.152); // toe housing
      gear(binding, RB(0.05, 0.018, 0.034, 0.008), bindAccent, 0, 0.03, -0.156);
      gear(binding, new THREE.CylinderGeometry(0.011, 0.011, 0.008, 16), bindSteel, 0, 0.036, -0.144);
      for (const x of [-1, 1]) gear(binding, RB(0.016, 0.01, 0.046, 0.004), bindSteel, x * 0.036, 0.029, -0.13, 0, x * 0.18, 0); // toe wings that clamp the boot lug
      gear(binding, RB(0.082, 0.048, 0.07, 0.016), bindPlate, 0, 0.015, 0.152); // heel housing
      gear(binding, RB(0.07, 0.03, 0.026, 0.01), bindPlate, 0, 0.04, 0.178, -0.35); // heel cup
      gear(binding, new THREE.CylinderGeometry(0.01, 0.012, 0.038, 14), bindSteel, 0, 0.05, 0.168); // spring tower
      gear(binding, RB(0.042, 0.006, 0.03, 0.002), bindAccent, 0, 0.041, 0.138);
      for (const x of [-1, 1]) { // brake arms folded up beside the sole
        gear(binding, new THREE.CylinderGeometry(0.0032, 0.0032, 0.19, 8), bindSteel, x * 0.058, 0.022, 0.07, Math.PI / 2, 0, 0);
        gear(binding, new THREE.CylinderGeometry(0.0034, 0.0034, 0.03, 8), bindSteel, x * 0.058, 0.01, 0.168);
        gear(binding, RB(0.012, 0.008, 0.026, 0.003), baseMat, x * 0.058, 0.022, -0.03); // brake pad
      }
      grp.userData.binding = binding;
      return grp;
    };
    const _seatR = new THREE.Euler(), _seatP = new THREE.Vector3();
    const skisRoot = new THREE.Group();
    const skiL = buildSki(), skiR = buildSki();
    skisRoot.add(skiL, skiR);
    // gloved hands that reach in for grabs
    const gloveLeather = new THREE.MeshStandardMaterial({ color: 0x2a2623, roughness: 0.58, metalness: 0 });
    const gloveFabric = new THREE.MeshStandardMaterial({ color: 0x17191d, roughness: 0.88, metalness: 0 });
    const gloveAccent = new THREE.MeshStandardMaterial({ color: 0xff5a1f, roughness: 0.6 });
    const gloveVelcro = new THREE.MeshStandardMaterial({ color: 0x0c0d0f, roughness: 0.95 });
    const finger = (parent, x, y, z, len, r, rx, rz = 0) => { // padded, slightly curled finger
      const a = gear(parent, new THREE.CapsuleGeometry(r, len, 4, 10), gloveLeather, x, y, z, rx, 0, rz);
      return a;
    };
    const makeGlove = (side) => {
      const g = new THREE.Group();
      gear(g, RB(0.1, 0.034, 0.11, 0.014), gloveLeather, 0, 0, 0);                     // palm
      gear(g, RB(0.098, 0.03, 0.05, 0.012), gloveFabric, 0, 0.012, 0.01);              // padded knuckle back
      [-0.036, -0.012, 0.012, 0.036].forEach((x, i) => { const L = [0.05, 0.058, 0.054, 0.042][i]; finger(g, x, -0.006, -0.082 - L * 0.1, L, 0.0125, 1.25 - i * 0.02); });
      gear(g, new THREE.CapsuleGeometry(0.0135, 0.046, 4, 10), gloveLeather, side * 0.062, -0.008, -0.03, 1.2, 0, side * -0.65); // thumb
      gear(g, new THREE.CylinderGeometry(0.047, 0.04, 0.1, 18).rotateX(Math.PI / 2), gloveFabric, 0, 0.004, 0.105);         // gauntlet
      gear(g, new THREE.TorusGeometry(0.0445, 0.008, 6, 20).rotateY(Math.PI / 2).rotateZ(Math.PI / 2), gloveVelcro, 0, 0.004, 0.075); // wrist strap
      gear(g, new THREE.TorusGeometry(0.0435, 0.005, 6, 20).rotateY(Math.PI / 2).rotateZ(Math.PI / 2), gloveAccent, 0, 0.004, 0.098);
      g.visible = false;
      skisRoot.add(g);
      return g;
    };
    const gloveL = makeGlove(-1), gloveR = makeGlove(1);
    const _offQ = new THREE.Quaternion(), _offE = new THREE.Euler();
    const rig = new THREE.Group(); camera.add(rig); rig.add(skisRoot);
    /* ---------- first-person body: insulated ski pants, IK knees, buckle boots, carbon poles in gloved hands ---------- */
    const bodyRig = (() => {
      const pantsMat = plain(0x1c2027, 0.78), pantsSeam = plain(0x2c323c, 0.7), shellMat = plain(0x2a2f38, 0.38, 0.08), shellDark = plain(0x16181c, 0.4, 0.1);
      const buckleMat = plain(0xc8cdd2, 0.25, 1), strapMat = plain(0x111214, 0.6), soleMat = plain(0x0c0c0d, 0.9);
      const carbonMat = plain(0x15171a, 0.25, 0.3), alloyMat = plain(0xb8c0c8, 0.25, 1), gripMat = plain(0x0e0f10, 0.85), basketMat = plain(0x111111, 0.55);
      const basketMatP = new THREE.MeshStandardMaterial({ color: 0x1d2024, roughness: 0.5, metalness: 0.15 });
      const root = new THREE.Group(); rig.add(root);
      const nf = (m) => { m.frustumCulled = false; m.castShadow = false; return m; };
      const bShell = new THREE.MeshPhysicalMaterial({ color: 0x1b1f26, roughness: 0.3, metalness: 0.05, clearcoat: 0.75, clearcoatRoughness: 0.18, envMapIntensity: 1.3 });
      const bShellD = bShell.clone(); bShellD.side = THREE.DoubleSide;
      const bAccent = new THREE.MeshPhysicalMaterial({ color: 0xff5a1f, roughness: 0.34, metalness: 0.05, clearcoat: 0.6, clearcoatRoughness: 0.22 });
      const bRubber = new THREE.MeshStandardMaterial({ color: 0x0b0b0c, roughness: 0.94 });
      const bFabric = new THREE.MeshStandardMaterial({ color: 0x15171a, roughness: 0.9 });
      const bMetal = new THREE.MeshStandardMaterial({ color: 0xcfd4d9, roughness: 0.2, metalness: 1, envMapIntensity: 1.6 });
      const bLever = new THREE.MeshStandardMaterial({ color: 0xff5a1f, roughness: 0.28, metalness: 0.85, envMapIntensity: 1.4 });
      const logoCv = document.createElement("canvas"); logoCv.width = 256; logoCv.height = 128;
      { const c = logoCv.getContext("2d"); c.fillStyle = "#ff5a1f"; c.fillRect(0, 54, 256, 6); c.fillStyle = "#f2f4f6"; c.font = "italic 900 54px Helvetica, Arial, sans-serif"; c.textAlign = "center"; c.textBaseline = "alphabetic"; c.fillText("ALPINE", 128, 46); c.font = "700 22px Helvetica, Arial, sans-serif"; c.fillText("RACE 130", 128, 92); }
      const logoTex = new THREE.CanvasTexture(logoCv); logoTex.colorSpace = THREE.SRGBColorSpace; logoTex.anisotropy = maxAniso;
      const bLogo = new THREE.MeshStandardMaterial({ map: logoTex, transparent: true, roughness: 0.5, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
      const bLogo2 = new THREE.MeshStandardMaterial({ color: 0xe9edf0, roughness: 0.4 });
      // legs: unit-length tapered cylinders, aligned to +y, scaled to the bone length each frame
      const thighG = new THREE.CylinderGeometry(0.068, 0.058, 1, 12, 1).translate(0, 0.5, 0);
      const shinG = new THREE.CylinderGeometry(0.056, 0.05, 1, 12, 1).translate(0, 0.5, 0);
      const legs = [-1, 1].map((sd) => {
        const thigh = nf(new THREE.Mesh(thighG, pantsMat)), shin = nf(new THREE.Mesh(shinG, pantsMat));
        const knee = nf(new THREE.Mesh(new THREE.SphereGeometry(0.064, 12, 8), pantsSeam));
        const hipBall = nf(new THREE.Mesh(new THREE.SphereGeometry(0.078, 12, 8), pantsMat));
        root.add(thigh, shin, knee, hipBall);
        // race-style four-buckle boot: sculpted lower shell, cuff with overlap, instep ladders, power strap, lugged sole
        const boot = new THREE.Group();
        const bpart = (geo, m, x, y, z, rx = 0, ry = 0, rz = 0) => gear(boot, geo, m, x, y, z, rx, ry, rz);
        const tOf = (z) => 1 - smoothstep(0, 0.4, (z + 0.155) / 0.31);
        const lg = new RoundedBoxGeometry(0.106, 0.092, 0.31, 6, 0.036);
        { const p = lg.attributes.position; for (let i = 0; i < p.count; i++) { let x = p.getX(i), y = p.getY(i); const z = p.getZ(i), t = tOf(z), h = smoothstep(0.72, 1, (z + 0.155) / 0.31);
            x *= 1 - 0.22 * t - 0.1 * h; if (y > 0) y *= 1 - 0.5 * t; p.setXYZ(i, x, y, z); } lg.computeVertexNormals(); }
        bpart(lg, bShell, 0, 0.06, 0);
        bpart(RB(0.113, 0.02, 0.326, 0.008), bRubber, 0, 0.011, 0);                                        // sole
        bpart(RB(0.115, 0.026, 0.05, 0.008), bRubber, 0, 0.013, -0.146); bpart(RB(0.115, 0.026, 0.05, 0.008), bRubber, 0, 0.013, 0.146); // toe + heel lugs
        bpart(RB(0.098, 0.016, 0.07, 0.006), bAccent, 0, 0.046, -0.128, 0.0);                              // coloured toe bumper
        const yTop = (z) => 0.06 + 0.046 * (1 - 0.5 * tOf(z));
        // cuff
        const cuff = new THREE.Group(); cuff.position.set(0, 0.172, 0.04); cuff.rotation.x = 0.22; boot.add(cuff);
        const cyl = gear(cuff, new THREE.CylinderGeometry(0.06, 0.054, 0.17, 28, 1, true), bShellD, 0, 0, 0); cyl.scale.x = 0.92;
        gear(cuff, new THREE.TorusGeometry(0.057, 0.0065, 8, 28).rotateX(Math.PI / 2), bFabric, 0, 0.085, 0).scale.x = 0.92; // padded collar
        gear(cuff, new THREE.TorusGeometry(0.06, 0.005, 8, 28).rotateX(Math.PI / 2), bShell, 0, -0.085, 0).scale.x = 0.92;
        gear(cuff, RB(0.078, 0.15, 0.016, 0.007), bAccent, 0, 0, -0.057);                                  // front overlap panel
        gear(cuff, RB(0.012, 0.16, 0.012, 0.005), bRubber, 0, 0, -0.063);                                  // tongue seam
        const strap = gear(cuff, new THREE.TorusGeometry(0.0605, 0.0095, 6, 28).rotateX(Math.PI / 2), bFabric, 0, 0.056, 0); strap.scale.set(0.92, 1.6, 1); // power strap
        gear(cuff, RB(0.032, 0.022, 0.012, 0.004), bMetal, 0, 0.056, -0.066);
        gear(cuff, RB(0.034, 0.018, 0.01, 0.004), bAccent, 0, 0.056, -0.073);
        const logo = new THREE.Mesh(new THREE.PlaneGeometry(0.07, 0.035), bLogo); logo.position.set(0, -0.005, 0.0585); logo.frustumCulled = false; cuff.add(logo);
        for (const y of [0.014, -0.036]) { // cuff buckles on the outer shell
          gear(cuff, new THREE.CylinderGeometry(0.006, 0.006, 0.012, 10).rotateZ(Math.PI / 2), bMetal, sd * 0.054, y, -0.022);
          gear(cuff, RB(0.012, 0.016, 0.056, 0.004), bLever, sd * 0.058, y, -0.04, 0, sd * 0.4, 0);
          gear(cuff, RB(0.004, 0.012, 0.05, 0.0015), bMetal, sd * 0.052, y, -0.04, 0, sd * 0.4, 0);
        }
        // instep ladders and levers across the foot
        for (const z of [-0.088, -0.036]) {
          const y = yTop(z) + 0.0045;
          bpart(RB(0.096, 0.006, 0.027, 0.002), bFabric, 0, y, z, 0.0, 0, 0);
          for (let k = 0; k < 6; k++) bpart(new THREE.BoxGeometry(0.003, 0.0035, 0.02), bMetal, -0.03 + k * 0.012, y + 0.003, z);
          bpart(RB(0.03, 0.013, 0.03, 0.005), bLever, sd * 0.048, y + 0.005, z, 0, 0, sd * -0.12);
          bpart(new THREE.CylinderGeometry(0.0055, 0.0055, 0.032, 10).rotateX(Math.PI / 2), bMetal, sd * 0.044, y + 0.001, z);
        }
        bpart(RB(0.05, 0.004, 0.04, 0.0015), bLogo2, 0, yTop(-0.115) + 0.002, -0.115, -0.2); // toe-box logo plate
        root.add(boot);
        return { sd, thigh, shin, knee, hipBall, boot, lift: 0 };
      });
      // poles: grip, strap loop, shaft, basket, carbide tip — each held in a glove
      const poleCv = document.createElement("canvas"); poleCv.width = 64; poleCv.height = 64;
      { const c = poleCv.getContext("2d"); c.fillStyle = "#101214"; c.fillRect(0, 0, 64, 64); for (let i = -64; i < 128; i += 8) { c.fillStyle = "#23272c"; c.beginPath(); c.moveTo(i, 0); c.lineTo(i + 4, 0); c.lineTo(i + 68, 64); c.lineTo(i + 64, 64); c.fill(); c.fillStyle = "#1a1d21"; c.beginPath(); c.moveTo(i + 64, 0); c.lineTo(i + 68, 0); c.lineTo(i, 64); c.lineTo(i - 4, 64); c.fill(); } }
      const poleTex = new THREE.CanvasTexture(poleCv); poleTex.colorSpace = THREE.SRGBColorSpace; poleTex.wrapS = poleTex.wrapT = THREE.RepeatWrapping; poleTex.repeat.set(1, 14); poleTex.anisotropy = maxAniso;
      const shaftMat = new THREE.MeshPhysicalMaterial({ map: poleTex, color: 0xffffff, roughness: 0.28, metalness: 0.2, clearcoat: 0.9, clearcoatRoughness: 0.1, envMapIntensity: 1.3 });
      const gripRubber = new THREE.MeshStandardMaterial({ color: 0x15171a, roughness: 0.9 });
      const gripAccent = new THREE.MeshStandardMaterial({ color: 0xff5a1f, roughness: 0.55 });
      const poles = [-1, 1].map((sd) => {
        const g = new THREE.Group();
        const pole = new THREE.Group(); g.add(pole);
        const add = (geo, m, y) => { const k = nf(new THREE.Mesh(geo, m)); k.position.y = y; pole.add(k); return k; };
        // contoured grip: lathe profile with a palm swell and a finger shelf, ribbed rubber, flared top cap
        const gp = [[0.0125, -0.1], [0.0155, -0.098], [0.0165, -0.085], [0.0152, -0.06], [0.0148, -0.03], [0.0162, -0.005], [0.018, 0.012], [0.0205, 0.03], [0.0225, 0.04], [0.0185, 0.048], [0.0, 0.05]].map(([r, y]) => new THREE.Vector2(r, y));
        add(new THREE.LatheGeometry(gp, 20), gripRubber, 0);
        add(new THREE.CylinderGeometry(0.0168, 0.0168, 0.006, 16), gripAccent, -0.098 + 0.004);                   // coloured heel ring
        add(new THREE.CylinderGeometry(0.0095, 0.0125, 0.03, 12), bMetal, -0.115);                                  // grip-to-shaft collar
        add(new THREE.CylinderGeometry(0.0085, 0.0068, 0.78, 12, 6), shaftMat, -0.5);                               // carbon-weave shaft
        add(new THREE.CylinderGeometry(0.0092, 0.0092, 0.022, 12), bMetal, -0.3);                                   // adjuster ring
        add(new THREE.CylinderGeometry(0.0092, 0.0092, 0.014, 12), gripAccent, -0.32);
        // basket: dished disc on a hub with spokes and a rim
        const bkG = new THREE.Group(); bkG.position.y = -0.8; pole.add(bkG);
        gear(bkG, new THREE.ConeGeometry(0.044, 0.02, 20, 1, true).rotateX(Math.PI), new THREE.MeshStandardMaterial({ color: 0x15171a, roughness: 0.55, side: THREE.DoubleSide }), 0, 0.012, 0);
        gear(bkG, new THREE.TorusGeometry(0.044, 0.0042, 6, 24).rotateX(Math.PI / 2), basketMatP, 0, 0.0, 0);
        gear(bkG, new THREE.CylinderGeometry(0.011, 0.011, 0.026, 12), basketMatP, 0, 0.012, 0);
        for (let k = 0; k < 6; k++) gear(bkG, new THREE.BoxGeometry(0.044, 0.0025, 0.005), basketMatP, Math.cos(k * 1.0472) * 0.022, 0.005, Math.sin(k * 1.0472) * 0.022, 0, -k * 1.0472, 0);
        add(new THREE.CylinderGeometry(0.0068, 0.0068, 0.04, 10), bMetal, -0.835);
        add(new THREE.ConeGeometry(0.0068, 0.045, 10).rotateX(Math.PI), bMetal, -0.88);                             // carbide tip
        add(new THREE.ConeGeometry(0.0033, 0.014, 8).rotateX(Math.PI), new THREE.MeshStandardMaterial({ color: 0x2c2f33, roughness: 0.4, metalness: 1 }), -0.909);
        // webbing wrist strap
        const loop = new THREE.CatmullRomCurve3([new THREE.Vector3(0, 0.046, 0.0), new THREE.Vector3(0, 0.03, 0.045), new THREE.Vector3(0, -0.02, 0.07), new THREE.Vector3(0, -0.075, 0.05), new THREE.Vector3(0, -0.092, 0.0), new THREE.Vector3(0, -0.06, -0.03), new THREE.Vector3(0, 0.0, -0.032)], true);
        const strapG = new THREE.TubeGeometry(loop, 40, 0.0052, 6, true);
        const strapM = nf(new THREE.Mesh(strapG, gripAccent)); strapM.scale.x = 3.2; pole.add(strapM);
        // gloved fist around the grip: back-of-hand, four wrapped fingers, thumb and gauntlet
        const glove = new THREE.Group();
        gear(glove, RB(0.085, 0.11, 0.036, 0.016), gloveLeather, 0, -0.03, 0.034);                      // back of hand / palm base
        gear(glove, RB(0.08, 0.085, 0.014, 0.006), gloveFabric, 0, -0.03, 0.056);                       // padded knuckle shield
        [-0.075, -0.052, -0.029, -0.006].forEach((y) => {
          const a = gear(glove, new THREE.TorusGeometry(0.0265, 0.0112, 8, 20, Math.PI * 1.55).rotateX(Math.PI / 2).rotateY(Math.PI * 0.275 + (sd > 0 ? 0 : Math.PI * 0.45)), gloveLeather, 0, y, 0.004);
        });
        gear(glove, new THREE.CapsuleGeometry(0.0125, 0.05, 4, 10), gloveLeather, sd * 0.03, 0.022, 0.0, 0, 0, sd * -0.55);   // thumb over the top of the grip
        gear(glove, new THREE.CylinderGeometry(0.043, 0.038, 0.09, 18), gloveFabric, 0, 0.03, 0.072).rotation.x = -0.85;     // gauntlet toward the wrist
        gear(glove, new THREE.TorusGeometry(0.0425, 0.0075, 6, 20), gloveVelcro, 0, 0.0155, 0.0585).rotation.x = Math.PI / 2 - 0.85;
        gear(glove, new THREE.TorusGeometry(0.0405, 0.0045, 6, 20), gloveAccent, 0, 0.034, 0.086).rotation.x = Math.PI / 2 - 0.85;
        g.add(glove);
        g.scale.setScalar(0.66);
        root.add(g);
        return { sd, g, pole, glove, plant: 0, plantSide: false };
      });
      const v = new THREE.Vector3(), hipP = new THREE.Vector3(), ank = new THREE.Vector3(), kneeP = new THREE.Vector3(), tmp = new THREE.Vector3(), up = new THREE.Vector3(0, 1, 0);
      const inv = new THREE.Matrix4(), eye = new THREE.Vector3();
      const placeBone = (mesh, a, b) => { // cylinder from a to b
        tmp.subVectors(b, a); const len = tmp.length();
        mesh.position.copy(a); mesh.scale.set(1, len, 1);
        mesh.quaternion.setFromUnitVectors(up, tmp.multiplyScalar(1 / (len || 1)));
      };
      let lastSteer = 0, pushT = 0;
      const update = (dt, speed, gp, ride) => {
        const walking = P.onFoot && !ride;
        if (walking) { // true scale on foot: your boots are really on the ground under you
          root.rotation.set(-P.camPitch, 0, 0);
          root.position.set(0, camera.position.y - P.pos.y, 0.1).applyEuler(root.rotation).negate();
        } else { root.position.copy(skisRoot.position); root.rotation.copy(skisRoot.rotation); }
        root.updateMatrix(); inv.copy(root.matrix).invert(); eye.set(0, 0, 0).applyMatrix4(inv); // eye in the body frame
        const H0 = walking ? 1.74 : 0.75 + (ride ? 0.4 * ride.k : 0), eyeDist = Math.max(0.25 * H0, eye.y);
        let hipY = eyeDist * 0.53, hipZ = eye.z + (walking ? 0.32 : 0.02) + 0.1 * P.tuck + (walking ? 0 : 0.34 * P.tuck + 0.1 * (P.steepK || 0)); // hips sit back behind the lens so thighs never fill the view
        if (ride) { hipY = lerp(hipY, eye.y - 0.30, ride.k); hipZ = lerp(hipZ, eye.z + 0.05, ride.k); } // seated: thighs level, knees bent ~90 degrees, easing into the ski stance
        const lat = -P.steer * P.edge * 0.035;
        const ksc = walking ? 1.75 : 1; for (const L of legs) { L.thigh.scale.x = L.thigh.scale.z = L.shin.scale.x = L.shin.scale.z = 1; L.knee.scale.setScalar(ksc); L.hipBall.scale.setScalar(ksc); }
        for (const L of legs) {
          const ski = L.sd < 0 ? skiL : skiR;
          if (!walking) { // boots clipped into the bindings: follow the ski exactly
            L.boot.position.copy(ski.position); L.boot.rotation.copy(ski.rotation); L.boot.scale.setScalar(0.86);
            L.boot.position.y += 0.06; L.boot.translateZ(0.02);
            ank.set(0, 0.15, 0.045).applyEuler(ski.rotation).add(ski.position); ank.y += 0.06;
          } else { // unclipped: step-by-step in the boots
            const ph = P.walkPhase * Math.PI + (L.sd > 0 ? Math.PI : 0), amp = P.bobAmp || 0;
            const stride = Math.sin(ph) * 0.2 * amp, lift = Math.max(0, Math.cos(ph)) * 0.06 * amp;
            L.boot.position.set(L.sd * 0.13, lift, eye.z - 0.34 - stride); L.boot.scale.setScalar(1.15);
            L.boot.rotation.set(-Math.max(0, Math.cos(ph)) * 0.25 * amp, L.sd * 0.06, 0);
            ank.set(L.sd * 0.13, 0.24 + lift, eye.z - 0.26 - stride);
          }
          hipP.set(L.sd * 0.105 + lat, hipY, hipZ);
          // 2-bone IK: knee bends forward (-z), angulates into the turn
          const lt = 0.27 * H0, ls = 0.255 * H0;
          v.subVectors(ank, hipP); let d = v.length();
          const dMax = lt + ls - 0.002; if (d > dMax) { v.normalize(); hipP.copy(ank).addScaledVector(v, -dMax); v.multiplyScalar(dMax); d = dMax; } // too far (tuck): the hip drops, the shin stays on the boot
          const aLen = (lt * lt - ls * ls + d * d) / (2 * d), hgt = Math.sqrt(Math.max(0, lt * lt - aLen * aLen));
          const dir = tmp.copy(v).normalize();
          const bend = new THREE.Vector3(-P.steer * P.edge * 0.5 * (walking ? 0 : 1), 0, -1);
          bend.addScaledVector(dir, -bend.dot(dir)).normalize();
          kneeP.copy(hipP).addScaledVector(dir, aLen).addScaledVector(bend, hgt);
          placeBone(L.thigh, hipP, kneeP); placeBone(L.shin, kneeP, ank);
          const wsc = walking ? 1.4 : 0.8 - 0.2 * P.tuck; L.thigh.scale.x = L.thigh.scale.z = L.shin.scale.x = L.shin.scale.z = wsc; L.knee.scale.setScalar(wsc); L.hipBall.scale.setScalar(wsc);
          L.knee.position.copy(kneeP); L.hipBall.position.copy(hipP);
        }
        // ---- poles ----
        const showPoles = !walking;
        const climbing = (P.climbK || 0) > 0.3;
        const flats = !!P.skateOn && !climbing;
        if (Math.sign(P.steer) !== Math.sign(lastSteer) && Math.abs(P.steer) > 0.35 && speed > (P.steepK > 0.3 ? 2.2 : 4) && !P.airborne) { // edge change: plant the inside pole
          const side = P.steer > 0 ? 1 : -1; const pl = poles[side > 0 ? 1 : 0]; if (pl.plant <= 0) pl.plant = 1;
        }
        if (P.stop && Math.abs(P.steer) > 0.5 && speed > 3 && !P.airborne) { const pl = poles[P.steer > 0 ? 1 : 0]; if (pl.plant <= 0) pl.plant = 1; }
        lastSteer = Math.abs(P.steer) > 0.35 ? P.steer : lastSteer;
        if (flats) pushT += dt * 1.25; else pushT = 0;
        let tuckK = P.airborne ? Math.max(P.tuck, 0.3) : P.tuck; if (ride) tuckK = Math.max(tuckK, ride.k); // poles rest across the lap while seated
        for (const pl of poles) {
          pl.g.visible = showPoles;
          if (!showPoles) continue;
          pl.plant = Math.max(0, pl.plant - dt * 1.9);
          const pt = 1 - pl.plant; // 0 → 1 over the plant
          let hx = pl.sd * 0.3, hy = eye.y - 0.42, hz = eye.z - 0.42, ang = 0.42, roll = pl.sd * 0.12;
          if (pl.plant > 0) { const e = Math.sin(pt * Math.PI); hz -= 0.14 * e; hy += 0.05 * e; ang = lerp(-0.55, 0.85, smoothstep(0.15, 1, pt)); hx -= pl.sd * 0.04 * e; }
          if (climbing) { const ph = (P.climbPhase || 0) * Math.PI + (pl.sd > 0 ? Math.PI : 0), e = Math.max(0, Math.sin(ph)); hz -= 0.16 * e; hy += 0.05 * e; ang = lerp(-0.25, 0.7, (Math.cos(ph) + 1) / 2); hx += pl.sd * 0.06; }
          if (pushT > 0) { const c = (pushT % 1), e = Math.sin(c * Math.PI * 2); hz -= 0.12 * Math.max(0, e); hy += 0.04 * e; ang = 0.15 + c * 1.0; }
          // aero tuck: hands come in low and forward, poles go back under the arms
          hx = lerp(hx, pl.sd * 0.12, tuckK); hy = lerp(hy, eye.y - 0.4, tuckK); hz = lerp(hz, eye.z - 0.42, tuckK); ang = lerp(ang, 1.42, tuckK); roll = lerp(roll, pl.sd * 0.22, tuckK);
          if (gp > 0.05) { hy = lerp(hy, hipY + 0.05, gp); ang = lerp(ang, 1.5, gp); pl.glove.visible = gp < 0.5; } else pl.glove.visible = true;
          if (!P.airborne && !flats && !climbing && gp < 0.05) { const sw = clamp(speed / 12, 0, 1) * (0.4 + 0.6 * (P.steepK || 0)) * (1 - tuckK), ph2 = elapsed * 3.1 + (pl.sd > 0 ? Math.PI : 0); ang += Math.sin(ph2) * 0.09 * sw; hz += Math.cos(ph2) * 0.025 * sw; hy += Math.sin(ph2) * 0.012 * sw; } // rhythmic swing on steep turns
          hx += Math.sin(elapsed * 1.7 + pl.sd) * 0.004 + P.camRoll * 0.05;
          if (ride) { const sw = Math.sin(Math.PI * clamp(ride.e, 0, 1)); hz -= 0.12 * sw; hy += 0.07 * sw; ang -= 0.5 * sw; } // swing the poles forward into ready position
          pl.g.position.set(hx, hy, hz);
          pl.g.rotation.set(-ang, 0, roll, "XYZ");
        }
      };
      return { update, root };
    })();
    const applyFlex = (flex) => {
      for (const g of skiGeos) {
        const b = g.userData.base, p = g.attributes.position.array;
        for (let i = 0; i < p.length; i += 3) {
          const c = (-b[i + 2] / SKI_L) * 2;
          p[i + 1] = b[i + 1] - flex * (1 - c * c);
        }
        g.attributes.position.needsUpdate = true;
      }
      skiL.userData.binding.position.y = skiR.userData.binding.position.y = 0.035 - flex;
    };

    /* ---------- snow spray particles ---------- */
    const MAXP = 6000;
    const pPos = new Float32Array(MAXP * 3), pVel = new Float32Array(MAXP * 3);
    const pLife = new Float32Array(MAXP), pMax = new Float32Array(MAXP), pBase = new Float32Array(MAXP);
    const pA0 = new Float32Array(MAXP), pGrav = new Float32Array(MAXP); // per-particle opacity + gravity (clouds hang)
    const pSize = new Float32Array(MAXP), pAlpha = new Float32Array(MAXP);
    let pHead = 0;
    const pGeo = new THREE.BufferGeometry();
    pGeo.setAttribute("position", new THREE.BufferAttribute(pPos, 3));
    pGeo.setAttribute("aSize", new THREE.BufferAttribute(pSize, 1));
    pGeo.setAttribute("aAlpha", new THREE.BufferAttribute(pAlpha, 1));
    const pTex = tex(genSoftDot(), false);
    const pMat = new THREE.ShaderMaterial({
      uniforms: { uMap: { value: pTex }, uColor: { value: new THREE.Color(0.9, 0.93, 0.97) }, uScale: { value: 600 } },
      vertexShader: `
        attribute float aSize; attribute float aAlpha; uniform float uScale; varying float vAlpha;
        #include <common>
        #include <logdepthbuf_pars_vertex>
        void main(){
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          vAlpha = aAlpha * smoothstep(0.8, 1.6, length(mv.xyz)); // 0.65 m camera safe zone: invisible inside 0.8 m, so a flake never whites out the lens
          gl_PointSize = min(aSize * uScale / max(0.15, -mv.z), 320.0);
          gl_Position = projectionMatrix * mv;
          #include <logdepthbuf_vertex>
        }`,
      fragmentShader: `
        uniform sampler2D uMap; uniform vec3 uColor; varying float vAlpha;
        #include <logdepthbuf_pars_fragment>
        void main(){
          #include <logdepthbuf_fragment>
          float a = texture2D(uMap, gl_PointCoord).a * vAlpha;
          if (!(a >= 0.01)) discard;
          gl_FragColor = vec4(uColor, a);
        }`,
      transparent: true, depthWrite: false,
    });
    const points = new THREE.Points(pGeo, pMat);
    points.frustumCulled = false;
    scene.add(points);
    const emit = (x, y, z, vx, vy, vz, size, life, alpha = 0.85, grav = 1) => {
      const i = pHead; pHead = (pHead + 1) % MAXP;
      pPos[i * 3] = x; pPos[i * 3 + 1] = y; pPos[i * 3 + 2] = z;
      pVel[i * 3] = vx; pVel[i * 3 + 1] = vy; pVel[i * 3 + 2] = vz;
      pLife[i] = pMax[i] = life; pBase[i] = size; pA0[i] = alpha; pGrav[i] = grav;
    };
    const updateParticles = (dt) => {
      const dragHeavy = Math.exp(-1.6 * dt), dragCloud = Math.exp(-3.2 * dt);
      for (let i = 0; i < MAXP; i++) {
        if (pLife[i] <= 0) { pAlpha[i] = 0; pSize[i] = 0; continue; }
        pLife[i] -= dt;
        const o = i * 3, cloud = pGrav[i] < 0.5, drag = cloud ? dragCloud : dragHeavy;
        pVel[o] *= drag; pVel[o + 2] *= drag; pVel[o + 1] = pVel[o + 1] * drag - 5.5 * pGrav[i] * dt;
        pPos[o] += pVel[o] * dt; pPos[o + 1] += pVel[o + 1] * dt; pPos[o + 2] += pVel[o + 2] * dt;
        const g = sampleHeight(pPos[o], pPos[o + 2]);
        if (pPos[o + 1] < g) { pPos[o + 1] = g; pVel[o] *= 0.3; pVel[o + 1] = 0; pVel[o + 2] *= 0.3; }
        const t = clamp(1 - pLife[i] / pMax[i], 0, 1); // a particle's last frame overshoots t past 1: pow(negative, 1.4) was NaN, which blended into black squares
        pAlpha[i] = pA0[i] * Math.pow(1 - t, 1.4) * (cloud ? Math.min(1, t * 8) : 1);
        pSize[i] = pBase[i] * (1 + t * (cloud ? 1.5 : 2));
      }
      pGeo.attributes.position.needsUpdate = true;
      pGeo.attributes.aSize.needsUpdate = true;
      pGeo.attributes.aAlpha.needsUpdate = true;
    };

    /* ---------- wind + snow audio (Web Audio API) ---------- */
    const audio = { ctx: null };
    const initAudio = () => {
      if (audio.ctx) { audio.ctx.resume(); return; }
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return;
      const ctx = new AC();
      const len = ctx.sampleRate * 3;
      const buf = ctx.createBuffer(1, len, ctx.sampleRate);
      const d = buf.getChannelData(0);
      let b0 = 0, b1 = 0, b2 = 0;
      for (let i = 0; i < len; i++) { // pink-ish noise
        const w = Math.random() * 2 - 1;
        b0 = 0.99765 * b0 + w * 0.099; b1 = 0.963 * b1 + w * 0.2965; b2 = 0.57 * b2 + w * 1.0526;
        d[i] = (b0 + b1 + b2 + w * 0.1848) * 0.2;
      }
      const master = ctx.createGain(); master.gain.value = 0.7; master.connect(ctx.destination);
      const windSrc = ctx.createBufferSource(); windSrc.buffer = buf; windSrc.loop = true;
      const windBP = ctx.createBiquadFilter(); windBP.type = "bandpass"; windBP.Q.value = 0.8; windBP.frequency.value = 300;
      const windGain = ctx.createGain(); windGain.gain.value = 0;
      const lfo = ctx.createOscillator(); lfo.frequency.value = 0.17;
      const lfoGain = ctx.createGain(); lfoGain.gain.value = 90;
      lfo.connect(lfoGain).connect(windBP.frequency);
      windSrc.connect(windBP).connect(windGain).connect(master);
      const hissSrc = ctx.createBufferSource(); hissSrc.buffer = buf; hissSrc.loop = true; hissSrc.playbackRate.value = 1.3;
      const hissHP = ctx.createBiquadFilter(); hissHP.type = "highpass"; hissHP.frequency.value = 1800;
      const hissGain = ctx.createGain(); hissGain.gain.value = 0;
      hissSrc.connect(hissHP).connect(hissGain).connect(master);
      // powder whoosh: deep, muffled low rumble off the boots and chest in untracked snow
      const whSrc = ctx.createBufferSource(); whSrc.buffer = buf; whSrc.loop = true; whSrc.playbackRate.value = 0.55;
      const whLP = ctx.createBiquadFilter(); whLP.type = "lowpass"; whLP.frequency.value = 340; whLP.Q.value = 0.5;
      const whGain = ctx.createGain(); whGain.gain.value = 0; whSrc.connect(whLP).connect(whGain).connect(master);
      // summit wind howl: a narrow band swept slowly by a gust LFO
      const howSrc = ctx.createBufferSource(); howSrc.buffer = buf; howSrc.loop = true; howSrc.playbackRate.value = 0.8;
      const howBP = ctx.createBiquadFilter(); howBP.type = "bandpass"; howBP.Q.value = 7; howBP.frequency.value = 560;
      const howLFO = ctx.createOscillator(); howLFO.frequency.value = 0.09; const howLG = ctx.createGain(); howLG.gain.value = 230; howLFO.connect(howLG).connect(howBP.frequency);
      const howGain = ctx.createGain(); howGain.gain.value = 0; howSrc.connect(howBP).connect(howGain).connect(master);
      // fireplace: sparse wood pops over a soft fizz
      const cl = ctx.sampleRate * 2, cbuf = ctx.createBuffer(1, cl, ctx.sampleRate), cd = cbuf.getChannelData(0);
      let pop = 0, pa = 0;
      for (let i = 0; i < cl; i++) { if (Math.random() < 0.0009) { pop = 1; pa = 0.4 + Math.random() * 0.8; } cd[i] = (Math.random() * 2 - 1) * (0.04 + pop * pa); pop *= 0.9985 - Math.random() * 0.004; }
      const crSrc = ctx.createBufferSource(); crSrc.buffer = cbuf; crSrc.loop = true;
      const crHP = ctx.createBiquadFilter(); crHP.type = "highpass"; crHP.frequency.value = 900;
      const crGain = ctx.createGain(); crGain.gain.value = 0; crSrc.connect(crHP).connect(crGain).connect(master);
      const roar = ctx.createBufferSource(); roar.buffer = buf; roar.loop = true; roar.playbackRate.value = 0.45;
      const roarLP = ctx.createBiquadFilter(); roarLP.type = "lowpass"; roarLP.frequency.value = 260;
      const roarGain = ctx.createGain(); roarGain.gain.value = 0; roar.connect(roarLP).connect(roarGain).connect(master);
      // indoor ambience: a warm, muffled murmur of conversation and clinking
      const muSrc = ctx.createBufferSource(); muSrc.buffer = buf; muSrc.loop = true; muSrc.playbackRate.value = 0.7;
      const muBP = ctx.createBiquadFilter(); muBP.type = "bandpass"; muBP.frequency.value = 480; muBP.Q.value = 0.9;
      const muLFO = ctx.createOscillator(); muLFO.frequency.value = 0.23; const muLG = ctx.createGain(); muLG.gain.value = 0.25;
      const muGain = ctx.createGain(); muGain.gain.value = 0; muLFO.connect(muLG).connect(muGain.gain);
      muSrc.connect(muBP).connect(muGain).connect(master);
      whSrc.start(); howSrc.start(0.4); howLFO.start(); crSrc.start(); roar.start(0.2); muSrc.start(0.7); muLFO.start();
      windSrc.start(); hissSrc.start(1.1); lfo.start();
      Object.assign(audio, { ctx, windBP, windGain, hissGain, hissHP, whGain, howGain, crGain, roarGain, muGain });
    };
    const updateAudio = () => {
      if (!audio.ctx) return;
      const t = audio.ctx.currentTime, sp = P.vel.length();
      const s = clamp(sp / 32, 0, 1);
      audio.windGain.gain.setTargetAtTime((0.04 + Math.pow(s, 1.4) * (0.9 + 0.25 * P.tuck) + 0.1 * clamp((elevFt(P.pos.y) - 10300) / 1200, 0, 1)) * (P.inside ? 0.08 : 1), t, 0.25);
      audio.windBP.frequency.setTargetAtTime(220 + sp * 32, t, 0.2);
      const contact = P.onFoot ? P.stepPulse * 0.22 : P.airborne ? 0 : clamp(sp / 22, 0, 1) * 0.12 + P.edge * s * 0.18 + P.stop * clamp(sp / 8, 0, 1) * 0.55 + P.plow * s * 0.15;
      const deepK = P.onFoot || P.airborne || P.paved ? 0 : 1 - P.onTrail; // untracked powder
      audio.hissGain.gain.setTargetAtTime(contact * (1 - 0.65 * deepK) * (1 + (P.onFoot ? 0 : P.edge * 0.5)), t, 0.05); // steel-edge hiss on corduroy
      audio.hissHP.frequency.setTargetAtTime(P.onFoot ? 700 : P.stop > 0.4 ? 1100 : 1900 + P.edge * 900, t, 0.05);
      audio.whGain.gain.setTargetAtTime(P.onFoot ? 0 : deepK * clamp(sp / 16, 0, 1) * 0.9, t, 0.15);
      const alt = clamp((elevFt(P.pos.y) - 10300) / 1200, 0, 1); // wind howl near the 11,500 ft summit
      audio.howGain.gain.setTargetAtTime(alt * (P.inside ? 0.03 : 0.3), t, 0.6);
      let fd = 99; for (const fp of firepits) { if (Math.abs(fp.pos.y - P.pos.y) > 6) continue; const dd = Math.hypot(fp.pos.x - P.pos.x, fp.pos.z - P.pos.z); if (dd < fd) fd = dd; }
      const fv = Math.pow(clamp(1 - fd / 15, 0, 1), 1.5);
      audio.crGain.gain.setTargetAtTime(fv * 0.45, t, 0.2); audio.roarGain.gain.setTargetAtTime(fv * 0.18, t, 0.3);
      const nm = P.inside ? P.inside.name || "" : "";
      audio.muGain.gain.setTargetAtTime(P.inside ? (/Steak|Dining|Lounge|Lodge|Bar|Servery|Atrium|Grand/i.test(nm) ? 0.2 : 0.09) : 0, t, 0.5);
    };

    /* ---------- player state & controls ---------- */
    const SUMMIT_Y = sampleHeight(SPAWN.x, SPAWN.z);
    const P = {
      pos: new THREE.Vector3(), vel: new THREE.Vector3(), yaw: Math.PI, airborne: false, airTime: 0,
      steer: 0, yawRate: 0, edge: 0, tuck: 0, plow: 0, stop: 0, stopSide: 0, onFoot: false, walkPhase: 0, stepPulse: 0, inside: null, lookPitch: -0.05, skid: 0, onTrail: 0, paved: 0,
      flip: 0, flipVel: 0, flipTgt: null, spin: 0, spinVel: 0, spinTgt: null, grab: null, lastGrab: null, grabName: null, grabTotal: 0, airSwitch: false, crash: 0, score: 0, gp: 0,
      flexKick: 0, shake: 0, camPitch: -0.15, camRoll: 0, slopePitch: 0, fov: 70, emitAcc: 0, skiPitch: 0, skiRollC: 0, steepK: 0, sA: [0, 0, 0, 0, 0, 0],
    };
    const reset = () => {
      P.pos.set(SPAWN.x, SUMMIT_Y, SPAWN.z);
      P.vel.set(0, 0, 0); P.riding = null;
      P.yaw = Math.PI; P.airborne = false; P.onFoot = false; P.edge = P.steer = P.yawRate = 0; P.shake = 0; P.flip = P.flipVel = P.spin = P.spinVel = 0; P.crash = 0; P.grab = null;
    };
    reset(); window.__P = P;
    /* ---------- resort elevation model: base plaza 7,850 ft → mid-mountain 9,200 ft → summit 11,500 ft ---------- */
    const ELEV_PTS = [[sampleHeight(-20, 949), 7850], [sampleHeight(LODGES[1].x, LODGES[1].z), 9200], [SUMMIT_Y, 11500]];
    const elevFt = (y) => {
      const [a, b, c] = ELEV_PTS;
      if (y <= b[0]) return lerp(a[1], b[1], clamp((y - a[0]) / (b[0] - a[0]), -0.3, 1));
      return lerp(b[1], c[1], clamp((y - b[0]) / (c[0] - b[0]), 0, 1.1));
    };
    // current zone (named run / lodge / lift) for the telemetry strip
    const zoneAt = (x, z) => {
      if (P.inside) return P.inside.name || "Lodge";
      if (P.riding) return "On " + P.riding.l.D.name;
      return zoneXZ(x, z);
    };
    const zoneXZ = (x, z) => {
      for (const c of CHUTES) { if (c.ytop === undefined) continue; const ex = x - c.tx, ez = z - c.tz, s2 = ex * c.dx + ez * c.dz, l = ex * c.dz - ez * c.dx; if (s2 > -14 && s2 < c.L + 40 && Math.abs(l) < c.wa + 6) return c.name + " (double black)"; }
      if (z > 940 && x > -300 && x < 130) return "Village · Base Plaza";
      if (Math.hypot(x - LODGES[1].x, z - LODGES[1].z) < 55) return "Mid-Mountain Lodge";
      if (Math.hypot(x - LODGES[0].x, z - LODGES[0].z) < 55) return "Summit Station";
      let best = null, bd = 1e9;
      for (const t of TRAILS) { if (z < t.z0 || z > (t.z1 ?? 1e9)) continue; const d = Math.abs(x - t.x(z)) - t.hw; if (d < 2 && d < bd) { bd = d; best = t.name; } }
      if (best) return best;
      const [nd, nr] = natNearest(x, z);
      if (nr && nd < 2) return nr.name;
      return z < -870 ? "High Alpine Bowl" : z < -300 ? "Off-piste · Upper Glades" : "Off-piste · Lower Mountain";
    };
    const patrolSpot = PATROL_SPOTS.map((p) => [Math.abs(elevFt(sampleHeight(p.x, p.z)) - 8900), p]).sort((a, b) => a[0] - b[0])[0][1];
    const runByName = (n) => RUNS.find((r) => r.name === n);
    const TPDEST = {
      summit: null, // = reset()
      chutes: { x: 352, z: -1150, yaw: Math.PI },
      bowl: () => { const r = runByName("Mineral Basin Bowl"), a = r.pts[1], b = r.pts[2]; return { x: a[0], z: a[1], yaw: Math.atan2(-(b[0] - a[0]), -(b[1] - a[1])) }; },
      mid: () => { const l = LODGES[1]; return { x: l.x + 4, z: l.z + l.r + 8, yaw: Math.PI }; },
      patrol: () => ({ x: patrolSpot.x + 4, z: patrolSpot.z + 5, yaw: patrolSpot.rot + Math.PI }),
      bunny: { x: -192, z: 886, yaw: Math.atan2(-0.85, -0.53) },
      base: { x: -20, z: 949.5, yaw: Math.PI },
      steak: () => (RESTLOT ? { x: RESTLOT.cx, z: RESTLOT.cz - RESTLOT.hz - 3.2, yaw: Math.PI } : null),
      shop: () => (SHOPLOT ? { x: SHOPLOT.cx - SHOPLOT.hz - 3.2, z: SHOPLOT.cz, yaw: -Math.PI / 2 } : null),
      village: () => { const sp = SUNKEN[0]; return { x: sp.x, z: sp.z + 6.2, yaw: 0 }; },
    };
    const teleport = (where) => {
      if (seatSys.cur) seatSys.standUp();
      if (P.inside) exitInterior(true);
      reset();
      if (where === "hotel" || where === "piano") {
        if (where === "hotel") { // the Grand Lobby of the Snowli Valley Lodge: fireplace, reception, key wall
          P.pos.set(ML.x + 7, ML.floorY, ML.z - 1); P.onFoot = true; P.yaw = -Math.PI / 2; P.camPitch = P.lookPitch = -0.05; P.vel.set(0, 0, 0);
          return;
        }
        if (pianoRig) { // walk-in main lodge: stand at the keyboard, ready to sit (E)
          const ap = pianoRig.approach, gp2 = pianoRig.g.position;
          P.pos.copy(ap); P.onFoot = true; P.yaw = Math.atan2(-(gp2.x - ap.x), -(gp2.z - ap.z)); P.camPitch = P.lookPitch = -0.1; P.vel.set(0, 0, 0);
        }
        return;
      }
      if (COMPOUND.tp[where]) { const t = COMPOUND.tp[where]; P.pos.set(t.x, t.y, t.z); P.onFoot = true; P.yaw = t.yaw; P.camPitch = P.lookPitch = -0.05; P.vel.set(0, 0, 0); return; }
      const d = typeof TPDEST[where] === "function" ? TPDEST[where]() : TPDEST[where];
      if (d) { P.pos.set(d.x, 0, d.z); P.yaw = d.yaw; }
      if (where === "shop" || where === "steak") P.onFoot = true;
      P.pos.y = sampleHeight(P.pos.x, P.pos.z);
      P.camPitch = -0.15; P.lookPitch = -0.05;
    };
    // click-to-teleport onto a run: skis on, facing downhill from the trailhead
    const teleportXZ = (x, z, yaw) => {
      if (P.inside) exitInterior(true);
      reset(); P.pos.set(x, sampleHeight(x, z), z); P.yaw = yaw ?? Math.PI; P.camPitch = -0.15; P.lookPitch = -0.05;
    };
    const teleportRun = (name) => {
      const r = runByName(name); if (!r) return;
      const a = r.pts[0], b = r.pts[1], l = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1, dx = (b[0] - a[0]) / l, dz = (b[1] - a[1]) / l;
      teleportXZ(a[0] + dx * 22, a[1] + dz * 22, Math.atan2(-dx, -dz));
    };
    const keys = { left: false, right: false, tuck: false, plow: false, stop: false, grab: false, climb: false };
    let jumpQueued = false;
    const setKey = (e, down) => {
      if (PHOTO.key && PHOTO.key(e, down)) return;
      if (down && !e.repeat && e.code === "KeyZ" && P.riding && !pianoPlay.st.seated) { e.preventDefault(); liftSys.skipToTop(); return; }
      if (down && !e.repeat && e.code === "KeyV" && !pianoPlay.st.seated) { e.preventDefault(); uiRef.current.toggleGoggles && uiRef.current.toggleGoggles(); return; }
      if (down && !e.repeat && (e.code === "Tab" || (e.code === "KeyM" && !pianoPlay.st.seated))) { e.preventDefault(); if (e.code === "Tab") uiRef.current.toggleSide && uiRef.current.toggleSide(); else uiRef.current.toggleMap && uiRef.current.toggleMap(); return; }
      if (e.code === "Tab") { e.preventDefault(); return; }
      if (seatSys.cur) { if (down && !e.repeat && (e.code === "Space" || e.code === "Escape" || e.code === "KeyE")) { seatSys.standUp(); e.preventDefault(); } else if (["KeyW", "KeyA", "KeyS", "KeyD", "Space"].includes(e.code)) e.preventDefault(); return; }
      if (pianoPlay.st.seated) { if (pianoPlay.key(e, down)) e.preventDefault(); return; }
      if (e.code === "KeyX" && down && !e.repeat && held.kind && P.onFoot) setHeld(null);
      if (e.code === "KeyE" && down && !e.repeat && !P.riding && P.onFoot && seatSys.near && !nearStation && !nearDoor) { seatSys.sit(seatSys.near); e.preventDefault(); return; }
      if (e.code === "KeyE" && down && !e.repeat && pianoPlay.near()) { pianoPlay.sit(); e.preventDefault(); return; }
      if (e.code === "KeyE" && down && !e.repeat && !P.riding && nearStation) { takeItem(nearStation); e.preventDefault(); return; }
      if (e.code === "KeyE" && down && !e.repeat && !P.riding && held.kind && !nearDoor) { setHeld(null); e.preventDefault(); return; }
      if (e.code === "KeyE" && down && !e.repeat && !P.riding && nearDoor) { nearDoor.target = nearDoor.target ? 0 : 1; if (NETHOOK.door) NETHOOK.door(nearDoor); e.preventDefault(); return; }
      if (e.code === "KeyE" && down && !e.repeat && P.riding) { liftSys.hopOff(); e.preventDefault(); return; }
      if (e.code === "KeyE" && down && !e.repeat && !P.airborne) { const l = liftSys.nearLoad(); if (l) { liftSys.board(l); e.preventDefault(); return; } }
      if (P.riding) { if (["KeyW", "KeyA", "KeyS", "KeyD", "Space", "KeyF", "KeyT", "KeyE"].includes(e.code)) e.preventDefault(); return; }
      switch (e.code) {
        case "KeyA": case "ArrowLeft": keys.left = down; break;
        case "KeyD": case "ArrowRight": keys.right = down; break;
        case "KeyW": case "ArrowUp": keys.tuck = down; break;
        case "KeyS": case "ArrowDown": keys.plow = down; break;
        case "ShiftLeft": case "ShiftRight": keys.stop = down; break;
        case "Space": if (down && !e.repeat) jumpQueued = true; break;
        case "KeyE": keys.grab = down; break;
        case "KeyC": if (down && !e.repeat) toggleFree(); break;
        case "KeyX": keys.climb = down; break;
        case "KeyF":
        case "KeyT":
          if (down && !e.repeat && P.onFoot && P.pos.y - sampleHeight(P.pos.x, P.pos.z) > 0.35) { popup("Head outside to click in", "Skis go on out on the snow", "#ffffff"); break; }
          if (down && !e.repeat && !P.airborne && P.crash <= 0 && !P.inside) {
            P.onFoot = !P.onFoot;
            P.lookPitch = -0.05;
            if (!P.onFoot && document.pointerLockElement) document.exitPointerLock();
            P.vel.set(0, 0, 0); P.yawRate = 0; P.steer = 0;
            popup(P.onFoot ? "Skis off" : "Skis on", P.onFoot ? "WASD walk · click + mouse to look · SHIFT brisk walk · F to click in" : "Clicked in. Send it.", "#ffffff");
          }
          break;
        default: return;
      }
      e.preventDefault();
    };
    const toggleFree = () => {
      P.freeLook = !P.freeLook; if (!P.freeLook) { /* recentres smoothly */ }
      if (P.freeLook && !P.onFoot && !P.riding && cv.requestPointerLock && !document.pointerLockElement) { try { const pr = cv.requestPointerLock({ unadjustedMovement: true }); if (pr && pr.catch) pr.catch(() => {}); } catch (err) { /* click to capture */ } }
      uiRef.current.setFree && uiRef.current.setFree(P.freeLook);
      popup(P.freeLook ? "Free camera" : "Camera locked", P.freeLook ? "Move the mouse to look around (click if the cursor isn't captured) · C to lock" : "View follows your skis · C for free camera", "#ffffff");
      return P.freeLook;
    };
    const onDown = (e) => setKey(e, true);
    const onUp = (e) => setKey(e, false);
    const onBlur = () => { Object.keys(keys).forEach((k) => (keys[k] = false)); };
    // mouse look on foot: click to capture the pointer (Esc releases); hold-and-drag works everywhere
    const cv = renderer.domElement;
    let dragLook = false, lastX = 0, lastY = 0;
    const locked = () => document.pointerLockElement === cv;
    const look = (dx, dy) => {
      dx = clamp(dx, -60, 60); dy = clamp(dy, -60, 60); // no single event may whip the view around
      if (!P.onFoot && !P.riding) { // free camera while skiing: the head turns, the skis keep their heading
        P.lookYawOff = clamp((P.lookYawOff || 0) - dx * 0.0022, -3.0, 3.0); P.lookPitchOff = clamp((P.lookPitchOff || 0) - dy * 0.002, -1.2, 1.2); return;
      }
      P.yaw -= dx * 0.0022;
      P.lookPitch = clamp(P.lookPitch - dy * 0.002, -1.35, 1.35);
    };
    const onMouseDown = (e) => {
      if (held.kind && held.g.visible && e.button === 0 && held.sip < 0.2) held.sip = 1;
      if (PHOTO.on || (!P.onFoot && !P.riding && !P.freeLook) || e.button !== 0 || pianoPlay.st.seated) return;
      dragLook = true; lastX = e.clientX; lastY = e.clientY;
    };
    const onClick = () => {
      if (PHOTO.on || (!P.onFoot && !P.riding && !P.freeLook) || locked() || !cv.requestPointerLock || pianoPlay.st.seated) return;
      try {
        const pr = cv.requestPointerLock({ unadjustedMovement: true }); // raw mouse, no OS acceleration
        if (pr && pr.catch) pr.catch(() => { try { const p2 = cv.requestPointerLock(); if (p2 && p2.catch) p2.catch(() => {}); } catch (err) { /* drag-look still works */ } });
      } catch (err) { /* sandboxed preview: drag-look still works */ }
    };
    const onMouseMove = (e) => {
      if (PHOTO.on || (!P.onFoot && !P.riding && !P.freeLook)) return;
      if (locked()) {
        const dx = e.movementX || 0, dy = e.movementY || 0;
        if (Math.abs(dx) > 200 || Math.abs(dy) > 200) return; // browsers occasionally report bogus spikes
        look(dx, dy);
        return;
      }
      if (!dragLook) return;
      if ((e.buttons & 1) === 0) { dragLook = false; return; } // button released outside the page
      look(e.clientX - lastX, e.clientY - lastY); // our own deltas: movementX is unreliable in iframes
      lastX = e.clientX; lastY = e.clientY;
    };
    const stopDrag = () => { dragLook = false; };
    cv.addEventListener("mousedown", onMouseDown);
    cv.addEventListener("click", onClick);
    window.addEventListener("mouseup", stopDrag);
    window.addEventListener("blur", stopDrag);
    document.addEventListener("mouseleave", stopDrag);
    window.addEventListener("mousemove", onMouseMove);
    window.addEventListener("keydown", onDown);
    window.addEventListener("keyup", onUp);
    window.addEventListener("blur", onBlur);

    /* ---------- physics ---------- */
    const N = new THREE.Vector3(), F = new THREE.Vector3(), R = new THREE.Vector3();
    const GT = new THREE.Vector3(), PRED = new THREE.Vector3(), PN = new THREE.Vector3();
    const frame3 = () => {
      F.set(-Math.sin(P.yaw), 0, -Math.cos(P.yaw));
      F.addScaledVector(N, -F.dot(N)).normalize();
      R.crossVectors(F, N).normalize();
    };
    const spray = (kind, intensity) => {
      const pos = P.pos, v = P.vel, r = Math.random;
      if (kind === "carve") {
        const side = P.steer > 0 ? 1 : -1;
        const back = 0.2 + r() * 0.7;
        emit(
          pos.x + R.x * side * 0.25 - F.x * back, pos.y + 0.05, pos.z + R.z * side * 0.25 - F.z * back,
          v.x * 0.72 + R.x * side * (1.5 + 3.2 * r()) * intensity + (r() - 0.5),
          v.y * 0.5 + 1 + 2.6 * r(),
          v.z * 0.72 + R.z * side * (1.5 + 3.2 * r()) * intensity + (r() - 0.5),
          0.06 + r() * 0.14, 0.5 + r() * 0.6
        );
      } else if (kind === "stop") {
        // mega powder: volume, height and size all scale with entry speed (intensity = m/s)
        const k = clamp(intensity / 18, 0.15, 1.8), deep = 1 - P.onTrail;
        const vl = v.length() + 1e-3, vx = v.x / vl, vz = v.z / vl;
        const out = -(P.stopSide || 1); // the tails swing out this side, so the wall of snow goes this way
        const side = (r() < 0.8 ? out : -out) * (0.4 + r() * 1.6);
        if (r() < 0.16 + 0.14 * deep) { // lingering powder cloud
          emit(
            pos.x + vx * (0.5 + r() * 2) + R.x * side * 1.5, pos.y + 0.3 + r() * 0.8 * k, pos.z + vz * (0.5 + r() * 2) + R.z * side * 1.5,
            v.x * 0.35 + (r() - 0.5) * 1.4, 0.5 + r() * 1.5 * k, v.z * 0.35 + (r() - 0.5) * 1.4,
            (0.7 + r() * 1.3) * (0.6 + 0.7 * k) * (0.8 + 0.5 * deep), 1.4 + r() * 1.8 * k, 0.26 + 0.14 * deep, 0.12
          );
        } else {
          const lat = side * 3 * k;
          emit(
            pos.x + vx * (0.3 + r() * 0.9) + R.x * side * 0.5, pos.y + 0.08, pos.z + vz * (0.3 + r() * 0.9) + R.z * side * 0.5,
            v.x * (0.45 + r() * 0.5) + R.x * lat, (1.5 + r() * 4.5) * k * (0.75 + 0.5 * deep), v.z * (0.45 + r() * 0.5) + R.z * lat,
            (0.09 + r() * 0.26) * (0.8 + 0.6 * k) * (1 + 0.5 * deep), 0.6 + r() * 0.8 * (0.6 + 0.4 * k)
          );
        }
      } else if (kind === "face") {
        // face shots: powder thrown up ahead of the tips, which you then ski through
        const ahead = 1.5 + r() * 2.5;
        emit(
          pos.x + F.x * ahead + R.x * (r() - 0.5) * 2, pos.y + 0.3 + r() * 0.5, pos.z + F.z * ahead + R.z * (r() - 0.5) * 2,
          v.x * (0.25 + r() * 0.3) + (r() - 0.5) * 1.5, 3 + r() * 3, v.z * (0.25 + r() * 0.3) + (r() - 0.5) * 1.5,
          0.06 + r() * 0.2, 0.6 + r() * 0.6, 0.8
        );
      } else if (kind === "powder") {
        // constant plume kicked up from the skis, heavier off-piste
        const back = r() * 1.2, big = r() < 0.2 * intensity;
        emit(
          pos.x - F.x * back + R.x * (r() - 0.5) * 0.7, pos.y + 0.1, pos.z - F.z * back + R.z * (r() - 0.5) * 0.7,
          v.x * (0.55 + r() * 0.3) + (r() - 0.5) * 1.2, 0.8 + r() * 2 * (0.5 + intensity), v.z * (0.55 + r() * 0.3) + (r() - 0.5) * 1.2,
          big ? 0.5 + r() * 0.8 : 0.1 + r() * 0.25 * (0.5 + intensity), big ? 1.2 + r() : 0.6 + r() * 0.6, big ? 0.3 : 0.75, big ? 0.15 : 1
        );
      } else {
        emit(
          pos.x + (r() - 0.5) * 0.8, pos.y + 0.05, pos.z + (r() - 0.5) * 0.8,
          v.x * 0.6 + (r() - 0.5) * intensity * 3, 0.8 + r() * 2 * intensity, v.z * 0.6 + (r() - 0.5) * intensity * 3,
          0.08 + r() * 0.16, 0.5 + r() * 0.6
        );
      }
    };

    // judge a landing: name the trick, score it, or wipe out
    let popT = -10;
    const popup = (main, sub, color = "#ffffff") => {
      const el = trickRef.current;
      if (!el) return;
      el.children[0].textContent = main;
      el.children[1].textContent = sub;
      el.style.color = color;
      popT = elapsed;
    };
    // ---- going inside: swap lighting, swap position ----
    let insideState = null, lightTimer = 0, shadowAge = 0;
    P_inside = () => !!P.inside;
    const setInteriorLighting = (it) => {
      const on = !!it;
      sun.intensity = on ? 0 : ENV.sunI;
      hemi.intensity = on ? 0.04 : ENV.hemi;
      scene.environmentIntensity = on ? 0.2 : ENV.env;
      scene.fog.density = on ? 0 : ENV.fogDen;
      renderer.toneMappingExposure = on ? 0.6 : ENV.expo;
      lightRig.forEach((l, i) => { const sp = on ? it.lights[i] : null; l.intensity = sp ? sp[3] : 0; if (sp) l.position.set(sp[0], sp[1], sp[2]); });
    };
    const enterInterior = (door) => {
      insideState = { door, onFoot: P.onFoot };
      Object.assign(P, { inside: door.it, onFoot: true, airborne: false, yawRate: 0, yaw: 0, camPitch: -0.05, lookPitch: -0.05, flip: 0, spin: 0 });
      P.vel.set(0, 0, 0);
      P.pos.copy(door.it.spawn);
      setInteriorLighting(door.it);
      popup(door.it.name, "WASD walk · click + mouse to look · F at the doors to head out", "#ffffff");
    };
    const exitInterior = (silent) => {
      if (!P.inside) return;
      const d = insideState.door;
      P.inside = null; P.onFoot = insideState.onFoot; P.vel.set(0, 0, 0);
      P.pos.copy(d.trig); P.pos.y = sampleHeight(P.pos.x, P.pos.z);
      P.yaw = d.yawOut; P.camPitch = -0.1;
      setInteriorLighting(null);
      insideState = null;
      if (!silent) popup("Back outside", "", "#ffffff");
    };
    const nearestDoor = () => {
      if (P.inside) return Math.hypot(P.pos.x - P.inside.exit.x, P.pos.z - P.inside.exit.z) < 2.8 ? "exit" : null;
      if (P.airborne) return null;
      let best = null, bd = 4.2;
      for (const d of doorsOut) for (const tr of d.trigs) { const dd = Math.hypot(P.pos.x - tr.x, P.pos.z - tr.z); if (dd < bd && Math.abs(P.pos.y - tr.y) < 2.2) { bd = dd; best = d; } }
      return best;
    };
    const interact = () => { const n = nearestDoor(); if (n === "exit") exitInterior(); else if (n) enterInterior(n); };

    const takeoff = () => {
      Object.assign(P, { airborne: true, yawRate: 0, airTime: 0, flip: 0, flipVel: 0, flipTgt: null, spin: 0, spinVel: 0, spinTgt: null, grab: null, grabName: null, grabTotal: 0 });
      P.airSwitch = P.vel.dot(F) < -0.5;
    };
    const judgeLanding = (impact) => {
      const TAU = Math.PI * 2, vel = P.vel;
      const flipRem = P.flip - Math.round(P.flip / TAU) * TAU, flipDir = Math.sign(P.flip);
      const flips = Math.round(Math.abs(P.flip) / TAU), deg = Math.round(Math.abs(P.spin) / Math.PI) * 180;
      const s2 = vel.length(), align = s2 > 1 ? vel.dot(F) / s2 : 1;
      const sideways = Math.abs(align) < 0.8; // more than ~37 degrees off: you land skidding and have to correct it yourself
      // wipeout: under-rotated flip, landing broadside (~75 degrees+) with speed, or a huge impact
      const crash = Math.abs(flipRem) > 1.0 || (s2 > 5 && Math.abs(align) < 0.26) || impact > 38; // only a truly huge drop (~70 m+) is a wipeout on its own: long hang time on a slope no longer auto-crashes
      const sketchy = !crash && (Math.abs(flipRem) > 0.45 || sideways || impact > 26);
      const grabbed = P.grabName && P.grabTotal > 0.25;
      P.flip = 0; P.flipVel = 0; P.spin = 0; P.spinVel = 0; P.flipTgt = P.spinTgt = null; P.grab = null;
      if (crash) {
        vel.multiplyScalar(0.25); P.crash = 1.5; P.shake += 1.6;
        for (let i = 0; i < 160; i++) spray("puff", 2.2);
        popup("WIPEOUT", Math.abs(flipRem) > 1.0 ? "Didn't finish the rotation: let go sooner so you spot the landing" : "Landed sideways", "#ff7b6b");
        return;
      }
      if (sideways) { vel.multiplyScalar(lerp(0.6, 0.9, clamp((Math.abs(align) - 0.26) / 0.54, 0, 1))); P.shake += 0.6; } // scrubs speed; skis stay where they landed
      const mult = (n) => (n === 2 ? "Double " : n === 3 ? "Triple " : n >= 4 ? "Quad " : "");
      const parts = [];
      if (flips > 0 && deg >= 360) parts.push(`${mult(flips)}Cork ${deg}`);
      else {
        if (deg >= 180) parts.push(String(deg));
        if (flips > 0) parts.push(mult(flips) + (flipDir > 0 ? "Backflip" : "Frontflip"));
      }
      if (grabbed) parts.push((P.grabTotal > 1.1 ? "Tweaked " : "") + P.grabName);
      let score = (deg / 180) * 120 + flips * 450 + (flips && deg >= 360 ? 250 : 0) + (grabbed ? 100 + 150 * Math.min(P.grabTotal, 1.5) : 0);
      if (!parts.length && P.airTime > 1.3) { parts.push("Big Air"); score = 60; }
      if (score <= 0) return;
      score = Math.round(score * (1 + Math.min(P.airTime, 4) * 0.25) * (sketchy ? 0.6 : 1));
      const name = (P.airSwitch ? "Switch " : "") + parts.join(" ") + (align < -0.6 && deg >= 180 ? " to Switch" : "");
      P.score += score;
      popup(name, `${sketchy ? "Sketchy" : "Clean"}  +${score.toLocaleString()}`, sketchy ? "#ffd27a" : "#ffffff");
    };
    const pushBox = (t) => {
      const pos = P.pos, vel = P.vel;
      if (pos.y > t.y1 || pos.y < t.y0 - (t.tight ? 0.6 : 3)) return;
      const ex = pos.x - t.cx, ez = pos.z - t.cz;
      const lx = ex * t.c - ez * t.s, lz = ex * t.s + ez * t.c;
      const px = t.hx + 0.45 - Math.abs(lx), pz = t.hz + 0.45 - Math.abs(lz);
      if (px <= 0 || pz <= 0) return;
      let nx, nz, pen;
      if (px < pz) { const sg = Math.sign(lx) || 1; nx = t.c * sg; nz = -t.s * sg; pen = px; }
      else { const sg = Math.sign(lz) || 1; nx = t.s * sg; nz = t.c * sg; pen = pz; }
      pos.x += nx * pen; pos.z += nz * pen;
      const vn = vel.x * nx + vel.z * nz;
      if (vn < 0) { vel.x -= 1.5 * vn * nx; vel.z -= 1.5 * vn * nz; vel.multiplyScalar(0.5); P.shake += Math.min(1.5, -vn * 0.15); }
    };

    // on foot: boots grip, no sliding; slower uphill and in deep powder
    // ---- on foot: grounded, responsive, steps up low ledges, slides along walls ----
    const WALK_G = 30, STEP_H = 0.45, WALK_R = 0.35;
    const floorAt = (x, z) => (P.inside ? P.inside.y : sampleHeight(x, z));
    // highest walkable surface under (x,z): the ground/floor, or the top of a low collider within step height of the feet
    const supportAt = (x, z, feet) => {
      let y = floorAt(x, z);
      const gx = Math.floor(x / OBS_CELL), gz = Math.floor(z / OBS_CELL);
      for (let dx = -1; dx <= 1; dx++)
        for (let dz = -1; dz <= 1; dz++) {
          const arr = obsGrid.get((gx + dx + 1000) * 4096 + (gz + dz + 1000));
          if (!arr) continue;
          for (const t of arr) {
            let top, over;
            if (t.box) { const ex = x - t.cx, ez = z - t.cz; over = Math.abs(ex * t.c - ez * t.s) <= t.hx && Math.abs(ex * t.s + ez * t.c) <= t.hz; top = t.y1; }
            else { over = Math.hypot(x - t.x, z - t.z) <= t.r; top = t.y + t.h; }
            if (over && top > y && top - feet <= STEP_H) y = top;
          }
        }
      return y;
    };
    // rounded (capsule-vs-box / capsule-vs-cylinder) push-out; velocity is projected onto the wall so you slide
    const walkCollide = () => {
      const pos = P.pos, vel = P.vel, feet = pos.y;
      const solve = (nx, nz, pen) => {
        pos.x += nx * pen; pos.z += nz * pen;
        const vn = vel.x * nx + vel.z * nz;
        if (vn < 0) { vel.x -= vn * nx; vel.z -= vn * nz; }
      };
      const box = (t) => {
        if (feet > t.y1 - 0.01 || feet < t.y0 - (t.tight ? 0.6 : 3)) return;
        if (t.y1 - feet <= STEP_H) return; // low enough to step up onto
        const ex = pos.x - t.cx, ez = pos.z - t.cz;
        const lx = ex * t.c - ez * t.s, lz = ex * t.s + ez * t.c;
        const qx = clamp(lx, -t.hx, t.hx), qz = clamp(lz, -t.hz, t.hz);
        const dx = lx - qx, dz = lz - qz, d = Math.hypot(dx, dz);
        let nlx, nlz, pen;
        if (d > 1e-5) { if (d >= WALK_R) return; nlx = dx / d; nlz = dz / d; pen = WALK_R - d; } // rounded corners: no snagging
        else { // centre ended up inside: leave by the nearest face
          const px = t.hx - Math.abs(lx), pz = t.hz - Math.abs(lz);
          if (px < pz) { nlx = Math.sign(lx) || 1; nlz = 0; pen = px + WALK_R; } else { nlx = 0; nlz = Math.sign(lz) || 1; pen = pz + WALK_R; }
        }
        solve(nlx * t.c + nlz * t.s, -nlx * t.s + nlz * t.c, pen);
      };
      const circ = (t) => {
        const top = t.y + t.h;
        if (feet > top - (t.rock ? 0.2 : 0) || top - feet <= STEP_H) return;
        const ex = pos.x - t.x, ez = pos.z - t.z, d = Math.hypot(ex, ez), rr = t.r + WALK_R;
        if (d < rr && d > 1e-5) solve(ex / d, ez / d, rr - d);
      };
      const gx = Math.floor(pos.x / OBS_CELL), gz = Math.floor(pos.z / OBS_CELL);
      for (let dx = -1; dx <= 1; dx++)
        for (let dz = -1; dz <= 1; dz++) {
          const arr = obsGrid.get((gx + dx + 1000) * 4096 + (gz + dz + 1000));
          if (arr) for (const t of arr) (t.box ? box : circ)(t);
        }
      box(plowObs);
    };
    const walkStep = (dt) => {
      const pos = P.pos, vel = P.vel;
      if (pianoPlay.st.seated || seatSys.cur) { vel.set(0, 0, 0); jumpQueued = false; return; }
      if (P.inside) N.set(0, 1, 0); else sampleNormal(pos.x, pos.z, N);
      // WASD: W/S forward/back, A/D strafe; the mouse does the looking. SHIFT = brisk walk
      P.yawRate = 0;
      const fwd = (keys.tuck ? 1 : 0) - (keys.plow ? 1 : 0), str = (keys.right ? 1 : 0) - (keys.left ? 1 : 0);
      const fx = -Math.sin(P.yaw), fz = -Math.cos(P.yaw), rx = Math.cos(P.yaw), rz = -Math.sin(P.yaw);
      let mx = fx * fwd + rx * str, mz = fz * fwd + rz * str;
      const ml = Math.hypot(mx, mz);
      if (ml > 0) { mx /= ml; mz /= ml; }
      const rise = mx * (-N.x / N.y) + mz * (-N.z / N.y); // metres gained per metre walked
      const surface = (P.paved ? 1 : lerp(0.6, 0.9, P.onTrail)) * (P.wet ? 0.45 : 1);
      const target = (ml > 0 ? 1 : 0) * (keys.stop ? 4.9 : 2.3) * surface * clamp(1 - Math.max(0, rise) * 1.6, 0.25, 1) * (fwd < 0 && !str ? 0.7 : 1);
      const rate = P.airborne ? 1.5 : ml > 0 ? 9 : 13; // crisp starts, firm stops, a little air control
      vel.x = damp(vel.x, mx * target, rate, dt);
      vel.z = damp(vel.z, mz * target, rate, dt);
      if (!P.airborne && jumpQueued) { vel.y = 5.4; P.airborne = true; } // ~0.5 m hop, ~0.36 s airtime
      jumpQueued = false;
      pos.x += vel.x * dt; pos.z += vel.z * dt;
      const ground = supportAt(pos.x, pos.z, pos.y);
      if (P.airborne) {
        vel.y -= WALK_G * dt;
        pos.y += vel.y * dt;
        if (pos.y <= ground) { P.landDip = Math.min(0.13, -vel.y * 0.017); pos.y = ground; vel.y = 0; P.airborne = false; P.stepPulse = 1; }
      } else if (ground < pos.y - 0.36) { P.airborne = true; vel.y = 0; } // walked off a ledge
      else if (ground > pos.y) pos.y = Math.min(ground, pos.y + Math.max(0.025, (ground - pos.y) * Math.min(1, dt * 22))); // smooth step-up
      else pos.y = Math.max(ground, pos.y - Math.max(0.025, (pos.y - ground) * Math.min(1, dt * 22))); // ease down steps, hug slopes
      const moving = Math.hypot(vel.x, vel.z), ph0 = P.walkPhase;
      P.walkPhase += moving * dt * (keys.stop ? 0.95 : 1.2); // footsteps per metre
      if (Math.floor(P.walkPhase) !== Math.floor(ph0) && !P.airborne) {
        P.stepPulse = 1;
        if (!P.paved) for (let i = 0; i < 4 + (1 - P.onTrail) * 6; i++) spray("puff", 0.25);
      }
    };

    const step = (dt) => {
      const pos = P.pos, vel = P.vel;
      if (P.riding) { liftSys.rideUpdate(dt); return; }
      const crashed = P.crash > 0;
      if (crashed) P.crash -= dt;
      // steering input ramps in/out gradually (weight shift takes time) instead of snapping
      P.steer = damp(P.steer, crashed || P.onFoot ? 0 : (keys.left ? 1 : 0) - (keys.right ? 1 : 0), 4.2 + (keys.stop ? 4 : 0), dt);
      const skiing = !P.onFoot;
      { // W: slow = skate / stride forward on your skis with pole pushes; fast = aero tuck (hysteresis so it doesn't flicker)
        const spd0 = vel.length(), can = skiing && keys.tuck && !P.airborne && !crashed && (P.climbK || 0) < 0.3;
        P.skateOn = can && spd0 < (P.skateOn ? 8 : 6);
        P.skK = damp(P.skK || 0, P.skateOn ? 1 : 0, 6, dt); P.skPh = (P.skPh || 0) + dt * (1.1 + Math.min(spd0, 8) * 0.12) * (P.skateOn ? 1 : 0);
        P.tuck = damp(P.tuck, can && !P.skateOn ? 1 : 0, 5, dt);
      }
      { // hockey stop: S + SHIFT + A/D together = skis go parallel, swing across the fall line, edges bite and skid you to a halt
        const want = skiing && keys.plow && keys.stop && (keys.left || keys.right) && !P.airborne && !crashed && vel.length() > 2.5;
        P.hockey = damp(P.hockey || 0, want ? 1 : 0, want ? 7 : 4, dt);
        P.plow = damp(P.plow, skiing && keys.plow && !want && !P.airborne && !crashed ? 1 : 0, 6, dt);
      }
      // SHIFT = sharp turn: only bites while you're also steering
      P.stop = damp(P.stop, skiing && keys.stop && !crashed && (keys.left || keys.right) ? 1 : 0, 8, dt);
      if (Math.abs(P.steer) > 0.05) P.stopSide = -Math.sign(P.steer); // spray flies to the outside of the turn

      let speed = vel.length();
      if (P.inside) N.set(0, 1, 0); else sampleNormal(pos.x, pos.z, N);
      P.onTrail = P.inside ? 1 : trailMaskAt(pos.x, pos.z);
      P.paved = P.inside || pavedAt(pos.x, pos.z) ? 1 : 0;
      // wading through the creek (below the bank, inside the channel) is slow going
      P.wet = !P.inside && creekDist(pos.x, pos.z) < CREEK_HW && pos.y < villageY(pos.z) - 1.2 ? 1 : 0; // cobbles + heated asphalt: no snow, skis drag
      if (P.paved) P.onTrail = 1;

      if (P.onFoot) walkStep(dt);
      else {
      if (!P.airborne && jumpQueued && !crashed) {
        jumpQueued = false;
        vel.addScaledVector(N, 5.2 + 1.2 * P.tuck);
        takeoff();
        pos.addScaledVector(N, 0.05);
        P.flexKick = -0.03;
      }
      jumpQueued = false;

      if (!P.airborne) {
        // --- edging & turning ---
        const edgeT = Math.abs(P.steer) * (0.3 + 0.7 * clamp(speed / 10, 0, 1)) * (1 - 0.5 * P.plow);
        P.edge = damp(P.edge, edgeT, 4.8, dt);
        const carveW = speed / lerp(50, 11, P.edge); // tightest clean carve ~11 m radius, like a real GS-ish ski
        const pivotW = 1.0 * (1 - clamp(speed / 9, 0, 1)) + 0.4 * P.plow;
        const hk = P.hockey || 0, sharp = P.stop * Math.abs(P.steer) + 0.6 * hk;
        let omega = P.steer * clamp(Math.max(carveW, pivotW) * (1 + 1.0 * sharp), 0, 2.0 + 1.2 * sharp) * (1 - 0.45 * P.tuck);
        if (hk > 0.2) { const aF = vel.dot(F), aL = Math.abs(vel.dot(R)); omega *= 1 - smoothstep(1.1, 1.45, Math.atan2(aL, Math.max(aF, 0.01))) * (aF > -1 ? 1 : 0); }
        // body + skis have rotational inertia: turn rate builds up and bleeds off over a moment
        P.yawRate = damp(P.yawRate, omega, 4.5 + 4 * sharp, dt);
        P.yaw += P.yawRate * dt;
        frame3();

        // --- gravity along the slope ---
        GT.set(0, -G, 0).addScaledVector(N, G * N.y);
        vel.addScaledVector(GT, dt);
        if (P.skateOn) vel.addScaledVector(F, (2.6 + 7 * P.paved) * (0.55 + 0.9 * Math.max(0, Math.sin(P.skPh * Math.PI * 2))) * dt); // skating stride + pole push
        vel.addScaledVector(N, -vel.dot(N));

        // --- lateral edge grip: carve redirects momentum, skid sheds it ---
        let vF = vel.dot(F), vL = vel.dot(R);
        const grip = (1.2 + 13 * P.edge + 3 * (1 - P.onTrail)) * (1 - 0.55 * sharp); // sharp turns skid the tails out
        const vL2 = vL * Math.exp(-grip * dt);
        const shed = vL * vL - vL2 * vL2;
        const eff = 0.5 + 0.42 * P.edge;
        vF = (vF >= 0 ? 1 : -1) * Math.sqrt(vF * vF + shed * eff);
        vL = vL2;
        P.skid = Math.abs(vL);
        vel.copy(F).multiplyScalar(vF).addScaledVector(R, vL);

        // --- snow friction + aerodynamic drag + brakes ---
        speed = vel.length();
        const mu = lerp(0.075, 0.032, P.onTrail) + 0.34 * P.plow + 0.5 * P.paved + 0.8 * (P.wet || 0);
        const cdA = lerp(SPD.d[0], SPD.d[1], P.tuck) + 0.25 * P.plow; // upright is only a hair draggier than the tuck, and the tuck is much faster
        const decel = mu * G * N.y + ((0.5 * 1.2 * cdA) / 80) * speed * speed + 2.2 * sharp + 9 * hk * clamp(speed / 3, 0, 1) + (crashed ? 6 : 0);
        if (speed > 1e-4) {
          const ns = Math.max(0, speed - decel * dt);
          vel.multiplyScalar(ns / speed);
          speed = ns;
        }
        // --- uphill on skis: herringbone (W) or climbing skins (hold C) instead of sliding backward ---
        const facingUp = F.y > 0.03, wantUp = (keys.tuck || keys.climb) && facingUp && !crashed;
        P.climbK = damp(P.climbK || 0, wantUp && vel.dot(F) < 2.6 ? 1 : 0, 6, dt);
        if (P.climbK > 0.05) {
          P.climbPhase = (P.climbPhase || 0) + dt * (keys.climb ? 1.4 : 1.8); // one ski-step per unit
          const steep = clamp((F.y - 0.05) / 0.35, 0, 1), cad = 0.6 + 0.4 * Math.abs(Math.sin(P.climbPhase * Math.PI));
          const tgt = (keys.climb ? 1.7 : 1.35) * (1 - 0.4 * steep) * cad + 0.15;
          const vF2 = vel.dot(F), vL3 = vel.dot(R), k = (1 - Math.exp(-dt * 32)) * P.climbK;
          vel.copy(F).multiplyScalar(lerp(vF2, tgt, k)).addScaledVector(R, vL3 * (1 - k));
          speed = vel.length();
          if (Math.floor(P.climbPhase) !== Math.floor(P.climbPhase - dt * 1.8) && Math.random() < 0.9) for (let i = 0; i < 5; i++) spray("puff", 0.3);
        }
        const slopeG = GT.length();
        if (speed < 0.35 && (slopeG < 0.9 || (P.plow > 0.7 && slopeG < 3.5)) && !keys.tuck) {
          vel.set(0, 0, 0); speed = 0;
        }

        // --- integrate & follow terrain (leave ground off drops) ---
        PRED.copy(pos).addScaledVector(vel, dt);
        const hNew = sampleHeight(PRED.x, PRED.z);
        pos.copy(PRED);
        // take off when the ground falls away (cliffs) OR the surface bends away faster than
        // gravity can hold you (kicker lips, mogul crests, wind lips)
        const vUp = vel.dot(sampleNormal(PRED.x, PRED.z, PN));
        if ((PRED.y > hNew + 0.12 || vUp > 1.2) && speed > 4) { takeoff(); pos.y = Math.max(PRED.y, hNew + 0.01); }
        else pos.y = hNew;

        // --- spray ---
        const deep = 1 - P.onTrail, spd = clamp(speed, 0, 35);
        const rStop = (P.stop * Math.abs(P.steer) + 1.2 * (P.hockey || 0)) * Math.pow(spd, 1.35) * (12 + 30 * deep);
        const rCarve = P.edge * spd * (6 + 8 * deep) + P.skid * (10 + 12 * deep);
        const rPowder = deep * spd * 6 + P.plow * spd * (4 + 6 * deep) + spd * 0.8;
        const rFace = deep * smoothstep(7, 18, spd) * (P.edge * 35 + P.stop * Math.abs(P.steer) * 25);
        const total = rStop + rCarve + rPowder + rFace;
        P.emitAcc += total * dt * (1 - P.paved);
        let budget = 90;
        while (P.emitAcc >= 1 && budget-- > 0) {
          P.emitAcc -= 1;
          let roll = Math.random() * total;
          if ((roll -= rStop) < 0) spray("stop", spd);
          else if ((roll -= rCarve) < 0) spray("carve", 0.5 + P.edge);
          else if ((roll -= rPowder) < 0) spray("powder", deep);
          else spray("face", deep);
        }
        if (P.emitAcc > 5) P.emitAcc = 0;
        { // rooster-tail plume: a hard, fast carve flings a fan of snow off the outside ski's tail, arcing up and away from the turn
          const sharp = Math.abs(P.steer) * P.edge, k = smoothstep(0.42, 0.85, sharp) * smoothstep(10, 22, spd) * (1 - P.paved);
          if (k > 0) {
            P.plumeAcc = (P.plumeAcc || 0) + dt * k * (55 + 70 * deep); let bud = 30; const side = P.steer > 0 ? 1 : -1, r = Math.random;
            while (P.plumeAcc >= 1 && bud-- > 0) {
              P.plumeAcc -= 1; const fan = (r() - 0.3) * 0.9, out = 3.2 + 5.5 * r() * k, up = 2.2 + 3.6 * r() * k;
              emit(pos.x + R.x * side * 0.3 - F.x * (0.55 + r() * 0.3), pos.y + 0.06, pos.z + R.z * side * 0.3 - F.z * (0.55 + r() * 0.3),
                vel.x * 0.45 + R.x * side * out + F.x * fan * 2.2, up, vel.z * 0.45 + R.z * side * out + F.z * fan * 2.2,
                0.12 + r() * (0.3 + 0.35 * deep), 0.7 + r() * 0.7, 0.7, 0.75);
            }
          } else P.plumeAcc = 0;
        }
        { // crisp plume off the downhill edge while carving or sliding on a steep face
          const steepSlide = P.steepK > 0.25 && spd > 5, carving = P.edge > 0.25 && spd > 6;
          if (steepSlide || carving) {
            P.edgeAcc = (P.edgeAcc || 0) + dt * spd * (steepSlide ? 3.2 : 4.2) * (0.6 + 0.8 * deep + 0.5 * P.edge) * (1 - P.paved);
            let bud = 22;
            const dside = Math.abs(P.skiRollC) > 0.05 ? -Math.sign(P.skiRollC) : (P.steer ? Math.sign(P.steer) : 1); // downhill side of the traverse
            while (P.edgeAcc >= 1 && bud-- > 0) {
              P.edgeAcc -= 1; const r = Math.random, back = 0.1 + r() * 0.8;
              emit(pos.x + R.x * dside * 0.24 + F.x * (0.45 - back), pos.y + 0.04, pos.z + R.z * dside * 0.24 + F.z * (0.45 - back),
                vel.x * 0.55 + R.x * dside * (1.8 + 3 * r()) + (r() - 0.5) * 0.6, 1.4 + 2.6 * r() + 0.04 * spd, vel.z * 0.55 + R.z * dside * (1.8 + 3 * r()) + (r() - 0.5) * 0.6,
                0.07 + r() * 0.13, 0.5 + r() * 0.6, 0.85);
            }
          }
        }
      } else {
        // --- airborne ---
        P.airTime += dt;
        vel.y -= G * dt;
        const sp = vel.length();
        vel.multiplyScalar(1 - ((0.5 * 1.2 * lerp(SPD.d[0], SPD.d[1], P.tuck)) / 80) * sp * dt);
        // --- tricks: S backflip, W frontflip, A/D spin, E grab ---
        const TAU = Math.PI * 2;
        // hold to rotate; let go and momentum carries you to the next upright (or back, if you barely started)
        const spot = (ang, vel, tgt, unit, commit, minVel, hold, rate, input, ramp = 7) => {
          if (input) return { ang: ang + (vel = damp(vel, input * rate, ramp, dt)) * dt, vel, tgt: null };
          if (tgt === null) {
            const dir = Math.sign(vel) || 1;
            const prev = (dir > 0 ? Math.floor(ang / unit + 1e-6) : Math.ceil(ang / unit - 1e-6)) * unit;
            tgt = Math.abs(ang - prev) < commit ? prev : prev + dir * unit;
          }
          const togo = tgt - ang;
          if (Math.abs(togo) < hold) { const a1 = damp(ang, tgt, 8, dt); return { ang: a1, vel: (a1 - ang) / dt, tgt }; }
          vel = Math.sign(togo) * Math.max(Math.abs(vel), minVel);
          return { ang: ang + vel * dt, vel, tgt };
        };
        const fl = spot(P.flip, P.flipVel, P.flipTgt, TAU, 0.9, 4.5, 1.3, 6.4, crashed ? 0 : (keys.plow ? 1 : 0) - (keys.tuck ? 1 : 0));
        P.flip = fl.ang; P.flipVel = fl.vel; P.flipTgt = fl.tgt;
        const spin0 = P.spin;
        // spins wind up and carry momentum like a real body: ~1.5 s for a 360
        // no auto-finish: release A/D and the spin keeps its momentum, bleeding off slowly; you stop it where you want with the other key
        const spinIn = crashed ? 0 : (keys.left ? 1 : 0) - (keys.right ? 1 : 0);
        P.spinVel = spinIn ? damp(P.spinVel, spinIn * 4.6, 3.2, dt) : damp(P.spinVel, 0, 0.9, dt);
        P.spin += P.spinVel * dt; P.spinTgt = null;
        P.yaw += P.spin - spin0;
        if (keys.grab && !crashed) {
          if (!P.grab) P.grab = Math.abs(P.spinVel) > 2 ? "Japan" : P.flipVel > 2 ? "Safety" : P.flipVel < -2 ? "Truck Driver" : P.airTime < 0.2 ? "Tail Grab" : "Mute";
          if (!P.grabName) P.grabName = P.grab;
          P.grabTotal += dt;
        } else P.grab = null;
        P.edge = damp(P.edge, 0, 4, dt);
        pos.addScaledVector(vel, dt);
        const h = sampleHeight(pos.x, pos.z);
        if (pos.y <= h) {
          pos.y = h;
          sampleNormal(pos.x, pos.z, N);
          frame3();
          const vn = vel.dot(N);
          vel.addScaledVector(N, -vn);
          const impact = Math.max(0, -vn);
          P.airborne = false;
          P.flexKick = Math.min(0.09, impact * 0.008);
          P.shake += Math.min(1, impact * 0.05);
          judgeLanding(impact);
          const burst = Math.min(240, (10 + impact * 10) * (1 + (1 - trailMaskAt(pos.x, pos.z))));
          for (let i = 0; i < burst; i++) spray("puff", 1 + impact * 0.15);
        }
      }

      } // end skiing

      // --- tree + rock collisions ---
      if (P.onFoot) { walkCollide(); walkCollide(); }
      else {
      const gx = Math.floor(pos.x / OBS_CELL), gz = Math.floor(pos.z / OBS_CELL);
      for (let dx = -1; dx <= 1; dx++)
        for (let dz = -1; dz <= 1; dz++) {
          const arr = obsGrid.get((gx + dx + 1000) * 4096 + (gz + dz + 1000));
          if (!arr) continue;
          for (const t of arr) {
            if (t.box) { pushBox(t); continue; }
            if (pos.y > t.y + t.h - (t.rock ? 0.2 : 0)) continue;
            const ex = pos.x - t.x, ez = pos.z - t.z, d = Math.hypot(ex, ez), rr = t.r + 0.45;
            if (d < rr && d > 1e-4) {
              const nx = ex / d, nz = ez / d;
              pos.x = t.x + nx * rr; pos.z = t.z + nz * rr;
              const vn = vel.x * nx + vel.z * nz;
              if (vn < 0) {
                const hit = -vn;
                if (hit > (t.rock ? 6.5 : 8.5) && P.crash <= 0) { // head-on at speed: wipeout tumble instead of clipping into the solid
                  vel.x -= 1.2 * vn * nx; vel.z -= 1.2 * vn * nz;
                  vel.multiplyScalar(0.25); P.crash = 1.5; P.shake += 1.8;
                  for (let k = 0; k < 90; k++) spray("puff", 1.6);
                  popup("WIPEOUT", t.rock ? "Hit a rock head-on: scan the line, steer around outcrops" : "Hit a tree head-on: slow down in the trees", "#ff7b6b");
                } else { // brushing it: scrape and deflect along the surface with a spit of snow
                  vel.x -= 1.25 * vn * nx; vel.z -= 1.25 * vn * nz;
                  vel.multiplyScalar(hit > 3 ? 0.78 : 0.9);
                  P.shake += Math.min(1.2, hit * 0.12);
                  for (let k = 0, n = Math.min(14, 3 + Math.floor(hit * 1.4)); k < n; k++) spray("puff", 0.5 + hit * 0.08);
                }
              }
            }
          }
        }

      pushBox(plowObs);
      } // end ski collisions
      if (P.inside) return; // sealed interior: no map bounds

      // --- mountain bounds ---
      const lim = HALF - 25;
      if (pos.x < -lim) { pos.x = -lim; if (vel.x < 0) vel.x = 0; }
      if (pos.x > lim) { pos.x = lim; if (vel.x > 0) vel.x = 0; }
      if (pos.z < -lim) { pos.z = -lim; if (vel.z < 0) vel.z = 0; }
      if (pos.z > lim) { pos.z = lim; if (vel.z > 0) vel.z = 0; }
      if (!P.airborne && !P.onFoot) pos.y = sampleHeight(pos.x, pos.z);
    };

    /* ---------- camera, skis, sun ---------- */
    let lastT = performance.now();
    const tick = () => { const n = performance.now(); const d = (n - lastT) / 1000; lastT = n; return d; };
    /* ---------- multiplayer: room codes, other skiers (pooled body slots), name tags, lift-phase sync ---------- */
    const MP = { net: null, remotes: new Map(), name: "", sendAcc: 0, lpAcc: 99, codeDraft: "", open: false, toastT: 0 };
    try { MP.name = localStorage.getItem("alpine_name") || ""; } catch (e) { /* storage blocked */ }
    if (!MP.name) MP.name = "Skier" + (10 + Math.floor(Math.random() * 90));
    const mpStyle = document.createElement("style");
    mpStyle.textContent = `#mp-btn{position:fixed;right:16px;bottom:58px;z-index:40;font:600 13px system-ui,sans-serif;color:#e8eef6;background:rgba(22,30,42,.88);border:1px solid rgba(255,255,255,.16);border-radius:999px;padding:9px 16px;cursor:pointer;backdrop-filter:blur(6px)}
#mp-btn:hover{background:rgba(40,54,74,.94)}#mp-btn b{color:#f4c542}
#mp-panel{position:fixed;right:16px;bottom:104px;z-index:41;width:310px;max-width:calc(100vw - 32px);max-height:calc(100vh - 124px);overflow-y:auto;font:14px system-ui,sans-serif;color:#e8eef6;background:rgba(22,30,42,.96);border:1px solid rgba(255,255,255,.14);border-radius:14px;padding:16px;box-shadow:0 12px 40px rgba(0,0,0,.45);display:none}
#mp-panel h3{margin:0 0 10px;font-size:15px;letter-spacing:.04em}#mp-panel label{display:block;font-size:11px;letter-spacing:.08em;color:#9fb3c8;margin:10px 0 4px}
#mp-panel input{width:100%;box-sizing:border-box;padding:9px 10px;border-radius:8px;border:1px solid rgba(255,255,255,.18);background:rgba(255,255,255,.07);color:#fff;font:inherit}
#mp-panel button{cursor:pointer;font:600 13px system-ui,sans-serif;border:0;border-radius:8px;padding:10px 12px;color:#10202f;background:#f4c542}#mp-panel button.alt{background:rgba(255,255,255,.14);color:#e8eef6}#mp-panel button:hover{filter:brightness(1.1)}
#mp-panel .row{display:flex;gap:8px;margin-top:8px}#mp-panel .row>*{flex:1}#mp-panel .code{font:800 38px ui-monospace,Menlo,monospace;letter-spacing:.3em;text-align:center;color:#f4c542;margin:6px 0 2px}
#mp-panel .err{color:#ff9a8a;margin-top:8px;font-size:13px}#mp-panel .note{color:#9fb3c8;font-size:12px;margin-top:8px;line-height:1.45}#mp-panel ul{list-style:none;margin:8px 0 0;padding:0}#mp-panel li{padding:4px 0;display:flex;align-items:center;gap:8px}
#mp-panel li i{display:inline-block;width:10px;height:10px;border-radius:50%}
#mp-panel .pl{display:flex;align-items:center;gap:8px;padding:5px 0;border-top:1px solid rgba(255,255,255,.07)}#mp-panel .pl:first-child{border-top:0}#mp-panel .pl .nm{flex:1;min-width:0}#mp-panel .pl small{display:block;color:#9fb3c8;font-size:11px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}#mp-panel .pl button{flex:0 0 auto;padding:5px 9px;font-size:12px}
#mp-panel .emo{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:8px}#mp-panel .emo button{background:rgba(255,255,255,.1);color:#e8eef6;padding:8px 6px;font-size:12px}
#mp-call{position:fixed;left:50%;top:118px;transform:translateX(-50%);z-index:42;font:600 13px system-ui,sans-serif;color:#e8eef6;background:rgba(22,30,42,.95);border:1px solid rgba(244,197,66,.5);padding:8px 10px 8px 16px;border-radius:999px;display:none;align-items:center;gap:10px}#mp-call button{cursor:pointer;border:0;border-radius:999px;padding:6px 12px;font:700 12px system-ui,sans-serif;background:#f4c542;color:#10202f}
#mp-toast{position:fixed;left:50%;top:76px;transform:translateX(-50%);z-index:42;font:600 13px system-ui,sans-serif;color:#10202f;background:#f4c542;padding:8px 16px;border-radius:999px;display:none}`;
    document.head.appendChild(mpStyle);
    const mpRoot = document.createElement("div");
    mpRoot.innerHTML = `<button id="mp-btn" type="button">👥 Multiplayer</button><div id="mp-panel"></div><div id="mp-toast"></div><div id="mp-call"></div>`;
    document.body.appendChild(mpRoot);
    const mpBtn = mpRoot.querySelector("#mp-btn"), mpPanel = mpRoot.querySelector("#mp-panel"), mpToast = mpRoot.querySelector("#mp-toast"), mpCall = mpRoot.querySelector("#mp-call");
    const mpEsc = (t) => String(t).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
    const mpSay = (t) => { mpToast.textContent = t; mpToast.style.display = "block"; clearTimeout(MP.toastT); MP.toastT = setTimeout(() => { mpToast.style.display = "none"; }, 2600); };
    const mpColor = (k) => "#" + [0xe8452a, 0x2f7de1, 0x2fb36b, 0xf2c21a, 0xb15be0, 0x14b8c4, 0xe85a9a, 0xf2f2f2][k].toString(16).padStart(6, "0");
    const inRoom = () => MP.net && (MP.net.status === "hosting" || MP.net.status === "joined");
    const mpInvite = () => location.origin + location.pathname + "?room=" + MP.net.code;
    const mpRender = () => {
      const n = MP.net, st = n ? n.status : "offline", count = MP.remotes.size + 1;
      mpBtn.innerHTML = inRoom() ? `👥 Room <b>${mpEsc(n.code)}</b> · ${count}` : "👥 Multiplayer";
      let h = "";
      if (inRoom()) {
        h = `<h3>MULTIPLAYER ROOM</h3><div class="code">${mpEsc(n.code)}</div><div class="note" style="text-align:center;margin:0">Share this code, or the invite link</div>
<div class="row"><button class="alt" data-a="copycode">Copy code</button><button class="alt" data-a="copylink">Copy invite link</button></div>
<label>ON THE MOUNTAIN (${count})</label><div><div class="pl"><i style="display:inline-block;width:10px;height:10px;border-radius:50%;background:#f4c542"></i><div class="nm">${mpEsc(MP.name)} (you)</div></div>${[...MP.remotes.values()].map((r) => `<div class="pl"><i style="display:inline-block;width:10px;height:10px;border-radius:50%;background:${mpColor(r.slot)}"></i><div class="nm">${mpEsc(r.name || "Skier")}<small id="mp-st-${r.slot}">${mpEsc(mpStatusLine(r))}</small></div><button class="alt" data-a="tp" data-id="${mpEsc(r.id)}">Teleport</button></div>`).join("")}</div>
<label>CALLOUTS</label><div class="emo">${Object.entries(EMO).map(([k, e]) => `<button data-a="emo" data-k="${k}">${e[0]} ${mpEsc(e[1])}</button>`).join("")}</div>
<div class="note">${n.isHost ? "You're hosting: everyone must join while you stay in the room." : "Connected. If the host leaves, you can keep skiing together but nobody new can join with this code."}</div>
<div class="row"><button class="alt" data-a="leave">Leave room</button></div>`;
      } else if (st === "connecting" || st === "joining") {
        h = `<h3>MULTIPLAYER</h3><div class="note">${st === "joining" ? "Joining room " + mpEsc(n.code) + "…" : "Opening a room…"}</div><div class="row"><button class="alt" data-a="leave">Cancel</button></div>`;
      } else {
        h = `<h3>MULTIPLAYER</h3><label>YOUR NAME</label><input id="mp-name" maxlength="14" value="${mpEsc(MP.name)}" autocomplete="off">
<div class="row"><button data-a="host">Host a room</button></div>
<label>OR JOIN WITH A ROOM CODE</label><div class="row"><input id="mp-code" maxlength="4" placeholder="KQ7M" value="${mpEsc(MP.codeDraft)}" autocomplete="off" style="text-transform:uppercase;letter-spacing:.25em;text-align:center"><button data-a="join">Join</button></div>
${st === "error" && n.err ? `<div class="err">${mpEsc(n.err)}</div>` : ""}<div class="note">Up to 8 skiers. Everyone sees the same mountain; you see each other skiing, walking and riding the lifts.</div>`;
      }
      mpPanel.innerHTML = h;
    };
    // ---- callouts / emotes: a speech bubble over the sender (texture drawn once per kind), a toast, and a Go button for meet-up callouts ----
    const EMO = { wave: ["👋", "Wave"], shred: ["🤘", "Shred!"], meet: ["📍", "Meet at Mid-Mountain", "mid"], jam: ["🎹", "Lodge Piano Jam", "piano"] };
    const emoTex = {};
    const mkEmoTex = (k) => emoTex[k] || (emoTex[k] = (() => {
      const e = EMO[k], c = document.createElement("canvas"); c.width = 512; c.height = 128; const g = c.getContext("2d"), txt = e[0] + " " + e[1];
      g.font = "700 46px system-ui, 'Segoe UI Emoji', 'Apple Color Emoji', sans-serif"; const w = Math.min(500, g.measureText(txt).width + 56), x = 256 - w / 2;
      g.fillStyle = "rgba(244,197,66,0.96)"; g.beginPath(); if (g.roundRect) g.roundRect(x, 10, w, 86, 43); else g.rect(x, 10, w, 86); g.fill();
      g.beginPath(); g.moveTo(240, 94); g.lineTo(272, 94); g.lineTo(256, 118); g.fill();
      g.fillStyle = "#10202f"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(txt, 256, 55, 470);
      const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.generateMipmaps = false; t.minFilter = THREE.LinearFilter; return t;
    })());
    const mpCallout = (who, k) => {
      const e = EMO[k]; if (!e) return;
      mpCall.innerHTML = `<span>${mpEsc(who)}: ${e[0]} ${mpEsc(e[1])}</span>${e[2] ? `<button type="button" data-go="${e[2]}">Go there</button>` : ""}`;
      mpCall.style.display = "flex"; clearTimeout(MP.callT); MP.callT = setTimeout(() => { mpCall.style.display = "none"; }, e[2] ? 9000 : 3500);
    };
    mpCall.addEventListener("click", (e) => { const g = e.target && e.target.dataset && e.target.dataset.go; if (!g) return; mpCall.style.display = "none"; if (P.riding) { mpSay("Hop off the lift first"); return; } teleport(g); });
    const mpStatusLine = (r) => {
      const t = r.tgt; if (!t) return "…";
      const where = t.zn || "On the mountain", what = t.c ? "wiped out!" : t.r ? "riding" : t.st ? (t.pi ? "at the piano" : "sitting") : t.f ? "walking" : Math.round(t.sp * 2.237) + " mph";
      return where + " · " + what;
    };
    const mpOpen = (v) => { MP.open = v; mpPanel.style.display = v ? "block" : "none"; if (v) { if (document.pointerLockElement) document.exitPointerLock(); mpRender(); } };
    for (const ev of ["keydown", "keyup", "keypress"]) mpPanel.addEventListener(ev, (e) => { e.stopPropagation(); if (ev === "keydown" && e.key === "Enter") { const c = mpPanel.querySelector("#mp-code"); if (c && document.activeElement === c) mpPanel.querySelector('[data-a="join"]').click(); } });
    mpBtn.addEventListener("click", () => mpOpen(!MP.open));
    const mpSaveName = () => { const el = mpPanel.querySelector("#mp-name"); if (el) { MP.name = (el.value || "").trim().slice(0, 14) || MP.name; try { localStorage.setItem("alpine_name", MP.name); } catch (e) { /* ignore */ } } const c = mpPanel.querySelector("#mp-code"); if (c) MP.codeDraft = c.value.toUpperCase(); };
    const mpDropRemote = (id, quiet) => { const r = MP.remotes.get(id); if (!r) return; r.p.y = -500; r.p.nr = null; r.p.pose = "stand"; if (r.bub) { scene.remove(r.bub); r.bub.material.dispose(); } scene.remove(r.tag); r.tag.material.map.dispose(); r.tag.material.dispose(); MP.remotes.delete(id); if (!quiet) mpSay((r.name || "A skier") + " left"); mpRender(); };
    const mpClear = () => { for (const id of [...MP.remotes.keys()]) mpDropRemote(id, true); for (const l of liftSys.lifts) for (const c of l.carriers) c.netOcc = false; };
    // name-tag textures are drawn ONCE per player (on join / rename), then reused as a THREE.Sprite: nothing touches the DOM or a 2D canvas while the game is running
    const mkTagTex = (name) => {
      const c = document.createElement("canvas"); c.width = 256; c.height = 64; const g = c.getContext("2d");
      g.font = "600 30px system-ui, sans-serif"; const w = Math.min(248, g.measureText(name).width + 40), x = 128 - w / 2;
      g.fillStyle = "rgba(4,8,14,0.92)"; g.beginPath(); if (g.roundRect) g.roundRect(x, 8, w, 48, 24); else g.rect(x, 8, w, 48); g.fill();
      g.fillStyle = "#fff"; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(name, 128, 33, 232);
      const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.generateMipmaps = false; t.minFilter = THREE.LinearFilter; t.anisotropy = 1; return t;
    };
    const mpGet = (id) => {
      let r = MP.remotes.get(id); if (r) return r;
      const used = new Set([...MP.remotes.values()].map((q) => q.slot)); let slot = -1; for (let k = 0; k < netPeople.length; k++) if (!used.has(k)) { slot = k; break; }
      if (slot < 0) return null; // room is full
      const tag = new THREE.Sprite(new THREE.SpriteMaterial({ map: mkTagTex("Skier"), sizeAttenuation: false, depthWrite: false, toneMapped: false, fog: false, transparent: true, color: new THREE.Color(2.6, 2.6, 2.6) })); // HDR multiplier: survives the exposure / tone-map stage
      tag.renderOrder = 30; tag.visible = false; tag.center.set(0.5, 0); scene.add(tag);
      r = { id, slot, p: netPeople[slot], name: "", cur: null, tgt: null, last: performance.now(), tag, joined: false }; MP.remotes.set(id, r); return r;
    };
    const pianoGain = () => { // how loud the lodge piano is where *I* am standing
      if (!pianoRig) return 0; const gp = pianoRig.g.position, cp = camera.position, dy = Math.abs(cp.y - gp.y); if (dy > 6) return 0;
      const d = Math.hypot(cp.x - gp.x, cp.z - gp.z); return d < 9 ? 1 : Math.max(0, 1 - (d - 9) / 32);
    };
    const mpMsg = (id, m) => {
      if (m.t === "bye") { mpDropRemote(id); return; }
      if (m.t === "pn") { pianoPlay.remoteOn(m.m | 0, Math.max(1, Math.min(127, m.v | 0)), pianoGain()); const r = MP.remotes.get(id); if (r) r.lastPiano = performance.now(); return; }
      if (m.t === "pf") { pianoPlay.remoteOff(m.m | 0); return; }
      if (m.t === "ps") { pianoPlay.remoteSus(!!m.on); return; }
      if (m.t === "door") { const d = doorList[m.i | 0]; if (d) d.target = m.o ? 1 : 0; return; }
      if (m.t === "doors") { if (Array.isArray(m.open)) for (const i of m.open) { const d = doorList[i | 0]; if (d) d.target = 1; } return; }
      if (m.t === "emo") { const r = MP.remotes.get(id); if (r && EMO[m.k]) { mpCallout(r.name || "A skier", m.k); r.emoK = m.k; r.emoT = 4.5; if (r.bub) { r.bub.material.map = mkEmoTex(m.k); r.bub.material.needsUpdate = true; } } return; }
      if (m.t !== "s" || typeof m.x !== "number") return;
      const r = mpGet(id); if (!r) return;
      r.last = performance.now(); if (!m.zn && r.tgt && r.tgt.zn) m.zn = r.tgt.zn; r.tgt = m; if (m.n && m.n !== r.name) { r.name = String(m.n).slice(0, 14); r.tag.material.map.dispose(); r.tag.material.map = mkTagTex(r.name); r.tag.material.needsUpdate = true; if (!r.joined) { r.joined = true; mpSay(r.name + " joined"); } mpRender(); }
      if (!r.cur) r.cur = { x: m.x, y: m.y, z: m.z, yaw: m.w };
      if (m.lp && MP.net && id === MP.net.hostId && !MP.net.isHost && !P.riding) m.lp.forEach((hp, li) => liftSys.syncPhase(li, hp)); // chairs line up with the host's
    };
    const mpStatus = (s) => { if (s === "offline" || s === "error") mpClear(); mpRender(); if (s === "hosting") mpSay("Room open: " + MP.net.code); else if (s === "joined") mpSay("Joined room " + MP.net.code); };
    const mpNet = () => MP.net || (MP.net = createNet({ onStatus: mpStatus, onJoin: () => { MP.lpAcc = 99; mpRender(); setTimeout(() => { if (inRoom()) { const open = []; doorList.forEach((d, i) => { if (d.target) open.push(i); }); if (open.length) MP.net.send({ t: "doors", open }); } }, 600); }, onLeave: (id) => mpDropRemote(id), onMsg: mpMsg }, { test: new URLSearchParams(location.search).get("nettest") }));
    mpPanel.addEventListener("click", (e) => {
      const a = e.target && e.target.dataset && e.target.dataset.a; if (!a) return; mpSaveName();
      if (a === "host") mpNet().host();
      else if (a === "join") mpNet().join(MP.codeDraft);
      else if (a === "leave") { MP.net && MP.net.leave(); MP.codeDraft = ""; mpRender(); }
      else if (a === "tp") { const r = MP.remotes.get(e.target.dataset.id); if (r) mpTeleportTo(r); }
      else if (a === "emo") { const k = e.target.dataset.k; if (EMO[k] && inRoom()) { MP.net.send({ t: "emo", k }); mpCallout("You", k); MP.myEmoT = 4.5; } }
      else if (a === "copycode" || a === "copylink") { const t = a === "copycode" ? MP.net.code : mpInvite(); try { navigator.clipboard.writeText(t); mpSay("Copied"); } catch (er) { mpSay(t); } }
    });
    const mpTeleportTo = (r) => { // drop in just behind a friend, facing the way they face (on a chair: their lift's base station)
      const t = r.tgt; if (!t) return; if (P.riding) { mpSay("Hop off the lift first"); return; }
      if (seatSys.cur) seatSys.standUp(); if (pianoPlay.st.seated) pianoPlay.stand();
      mpOpen(false);
      if (t.r) { const l = liftSys.lifts[t.r[0]]; if (l) { if (P.inside) exitInterior(true); teleportXZ(l.A.x + l.u.x * -14, l.A.z + l.u.z * -14, Math.atan2(-l.u.x, -l.u.z)); mpSay((r.name || "Your friend") + " is riding " + l.D.name + ": meet at the bottom"); } return; }
      if (P.inside) exitInterior(true);
      reset();
      const bx = t.x - Math.sin(t.w) * 1.4, bz = t.z - Math.cos(t.w) * 1.4, gh = sampleHeight(bx, bz), indoor = t.y - sampleHeight(t.x, t.z) > 1.2;
      P.pos.set(indoor ? t.x - Math.sin(t.w) * 0.9 : bx, indoor ? t.y + 0.05 : Math.max(gh, t.y - 0.5), indoor ? t.z - Math.cos(t.w) * 0.9 : bz);
      P.onFoot = !!t.f || indoor || !!t.st; P.yaw = t.w - Math.PI; P.vel.set(0, 0, 0); P.camPitch = P.lookPitch = -0.08;
      mpSay("Teleported to " + (r.name || "your friend"));
    };
    { const rm = new URLSearchParams(location.search).get("room"); if (rm) { MP.codeDraft = rm.toUpperCase().slice(0, 4); mpOpen(true); } }
    const netTick = (dt) => {
      const n = MP.net, live = inRoom();
      if (live) { // ---- send our state ~12x/s (the room host also shares the lift clock every 1.5 s) ----
        MP.sendAcc += dt; MP.lpAcc += dt;
        if (MP.sendAcc >= 1 / 12) {
          MP.sendAcc = 0;
          const rd = P.riding && !P.riding.un ? [P.riding.l.li, P.riding.l.carriers.indexOf(P.riding.c)] : 0;
          const seatH = seatSys.cur ? seatSys.cur.h : pianoPlay.st.seated ? 0.52 : 0;
          const m = { t: "s", n: MP.name, x: +P.pos.x.toFixed(2), y: +P.pos.y.toFixed(2), z: +P.pos.z.toFixed(2), w: +((seatSys.cur ? seatSys.cur.yaw : P.yaw) + Math.PI).toFixed(3), sp: +P.vel.length().toFixed(1), f: P.onFoot ? 1 : 0, tk: P.tuck > 0.5 ? 1 : 0, a: P.airborne ? 1 : 0, r: rd,
            e: P.onFoot || P.airborne ? 0 : +(-P.steer * P.edge).toFixed(2), c: P.crash > 0 ? 1 : 0, st: seatH ? +seatH.toFixed(2) : 0, pi: pianoPlay.st.seated ? 1 : 0 };
          MP.znAcc = (MP.znAcc || 0) + 1; if (MP.znAcc >= 12) { MP.znAcc = 0; m.zn = zoneAt(P.pos.x, P.pos.z); }
          if (n.isHost && MP.lpAcc > 1.5) { MP.lpAcc = 0; m.lp = liftSys.lifts.map((l) => +l.phase.toFixed(2)); }
          n.send(m);
        }
      }
      if (MP.myEmoT > 0) MP.myEmoT -= dt;
      if (MP.open && live) { MP.stAcc = (MP.stAcc || 0) + dt; if (MP.stAcc > 1) { MP.stAcc = 0; for (const r of MP.remotes.values()) { const el = mpPanel.querySelector("#mp-st-" + r.slot); if (el) el.textContent = mpStatusLine(r); } } } // 1 Hz, only while the drawer is open
      if (!MP.remotes.size) return;
      const now = performance.now(), k = Math.min(1, dt * 9), tagH = (26 / Math.max(1, mount.clientHeight)) * 2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)); // 26 px high at any resolution
      for (const l of liftSys.lifts) for (const c of l.carriers) c.netOcc = false;
      for (const r of MP.remotes.values()) { // (deleting the current entry while iterating a Map is safe: no per-frame array copy)
        if (now - r.last > 8000 || (!live && !MP.inj)) { mpDropRemote(r.id); continue; }
        const t = r.tgt, c = r.cur, p = r.p; if (!t || !c) continue;
        if (Math.hypot(t.x - c.x, t.z - c.z) > 40) { c.x = t.x; c.y = t.y; c.z = t.z; } else { c.x += (t.x - c.x) * k; c.y += (t.y - c.y) * k; c.z += (t.z - c.z) * k; }
        let dy = t.w - c.yaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy)); c.yaw += dy * Math.min(1, dt * 10);
        p.x = c.x; p.y = c.y; p.z = c.z; p.yaw = c.yaw;
        { const lt = t.c ? 1.45 : t.f || t.st ? 0 : Math.max(-0.6, Math.min(0.6, (t.e || 0) * 0.62)); r.lean = (r.lean || 0) + (lt - (r.lean || 0)) * Math.min(1, dt * (t.c ? 5 : 8)); p.lean = r.lean; } // carve lean into the turn; a wipeout lays the skier on the snow
        const rl = t.r && liftSys.lifts[t.r[0]], rc = rl && rl.carriers[t.r[1]];
        if (rc) { const gond = rl.D.kind === "gondola"; p.nr = { c: rc, sx: gond ? 0.45 : -0.28, sy: -rl.D.hang + (gond ? 0.64 : 0.34), sz: gond ? -0.68 : 0, face: 0 }; p.pose = "sit"; rc.netOcc = true; }
        else if (t.st) { p.nr = null; p.pose = "sit"; p.y = c.y + t.st - p.hipH * p.scale; p.lean = 0; }
        else { p.nr = null; if (t.f) { p.pose = t.sp > 0.4 ? "walk" : "stand"; p.wph = (p.wph || 0) + dt * Math.min(t.sp, 2.2) * 1.75; } else p.pose = t.sp > 9 || t.tk ? "ski" : "glide"; }
        // name tag: a world-space sprite (constant on-screen size), culled beyond 80 m, faded over the last 25 m
        const dx = c.x - camera.position.x, dz = c.z - camera.position.z, d2 = dx * dx + dz * dz;
        if (d2 > 6400) r.tag.visible = false;
        else { const d = Math.sqrt(d2); r.tag.visible = true; r.tag.position.set(c.x, c.y + 2.1, c.z); r.tag.material.opacity = d < 55 ? 1 : (80 - d) / 25; r.tag.scale.set(tagH * 4, tagH, 1); }
        if (r.emoT > 0) {
          r.emoT -= dt;
          if (!r.bub) { r.bub = new THREE.Sprite(new THREE.SpriteMaterial({ map: mkEmoTex(r.emoK), sizeAttenuation: false, depthWrite: false, toneMapped: false, fog: false, transparent: true, color: new THREE.Color(2.4, 2.4, 2.4) })); r.bub.center.set(0.5, 0); r.bub.renderOrder = 31; scene.add(r.bub); }
          const vis = d2 < 25600; r.bub.visible = vis; if (vis) { r.bub.position.set(c.x, c.y + 2.1, c.z); r.bub.scale.set(tagH * 7.2, tagH * 1.8, 1); r.bub.center.set(0.5, -0.62); r.bub.material.opacity = Math.min(1, r.emoT * 2); }
        } else if (r.bub && r.bub.visible) r.bub.visible = false;
      }
    };
    NETHOOK.door = (d) => { if (inRoom()) MP.net.send({ t: "door", i: doorList.indexOf(d), o: d.target ? 1 : 0 }); };
    NETHOOK.piano = (kind, m, v) => { if (!inRoom()) return; if (kind === 1) MP.net.send({ t: "pn", m, v }); else if (kind === 0) MP.net.send({ t: "pf", m }); else MP.net.send({ t: "ps", on: m }); };
    const netDispose = () => { try { MP.net && MP.net.leave(); } catch (e) { /* ignore */ } mpClear(); mpRoot.remove(); mpStyle.remove(); };
    window.__mp = { doorTest: (i) => { const d = doorList[i]; d.target = d.target ? 0 : 1; NETHOOK.door(d); return d.target; }, doorState: (i) => doorList[i].target, pianoTest: (m, on) => (on ? pianoPlay.noteOn(m, 100) : pianoPlay.noteOff(m)), keyT: (m) => (pianoRig ? pianoRig.byMidi.get(m).target : null), MP, emo: (k) => { if (EMO[k]) { if (inRoom()) MP.net.send({ t: "emo", k }); mpCallout("You", k); } }, tp: (id) => { const r = MP.remotes.get(id); if (r) mpTeleportTo(r); }, inject: (id, m) => { MP.inj = true; mpMsg(id, m); }, host: () => mpNet().host(), join: (c) => mpNet().join(c), open: mpOpen };
    const BOOT = {}; let bootT = performance.now(); const lap = (k) => { const t = performance.now(); BOOT[k] = Math.round(t - bootT); bootT = t; };
    /* ================= tactile snow, living-mountain details, photo mode ================= */
    // ---- surface probe: casts straight down against the meshes around a point (build-time prop placement + the spatial audit) ----
    const probe = (() => {
      // plain meshes: one bounding-sphere entry each; instanced batches: a 4 m grid of their instances, so a ray tests only the handful under it
      let list = null, grid = null; const rc = new THREE.Raycaster(), dn = new THREE.Vector3(0, -1, 0), o = new THREE.Vector3(), sph = new THREE.Sphere(), M = new THREE.Matrix4(), bb = new THREE.Box3(); rc.layers.enableAll();
      const tmp = new THREE.Mesh(); const hits = [];
      const G = 4, key = (x, z) => (Math.floor(x / G) + 8000) * 65536 + (Math.floor(z / G) + 8000);
      const build = () => {
        list = []; grid = new Map(); scene.updateMatrixWorld(true);
        scene.traverse((m) => {
          if (!m.isMesh || m.isSkinnedMesh || !m.geometry || m.userData.noProbe || m === terrain) return;
          const mat = Array.isArray(m.material) ? m.material[0] : m.material; if (!mat || (mat.transparent && mat.opacity < 0.5) || mat.blending === THREE.AdditiveBlending) return;
          const g = m.geometry; if (!g.boundingBox) g.computeBoundingBox();
          if (!m.isInstancedMesh && (g.index ? g.index.count : g.attributes.position.count) > 60000) return; // terrain-scale sheets (ground, corduroy skins): the height grid answers for them

          if (m.isInstancedMesh) {
            for (let i = 0; i < m.count; i++) {
              m.getMatrixAt(i, M); M.premultiply(m.matrixWorld); bb.copy(g.boundingBox).applyMatrix4(M);
              const x0 = Math.floor(bb.min.x / G), x1 = Math.floor(bb.max.x / G), z0 = Math.floor(bb.min.z / G), z1 = Math.floor(bb.max.z / G); if ((x1 - x0 + 1) * (z1 - z0 + 1) > 400) continue;
              const e = { m, i, x0: bb.min.x, x1: bb.max.x, z0: bb.min.z, z1: bb.max.z };
              for (let x = x0; x <= x1; x++) for (let z = z0; z <= z1; z++) { const k = (x + 8000) * 65536 + (z + 8000); let a2 = grid.get(k); if (!a2) grid.set(k, (a2 = [])); a2.push(e); }
            }
          } else { if (!g.boundingSphere) g.computeBoundingSphere(); sph.copy(g.boundingSphere).applyMatrix4(m.matrixWorld); list.push({ m, x: sph.center.x, z: sph.center.z, r: sph.radius }); }
        });
      };
      const down = (x, z, yTop, far = 60) => {
        if (!list) build(); o.set(x, yTop, z); rc.set(o, dn); rc.far = far; hits.length = 0;
        for (const e of list) if (Math.abs(e.x - x) < e.r && Math.abs(e.z - z) < e.r) e.m.raycast(rc, hits);
        const a2 = grid.get(key(x, z));
        if (a2) for (const e of a2) { if (x < e.x0 || x > e.x1 || z < e.z0 || z > e.z1) continue; e.m.getMatrixAt(e.i, M); tmp.geometry = e.m.geometry; tmp.material = e.m.material; tmp.matrixWorld.multiplyMatrices(e.m.matrixWorld, M); const n0 = hits.length; tmp.raycast(rc, hits); for (let k = n0; k < hits.length; k++) { hits[k].object = e.m; hits[k].instanceId = e.i; } }
        let best = null; for (const h of hits) if (h.distance <= far && (!best || h.distance < best.distance)) best = h;
        const gy = sampleHeight(x, z); // the ground, from the same height grid the physics uses (no million-triangle raycast)
        if (gy <= yTop && yTop - gy <= far && (!best || gy > best.point.y)) return { y: gy, o: terrain, id: undefined };
        return best ? { y: best.point.y, o: best.object, id: best.instanceId } : null;
      };
      return { down, reset: () => { list = null; grid = null; } };
    })();
    // ---- is a footprint free of walls, railings, furniture and trees? (reads the same 2D obstacle grid the player collides with) ----
    const clearAt = (x, z, rad, y) => {
      const g0x = Math.floor((x - rad - 2) / OBS_CELL), g1x = Math.floor((x + rad + 2) / OBS_CELL), g0z = Math.floor((z - rad - 2) / OBS_CELL), g1z = Math.floor((z + rad + 2) / OBS_CELL);
      for (let gx = g0x; gx <= g1x; gx++) for (let gz = g0z; gz <= g1z; gz++) {
        const arr = obsGrid.get((gx + 1000) * 4096 + (gz + 1000)); if (!arr) continue;
        for (const t of arr) {
          if (t.box) {
            if (y + 0.05 > t.y1 || y + 1.9 < t.y0) continue;
            const ex = x - t.cx, ez = z - t.cz, lx = ex * t.c - ez * t.s, lz = ex * t.s + ez * t.c;
            const qx = Math.max(-t.hx, Math.min(t.hx, lx)) - lx, qz = Math.max(-t.hz, Math.min(t.hz, lz)) - lz; if (qx * qx + qz * qz < rad * rad) return false;
          } else { if (y > t.y + t.h || y + 1.9 < t.y) continue; if (Math.hypot(x - t.x, z - t.z) < rad + t.r) return false; }
        }
      }
      return true;
    };
    // flat, free spot for a prop: footprint corners all within 4 cm of one surface, nothing in the way. Tries a spiral of candidates around (x, z).
    const findSpot = (x, z, rad, yTop, maxR = 6, wantY = null, flat = 0.04, wantTol = 1.2) => {
      for (let k = 0; k < 60; k++) {
        const a = k * 2.399, rr = k === 0 ? 0 : Math.min(maxR, 0.35 * Math.sqrt(k) * 2.2), px = x + Math.cos(a) * rr, pz = z + Math.sin(a) * rr;
        const h = probe.down(px, pz, yTop, 80); if (!h) continue; if (wantY !== null && Math.abs(h.y - wantY) > wantTol) continue;
        let ok = true, lo = h.y; for (const [ox, oz] of [[rad, 0], [-rad, 0], [0, rad], [0, -rad]]) { const h2 = probe.down(px + ox, pz + oz, yTop, 80); if (!h2 || Math.abs(h2.y - h.y) > flat) { ok = false; break; } lo = Math.min(lo, h2.y); }
        if (ok && clearAt(px, pz, rad, h.y)) return { x: px, z: pz, y: flat > 0.05 ? lo : h.y }; // on a gentle slope the footing sinks to the lowest corner
      }
      return null;
    };

    // ======== dual carved ski tracks (yours + friends'): one ring of ribbon quads, fading in the shader (no per-frame buffer rewrites) ========
    const TRK = (() => {
      const N = 5200, pos = new Float32Array(N * 12), col = new Float32Array(N * 16), birth = new Float32Array(N * 4).fill(-1e4), idx = new Uint32Array(N * 6);
      for (let i = 0; i < N; i++) { const v = i * 4, o = i * 6; idx[o] = v; idx[o + 1] = v + 1; idx[o + 2] = v + 2; idx[o + 3] = v + 2; idx[o + 4] = v + 1; idx[o + 5] = v + 3; }
      const g = new THREE.BufferGeometry();
      const pA = new THREE.BufferAttribute(pos, 3).setUsage(THREE.DynamicDrawUsage), cA = new THREE.BufferAttribute(col, 4).setUsage(THREE.DynamicDrawUsage), bA = new THREE.BufferAttribute(birth, 1).setUsage(THREE.DynamicDrawUsage);
      g.setAttribute("position", pA); g.setAttribute("color", cA); g.setAttribute("aBirth", bA); g.setIndex(new THREE.BufferAttribute(idx, 1));
      g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 1e5);
      const uNow = { value: 0 }, LIFE = 75;
      const mat = new THREE.MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, fog: true });
      mat.onBeforeCompile = (sh) => {
        sh.uniforms.uNow = uNow;
        sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nattribute float aBirth; uniform float uNow; varying float vFade;").replace("#include <begin_vertex>", "#include <begin_vertex>\nvFade = 1.0 - smoothstep(" + (LIFE * 0.45).toFixed(1) + ", " + LIFE.toFixed(1) + ", uNow - aBirth);")
          .replace("#include <project_vertex>", "#include <project_vertex>\nmvPosition.xyz -= normalize(mvPosition.xyz) * 0.22; gl_Position = projectionMatrix * mvPosition;"); // pulled 22 cm toward the eye: always drawn over the snow / corduroy skins it lies on
        sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nvarying float vFade;").replace("#include <color_fragment>", "#include <color_fragment>\ndiffuseColor.a *= vFade;");
      };
      const mesh = new THREE.Mesh(g, mat); mesh.frustumCulled = false; mesh.renderOrder = 2; mesh.userData.noProbe = true; mesh.userData.keepAlways = true; scene.add(mesh);
      let cur = 0; const src = new Map(), now = { t: 0 };
      // one quad: continues from the source's last edge pair so curves stay seamless
      const quad = (s, ax, ay, az, bx, by, bz, w, c, a) => {
        const dx = bx - ax, dz = bz - az, L = Math.hypot(dx, dz) || 1, px = (-dz / L) * w * 0.5, pz = (dx / L) * w * 0.5;
        const i = cur; cur = (cur + 1) % N; const p = i * 12;
        const l0 = s.edge || [ax - px, ay, az - pz, ax + px, ay, az + pz];
        pos[p] = l0[0]; pos[p + 1] = l0[1]; pos[p + 2] = l0[2]; pos[p + 3] = l0[3]; pos[p + 4] = l0[4]; pos[p + 5] = l0[5];
        pos[p + 6] = bx - px; pos[p + 7] = by; pos[p + 8] = bz - pz; pos[p + 9] = bx + px; pos[p + 10] = by; pos[p + 11] = bz + pz;
        s.edge = [bx - px, by, bz - pz, bx + px, by, bz + pz];
        for (let k = 0; k < 4; k++) { const q = i * 16 + k * 4; col[q] = c[0]; col[q + 1] = c[1]; col[q + 2] = c[2]; col[q + 3] = a; birth[i * 4 + k] = now.t; }
        pA.addUpdateRange(p, 12); cA.addUpdateRange(i * 16, 16); bA.addUpdateRange(i * 4, 4); pA.needsUpdate = cA.needsUpdate = bA.needsUpdate = true;
      };
      const GROOVE = [0.36, 0.44, 0.6], POW = [0.34, 0.42, 0.58], SKID = [0.55, 0.62, 0.74];
      // groomed runs carry a corduroy skin 0.1 m over the base snow: tracks ride on whichever surface is on top
      const onCord = (x, z) => { for (const t of TRAILS) { if (z < t.z0 || z > (t.z1 ?? 1e9)) continue; if (Math.abs(x - t.x(z)) < t.hw - 0.5) return true; } return false; };
      const surf = (x, z) => (onCord(x, z) ? baseHeight(x, z) + 0.104 : sampleHeight(x, z) + 0.012);
      // feed: x, z, ground y at the skier, heading (forward = (fx, fz)), groomed 0..1, carve 0..1, skid 0..1
      const feed = (key, x, y, z, fx, fz, groomed, carve, skid, live) => {
        let s = src.get(key); if (!s) src.set(key, (s = { lx: null, rx: null, edge: null, edgeR: null, gx: 0 }));
        if (!live) { s.lx = null; return; }
        const rx = -fz, rz = fx, half = 0.12 + 0.05 * skid;
        const Lx = x - rx * half, Lz = z - rz * half, Rx = x + rx * half, Rz = z + rz * half;
        const Ly = surf(Lx, Lz), Ry = surf(Rx, Rz);
        if (s.lx === null) { s.lx = Lx; s.lz = Lz; s.ly = Ly; s.rx = Rx; s.rz = Rz; s.ry = Ry; s.edge = s.edgeR = null; return; }
        const d = Math.hypot(Lx - s.lx, Lz - s.lz); if (d < 0.32) return;
        if (d > 4) { s.lx = null; return; } // a jump or a teleport: start fresh strips
        const deep = 1 - groomed, w = skid > 0.35 ? 0.16 + 0.22 * skid : 0.085 + 0.1 * deep + 0.02 * carve, a = (skid > 0.35 ? 0.38 : 0.66 + 0.2 * deep) * (0.8 + 0.2 * carve), c = skid > 0.35 ? SKID : deep > 0.5 ? POW : GROOVE;
        const eL = s.edge; s.edge = eL; quad(s, s.lx, s.ly, s.lz, Lx, Ly, Lz, w, c, a);
        const sL = s.edge; s.edge = s.edgeR; quad(s, s.rx, s.ry, s.rz, Rx, Ry, Rz, w, c, a); s.edgeR = s.edge; s.edge = sL;
        s.lx = Lx; s.lz = Lz; s.ly = Ly; s.rx = Rx; s.rz = Rz; s.ry = Ry;
      };
      return { feed, uNow, now, mesh, drop: (key) => src.delete(key) };
    })();

    lap("tracks");
    // ======== grooming snowcats: work the side trails at dusk and night, amber beacons sweeping, headlights blazing ========
    const CATS = (() => {
      const box = (w, h, d, x, y, z, rx = 0) => new THREE.BoxGeometry(w, h, d).rotateX(rx).translate(x, y, z);
      const red = [box(2.3, 1.45, 2.0, 0, 2.25, -0.2), box(2.5, 0.95, 1.9, 0, 1.6, 1.55), box(2.7, 0.35, 2.3, 0, 1.25, -1.75), box(2.32, 0.08, 2.05, 0, 2.99, -0.2)];
      const dark = [box(0.95, 0.95, 4.7, -1.45, 0.48, 0), box(0.95, 0.95, 4.7, 1.45, 0.48, 0), box(3.9, 0.55, 1.1, 0, 0.55, -3.25), box(3.6, 0.08, 1.4, 0, 0.12, -3.9), box(2.34, 0.75, 0.04, 0, 2.35, 0.82), box(0.04, 0.7, 1.6, -1.16, 2.35, -0.25), box(0.04, 0.7, 1.6, 1.16, 2.35, -0.25), box(0.3, 0.9, 0.3, 0.9, 2.1, -1.4)];
      const steel = [box(4.6, 1.05, 0.22, 0, 0.62, 3.55, -0.18), box(0.18, 0.18, 1.4, -0.9, 0.9, 2.75, -0.3), box(0.18, 0.18, 1.4, 0.9, 0.9, 2.75, -0.3), box(0.14, 0.14, 1.2, 0, 1.0, -2.6, 0.4)];
      const lit = [box(0.34, 0.16, 0.06, -0.7, 3.06, 0.8), box(0.34, 0.16, 0.06, -0.25, 3.06, 0.8), box(0.34, 0.16, 0.06, 0.25, 3.06, 0.8), box(0.34, 0.16, 0.06, 0.7, 3.06, 0.8), box(0.3, 0.14, 0.05, -0.85, 1.75, 2.51), box(0.3, 0.14, 0.05, 0.85, 1.75, 2.51), box(0.25, 0.12, 0.05, -1.0, 1.4, -2.92), box(0.25, 0.12, 0.05, 1.0, 1.4, -2.92)];
      const gRed = mergeGeometries(red), gDark = mergeGeometries(dark), gSteel = mergeGeometries(steel), gLit = mergeGeometries(lit);
      const mRed = plain(0xc0262c, 0.45, 0.25), mDark = plain(0x1c1e22, 0.7, 0.2), mSteel = plain(0xaab2ba, 0.3, 0.85), mLit = new THREE.MeshBasicMaterial({ color: new THREE.Color(3.2, 3.0, 2.6), toneMapped: false });
      const mAmber = new THREE.MeshBasicMaterial({ color: new THREE.Color(3.4, 1.6, 0.2), toneMapped: false });
      const beamMat = new THREE.MeshBasicMaterial({ color: 0xfff0d0, vertexColors: true, transparent: true, opacity: 0.1, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide, fog: true });
      const sweepMat = new THREE.MeshBasicMaterial({ color: 0xffa020, vertexColors: true, transparent: true, opacity: 0.3, blending: THREE.AdditiveBlending, depthWrite: false, side: THREE.DoubleSide, fog: true });
      const fadeCone = (r, len, seg) => { // open cone, apex at the origin pointing down -y, brightness fading to nothing at the mouth
        const g = new THREE.ConeGeometry(r, len, seg, 6, true).translate(0, -len / 2, 0), p = g.attributes.position, c = new Float32Array(p.count * 4);
        for (let i = 0; i < p.count; i++) { const t = Math.min(1, -p.getY(i) / len), a = Math.pow(1 - t, 1.6); c[i * 4] = c[i * 4 + 1] = c[i * 4 + 2] = 1; c[i * 4 + 3] = a; }
        g.setAttribute("color", new THREE.BufferAttribute(c, 4)); return g;
      };
      const beamG = fadeCone(3.2, 18, 20).rotateX(-Math.PI / 2 + 0.12); // apex at the lamp, opening forward and slightly down
      const sweepG = fadeCone(0.9, 8, 12).rotateZ(Math.PI / 2);          // a narrow rotating amber cone pointing out along +x
      const domeG = new THREE.SphereGeometry(0.16, 12, 8, 0, Math.PI * 2, 0, Math.PI / 2), domeBase = new THREE.CylinderGeometry(0.17, 0.19, 0.1, 12);
      const branches = TRAILS.slice(TRAILS0_N).map((t, i) => ({ t, i, len: (t.z1 ?? t.z0 + 300) - t.z0 })).filter((e) => e.len > 160).sort((a, b) => b.len - a.len).slice(0, 3);
      const list = branches.map((b, k) => {
        const G = new THREE.Group(); G.rotation.order = "YXZ";
        for (const [geo, mat, cast] of [[gRed, mRed, true], [gDark, mDark, true], [gSteel, mSteel, false], [gLit, mLit, false]]) { const m = new THREE.Mesh(geo, mat); m.castShadow = cast; m.userData.noProbe = true; G.add(m); }
        const db = new THREE.Mesh(domeBase, mDark); db.position.set(-0.6, 3.08, -0.6); G.add(db);
        const dome = new THREE.Mesh(domeG, mAmber); dome.position.set(-0.6, 3.13, -0.6); G.add(dome);
        const sw = new THREE.Group(); sw.position.set(-0.6, 3.22, -0.6); G.add(sw);
        for (const r of [0, Math.PI]) { const p = new THREE.Mesh(sweepG, sweepMat); p.rotation.y = r; p.rotation.z = -0.05; sw.add(p); }
        for (const bx of [-0.55, 0.55]) { const bm = new THREE.Mesh(beamG, beamMat); bm.position.set(bx, 3.0, 0.85); G.add(bm); }
        G.traverse((o) => { o.userData.noProbe = true; o.userData.keepAlways = true; });
        G.visible = false; scene.add(G);
        const z0 = b.t.z0 + 25, z1 = (b.t.z1 ?? b.t.z0 + 300) - 25;
        return { G, sw, dome, t: b.t, z0, z1, s: Math.random(), dir: k % 2 ? 1 : -1, side: k % 2 ? 0.3 : -0.3, ph: Math.random() * 6 };
      });
      const tick = (dt, time) => {
        const on = ENV.night > 0.22 || ENV.day < 0.55;
        for (const c of list) {
          c.G.visible = on; if (!on) continue;
          const L = c.z1 - c.z0; c.s += (c.dir * 3.1 * dt) / L; if (c.s > 1) { c.s = 1; c.dir = -1; } if (c.s < 0) { c.s = 0; c.dir = 1; }
          const z = c.z0 + c.s * L, x = c.t.x(z) + c.side * c.t.hw, dz = c.dir * 2, x2 = c.t.x(z + dz) + c.side * c.t.hw;
          const y = sampleHeight(x, z), y2 = sampleHeight(x2, z + dz);
          c.G.position.set(x, y, z); c.G.rotation.y = Math.atan2(x2 - x, dz); c.G.rotation.x = -Math.atan2(y2 - y, Math.hypot(x2 - x, dz));
          c.sw.rotation.y = time * 5.2 + c.ph; const fl = 0.75 + 0.25 * Math.sin(time * 10.4 + c.ph); mAmber.color.setRGB(3.4 * fl, 1.6 * fl, 0.2);
        }
        beamMat.opacity = 0.05 + 0.08 * ENV.night; sweepMat.opacity = 0.12 + 0.3 * ENV.night;
      };
      return { list, tick };
    })();

    lap("cats");
    // ======== steaming rooftop vents: stainless stacks set onto real roof planes next to each chimney ========
    let VENTS = [];
    const buildVents = () => { VENTS = (() => {
      const out = [];
      for (const ch of chimneys) {
        for (let k = 0; k < 10; k++) {
          const a = k * 0.83 + 0.4, rr = 3 + (k % 3) * 1.2, x = ch.x + Math.cos(a) * rr, z = ch.z + Math.sin(a) * rr;
          const h = probe.down(x, z, ch.y + 8, 30); if (!h || h.y < sampleHeight(x, z) + 3.2 || h.y > ch.y) continue;
          const h1 = probe.down(x + 0.5, z, ch.y + 8, 30), h2 = probe.down(x, z + 0.5, ch.y + 8, 30), h3 = probe.down(x - 0.5, z, ch.y + 8, 30), h4 = probe.down(x, z - 0.5, ch.y + 8, 30);
          if (!h1 || !h2 || !h3 || !h4 || [h1, h2, h3, h4].some((q) => Math.abs(q.y - h.y) > 0.6)) continue; // a roof plane under all four sides, not a ridge or an eave
          out.push({ x, z, y: Math.min(h.y, h1.y, h2.y, h3.y, h4.y) }); break;
        }
      }
      if (out.length) {
        const steel = plain(0x9aa1a8, 0.35, 0.8), dark = plain(0x2a2c30, 0.6, 0.3);
        const pipe = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.17, 0.17, 1, 12), steel, out.length), cap = new THREE.InstancedMesh(new THREE.ConeGeometry(0.34, 0.24, 12), dark, out.length), flash = new THREE.InstancedMesh(new THREE.CylinderGeometry(0.36, 0.42, 0.12, 12), dark, out.length);
        const m = new THREE.Matrix4(), q = new THREE.Quaternion(), s = new THREE.Vector3(), p = new THREE.Vector3();
        out.forEach((v, i) => {
          m.compose(p.set(v.x, v.y + 0.45, v.z), q, s.set(1, 1.5, 1)); pipe.setMatrixAt(i, m);           // 0.3 m sunk into the roof, 1.2 m proud of it
          m.compose(p.set(v.x, v.y + 1.36, v.z), q, s.set(1, 1, 1)); cap.setMatrixAt(i, m);
          m.compose(p.set(v.x, v.y + 0.02, v.z), q, s.set(1, 1, 1)); flash.setMatrixAt(i, m);
        });
        for (const im of [pipe, cap, flash]) { im.castShadow = true; im.receiveShadow = true; im.computeBoundingSphere(); im.userData.noProbe = true; scene.add(im); }
      }
      return out;
    })(); };

    lap("vents");
    // ======== glistening icicles: tiny sparkles twinkle across the ice as you move ========
    const glint = { value: 0 };
    const icePrevOBC = iceMat.onBeforeCompile;
    iceMat.onBeforeCompile = (sh, rr) => {
      if (icePrevOBC) icePrevOBC(sh, rr);
      sh.uniforms.uGlint = glint;
      sh.vertexShader = sh.vertexShader.replace("#include <common>", "#include <common>\nvarying vec3 vGlP;").replace("#include <begin_vertex>", "#include <begin_vertex>\n{ vec4 gp = vec4(transformed, 1.0);\n#ifdef USE_INSTANCING\n gp = instanceMatrix * gp;\n#endif\n vGlP = (modelMatrix * gp).xyz; }");
      sh.fragmentShader = sh.fragmentShader.replace("#include <common>", "#include <common>\nvarying vec3 vGlP; uniform float uGlint;").replace("#include <emissivemap_fragment>", "#include <emissivemap_fragment>\n{ vec3 c = floor(vGlP * 9.0); float h = fract(sin(dot(c, vec3(12.9898, 78.233, 37.719))) * 43758.5453); float tw = pow(max(0.0, sin(uGlint * (1.5 + h * 2.0) + h * 40.0)), 48.0); totalEmissiveRadiance += vec3(0.85, 0.93, 1.0) * tw * 2.6; }");
    };
    iceMat.needsUpdate = true;

    // ======== digital LED lift-status + weather boards (Base Plaza, Mid-Mountain): redrawn every 2 s, never per frame ========
    let BOARDS = { out: [], tick: () => {} };
    const buildBoards = () => { BOARDS = (() => {
      const out = [];
      const dots = document.createElement("canvas"); dots.width = 1024; dots.height = 576; { const g = dots.getContext("2d"); g.fillStyle = "rgba(0,0,0,0.42)"; for (let y = 0; y < 576; y += 4) g.fillRect(0, y + 3, 1024, 1); for (let x = 0; x < 1024; x += 4) g.fillRect(x + 3, 0, 1, 576); }
      const steel = plain(0x5a6068, 0.4, 0.8), housing = plain(0x16191d, 0.55, 0.4);
      const mk = (title, near, faceToward) => {
        const sp = findSpot(near.x, near.z, 1.2, sampleHeight(near.x, near.z) + 30, 14, null, 0.3); if (!sp) return;
        const c = document.createElement("canvas"); c.width = 1024; c.height = 576; const tex = new THREE.CanvasTexture(c); tex.colorSpace = THREE.SRGBColorSpace; tex.anisotropy = 4;
        const G = new THREE.Group(); G.position.set(sp.x, sp.y, sp.z); G.rotation.y = Math.atan2(faceToward.x - sp.x, faceToward.z - sp.z);
        for (const px of [-1.75, 1.75]) { const post = new THREE.Mesh(new THREE.CylinderGeometry(0.09, 0.11, 4.2, 10), steel); post.position.set(px, 2.0, -0.1); post.castShadow = true; G.add(post); const foot = new THREE.Mesh(new THREE.CylinderGeometry(0.24, 0.28, 0.12, 12), housing); foot.position.set(px, 0.06, -0.1); G.add(foot); }
        const body = new THREE.Mesh(new THREE.BoxGeometry(4.0, 2.35, 0.26), housing); body.position.set(0, 3.15, -0.1); body.castShadow = true; G.add(body);
        const hood = new THREE.Mesh(new THREE.BoxGeometry(4.2, 0.08, 0.6), steel); hood.position.set(0, 4.36, 0.05); G.add(hood);
        const face = new THREE.Mesh(new THREE.PlaneGeometry(3.8, 2.14), new THREE.MeshBasicMaterial({ map: tex, toneMapped: false, color: new THREE.Color(1.5, 1.5, 1.5) })); face.position.set(0, 3.15, 0.035); G.add(face);
        G.traverse((o) => { o.userData.noProbe = true; o.userData.keepAlways = true; }); scene.add(G);
        G.updateMatrixWorld(true); const w = new THREE.Vector3(0, 0, 0).applyMatrix4(G.matrixWorld);
        addBoxObstacle(w.x, w.z, 2.1, 0.3, G.rotation.y, sp.y - 0.5, sp.y + 4.5);
        out.push({ title, c, tex, y: sp.y, G });
      };
      const base = { x: -6, z: 941 }, mid = LODGES[1];
      mk("BASE PLAZA", base, { x: -20, z: 960 });
      mk("MID-MOUNTAIN", { x: mid.x + 12, z: mid.z + mid.r + 4 }, { x: mid.x + 4, z: mid.z + mid.r + 16 });
      const wxSeed = Math.random() * 100;
      const draw = (b, time) => {
        const g = b.c.getContext("2d"), W = 1024, H = 576, el = elevFt(b.y), wx = ENV.wx || 0, nt = ENV.night;
        const tempF = Math.round(34 - (el - 6500) / 1000 * 3.6 - nt * 9 - wx * 5 + Math.sin(time * 0.01 + wxSeed) * 1.5);
        const wind = Math.max(2, Math.round(6 + wx * 28 + (el - 6500) / 1000 * 2.5 + Math.sin(time * 0.07 + wxSeed) * 4));
        const depth = Math.round(88 + (el - 6500) / 1000 * 14), fresh = Math.round(wx * 9 + 2);
        const hr = 9 + (ENV.tod || 0) * 11.5, hh = Math.floor(hr), mm = Math.floor((hr - hh) * 60), ampm = hh >= 12 ? "PM" : "AM", h12 = ((hh + 11) % 12) + 1;
        g.fillStyle = "#050607"; g.fillRect(0, 0, W, H);
        g.fillStyle = "#f4c542"; g.font = "700 40px ui-monospace, Menlo, Consolas, monospace"; g.textBaseline = "top"; g.fillText("SNOWLI VALLEY · " + b.title, 32, 22);
        g.fillStyle = "#ffb24a"; g.textAlign = "right"; g.fillText(h12 + ":" + String(mm).padStart(2, "0") + " " + ampm, W - 32, 22); g.textAlign = "left";
        g.fillStyle = "#1c2a1c"; g.fillRect(32, 80, W - 64, 3);
        const stat = (x, label, val, unit, colr) => { g.fillStyle = "#7fa3c0"; g.font = "600 26px ui-monospace, Menlo, Consolas, monospace"; g.fillText(label, x, 100); g.fillStyle = colr; g.font = "800 72px ui-monospace, Menlo, Consolas, monospace"; g.fillText(String(val), x, 132); const w2 = g.measureText(String(val)).width; g.font = "700 30px ui-monospace, Menlo, Consolas, monospace"; g.fillText(unit, x + w2 + 8, 168); };
        stat(32, "TEMP", tempF, "°F", "#ffffff"); stat(280, "WIND", wind, "MPH", wind > 35 ? "#ffb020" : "#ffffff"); stat(540, "BASE DEPTH", depth, "IN", "#9fe6ff"); stat(820, "NEW 24H", fresh, "IN", "#9fe6ff");
        g.fillStyle = "#1c2a1c"; g.fillRect(32, 228, W - 64, 3);
        g.font = "700 28px ui-monospace, Menlo, Consolas, monospace";
        liftSys.lifts.forEach((l, i) => {
          const col2 = i < 4 ? 0 : 1, row = i < 4 ? i : i - 4, x = 32 + col2 * 500, y = 248 + row * 74;
          const topFt = elevFt(Math.max(l.yA, l.yB)), hold = wind > 38 && topFt > 10300, closed = nt > 0.75 && l.D.kind !== "gondola";
          const st = closed ? ["CLOSED", "#ff4a3a"] : hold ? ["WIND HOLD", "#ffb020"] : ["OPEN", "#3aff7a"];
          g.fillStyle = st[1]; g.beginPath(); g.arc(x + 14, y + 18, 11, 0, Math.PI * 2); g.fill();
          g.fillStyle = "#e8eef6"; g.fillText(l.D.name.toUpperCase().slice(0, 19), x + 38, y + 4);
          g.fillStyle = st[1]; g.textAlign = "right"; g.fillText(st[0], x + 470, y + 4); g.textAlign = "left";
        });
        g.drawImage(dots, 0, 0); b.tex.needsUpdate = true;
      };
      for (const b of out) draw(b, 0); // painted once at build, then refreshed every 2 s (wall clock) while someone is near
      let last = 0;
      const tick = (dt, time) => { const now = performance.now(); if (now - last < 2000) return; last = now; for (const b of out) if (b.G.position.distanceToSquared(camera.position) < 250 * 250) draw(b, time); };
      return { out, tick };
    })(); };

    lap("boards");
    // ======== brass boot scrapers + wooden ski-tuning benches outside the lodges (placed on free, flat ground or deck) ========
    let GEAR = [];
    const buildGear = () => { GEAR = (() => {
      const placed = [];
      const brass = goldMat, iron = plain(0x2a2c30, 0.6, 0.6), bristle = plain(0x3a2a1a, 0.95), wood = plain(0x8a5a32, 0.75), vise = plain(0x3a4048, 0.5, 0.7);
      const parts = { brass: [], iron: [], bristle: [], wood: [], vise: [] };
      const add = (k, g) => parts[k].push(g);
      const scraper = (x, y, z, ry) => { // cast-iron frame, brass blade, twin side brushes
        const T = (g) => g.rotateY(ry).translate(x, y, z);
        add("iron", T(new THREE.BoxGeometry(0.62, 0.04, 0.4).translate(0, 0.02, 0)));
        for (const sx of [-0.27, 0.27]) add("iron", T(new THREE.BoxGeometry(0.04, 0.32, 0.36).translate(sx, 0.18, 0)));
        add("brass", T(new THREE.BoxGeometry(0.5, 0.12, 0.012).translate(0, 0.1, 0)));
        for (const sx of [-0.2, 0.2]) add("bristle", T(new THREE.BoxGeometry(0.08, 0.2, 0.3).translate(sx, 0.14, 0)));
        add("brass", T(new THREE.TorusGeometry(0.12, 0.012, 6, 16, Math.PI).translate(0, 0.34, 0)));
      };
      const bench = (x, y, z, ry) => { // timber tuning bench: top, legs, two vises, iron, scraper + file on the top
        const T = (g) => g.rotateY(ry).translate(x, y, z);
        add("wood", T(new THREE.BoxGeometry(2.2, 0.08, 0.55).translate(0, 0.9, 0)));
        for (const sx of [-0.98, 0.98]) for (const sz of [-0.22, 0.22]) add("wood", T(new THREE.BoxGeometry(0.08, 0.86, 0.08).translate(sx, 0.43, sz)));
        add("wood", T(new THREE.BoxGeometry(2.0, 0.05, 0.08).translate(0, 0.22, 0)));
        for (const sx of [-0.6, 0.6]) { add("vise", T(new THREE.BoxGeometry(0.14, 0.12, 0.3).translate(sx, 1.0, 0))); add("vise", T(new THREE.BoxGeometry(0.04, 0.1, 0.32).translate(sx, 1.1, 0))); }
        add("iron", T(new THREE.BoxGeometry(0.22, 0.06, 0.12).translate(0.15, 0.97, 0.12))); add("iron", T(new THREE.BoxGeometry(0.03, 0.08, 0.03).translate(0.15, 1.04, 0.12)));
        add("bristle", T(new THREE.BoxGeometry(0.18, 0.005, 0.08).translate(-0.2, 0.943, 0.14)));
        add("brass", T(new THREE.BoxGeometry(0.3, 0.012, 0.03).translate(-0.25, 0.946, -0.12)));
      };
      const sites = [
        { near: { x: ML.x + 9, z: ML.z - ML.D / 2 - 3.5 }, face: { x: ML.x, z: ML.z } },
        { near: { x: LODGES[1].x - 9, z: LODGES[1].z + LODGES[1].d / 2 + 5 }, face: { x: LODGES[1].x, z: LODGES[1].z } },
        { near: { x: LODGES[0].x + 8, z: LODGES[0].z + LODGES[0].d / 2 + 5 }, face: { x: LODGES[0].x, z: LODGES[0].z } },
      ];
      for (const s of sites) {
        const yT = sampleHeight(s.near.x, s.near.z) + 25;
        const b = findSpot(s.near.x, s.near.z, 1.25, yT, 12, null, 0.06); if (!b) continue;
        const ry = Math.atan2(s.face.x - b.x, s.face.z - b.z) + Math.PI / 2; bench(b.x, b.y, b.z, ry); addBoxObstacle(b.x, b.z, 1.15, 0.32, ry, b.y - 0.3, b.y + 1.0); placed.push(["bench", b]);
        for (let k = 0; k < 2; k++) { const sc = findSpot(b.x + Math.cos(ry) * (1.9 + k * 0.9), b.z - Math.sin(ry) * (1.9 + k * 0.9), 0.4, b.y + 3, 2.5, b.y, 0.03, 0.15); if (sc) { scraper(sc.x, sc.y, sc.z, ry); addBoxObstacle(sc.x, sc.z, 0.32, 0.22, ry, sc.y - 0.2, sc.y + 0.4); placed.push(["scraper", sc]); } }
      }
      const mats = { brass, iron, bristle, wood, vise };
      for (const k in parts) if (parts[k].length) { const m = new THREE.Mesh(mergeGeometries(parts[k]), mats[k]); m.castShadow = k !== "bristle"; m.receiveShadow = true; m.userData.noProbe = true; scene.add(m); }
      return placed;
    })(); };

    lap("gear");
    // ======== Photo Mode (P): HUD hidden, free orbit camera, FOV / exposure / tilt, optional time freeze ========
    const PH = { T: new THREE.Vector3(), r: 4.5, th: 0, ph: 0.25, fov: 55, ev: 0, roll: 0, freeze: false, hide: false, k: {}, drag: null, ui: null };
    const phStyle = document.createElement("style");
    phStyle.textContent = `body.alp-photo .alp-root > :not(.alp-keep){visibility:hidden!important}body.alp-photo #mp-btn,body.alp-photo #mp-panel,body.alp-photo #mp-toast,body.alp-photo #mp-call{display:none!important}
#ph-ui{position:fixed;left:16px;bottom:16px;z-index:45;width:270px;font:13px system-ui,sans-serif;color:#e8eef6;background:rgba(16,22,32,.9);border:1px solid rgba(255,255,255,.14);border-radius:14px;padding:14px 16px;display:none;backdrop-filter:blur(6px)}
#ph-ui h3{margin:0 0 6px;font-size:13px;letter-spacing:.12em;color:#f4c542}#ph-ui label{display:flex;justify-content:space-between;font-size:11px;letter-spacing:.06em;color:#9fb3c8;margin:10px 0 3px}#ph-ui input[type=range]{width:100%}
#ph-ui .row{display:flex;gap:8px;margin-top:12px}#ph-ui button{flex:1;cursor:pointer;border:0;border-radius:8px;padding:8px;font:600 12px system-ui,sans-serif;background:rgba(255,255,255,.14);color:#e8eef6}#ph-ui button.y{background:#f4c542;color:#10202f}
#ph-ui .hint{font-size:11px;color:#9fb3c8;line-height:1.5;margin-top:8px}#ph-ui .ck{display:flex;align-items:center;gap:8px;margin-top:10px;font-size:12px}`;
    document.head.appendChild(phStyle);
    const phUI = document.createElement("div"); phUI.id = "ph-ui";
    phUI.innerHTML = `<h3>PHOTO MODE</h3><div class="hint">Drag to orbit · wheel to zoom · WASD move · Q/E down/up · Shift faster · H hide this panel · P exit</div>
<label>FIELD OF VIEW <span id="ph-fv">55°</span></label><input id="ph-fov" type="range" min="18" max="100" value="55">
<label>EXPOSURE <span id="ph-ev">0.0 EV</span></label><input id="ph-exp" type="range" min="-20" max="20" value="0">
<label>CAMERA TILT <span id="ph-rv">0°</span></label><input id="ph-roll" type="range" min="-30" max="30" value="0">
<div class="ck"><input id="ph-frz" type="checkbox"> <span>Freeze time (lifts, skiers, snow)</span></div>
<div class="row"><button id="ph-hide">Hide panel (H)</button><button class="y" id="ph-exit">Exit (P)</button></div>`;
    document.body.appendChild(phUI);
    for (const ev of ["keydown", "keyup", "keypress"]) phUI.addEventListener(ev, (e) => { if (e.code !== "KeyP" && e.code !== "KeyH" && e.code !== "Escape") e.stopPropagation(); });
    const q$ = (id) => phUI.querySelector(id);
    q$("#ph-fov").addEventListener("input", (e) => { PH.fov = +e.target.value; q$("#ph-fv").textContent = PH.fov + "°"; });
    q$("#ph-exp").addEventListener("input", (e) => { PH.ev = +e.target.value / 10; q$("#ph-ev").textContent = (PH.ev > 0 ? "+" : "") + PH.ev.toFixed(1) + " EV"; });
    q$("#ph-roll").addEventListener("input", (e) => { PH.roll = +e.target.value; q$("#ph-rv").textContent = PH.roll + "°"; });
    q$("#ph-frz").addEventListener("change", (e) => { PH.freeze = e.target.checked; });
    q$("#ph-hide").addEventListener("click", () => { PH.hide = true; phUI.style.display = "none"; });
    const photoSet = (on) => {
      if (on === PHOTO.on) return;
      if (on && (P.inside && pianoPlay.st.seated)) return;
      PHOTO.on = on; document.body.classList.toggle("alp-photo", on);
      if (on) {
        if (document.pointerLockElement) document.exitPointerLock();
        for (const k in keys) keys[k] = false;
        PH.T.set(P.pos.x, P.pos.y + 1.2, P.pos.z); PH.th = P.yaw + Math.PI * 0.85; PH.ph = 0.22; PH.r = P.inside ? 2.6 : 4.8; PH.fov = 55; PH.ev = 0; PH.roll = 0; PH.freeze = false; PH.hide = false; PH.k = {};
        q$("#ph-fov").value = 55; q$("#ph-fv").textContent = "55°"; q$("#ph-exp").value = 0; q$("#ph-ev").textContent = "0.0 EV"; q$("#ph-roll").value = 0; q$("#ph-rv").textContent = "0°"; q$("#ph-frz").checked = false;
        phUI.style.display = "block";
      } else { phUI.style.display = "none"; selfAv.y = -500; }
    };
    q$("#ph-exit").addEventListener("click", () => photoSet(false));
    PHOTO.key = (e, down) => {
      const tgt = e.target && e.target.tagName; if (tgt === "INPUT" || tgt === "TEXTAREA") return false;
      if (e.code === "KeyP" && down && !e.repeat && !pianoPlay.st.seated) { photoSet(!PHOTO.on); e.preventDefault(); return true; }
      if (!PHOTO.on) return false;
      if (e.code === "Escape" && down) { photoSet(false); return true; }
      if (e.code === "KeyH" && down && !e.repeat) { PH.hide = !PH.hide; phUI.style.display = PH.hide ? "none" : "block"; return true; }
      PH.k[e.code] = down; e.preventDefault(); return true;
    };
    const cvEl = renderer.domElement;
    const phDown = (e) => { if (!PHOTO.on || e.button !== 0) return; PH.drag = { x: e.clientX, y: e.clientY }; e.preventDefault(); };
    const phMove = (e) => { if (!PHOTO.on || !PH.drag) return; const dx = e.clientX - PH.drag.x, dy = e.clientY - PH.drag.y; PH.drag.x = e.clientX; PH.drag.y = e.clientY; PH.th -= dx * 0.0055; PH.ph = Math.max(-1.35, Math.min(1.45, PH.ph + dy * 0.0045)); };
    const phUp = () => { PH.drag = null; };
    const phWheel = (e) => { if (!PHOTO.on) return; PH.r = Math.max(0.6, Math.min(80, PH.r * Math.exp(e.deltaY * 0.0012))); e.preventDefault(); };
    cvEl.addEventListener("pointerdown", phDown); window.addEventListener("pointermove", phMove); window.addEventListener("pointerup", phUp); cvEl.addEventListener("wheel", phWheel, { passive: false });
    const _phF = new THREE.Vector3(), _phR = new THREE.Vector3();
    const photoCam = (dt) => {
      // the local skier, seen from outside: pooled body slot mirrors your pose; the first-person skis / arms / held items hide
      const p = selfAv;
      if (!PHOTO.on) { if (p.y > -400) p.y = -500; rig.visible = true; return; }
      rig.visible = false; bodyRig.root.visible = false; held.g.visible = false;
      p.x = P.pos.x; p.y = P.pos.y; p.z = P.pos.z; p.yaw = (seatSys.cur ? seatSys.cur.yaw : P.yaw) + Math.PI; p.nr = null;
      if (P.riding && P.riding.c && P.riding.c.pos) { const l = P.riding.l, gond = l.D.kind === "gondola"; p.nr = { c: P.riding.c, sx: gond ? 0.45 : -0.28, sy: -l.D.hang + (gond ? 0.64 : 0.34), sz: gond ? -0.68 : 0, face: 0 }; p.pose = "sit"; p.lean = 0; }
      else if (seatSys.cur || pianoPlay.st.seated) { p.pose = "sit"; p.y = P.pos.y + (seatSys.cur ? seatSys.cur.h : 0.52) - p.hipH * p.scale; p.lean = 0; }
      else if (P.onFoot) { const hs = Math.hypot(P.vel.x, P.vel.z); p.pose = hs > 0.4 ? "walk" : "stand"; p.lean = 0; }
      else { p.pose = P.vel.length() > 9 || P.tuck > 0.5 ? "ski" : "glide"; p.lean = P.crash > 0 ? 1.45 : P.airborne ? 0 : Math.max(-0.6, Math.min(0.6, -P.steer * P.edge * 0.62)); }
      // free camera
      const sp = (PH.k.ShiftLeft || PH.k.ShiftRight ? 14 : 4) * dt;
      _phF.set(-Math.sin(PH.th), 0, -Math.cos(PH.th)); _phR.set(-_phF.z, 0, _phF.x);
      if (PH.k.KeyW) PH.T.addScaledVector(_phF, -sp); if (PH.k.KeyS) PH.T.addScaledVector(_phF, sp);
      if (PH.k.KeyA) PH.T.addScaledVector(_phR, sp); if (PH.k.KeyD) PH.T.addScaledVector(_phR, -sp);
      if (PH.k.KeyE) PH.T.y += sp; if (PH.k.KeyQ) PH.T.y -= sp;
      const cp = Math.cos(PH.ph);
      camera.position.set(PH.T.x + Math.sin(PH.th) * cp * PH.r, PH.T.y + Math.sin(PH.ph) * PH.r, PH.T.z + Math.cos(PH.th) * cp * PH.r);
      const gy = sampleHeight(camera.position.x, camera.position.z) + 0.3; if (!P.inside && camera.position.y < gy) camera.position.y = gy;
      camera.lookAt(PH.T); camera.rotateZ(THREE.MathUtils.degToRad(PH.roll));
      camera.fov = PH.fov; camera.updateProjectionMatrix();
    };

    // ======== per-frame: tracks for everyone on snow, cats, boards, glints, rooftop steam ========
    const fxTick = (dt, time) => {
      TRK.now.t = time; TRK.uNow.value = time; glint.value = time;
      { // your skis
        const live = !P.onFoot && !P.airborne && !P.riding && !P.inside && !P.paved && P.vel.length() > 1.2 && !PHOTO.freezeNow;
        TRK.feed("me", P.pos.x, P.pos.y, P.pos.z, -Math.sin(P.yaw), -Math.cos(P.yaw), P.onTrail, P.edge, Math.max(P.skid || 0, P.stop * Math.abs(P.steer), P.plow * 0.6), live);
      }
      for (const r of MP.remotes.values()) { // friends' skis (on snow, skiing, within 160 m)
        const t = r.tgt, c = r.cur; if (!t || !c) continue;
        const live = !t.f && !t.a && !t.r && !t.st && t.sp > 1.2 && (c.x - P.pos.x) ** 2 + (c.z - P.pos.z) ** 2 < 25600 && c.y - sampleHeight(c.x, c.z) < 0.6;
        TRK.feed(r.id, c.x, c.y, c.z, Math.sin(c.yaw), Math.cos(c.yaw), 0.7, Math.abs(t.e || 0), t.c ? 1 : 0, live);
      }
      CATS.tick(dt, time); BOARDS.tick(dt, time);
      if (!P.inside) for (const v of VENTS) if ((v.x - P.pos.x) ** 2 + (v.z - P.pos.z) ** 2 < 260 * 260 && Math.random() < dt * 4)
        emit(v.x + (Math.random() - 0.5) * 0.2, v.y + 1.45, v.z + (Math.random() - 0.5) * 0.2, (Math.random() - 0.5) * 0.35 + 0.3, 0.75 + Math.random() * 0.35, (Math.random() - 0.5) * 0.35, 0.45 + Math.random() * 0.7, 3 + Math.random() * 1.8, 0.3, -0.07);
    };
    const fxDispose = () => { cvEl.removeEventListener("pointerdown", phDown); window.removeEventListener("pointermove", phMove); window.removeEventListener("pointerup", phUp); cvEl.removeEventListener("wheel", phWheel); phUI.remove(); phStyle.remove(); document.body.classList.remove("alp-photo"); };
    let elapsed = 0, fxClock = 0;
    const updateView = (dt) => {
      elapsed += dt;
      const speed = P.vel.length();
      if (P.inside) N.set(0, 1, 0); else sampleNormal(P.pos.x, P.pos.z, N);
      frame3();
      P.slopePitch = Math.asin(clamp(F.y, -1, 1));
      P.steepK = damp(P.steepK, P.onFoot || P.airborne || P.inside ? 0 : clamp((-P.slopePitch - 0.35) / 0.4, 0, 1), 3, dt); // 0 on groomers → 1 on 40°+ chutes
      P.camPitch = P.onFoot ? damp(P.camPitch, P.lookPitch, 25, dt) : damp(P.camPitch, P.slopePitch * 0.55 - 0.16 - 0.05 * P.tuck - 0.09 * P.steepK, 4, dt); // glance down a little more on steeps so tips, boots and poles stay framed
      const lean = P.airborne || P.onFoot ? 0 : P.steer * P.edge * clamp(speed / 9, 0, 1) * 0.42 * (1 + 0.3 * P.steepK) * (1 + 0.5 * P.stop * Math.abs(P.steer) + 0.6 * (P.hockey || 0));
      P.camRoll = damp(P.camRoll, lean, 4, dt);
      P.shake = damp(P.shake, 0, 3, dt);
      P.flexKick = damp(P.flexKick, 0, 6, dt);
      const firm = P.airborne || P.onFoot ? 0 : clamp(speed / 20, 0, 1) * (0.35 + 0.65 * P.steepK) * (0.35 + 0.65 * P.onTrail + 0.4 * P.steepK > 1 ? 1 : 0.35 + 0.65 * P.onTrail + 0.4 * P.steepK); // firm/steep, fast = more chatter
      P.chatK = firm;
      const sh = P.shake * 0.06 + (P.airborne || P.onFoot ? 0 : speed * 0.0009 * (0.35 + 0.65 * P.onTrail)) + firm * 0.0042; // fine corduroy chatter on groomers; powder damps it out
      const crashK = Math.max(0, P.crash) / 1.5;
      P.stepPulse = damp(P.stepPulse, 0, 10, dt);
      const hs = Math.hypot(P.vel.x, P.vel.z);
      P.bobAmp = damp(P.bobAmp || 0, P.onFoot && !P.airborne ? clamp(hs / 2.3, 0, 1) * (keys.stop ? 1.45 : 1) : 0, 8, dt);
      P.landDip = damp(P.landDip || 0, 0, 9, dt);
      // one gentle dip per footfall, a side-to-side sway every two steps, a little dip on landing
      const walkBob = P.onFoot ? (0.5 - 0.5 * Math.cos(P.walkPhase * Math.PI * 2)) * 0.04 * P.bobAmp - 0.015 * P.bobAmp - P.landDip : 0;
      const sway = P.onFoot ? Math.sin(P.walkPhase * Math.PI) * 0.02 * P.bobAmp : 0;
      { // mogul absorption: the legs fold over crests and extend through troughs
        const hv = Math.hypot(P.vel.x, P.vel.z), live = P.airborne || P.onFoot || hv < 1.2 ? 0 : clamp(hv / 5, 0, 1);
        let bump = 0;
        if (live > 0) { const fx = P.vel.x / hv, fz = P.vel.z / hv, a = 2.6; bump = clamp(sampleHeight(P.pos.x, P.pos.z) - (sampleHeight(P.pos.x + fx * a, P.pos.z + fz * a) + sampleHeight(P.pos.x - fx * a, P.pos.z - fz * a)) / 2, -0.8, 0.8) * live; }
        const prev = P.absorb || 0;
        P.absorb = damp(prev, bump, 20, dt);
        if (prev > 0.09 && P.absorb <= 0.09 && Math.abs(P.steer) > 0.25 && hv > 3) for (let i = 0; i < 5; i++) spray("puff", 0.4); // pivot off the crest
      }
      P.floatK = damp(P.floatK || 0, P.airborne || P.onFoot || P.paved ? 0 : (1 - P.onTrail) * clamp(speed / 12, 0, 1), 2, dt); // deep-powder float: a slow, soft rise and settle
      const eyeH = 1.68 + P.floatK * (Math.sin(elapsed * 1.9) * 0.045 + Math.sin(elapsed * 1.17 + 1.3) * 0.03) - 0.95 * clamp(P.absorb || 0, -0.4, 0.4) + (P.onFoot ? 0.06 + walkBob : 0) - 0.5 * P.tuck - 0.1 * P.plow - (P.airborne ? 0 : (1 - P.onTrail) * 0.08) - P.flexKick * 2 - crashK * 0.9;
      camera.position.set(
        P.pos.x + (Math.sin(elapsed * 37) + Math.sin(elapsed * 23.3)) * 0.5 * sh + Math.cos(P.yaw) * sway,
        P.pos.y + eyeH + Math.sin(elapsed * 41.7) * sh,
        P.pos.z - Math.sin(P.yaw) * sway
      );
      camera.rotation.set(P.camPitch + P.flip + Math.sin(elapsed * 29) * sh * 0.3 + Math.sin(elapsed * 71) * (P.chatK || 0) * 0.0035 - crashK * 0.5, P.yaw, P.camRoll + Math.sin(P.crash * 9) * 0.55 * crashK - sway * 0.35);
      { // free camera: look anywhere while the skis, legs and poles stay on your heading
        const want = P.freeLook && !P.onFoot && !P.riding;
        P.lookYawOff = damp(P.lookYawOff || 0, want ? P.lookYawOff : 0, want ? 100 : 5, dt); P.lookPitchOff = damp(P.lookPitchOff || 0, want ? P.lookPitchOff : 0, want ? 100 : 5, dt);
        if (Math.abs(P.lookYawOff) > 1e-3 || Math.abs(P.lookPitchOff) > 1e-3) {
          camera.updateMatrixWorld(); _offQ.setFromEuler(_offE.set(P.lookPitchOff, P.lookYawOff, 0, "YXZ")); camera.quaternion.multiply(_offQ); rig.quaternion.copy(_offQ).invert();
        } else rig.quaternion.identity();
      }
      P.fov = damp(P.fov, 68 + 4.5 * P.steepK + clamp(speed, 0, 40) * 0.32 + P.tuck * 2, 3, dt); // 72–75° on steeps
      camera.fov = P.fov;
      camera.updateProjectionMatrix();

      // skis: lie on slope in camera space, tilt on edges, flex under load
      const air = P.airborne ? 1 : 0;
      skisRoot.visible = !P.onFoot;
      // the ski view-model lives in a level frame anchored under the eye, so looking straight down still finds your skis
      // ---- slope-normal alignment: sample the snow under each ski (tip, tail, both edges) and lay pitch + roll on the real surface ----
      const A = P.sA; // [pitchL, pitchR, rollL, rollR, dyL, dyR]
      let basePitch = P.slopePitch, cross = 0;
      {
        const grounded = !P.airborne && !P.onFoot && !P.inside;
        const fx = -Math.sin(P.yaw), fz = -Math.cos(P.yaw), rxv = Math.cos(P.yaw), rzv = -Math.sin(P.yaw);
        const gh = (a, b) => sampleHeight(P.pos.x + fx * a + rxv * b, P.pos.z + fz * a + rzv * b);
        let tP = [0, 0], tR = [0, 0], tD = [0, 0];
        if (grounded) {
          const CF = 0.45, hc = gh(CF, 0); // skis sit a fixed 0.45 m ahead of the ankles: never stretching forward with speed
          const hT = gh(CF + 0.85, 0), hB = gh(CF - 0.85, 0);
          basePitch = Math.atan2(hT - hB, 1.7);
          P.skiPitch = damp(P.skiPitch, basePitch, 14, dt);
          cross = Math.atan2(gh(CF, 0.5) - gh(CF, -0.5), 1.0);
          P.skiRollC = damp(P.skiRollC, clamp(cross, -0.9, 0.9), 10, dt);
          for (let i = 0; i < 2; i++) {
            const sd = i ? 1 : -1, b = sd * 0.16;
            tP[i] = clamp(Math.atan2(gh(CF + 0.85, b) - gh(CF - 0.85, b), 1.7) - basePitch, -0.35, 0.35); // each ski rolls over crests on its own
            tR[i] = clamp(Math.atan2(gh(CF, b + 0.17) - gh(CF, b - 0.17), 0.34) - cross, -0.3, 0.3);
            tD[i] = clamp(gh(CF, b) - hc, -0.12, 0.12);
          }
        } else { P.skiPitch = damp(P.skiPitch, P.slopePitch, 8, dt); P.skiRollC = damp(P.skiRollC, 0, 6, dt); }
        for (let i = 0; i < 2; i++) { A[i] = damp(A[i], tP[i], 16, dt); A[2 + i] = damp(A[2 + i], tR[i], 16, dt); A[4 + i] = damp(A[4 + i], tD[i], 16, dt); }
      }
      skisRoot.rotation.set(P.skiPitch - P.camPitch, 0, -P.camRoll * 0.85);
      // ground contact stays put while the knees flex: the eye drops toward the snow, the skis do not follow it up
      const perp = 0.75 * (eyeH / 1.68) * 0.7 + clamp(0.72 + (eyeH - 1.68) * 0.4, 0.55, 0.9) * 0.3; // mostly the original proportional rig (legs stay clear of the lens), slightly weighted toward staying on the snow
      skisRoot.position.set(0, perp - 0.15 * air, 0.55).applyEuler(skisRoot.rotation).negate();
      const ck = P.climbK || 0, cph = (P.climbPhase || 0) * Math.PI;
      const sk = P.skK || 0, skS = Math.sin((P.skPh || 0) * Math.PI * 2);
      const wedge = P.plow * 0.2 - sk * 0.2 - ck * (keys.climb ? 0.06 : 0.42), stopYaw = 0, carveYaw = P.steer * (0.06 + 0.22 * P.stop); // skis swing across in a sharp turn
      const stance = 0.13 - 0.03 * P.tuck + 0.13 * P.plow + 0.05 * sk;
      const edgeRoll = P.steer * P.edge * 0.85 * (1 + 0.3 * P.stop) + Math.sign(P.steer || P.stopSide * -1 || 1) * 0.55 * (P.hockey || 0);
      const chatter = P.airborne ? 0 : Math.sin(elapsed * 61) * speed * 0.00012;
      skiL.position.set(-stance - ck * 0.04, chatter + ck * Math.max(0, Math.sin(cph)) * 0.07 + sk * Math.max(0, skS) * 0.06, -ck * Math.sin(cph) * 0.12 - sk * skS * 0.3);
      skiR.position.set(stance + ck * 0.04, -chatter + ck * Math.max(0, -Math.sin(cph)) * 0.07 + sk * Math.max(0, -skS) * 0.06, ck * Math.sin(cph) * 0.12 + sk * skS * 0.3);
      const crossRoll = P.skiRollC, chk = P.chatK || 0, cht = elapsed * 83;
      const chx = chk * 0.012 * Math.sin(cht) * (1 + Math.sin(elapsed * 19)), chz = chk * 0.02 * Math.sin(cht * 0.73 + 1.3);
      skiL.rotation.set(0.12 * air + A[0] + chx, -wedge + stopYaw + carveYaw, edgeRoll - 0.25 * P.plow + crossRoll * 0.9 + A[2] + chz);
      skiR.rotation.set(0.12 * air + A[1] - chx, wedge + stopYaw + carveYaw, edgeRoll + 0.25 * P.plow + crossRoll * 0.9 + A[3] - chz);
      skiL.position.y += A[4] + 0.03 * (P.airborne ? 0 : 1) + chk * 0.006 * Math.sin(cht * 1.1);
      skiR.position.y += A[5] + 0.03 * (P.airborne ? 0 : 1) + chk * 0.006 * Math.sin(cht * 1.1 + 2);
      // grab poses: pull the skis up, cross them for a Japan, tips high for a Truck Driver
      P.gp = damp(P.gp, P.grab ? 1 : 0, 12, dt);
      if (P.grab) P.lastGrab = P.grab;
      const gp = P.gp, gk = P.lastGrab;
      if (gp > 0.01) {
        const rx = { Mute: 0.25, Japan: 0.45, Safety: 0.35, "Truck Driver": 0.6, "Tail Grab": -0.35 }[gk] || 0.25;
        const cross = gk === "Japan" ? 0.42 : 0;
        skisRoot.position.y += 0.12 * gp;
        skiL.rotation.x += rx * gp; skiR.rotation.x += rx * gp;
        skiL.rotation.y -= cross * gp; skiR.rotation.y += cross * gp;
        skiL.position.x += 0.06 * gp * (cross ? 1 : 0); skiR.position.x -= 0.06 * gp * (cross ? 1 : 0);
        const grip = (ski, side, z) => new THREE.Vector3(ski.position.x + side * 0.02, 0.07 + Math.sin(rx * gp) * -z, z);
        const hide = (side) => new THREE.Vector3(side * 0.4, -0.75, 0.1);
        const both = gk === "Truck Driver";
        gloveR.visible = true;
        gloveR.position.lerpVectors(hide(1), grip(gk === "Japan" ? skiL : skiR, 1, both ? -0.75 : -0.42), gp);
        gloveR.rotation.set(-0.5, 0, 0);
        gloveL.visible = both;
        if (both) { gloveL.position.lerpVectors(hide(-1), grip(skiL, -1, -0.75), gp); gloveL.rotation.set(-0.5, 0, 0); }
      } else { gloveL.visible = gloveR.visible = false; }
      applyFlex(0.006 + P.edge * clamp(speed / 15, 0, 1) * 0.035 + P.flexKick);
      const RS = liftSys.rigState();
      if (RS) { // riding: skis dangle from the chair (tips down ~20 deg), then touch down flush on the ramp (~8 deg tip dip) as you stand
        const k = RS.k, hold = _seatR.set(-P.lookPitch, -P.yaw, 0);
        _seatP.set(0, 0.8, 0.306).applyEuler(hold).negate();
        skisRoot.visible = true;
        skisRoot.rotation.set(lerp(skisRoot.rotation.x, hold.x, k), lerp(skisRoot.rotation.y, hold.y, k), lerp(skisRoot.rotation.z, 0, k));
        skisRoot.position.lerp(_seatP, k);
        const dip = -0.14 * Math.sin(Math.PI * RS.e), sw = Math.sin(elapsed * 1.1) * 0.035 * k;
        skiL.rotation.x = lerp(skiL.rotation.x, -0.36 + sw, k) + dip; skiR.rotation.x = lerp(skiR.rotation.x, -0.36 - sw, k) + dip;
        skiL.position.x = lerp(skiL.position.x, -0.13, k); skiR.position.x = lerp(skiR.position.x, 0.13, k); skiL.position.y = lerp(skiL.position.y, 0, k); skiR.position.y = lerp(skiR.position.y, 0, k); skiL.position.z = lerp(skiL.position.z, 0, k); skiR.position.z = lerp(skiR.position.z, 0, k);
        skiL.rotation.y = lerp(skiL.rotation.y, 0.04, k); skiR.rotation.y = lerp(skiR.rotation.y, -0.04, k); skiL.rotation.z = lerp(skiL.rotation.z, 0, k); skiR.rotation.z = lerp(skiR.rotation.z, 0, k);
        gloveL.visible = gloveR.visible = false;
      }
      bodyRig.update(dt, speed, gp, RS);
      pianoPlay.update(dt); pianoPlay.applyCamera(); seatSys.applyCamera(dt); skierCollide(dt); bodyRig.root.visible = pianoPlay.st.k < 0.3 && (!P.riding || !!RS) && !seatSys.cur;
      if (liftSys.applyCamera()) { skisRoot.visible = !!RS; }

      sun.shadow.normalBias = lerp(0.5, 0.03, P.indoor || 0); sun.shadow.bias = -0.0004;
      if (envDirty && performance.now() - envStamp > 450) { envStamp = performance.now(); rebuildEnv(); }
      // shadow scheduling: the shadow camera is re-centred (snapped to the shadow-texel grid, so edges don't shimmer) and the map redrawn only every 3rd frame,
      // when the player has moved > 4 m from the last anchor, or when the sun direction / map size changed; in between, the last map stays valid in world space
      SH.f++;
      if (SH.force || SH.f % 3 === 0 || P.pos.distanceToSquared(SH.a) > 16 || LIGHT_DIR.dot(SH.d) < 0.99995) {
        SH.force = false; SH.d.copy(LIGHT_DIR); SH.a.copy(P.pos);
        SH.fw.copy(LIGHT_DIR).negate(); SH.r.crossVectors(SH.fw, SH.up); if (SH.r.lengthSq() < 1e-6) SH.r.set(1, 0, 0); SH.r.normalize(); SH.u.crossVectors(SH.r, SH.fw).normalize();
        const tx = (SH_HALF * 2) / sun.shadow.mapSize.x, ar = P.pos.dot(SH.r), au = P.pos.dot(SH.u);
        SH.t.copy(P.pos).addScaledVector(SH.r, Math.round(ar / tx) * tx - ar).addScaledVector(SH.u, Math.round(au / tx) * tx - au);
        sun.position.copy(SH.t).addScaledVector(LIGHT_DIR, 450); sun.target.position.copy(SH.t); sun.target.updateMatrixWorld();
        renderer.shadowMap.needsUpdate = true;
      }
    };

    /* ---------- falling snow: camera-centred, wraps endlessly, driven by the weather slider ---------- */
    const SNOW_N = 24000, snowGeo = new THREE.BufferGeometry();
    { const sd = new Float32Array(SNOW_N * 4); for (let i = 0; i < SNOW_N; i++) { sd[i * 4] = Math.random(); sd[i * 4 + 1] = Math.random(); sd[i * 4 + 2] = Math.random(); sd[i * 4 + 3] = Math.random(); }
      snowGeo.setAttribute("position", new THREE.BufferAttribute(new Float32Array(SNOW_N * 3), 3)); snowGeo.setAttribute("aSeed", new THREE.BufferAttribute(sd, 4)); }
    const snowMatF = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, fog: false,
      uniforms: { uTime: { value: 0 }, uCam: { value: new THREE.Vector3() }, uWind: { value: new THREE.Vector2(3, 1) }, uAlpha: { value: 0 }, uPx: { value: 1 }, uTone: { value: 1 } },
      vertexShader: `uniform float uTime; uniform vec3 uCam; uniform vec2 uWind; uniform float uPx; attribute vec4 aSeed; varying float vA;
        void main(){ vec3 box = vec3(46.0, 26.0, 46.0);
          vec3 b = aSeed.xyz * box; float fall = 1.6 + aSeed.w * 2.4;
          b.y -= uTime * fall; b.x += uTime * uWind.x * (0.7 + aSeed.w * 0.6) + sin(uTime * 0.9 + aSeed.x * 40.0) * 0.5; b.z += uTime * uWind.y * (0.7 + aSeed.w * 0.6) + cos(uTime * 0.7 + aSeed.z * 40.0) * 0.5;
          vec3 rel = mod(b - uCam, box) - box * 0.5; vec3 wp = uCam + rel;
          vec4 mv = viewMatrix * vec4(wp, 1.0); gl_Position = projectionMatrix * mv;
          float d = -mv.z; gl_PointSize = clamp((0.07 + aSeed.w * 0.08) * 900.0 * uPx / max(d, 0.5), 1.8, 11.0);
          vA = smoothstep(23.0, 4.0, length(rel.xz)) * (0.55 + 0.45 * aSeed.w) * smoothstep(0.8, 1.6, length(mv.xyz)); }`,
      fragmentShader: `uniform float uAlpha; uniform float uTone; varying float vA; void main(){ float r = length(gl_PointCoord - 0.5) * 2.0; float a = smoothstep(1.0, 0.2, r) * vA * uAlpha; if (!(a >= 0.01)) discard; gl_FragColor = vec4(vec3(0.96, 0.98, 1.0) * uTone, a); }`,
    });
    const snowPts = new THREE.Points(snowGeo, snowMatF); snowPts.frustumCulled = false; snowPts.renderOrder = 8; scene.add(snowPts);
    let windGust = 0;
    const updateWeather = (dt) => {
      const wxv = ENV.snowAmt || 0, active = wxv > 0.03 && P.indoor < 0.6 && !P.inside;
      snowPts.visible = active; if (!active) return;
      windGust = 0.5 + 0.5 * Math.sin(elapsed * 0.23) * Math.sin(elapsed * 0.57 + 1.3) + 0.5 * Math.sin(elapsed * 1.7) * 0.25;
      const w = (1.5 + 7 * wxv) * (0.55 + 0.9 * clamp(windGust, 0, 1.2));
      const u = snowMatF.uniforms;
      u.uTime.value = elapsed; u.uCam.value.copy(camera.position); u.uWind.value.set(w, w * 0.35); u.uPx.value = renderer.getPixelRatio();
      u.uAlpha.value = ENV.snowA * (0.8 + 0.2 * wxv); u.uTone.value = 0.35 + 0.65 * ENV.day * 0.9 + 0.12;
      snowGeo.setDrawRange(0, Math.round(SNOW_N * clamp(0.18 + wxv * 0.85, 0.18, 1) * (ctl.tier === "low" ? 0.4 : ctl.tier === "medium" ? 0.7 : 1)));
    };

    /* ---------- live sunbeams: golden shafts + drifting dust motes through sun-facing windows ---------- */
    const BEAMS = 8, beamPool = [];
    const dustVS = `uniform vec3 uO; uniform vec3 uU; uniform vec3 uV; uniform vec3 uD; uniform float uTime; uniform float uPx; attribute vec3 aR; varying float vA;
      void main(){ vec3 q = aR; float t = uTime * (0.05 + aR.z * 0.06);
        vec3 p = uO + uU * q.x + uV * q.y + uD * fract(q.z + t);
        p += vec3(sin(uTime * 0.6 + aR.x * 31.0), sin(uTime * 0.5 + aR.y * 27.0) * 0.6, cos(uTime * 0.45 + aR.z * 23.0)) * 0.07;
        vec4 mv = viewMatrix * vec4(p, 1.0); gl_Position = projectionMatrix * mv;
        gl_PointSize = clamp(0.035 * 900.0 * uPx / max(-mv.z, 0.4), 1.0, 4.5);
        float f = fract(q.z + t); vA = sin(f * 3.14159) * (0.45 + 0.55 * sin(uTime * 1.3 + aR.x * 50.0) * 0.5 + 0.25) * smoothstep(0.8, 1.8, length(mv.xyz)); }`;
    const dustFS = `uniform float uAlpha; varying float vA; void main(){ float r = length(gl_PointCoord - 0.5) * 2.0; float a = smoothstep(1.0, 0.1, r) * vA * uAlpha; if (!(a >= 0.01)) discard; gl_FragColor = vec4(1.0, 0.86, 0.58, a); }`;
    for (let i = 0; i < BEAMS; i++) {
      const mesh = { visible: false }; /* no shaft geometry: only the dust motes remain */
      const N = 44, dg = new THREE.BufferGeometry(), rr = new Float32Array(N * 3); for (let k = 0; k < N * 3; k++) rr[k] = Math.random();
      dg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(N * 3), 3)); dg.setAttribute("aR", new THREE.BufferAttribute(rr, 3));
      const dm = new THREE.ShaderMaterial({ transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, fog: false, vertexShader: dustVS, fragmentShader: dustFS,
        uniforms: { uO: { value: new THREE.Vector3() }, uU: { value: new THREE.Vector3() }, uV: { value: new THREE.Vector3() }, uD: { value: new THREE.Vector3() }, uTime: { value: 0 }, uPx: { value: 1 }, uAlpha: { value: 1 } } });
      const pts = new THREE.Points(dg, dm); pts.frustumCulled = false; pts.visible = false; pts.renderOrder = 7; scene.add(pts);
      beamPool.push({ mesh, pts, dm, dg });
    }
    let beamT = 0;
    const _bd = new THREE.Vector3(), _bu = new THREE.Vector3(), _bc = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()], _bf = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
    const zoneAtPt = (x, y, z) => inZones.some((q) => x > q.x0 && x < q.x1 && z > q.z0 && z < q.z1 && y > q.y0 - 0.3 && y < q.y1);
    const updateBeams = (dt) => {
      const active = P.indoor > 0.15 && ENV.day > 0.2 && !P.inside && (ENV.snowAmt || 0) < 0.9;
      beamT -= dt;
      for (const b of beamPool) b.dm.uniforms.uTime.value = elapsed;
      if (!active) { if (beamT < 0) { beamT = 0.4; for (const b of beamPool) b.mesh.visible = b.pts.visible = false; } return; }
      if (beamT > 0) return;
      beamT = 0.25;
      const maxN = Math.max(2, Math.round(BEAMS * (ctl.beamQ ?? 1))), cand = [];
      _bd.copy(SUN_DIR).negate(); // light travels down and inward
      for (const w of beamWins) {
        const dx = w.c.x - P.pos.x, dz = w.c.z - P.pos.z, d2 = dx * dx + dz * dz;
        if (d2 > 26 * 26 || Math.abs(w.c.y - P.pos.y) > 7) continue;
        if (!w.side) { // resolve once: which face of the wall looks into a building
          const i1 = zoneAtPt(w.c.x + w.n.x * 2.2, w.floorY + 1, w.c.z + w.n.z * 2.2), i2 = zoneAtPt(w.c.x - w.n.x * 2.2, w.floorY + 1, w.c.z - w.n.z * 2.2);
          w.side = i1 && !i2 ? 1 : i2 && !i1 ? -1 : 2; // 1: +n is indoors; -1: -n is indoors; 2: unusable
        }
        if (w.side === 2) continue;
        const out = w.side === 1 ? -1 : 1; // outward sign
        if ((w.n.x * out * SUN_DIR.x + w.n.z * out * SUN_DIR.z) < 0.2) continue;
        cand.push([d2, w]);
      }
      cand.sort((a, b) => a[0] - b[0]);
      beamPool.forEach((b, i) => {
        const e = cand[i]; if (!e || i >= maxN) { b.mesh.visible = b.pts.visible = false; return; }
        const w = e[1], hw = w.w / 2, hh = w.h / 2;
        const sx = [-1, 1, 1, -1], sy = [-1, -1, 1, 1];
        for (let k = 0; k < 4; k++) {
          _bc[k].copy(w.c).addScaledVector(w.tu, sx[k] * hw); _bc[k].y += sy[k] * hh;
          const len = Math.min(13, Math.max(0.5, (_bc[k].y - w.floorY) / Math.max(0.12, -_bd.y)));
          _bf[k].copy(_bc[k]).addScaledVector(_bd, len);
        }
        const u = b.dm.uniforms; u.uO.value.copy(_bc[0]); u.uU.value.copy(_bc[1]).sub(_bc[0]); u.uV.value.copy(_bc[3]).sub(_bc[0]);
        u.uD.value.copy(_bf[0]).sub(_bc[0]); u.uPx.value = renderer.getPixelRatio(); u.uAlpha.value = clamp(ENV.day * 1.2, 0, 1) * (ctl.beamQ ?? 1);
        b.pts.visible = true;
      });
    };

    /* ---------- god rays: drive the screen-space scatter pass from the sun's projected position ---------- */
    const _gs = new THREE.Vector3(); let grK = 0;
    const updateGodRays = (dt) => {
      if (!POST.c || !POST.gr || !POST.grOn) return;
      const want = P.indoor > 0.15 && !P.inside && ENV.day > 0.2 ? clamp(P.indoor, 0, 1) * clamp(ENV.day * 1.2, 0, 1) * (1 - 0.85 * (ENV.snowAmt || 0)) : 0;
      grK = damp(grK, want, 3, dt);
      // sun in front of the camera? project a far point along the sun direction
      camera.getWorldDirection(_bd); const facing = _bd.dot(SUN_DIR);
      _gs.copy(camera.position).addScaledVector(SUN_DIR, 1000).project(camera);
      const vis = clamp((facing + 0.1) * 3.0, 0, 1);
      POST.gr.enabled = grK * vis > 0.01;
      const u = POST.gr.uniforms; u.uSun.value.set(_gs.x * 0.5 + 0.5, _gs.y * 0.5 + 0.5); u.uInt.value = grK * vis * 0.9; u.uN.value = POST.grN;
    };

    /* ---------- living world: plow, firepits, clock, steam ---------- */
    const updateWorld = (dt) => {
      plowState.t += (dt * 4) / 57;
      const [px, pz] = plowAt(plowState.t), [qx, qz] = plowAt(plowState.t + 0.004);
      const hd = Math.atan2(-(qz - pz), qx - px), hc = Math.cos(hd), hs = Math.sin(hd);
      plow.position.set(px, sampleHeight(px, pz) + 0.02, pz);
      plow.rotation.y = hd;
      Object.assign(plowObs, { cx: px + hc * 0.4, cz: pz - hs * 0.4, c: hc, s: hs, y0: plow.position.y, y1: plow.position.y + 3.2 });
      const blink = Math.sin(elapsed * 9) > 0;
      beaconA.emissiveIntensity = blink ? 4 : 0.2;
      beaconB.emissiveIntensity = blink ? 0.2 : 4;
      if (Math.hypot(P.pos.x - px, P.pos.z - pz) < 160 && Math.random() < dt * 40) { // snow curling off the blade
        const wx = px + 4.5 * hc + 1.9 * hs, wz = pz - 4.5 * hs + 1.9 * hc;
        emit(wx, plow.position.y + 0.6, wz, hs * 2.2 + (Math.random() - 0.5), 1.4 + Math.random() * 1.6, hc * 2.2 + (Math.random() - 0.5), 0.12 + Math.random() * 0.2, 0.8 + Math.random() * 0.4);
      }
      fireMat.emissiveIntensity = 3.6 + 0.8 * Math.sin(elapsed * 13);
      crowd.update(dt, elapsed);
      liftSys.update(dt, elapsed); liftSys.autoBoard(dt);
      // mountain ops + atmosphere
      for (const s2 of opsAnim.spinners) s2.g.rotation.y += s2.rate * dt;
      const wind = (0.7 + 0.3 * Math.sin(elapsed * 0.31)) * (ENV.wind || 1);
      cloudDome.position.copy(camera.position); sky.position.copy(camera.position);
      updateWeather(dt); updateBeams(dt); updateDoors(dt); updateGodRays(dt);
      for (const sk of opsAnim.socks) { sk.g.rotation.y = -0.6 + Math.sin(elapsed * 0.4 + sk.ph) * 0.35; sk.g.rotation.z = -0.25 * (1 - wind) - 0.05; sk.segs.forEach((sg2, k) => { sg2.position.y = Math.sin(elapsed * 6 + k * 0.9 + sk.ph) * 0.02 * k - k * 0.04 * (1 - wind); }); }
      for (const gnn of snowGuns) if (gnn.p.distanceToSquared(P.pos) < 260 * 260) for (let k = 0; k < 3; k++) if (Math.random() < dt * 30) { const sp = 6 + Math.random() * 6; emit(gnn.p.x, gnn.p.y, gnn.p.z, gnn.dir.x * sp + (Math.random() - 0.5) * 2, gnn.dir.y * sp + Math.random(), gnn.dir.z * sp + (Math.random() - 0.5) * 2, 0.5 + Math.random() * 0.6, 2.5 + Math.random() * 1.5, 0.35, 0.25); }
      for (const ch of chimneys) if (ch.distanceToSquared(P.pos) < 320 * 320 && Math.random() < dt * 5) emit(ch.x + (Math.random() - 0.5) * 0.6, ch.y, ch.z + (Math.random() - 0.5) * 0.6, 0.6 + Math.random() * 0.4, 0.9 + Math.random() * 0.5, -0.2 + Math.random() * 0.4, 1.0 + Math.random() * 1.2, 5 + Math.random() * 3, 0.22, -0.04);
      if (P.indoor < 0.5 && Math.random() < dt * 40) { // diamond dust: glittering ice crystals hanging in the sun
        const a = Math.random() * Math.PI * 2, r = 3 + Math.random() * 18;
        emit(P.pos.x + Math.cos(a) * r, P.pos.y + 0.5 + Math.random() * 5, P.pos.z + Math.sin(a) * r, 0.3 + (Math.random() - 0.5) * 0.3, (Math.random() - 0.5) * 0.1, (Math.random() - 0.5) * 0.3, 0.05 + Math.random() * 0.06, 4 + Math.random() * 3, 0.9, -0.02);
      }
      if (P.pos.z < -420 && Math.random() < dt * 25 * wind * (1 + 2.5 * (ENV.snowAmt || 0))) { // spindrift peeling off the upper ridges
        const a = Math.random() * Math.PI * 2, r = 40 + Math.random() * 110, x = P.pos.x + Math.cos(a) * r, z = P.pos.z + Math.sin(a) * r, y = sampleHeight(x, z);
        if (y > P.pos.y + 4) for (let k = 0; k < 4; k++) emit(x, y + 0.3, z, 7 + Math.random() * 5, 1 + Math.random() * 2, -2 + Math.random() * 4, 0.6 + Math.random() * 0.8, 2.5 + Math.random() * 1.5, 0.45, 0.1);
      }
      for (const dm of dust) if (dm.c.distanceToSquared(P.pos) < 70 * 70) { for (let i = 0; i < dm.base.length; i++) { const b = dm.base[i]; dm.mp[i * 3] = b.x + Math.sin(elapsed * 0.13 + i) * 0.35; dm.mp[i * 3 + 1] = b.y + Math.sin(elapsed * 0.09 + i * 1.7) * 0.4; dm.mp[i * 3 + 2] = b.z + Math.cos(elapsed * 0.11 + i * 0.7) * 0.35; } dm.motes.geometry.attributes.position.needsUpdate = true; }
      { const hs2 = lerp(95, 42, P.indoor); if (Math.abs(sc.right - hs2) > 0.5) { sc.left = -hs2; sc.right = hs2; sc.top = hs2; sc.bottom = -hs2; sc.updateProjectionMatrix(); } } // tighter, crisper shadows indoors
      // seamless interiors: the 4 warm rig lights follow the nearest interior spots; indoors the sky light eases down
      lightTimer -= dt;
      if (lightTimer <= 0) {
        lightTimer = 0.25;
        const ranked = lightSpots.filter((sp) => !sp.night || ENV.lamp > 0.05).map((sp) => [sp, sp.p.distanceToSquared(P.pos)]).sort((a, b) => a[1] - b[1]).slice(0, 4);
        lightRig.forEach((l, i) => { const e = ranked[i]; const ns = e && e[1] < 90 * 90 ? e[0] : null; if (ns !== l.userData.sp && i < 2) l.shadow.needsUpdate = true; l.userData.sp = ns; if (ns) { l.position.copy(e[0].p); l.distance = e[0].d * 1.6; } });
        shadowAge += 0.25; if (shadowAge > 1.6 && P.indoor > 0.3) { shadowAge = 0; lightRig[0].shadow.needsUpdate = lightRig[1].shadow.needsUpdate = true; }
      }
      lightRig.forEach((l) => { const sp = l.userData.sp; const tgt = sp ? sp.i * (sp.night ? ENV.lamp : 1 + 0.7 * ENV.night) * (sp.flicker ? 0.85 + 0.15 * Math.sin(elapsed * 11) * Math.sin(elapsed * 7.3) : 1) : 0; l.intensity = damp(l.intensity, tgt, 6, dt); });
      const indoor = inZones.some((z) => P.pos.x > z.x0 && P.pos.x < z.x1 && P.pos.z > z.z0 && P.pos.z < z.z1 && P.pos.y > z.y0 - 0.3 && P.pos.y < z.y1) ? 1 : 0;
      P.indoor = damp(P.indoor || 0, indoor, 2.5, dt);
      if (!P.inside) { scene.environmentIntensity = lerp(ENV.env, ENV.env * 0.55, P.indoor); hemi.intensity = lerp(ENV.hemi, ENV.hemi * 0.47, P.indoor); renderer.toneMappingExposure = lerp(ENV.expo, ENV.expo + 0.08, P.indoor); }
      for (const d of doorsOut) {
        d.k = damp(d.k, !P.inside && d.trigs.some((tr) => Math.hypot(P.pos.x - tr.x, P.pos.z - tr.z) < 7.5) ? 1 : 0, 5, dt);
        d.panels.forEach((p) => p.m.position.copy(p.base).addScaledVector(p.dir, d.k * p.slide));
      }
      for (const it of interiors) {
        it.k = damp(it.k, P.inside === it && Math.hypot(P.pos.x - it.exit.x, P.pos.z - it.exit.z) < 5 ? 1 : 0, 5, dt);
        it.panels.forEach((p) => p.m.position.copy(p.base).addScaledVector(p.dir, it.k * p.slide));
      }
      waterBump.offset.y += dt * 0.12;
      if (!P.inside) for (const v of steamVents) if (Math.hypot(P.pos.x - v.x, P.pos.z - v.z) < 140 && Math.random() < dt * 3)
        emit(v.x + (Math.random() - 0.5) * v.r, v.y, v.z + (Math.random() - 0.5) * v.r, (Math.random() - 0.5) * 0.3, 0.45, (Math.random() - 0.5) * 0.3, 0.7 + Math.random() * 0.9, 3 + Math.random() * 1.5, 0.16, -0.05);
      for (const fp of firepits) {
        fp.flames.forEach((m, k) => {
          const s = 0.8 + 0.3 * Math.sin(elapsed * (8 + k) + fp.phase + k * 1.7) + 0.15 * Math.sin(elapsed * 17 + k);
          m.scale.set(1, s * (k ? 0.75 : 1.25), 1);
          m.rotation.y = elapsed * 0.5 + k;
        });
        fp.glow.scale.setScalar(4.2 + 0.6 * Math.sin(elapsed * 11 + fp.phase));
      }
      const now = new Date(), mins = now.getMinutes() + now.getSeconds() / 60, hrs = (now.getHours() % 12) + mins / 60;
      for (const h of clockHands) { h.m.rotation.z = -(mins / 60) * Math.PI * 2; h.h.rotation.z = -(hrs / 12) * Math.PI * 2; }
      const LOT = PAVED[1];
      if (Math.hypot(P.pos.x + 190, P.pos.z - 1105) < 320 && Math.random() < dt * 5) { // steam off the heated asphalt
        const x = lerp(LOT.x0, LOT.x1, Math.random()), z = lerp(LOT.z0, LOT.z1, Math.random());
        emit(x, sampleHeight(x, z) + 0.3, z, (Math.random() - 0.5) * 0.4, 0.3, (Math.random() - 0.5) * 0.4, 1.2 + Math.random() * 1.8, 4 + Math.random() * 2, 0.12, -0.04);
      }
    };

    /* ---------- the concert grand: sit, play, Web MIDI (Clavinova CLP-895GP), Web Audio piano voice ---------- */
    // ---- door animation + 'Press [E]' prompt ----
    let nearDoor = null, nearStation = null;
    // ---- first-person held items: a steaming mug or a food tray, parented to the camera ----
    const held = { kind: null, variant: null, g: new THREE.Group(), acc: 0, sip: 0 };
    held.g.visible = false; camera.add(held.g);
    const hm = (geo, mat, x, y, z, sx = 1, sy = 1, sz = 1, rx = 0, rz = 0) => { const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.scale.set(sx, sy, sz); m.rotation.set(rx, 0, rz); m.castShadow = false; return m; };
    const hmat = { cer: plain(0xf6f2ea, 0.25), cocoa: plain(0x4a2414, 0.5), marsh: plain(0xfffaf0, 0.8), tray: plain(0x3a2a1e, 0.6), bowl: plain(0xe8e0d0, 0.3), chili: plain(0xa8431e, 0.6), bun: plain(0xc8902a, 0.7), patty: plain(0x4a2418, 0.7), fry: plain(0xe8c040, 0.6), cheese: plain(0xe8b030, 0.5), pep: plain(0x8a1e14, 0.6), crust: plain(0xc8a060, 0.7), red: plain(0xb42a22, 0.6), bottle: plain(0x1f6fd1, 0.2), pastry: plain(0xc8883a, 0.7), lettuce: plain(0x4a9a3a, 0.8) };
    const cyl8 = new THREE.CylinderGeometry(1, 1, 1, 16), sph8 = new THREE.SphereGeometry(1, 14, 10), box8 = new THREE.BoxGeometry(1, 1, 1), tri8 = new THREE.CylinderGeometry(1, 1, 1, 3), tor8 = new THREE.TorusGeometry(1, 0.22, 8, 16);
    const buildHeld = (kind, v) => {
      const g = new THREE.Group();
      if (kind === "mug") {
        g.add(hm(cyl8, hmat.cer, 0, 0, 0, 0.045, 0.05, 0.045)); g.add(hm(cyl8, hmat.cocoa, 0, 0.048, 0, 0.039, 0.004, 0.039)); g.add(hm(tor8, hmat.cer, 0.05, 0, 0, 0.026, 0.026, 0.03, Math.PI / 2 * 0, 0));
        for (let k = 0; k < 4; k++) g.add(hm(sph8, hmat.marsh, Math.cos(k * 1.7) * 0.02, 0.058, Math.sin(k * 1.7) * 0.02, 0.014, 0.011, 0.014));
        g.position.set(0.17, -0.2, -0.42); g.rotation.set(0.15, -0.3, 0);
      } else {
        g.add(hm(box8, hmat.tray, 0, 0, 0, 0.19, 0.008, 0.14));
        if (v === "chili") { g.add(hm(cyl8, hmat.bowl, 0, 0.03, 0, 0.065, 0.03, 0.065)); g.add(hm(cyl8, hmat.chili, 0, 0.059, 0, 0.055, 0.003, 0.055)); g.add(hm(cyl8, hmat.bun, 0.11, 0.015, 0.02, 0.04, 0.015, 0.04)); }
        else if (v === "pizza") { const sl = hm(tri8, hmat.crust, 0, 0.012, 0, 0.1, 0.007, 0.1, 0, 0); sl.rotation.y = Math.PI / 2; g.add(sl); const ch = hm(tri8, hmat.cheese, 0, 0.018, 0, 0.088, 0.004, 0.088); ch.rotation.y = Math.PI / 2; g.add(ch); for (const [x, z] of [[0.02, 0], [-0.03, 0.025], [-0.03, -0.025]]) g.add(hm(cyl8, hmat.pep, x, 0.023, z, 0.014, 0.003, 0.014)); }
        else if (v === "burger") { g.add(hm(box8, hmat.red, -0.03, 0.015, 0, 0.1, 0.02, 0.08)); g.add(hm(sph8, hmat.bun, -0.03, 0.03, 0, 0.045, 0.02, 0.045)); g.add(hm(cyl8, hmat.lettuce, -0.03, 0.04, 0, 0.044, 0.004, 0.044)); g.add(hm(cyl8, hmat.patty, -0.03, 0.046, 0, 0.04, 0.009, 0.04)); g.add(hm(sph8, hmat.bun, -0.03, 0.062, 0, 0.045, 0.02, 0.045)); for (let k = 0; k < 7; k++) g.add(hm(box8, hmat.fry, 0.07 + (k % 3) * 0.012, 0.03 + (k > 3 ? 0.01 : 0), -0.025 + k * 0.01, 0.005, 0.045, 0.005, 0, 0.12 * (k - 3))); }
        else { const c = hm(sph8, hmat.pastry, -0.04, 0.02, 0.0, 0.055, 0.022, 0.03); c.rotation.y = 0.4; g.add(c); g.add(hm(cyl8, hmat.bottle, 0.09, 0.05, 0.01, 0.018, 0.05, 0.018)); g.add(hm(cyl8, hmat.cer, 0.09, 0.105, 0.01, 0.009, 0.012, 0.009)); }
        g.position.set(0.0, -0.3, -0.52); g.rotation.set(0.08, 0, 0);
      }
      return g;
    };
    const setHeld = (kind, v) => {
      if (held.g.children.length) { const old = held.g.children[0]; held.g.remove(old); }
      held.kind = kind; held.variant = v || null;
      if (kind) { const g = buildHeld(kind, v); held.g.add(g); held.g.position.set(0, 0, 0); }
      held.g.visible = !!kind;
    };
    const takeItem = (st) => { if (held.kind === st.kind && held.variant === st.variant) setHeld(null); else setHeld(st.kind, st.variant); };
    const doorHint = document.createElement("div");
    doorHint.style.cssText = "position:fixed;left:50%;bottom:24%;transform:translateX(-50%);padding:8px 18px;border-radius:10px;background:rgba(18,22,30,.82);border:1px solid rgba(240,200,120,.55);color:#f6d58b;font:700 15px system-ui,sans-serif;letter-spacing:.04em;pointer-events:none;display:none;z-index:30";
    document.body.appendChild(doorHint);
    /* ---------- [E] to sit: any sofa, bench, booth, chair or lounger; Space / Esc / E stands up ---------- */
    const seatSys = { cur: null, t: 0, from: new THREE.Vector3(), stand: new THREE.Vector3(), near: null, nearD: 9, warm: 0, eye: new THREE.Vector3() };
    const seatVig = document.createElement("div");
    seatVig.style.cssText = "position:fixed;inset:0;pointer-events:none;opacity:0;transition:opacity .9s;z-index:4;background:radial-gradient(ellipse at 50% 58%,rgba(255,150,60,0) 38%,rgba(255,110,30,.34) 100%)";
    document.body.appendChild(seatVig);
    seatSys.sit = (s) => {
      seatSys.cur = s; seatSys.t = 0; seatSys.from.copy(camera.position); seatSys.stand.copy(P.pos);
      P.vel.set(0, 0, 0); P.pos.set(s.x, s.y, s.z); P.camPitch = P.lookPitch = -0.08; for (const k in keys) keys[k] = false;
    };
    seatSys.standUp = () => {
      if (!seatSys.cur) return;
      P.pos.copy(seatSys.stand); seatSys.cur = null; P.camPitch = P.lookPitch = -0.05; P.vel.set(0, 0, 0); for (const k in keys) keys[k] = false;
    };
    seatSys.applyCamera = (dt) => {
      const s = seatSys.cur;
      let warm = 0;
      if (s) {
        seatSys.t = Math.min(1, seatSys.t + dt / 0.6);
        const e = seatSys.t * seatSys.t * (3 - 2 * seatSys.t);
        let dy = P.yaw - s.yaw; dy = Math.atan2(Math.sin(dy), Math.cos(dy));
        if (seatSys.t < 1) dy *= 1 - Math.min(1, dt * 7); else dy = clamp(dy, -1.9, 1.9);
        P.yaw = s.yaw + dy;
        seatSys.eye.set(s.x - Math.sin(s.yaw) * -0.04, s.y + s.h + 0.74, s.z - Math.cos(s.yaw) * -0.04);
        camera.position.lerpVectors(seatSys.from, seatSys.eye, e);
        for (const fp of firepits) if (Math.abs(fp.pos.y - s.y) < 5 && Math.hypot(fp.pos.x - s.x, fp.pos.z - s.z) < 9) { warm = 1; break; }
      }
      seatVig.style.opacity = String(warm);
    };
    /* ---------- skier-to-skier capsules: shoulder bumps at low closing speed, a tumble for both at high speed ---------- */
    const _wpTmp = new THREE.Vector3();
    const skierCollide = (dt) => {
      if (P.onFoot || P.riding || P.inside || P.crash > 0.1) return;
      const pos = P.pos, vel = P.vel;
      for (const p of people) {
        if (p.trail === undefined || p.mode || p.rider || p.hitT > 0 || p.y < -100) continue;
        const dx = pos.x - p.x, dz = pos.z - p.z; if (Math.abs(dx) > 1.3 || Math.abs(dz) > 1.3 || Math.abs(pos.y - p.y) > 1.7) continue;
        const d = Math.hypot(dx, dz), RR = 0.95; if (d > RR) continue;
        const nx = d > 1e-3 ? dx / d : 1, nz = d > 1e-3 ? dz / d : 0;
        pos.x += nx * (RR - d); pos.z += nz * (RR - d);
        const rvx = vel.x - Math.sin(p.yaw) * p.speed, rvz = vel.z - Math.cos(p.yaw) * p.speed, closing = -(rvx * nx + rvz * nz);
        if (closing < 0.4) continue;
        if (closing > 9) { // head-on or hard side-swipe: both go down, then pop back up
          vel.multiplyScalar(0.3); vel.x += nx * 2; vel.z += nz * 2; P.crash = 1.6; P.shake += 2.2; p.hitT = 3.2;
          for (let k = 0; k < 110; k++) spray("puff", 1.7);
          for (let k = 0; k < 40; k++) emit(p.x + (Math.random() - 0.5) * 0.8, p.y + 0.2, p.z + (Math.random() - 0.5) * 0.8, (Math.random() - 0.5) * 4, 1.2 + Math.random() * 3, (Math.random() - 0.5) * 4, 0.14 + Math.random() * 0.2, 0.8 + Math.random() * 0.8, 0.9);
          popup("COLLISION", "You and another skier went down: watch your line near other skiers", "#ff7b6b");
        } else { // brush past: shoulder bump and recoil
          vel.x += nx * closing * 0.55; vel.z += nz * closing * 0.55; vel.multiplyScalar(0.9); P.shake += Math.min(1, closing * 0.12);
          for (let k = 0; k < 8; k++) spray("puff", 0.5);
        }
      }
    };
    const updateDoors = (dt) => {
      const ease = Math.min(1, dt * 5.5);
      for (const d of doorList) {
        if (Math.abs(d.target - d.t) > 0.001) {
          d.t += (d.target - d.t) * ease; if (Math.abs(d.target - d.t) < 0.002) d.t = d.target;
          const e = d.t * d.t * (3 - 2 * d.t);
          if (d.slide) for (const l of d.leaves) l.g.position.x = l.x0 + (l.k ? 1 : -1) * 0 + (l.k ? 0 : e * (d.w / 2 - 0.04));
          else for (const l of d.leaves) l.g.rotation.y = l.base + l.sg * e * (l.amp || 1.75);
        }
        const open = d.t > 0.5 || d.target > 0.5; // walkable as soon as it has swung clear
        d.col.y0 = d.t > 0.45 ? -1e5 : d.y0; d.col.y1 = d.t > 0.45 ? -1e5 : d.y1;
      }
      for (const sp of steamPots) if (Math.abs(P.pos.y - sp.y) < 4 && Math.hypot(P.pos.x - sp.x, P.pos.z - sp.z) < 30 && Math.random() < dt * 2.2)
        emit(sp.x + (Math.random() - 0.5) * sp.r, sp.y, sp.z + (Math.random() - 0.5) * sp.r, (Math.random() - 0.5) * 0.12, 0.28 + Math.random() * 0.12, (Math.random() - 0.5) * 0.12, 0.2 + Math.random() * 0.16, 1.5 + Math.random(), 0.2, -0.08);
      held.g.visible = !!held.kind && P.onFoot && !P.riding;
      if (held.g.visible) { held.acc += dt; if (held.acc > 0.11) { held.acc = 0; const wp = held.g.children[0].getWorldPosition(_wpTmp); emit(wp.x + (Math.random() - 0.5) * 0.04, wp.y + 0.07, wp.z + (Math.random() - 0.5) * 0.04, (Math.random() - 0.5) * 0.05, 0.22, (Math.random() - 0.5) * 0.05, 0.06 + Math.random() * 0.04, 0.9, 0.2, -0.12); } }
      nearDoor = null; nearStation = null; seatSys.near = null;
      if (held.sip > 0) { held.sip = Math.max(0, held.sip - dt * 1.6); const k = Math.sin(Math.min(1, held.sip) * Math.PI); held.g.position.set(-0.05 * k, 0.16 * k, 0.05 * k); held.g.rotation.x = -0.55 * k; } else if (held.g.rotation.x) { held.g.rotation.x = 0; held.g.position.set(0, 0, 0); }
      if (P.onFoot && !P.riding && !pianoPlay.st.seated && !seatSys.cur) {
        let bd = 1.35; for (const s of SEATS) { if (Math.abs(P.pos.y - s.y) > 1.2) continue; const dd = Math.hypot(s.x - P.pos.x, s.z - P.pos.z); if (dd < bd) { bd = dd; seatSys.near = s; } }
        seatSys.nearD = bd;
      }
      if (P.onFoot && !P.riding && !pianoPlay.st.seated) {
        let bs = 1e9; for (const st of stations) { if (Math.abs(P.pos.y - st.y) > 2.4) continue; const dd = Math.hypot(st.x - P.pos.x, st.z - P.pos.z); if (dd < st.r && dd < bs) { bs = dd; nearStation = st; } }
      }
      if (P.onFoot && !P.riding && !pianoPlay.st.seated) {
        let best = 2.6, px = P.pos.x, pz = P.pos.z;
        for (const d of doorList) {
          if (Math.abs(P.pos.y + 1 - d.center.y - 1) > 2.4) continue;
          const dd = Math.hypot(d.center.x - px, d.center.z - pz); if (dd < best) { best = dd; nearDoor = d; }
        }
        if (nearDoor && seatSys.near && seatSys.nearD < best) nearDoor = null; else if (nearDoor) seatSys.near = null;
        if (nearStation) seatSys.near = null;
      }
      if (seatSys.cur) { doorHint.textContent = "Space / Esc to Stand" + (held.kind ? "  ·  Click to sip / bite" : ""); doorHint.style.display = "block"; }
      else if (seatSys.near) { doorHint.textContent = "Press [E] to Sit"; doorHint.style.display = "block"; }
      else if (nearStation) { doorHint.textContent = held.kind === nearStation.kind && held.variant === nearStation.variant ? "Press [E] to put it back" : "Press [E] to take " + nearStation.text; doorHint.style.display = "block"; }
      else if (nearDoor) { doorHint.textContent = nearDoor.target ? "Press [E] to Close" : "Press [E] to Open"; doorHint.style.display = "block"; }
      else if (held.kind && held.g.visible) { doorHint.textContent = "Press [E] or [X] to set it down  ·  Click to sip / bite"; doorHint.style.display = "block"; }
      else doorHint.style.display = "none";
    };
    const pianoPlay = (() => {
      const st = { seated: false, k: 0, mute: false, octave: 0, sustain: false, midi: "off", midiName: "", held: new Set(), sounding: new Map(), lastViz: 0 };
      let out = null, voices = [];
      const NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"];
      const graph = () => {
        const ctx = audio.ctx;
        if (!ctx) return null;
        if (!out) {
          out = ctx.createGain(); out.gain.value = 0.9;
          const comp = ctx.createDynamicsCompressor(); comp.threshold.value = -14; comp.ratio.value = 3;
          const conv = ctx.createConvolver(), len = Math.floor(ctx.sampleRate * 2.4), ir = ctx.createBuffer(2, len, ctx.sampleRate);
          for (let c = 0; c < 2; c++) { const d = ir.getChannelData(c); for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, 3.2) * (i < 300 ? i / 300 : 1); }
          conv.buffer = ir; const wet = ctx.createGain(); wet.gain.value = 0.22;
          out.connect(comp); out.connect(conv); conv.connect(wet); wet.connect(comp); comp.connect(ctx.destination);
        }
        return ctx;
      };
      let noiseBuf = null;
      const voiceOn = (m, vel, gmul = 1) => {
        const ctx = graph(); if (!ctx || st.mute) return;
        const t = ctx.currentTime, f0 = 440 * Math.pow(2, (m - 69) / 12), v = vel / 127, peak = Math.pow(v, 1.5) * 0.3 * (m < 40 ? 1.25 : 1) * gmul;
        const tau = clamp(3.8 - (m - 21) * 0.038, 0.35, 3.8) * (0.8 + 0.4 * v); // long, singing bass; short, bright treble
        const g = ctx.createGain(); g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(peak, t + 0.004); g.gain.setTargetAtTime(peak * 0.35, t + 0.004, 0.12); g.gain.setTargetAtTime(0, t + 0.2, tau);
        const lp = ctx.createBiquadFilter(); lp.type = "lowpass"; lp.Q.value = 0.4;
        const fc = Math.min(16000, f0 * (3 + 9 * v) + 300); lp.frequency.setValueAtTime(fc, t); lp.frequency.setTargetAtTime(Math.max(f0 * 1.6, 500), t + 0.02, 0.5 + tau * 0.2);
        const oscs = [];
        for (const [type, mult, amp, det] of [["triangle", 1, 1, 0], ["sine", 1, 0.5, 0.35], ["sine", 2.003, 0.38, -0.3], ["sine", 3.012, 0.16, 0.2], ["sine", 4.03, 0.08, 0], ["sawtooth", 1, 0.035 * v, 0.6]]) {
          if (f0 * mult > 18000) continue;
          const o = ctx.createOscillator(), og = ctx.createGain(); o.type = type; o.frequency.value = f0 * mult; o.detune.value = det; og.gain.value = amp;
          o.connect(og).connect(lp); o.start(t); oscs.push(o);
        }
        if (!noiseBuf) { noiseBuf = ctx.createBuffer(1, 2048, ctx.sampleRate); const d = noiseBuf.getChannelData(0); for (let i = 0; i < 2048; i++) d[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / 2048, 6); }
        const hn = ctx.createBufferSource(), hg = ctx.createGain(), hf = ctx.createBiquadFilter(); hn.buffer = noiseBuf; hf.type = "bandpass"; hf.frequency.value = Math.min(9000, f0 * 4); hg.gain.value = 0.12 * v; hn.connect(hf).connect(hg).connect(g); hn.start(t);
        lp.connect(g).connect(out);
        const end = t + 0.2 + tau * 6;
        oscs.forEach((o) => o.stop(end));
        const vc = { m, g, oscs, end };
        voices.push(vc);
        if (voices.length > 48) { const old = voices.shift(); release(old, 0.03); }
        const prev = st.sounding.get(m); if (prev) release(prev, 0.05);
        st.sounding.set(m, vc);
      };
      const release = (vc, r = 0.09) => {
        const ctx = audio.ctx; if (!ctx || vc.released) return; vc.released = true;
        const t = ctx.currentTime; vc.g.gain.cancelScheduledValues(t); vc.g.gain.setTargetAtTime(0, t, r);
        vc.oscs.forEach((o) => { try { o.stop(t + r * 8); } catch (e) { /* already stopped */ } });
        voices = voices.filter((x) => x !== vc);
      };
      const noteOn = (m, vel) => {
        if (m < 21 || m > 108) return;
        st.held.add(m); const k = pianoRig && pianoRig.byMidi.get(m); if (k) k.target = 0.6 + 0.4 * (vel / 127);
        voiceOn(m, vel); if (NETHOOK.piano) NETHOOK.piano(1, m, vel);
      };
      const noteOff = (m) => {
        st.held.delete(m); const k = pianoRig && pianoRig.byMidi.get(m); if (k) k.target = 0;
        const vc = st.sounding.get(m); if (vc && !st.sustain) { release(vc); st.sounding.delete(m); }
        if (NETHOOK.piano) NETHOOK.piano(0, m, 0);
      };
      // ---- another player's live performance (multiplayer): its own voice table + sustain pedal, so it never cuts off the local player's notes ----
      const rs = { sounding: new Map(), held: new Set(), sustain: false };
      const remoteOn = (m, vel, gain) => {
        if (m < 21 || m > 108) return; const k = pianoRig && pianoRig.byMidi.get(m); if (k) k.target = 0.6 + 0.4 * (vel / 127);
        rs.held.add(m); if (gain < 0.02) return;
        const mine = st.sounding.get(m); voiceOn(m, vel, gain); const vc = st.sounding.get(m);
        if (vc !== mine) { if (mine && !mine.released) st.sounding.set(m, mine); else st.sounding.delete(m); }
        const old = rs.sounding.get(m); if (old && old !== vc) release(old, 0.05); if (vc && vc !== mine) rs.sounding.set(m, vc);
      };
      const remoteOff = (m) => {
        rs.held.delete(m); const k = pianoRig && pianoRig.byMidi.get(m); if (k && !st.held.has(m)) k.target = 0;
        const vc = rs.sounding.get(m); if (vc && !rs.sustain) { release(vc); rs.sounding.delete(m); }
      };
      const remoteSus = (on) => { rs.sustain = on; if (pianoRig) pianoRig.sustain = on || st.sustain; if (!on) for (const [m, vc] of rs.sounding) if (!rs.held.has(m)) { release(vc, 0.12); rs.sounding.delete(m); } };
      const remoteAllOff = () => { for (const m of [...rs.held]) remoteOff(m); remoteSus(false); };
      const setSustain = (on) => {
        if (NETHOOK.piano && on !== st.sustain) NETHOOK.piano(2, on ? 1 : 0, 0);
        st.sustain = on;
        if (!on) for (const [m, vc] of st.sounding) if (!st.held.has(m)) { release(vc, 0.12); st.sounding.delete(m); }
      };
      // ---- Web MIDI ----
      const onMidi = (e) => {
        const [s0, d1, d2] = e.data, cmd = s0 & 0xf0;
        if (cmd === 0x90 && d2 > 0) noteOn(d1, d2);
        else if (cmd === 0x80 || (cmd === 0x90 && d2 === 0)) noteOff(d1);
        else if (cmd === 0xb0 && d1 === 64) setSustain(d2 >= 64);
      };
      const bindInputs = (acc) => {
        const names = [];
        acc.inputs.forEach((inp) => { inp.onmidimessage = onMidi; names.push(inp.name || "MIDI device"); });
        const clav = names.find((n) => /clavinova|clp|yamaha/i.test(n));
        st.midi = names.length ? "on" : "none"; st.midiName = clav || names[0] || "";
      };
      const connectMidi = () => {
        if (st.midi === "on" || st.midi === "asking") return;
        if (!navigator.requestMIDIAccess) { st.midi = "unsupported"; return; }
        st.midi = "asking";
        navigator.requestMIDIAccess({ sysex: false }).then((acc) => { bindInputs(acc); acc.onstatechange = () => bindInputs(acc); }, () => { st.midi = "blocked"; });
      };
      // ---- computer keyboard: A S D F G H J K L ; ' / = C…G, W E T Y U O P = sharps, Space = sustain, Z / X = octave ----
      const MAP = { KeyA: 0, KeyW: 1, KeyS: 2, KeyE: 3, KeyD: 4, KeyF: 5, KeyT: 6, KeyG: 7, KeyY: 8, KeyH: 9, KeyU: 10, KeyJ: 11, KeyK: 12, KeyO: 13, KeyL: 14, KeyP: 15, Semicolon: 16, Quote: 17, Slash: 19 };
      const down = new Map();
      const key = (e, isDown) => {
        if (e.code === "Escape") { if (isDown) stand(); return true; }
        if (e.code === "Space") { if (!e.repeat) setSustain(isDown); return true; }
        if (isDown && !e.repeat && e.code === "KeyZ") { st.octave = Math.max(-3, st.octave - 1); return true; }
        if (isDown && !e.repeat && e.code === "KeyX") { st.octave = Math.min(3, st.octave + 1); return true; }
        if (e.code in MAP) {
          if (isDown && !e.repeat) { const m = 60 + 12 * st.octave + MAP[e.code]; down.set(e.code, m); noteOn(m, e.shiftKey ? 118 : 92); }
          else if (!isDown && down.has(e.code)) { noteOff(down.get(e.code)); down.delete(e.code); }
          return true;
        }
        return ["KeyQ", "KeyR", "KeyI", "KeyC", "KeyV", "KeyB", "KeyN", "KeyM", "KeyF", "KeyT", "ShiftLeft", "ShiftRight"].includes(e.code);
      };
      const near = () => !!pianoRig && P.onFoot && !st.seated && Math.hypot(P.pos.x - pianoRig.seat.x, P.pos.z - pianoRig.seat.z) < 2.2 && Math.abs(P.pos.y - pianoRig.seat.y) < 1;
      const sit = () => { if (!pianoRig) return; st.seated = true; P.vel.set(0, 0, 0); if (document.pointerLockElement) document.exitPointerLock(); connectMidi(); for (const k in keys) keys[k] = false; };
      const stand = () => {
        if (!st.seated) return; st.seated = false;
        for (const m of [...st.held]) noteOff(m); down.clear(); setSustain(false);
        P.pos.set(pianoRig.approach.x, pianoRig.seat.y, pianoRig.approach.z); P.yaw = pianoRig.yaw; P.lookPitch = P.camPitch = -0.1;
      };
      const seatPos = new THREE.Vector3(), seatQ = new THREE.Quaternion(), eul = new THREE.Euler(0, 0, 0, "YXZ");
      const update = (dt) => {
        st.k = damp(st.k, st.seated ? 1 : 0, 5, dt);
        if (!pianoRig) return;
        let dirtyW = false, dirtyB = false;
        for (const k of pianoRig.keys88) {
          if (k.depth === k.target) continue;
          k.depth = damp(k.depth, k.target, k.target > k.depth ? 55 : 20, dt);
          if (Math.abs(k.depth - k.target) < 0.004) k.depth = k.target;
          pianoRig.placeKey(k); if (k.black) dirtyB = true; else dirtyW = true;
        }
        if (dirtyW) pianoRig.whiteIM.instanceMatrix.needsUpdate = true;
        if (dirtyB) pianoRig.blackIM.instanceMatrix.needsUpdate = true;
        pianoRig.pedals[2].rotation.x = damp(pianoRig.pedals[2].rotation.x, st.sustain ? 0.2 : 0, 18, dt);
      };
      const applyCamera = () => { // blend the view onto the bench, looking down the keys toward the fire + mountain windows
        if (!pianoRig || st.k < 0.001) return;
        seatPos.set(0, 1.24, 0.9).applyMatrix4(pianoRig.g.matrixWorld);
        eul.set(-0.42, pianoRig.yaw, 0); seatQ.setFromEuler(eul);
        camera.position.lerp(seatPos, st.k); camera.quaternion.slerp(seatQ, st.k);
      };
      const chordName = () => {
        const notes = [...st.held].sort((a, b) => a - b);
        if (!notes.length) return "";
        if (notes.length === 1) return NAMES[notes[0] % 12] + (Math.floor(notes[0] / 12) - 1);
        const pcs = [...new Set(notes.map((n) => n % 12))];
        const T = [["", [0, 4, 7]], ["m", [0, 3, 7]], ["dim", [0, 3, 6]], ["aug", [0, 4, 8]], ["sus2", [0, 2, 7]], ["sus4", [0, 5, 7]], ["7", [0, 4, 7, 10]], ["maj7", [0, 4, 7, 11]], ["m7", [0, 3, 7, 10]], ["m7♭5", [0, 3, 6, 10]], ["dim7", [0, 3, 6, 9]], ["6", [0, 4, 7, 9]], ["m6", [0, 3, 7, 9]], ["add9", [0, 2, 4, 7]], ["9", [0, 2, 4, 7, 10]], ["maj9", [0, 2, 4, 7, 11]], ["m9", [0, 2, 3, 7, 10]], ["5", [0, 7]]];
        const bass = notes[0] % 12;
        for (const root of [bass, ...pcs.filter((p) => p !== bass)]) {
          const iv = pcs.map((p) => (p - root + 12) % 12).sort((a, b) => a - b).join(",");
          const hit = T.find(([, set]) => set.join(",") === iv);
          if (hit) return NAMES[root] + hit[0] + (root !== bass ? "/" + NAMES[bass] : "");
        }
        return notes.map((n) => NAMES[n % 12]).join(" · ");
      };
      return { st, key, near, sit, stand, update, applyCamera, chordName, connectMidi, noteOn, noteOff, remoteOn, remoteOff, remoteSus, remoteAllOff, toggleMute: () => { st.mute = !st.mute; if (st.mute) { for (const vc of [...voices]) release(vc, 0.05); st.sounding.clear(); } return st.mute; } };
    })();

    /* ---------- HUD ---------- */
    let hudT = 0;
    const drawPianoViz = () => {
      const ui = pianoUiRef.current, st = pianoPlay.st;
      if (!ui) return;
      const show = st.k > 0.5;
      ui.style.opacity = show ? "1" : "0"; ui.style.pointerEvents = show ? "auto" : "none";
      if (!show && !st.held.size) return;
      const mb = midiRef.current;
      if (mb) {
        const txt = { on: `● MIDI Connected · ${st.midiName}`, none: "MIDI ready · no device found — plug in your Clavinova", asking: "Connecting to MIDI…", blocked: "MIDI blocked by this viewer — open the page directly in Chrome", unsupported: "This browser has no Web MIDI", off: "Connect MIDI" }[st.midi];
        if (mb.textContent !== txt) mb.textContent = txt;
        mb.style.color = st.midi === "on" ? "#7dffa6" : "#ffd27a";
      }
      if (muteRef.current) { const t = st.mute ? "🔇 In-game piano muted" : "🔊 In-game piano on"; if (muteRef.current.textContent !== t) muteRef.current.textContent = t; }
      if (chordRef.current) { const c = pianoPlay.chordName(); if (chordRef.current.textContent !== c) chordRef.current.textContent = c || "\u00a0"; }
      const cv2 = vizRef.current; if (!cv2) return;
      const g = cv2.getContext("2d"), Wc = cv2.width, Hc = cv2.height, ww = Wc / 52;
      g.clearRect(0, 0, Wc, Hc);
      const isB = (m) => [1, 3, 6, 8, 10].includes(m % 12);
      let wi = 0; const xs = {};
      for (let m = 21; m <= 108; m++) if (!isB(m)) { xs[m] = wi * ww; wi++; }
      for (let m = 21; m <= 108; m++) if (!isB(m)) { const on = st.held.has(m); g.fillStyle = on ? "#ffb84a" : st.sounding.has(m) ? "#ffe2b0" : "#f4f1ea"; g.fillRect(xs[m] + 0.5, 0, ww - 1, Hc); if (m % 12 === 0) { g.fillStyle = "#8a8a8a"; g.font = "9px sans-serif"; g.fillText("C" + (m / 12 - 1), xs[m] + 2, Hc - 4); } }
      for (let m = 21; m <= 108; m++) if (isB(m)) { const on = st.held.has(m); g.fillStyle = on ? "#ff8a1a" : st.sounding.has(m) ? "#7a5a30" : "#111"; g.fillRect(xs[m - 1] + ww * 0.68, 0, ww * 0.64, Hc * 0.6); }
      const lo = 60 + 12 * st.octave; g.fillStyle = "rgba(90,170,255,0.9)"; g.fillRect(xs[lo] ?? 0, Hc - 3, ((xs[lo + 19] ?? 0) - (xs[lo] ?? 0)) + ww, 3);
    };
    const updateHUD = (dt) => {
      drawPianoViz();
      const pe = trickRef.current;
      if (pe) {
        const age = elapsed - popT;
        pe.style.opacity = age < 2.4 ? String(clamp(age * 8, 0, 1) * clamp((2.4 - age) / 0.5, 0, 1)) : "0";
        pe.style.transform = `translateX(-50%) scale(${1 + Math.max(0, 0.2 - age)})`;
      }
      const pr = promptRef.current;
      if (pr) {
        const nearP = pianoPlay.near(), seated = pianoPlay.st.seated, nl = liftSys.nearLoad();
        pr.textContent = seated ? "Esc stand up  ·  A S D F G H J K L ; ' /  +  W E T Y U O P  ·  Space sustain  ·  Z / X octave" : nearP ? "Press [E] to Sit & Play Piano" : nl ? `Press [E] to ride the ${nl.D.name}` : "";
        pr.style.opacity = nearP || seated || nl ? "1" : "0";
        pr.style.bottom = seated ? "112px" : "44px";
      }
      const le = liveRef.current;
      if (le) {
        const deg = Math.round((Math.abs(P.spin) * 180) / Math.PI / 10) * 10, fl = Math.abs(P.flip) / (Math.PI * 2);
        const bits = [];
        if (deg >= 90) bits.push(`${deg}°`);
        if (fl > 0.25) bits.push(`${fl.toFixed(1)} ${P.flip > 0 ? "back" : "front"}flip`);
        if (P.grab) bits.push(P.grab);
        le.textContent = bits.join(" · ");
        le.style.opacity = P.airborne && bits.length ? "0.9" : "0";
      }
      hudT += dt;
      if (hudT < 0.1) return;
      hudT = 0;
      if (scoreRef.current) scoreRef.current.textContent = P.score.toLocaleString();
      if (modeRef.current) modeRef.current.style.display = P.onFoot ? "block" : "none";
      if (speedRef.current) speedRef.current.textContent = Math.round(P.vel.length() * 2.23694);
      ctl.zoneT = (ctl.zoneT || 0) + 0.1; if (ctl.zoneT >= 0.4 || !ctl.zone) { ctl.zoneT = 0; ctl.zone = zoneAt(P.pos.x, P.pos.z); }
      if (liftBtnRef.current) { const v = P.riding ? "block" : "none"; if (liftBtnRef.current.style.display !== v) liftBtnRef.current.style.display = v; }
      if (elevRef.current) elevRef.current.textContent = Math.round(elevFt(P.inside && insideState ? insideState.door.trig.y : P.pos.y)).toLocaleString();
      if (zoneRef.current) zoneRef.current.textContent = ctl.zone;
      if (fpsRef.current) fpsRef.current.textContent = Math.round(ctl.fps);
      if (gfxRef.current) gfxRef.current.textContent = Math.round(ctl.fps) + " FPS · " + ctl.calls + " draw calls · " + (ctl.tris / 1000).toFixed(0) + "k tris";
      syncNet();
      if (vertRef.current) vertRef.current.textContent = Math.max(0, Math.round((SUMMIT_Y - (P.inside && insideState ? insideState.door.trig.y : P.pos.y)) * 3.28084)).toLocaleString();
    };

    /* ---------- loop / resize / api ---------- */
    let running = false;
    applyEnv(0, 0);
    apiRef.current = {
      piano: pianoPlay,
      reset: () => { reset(); },
      teleport, teleportRun, teleportXZ,
      seatInfo: () => ({ n: SEATS.length, cur: !!seatSys.cur, near: !!seatSys.near, seats: SEATS }),
      start: () => { initAudio(); running = true; tick(); },
      beamInfo: () => ({ wins: beamWins.length, sides: beamWins.reduce((a, w) => { a[w.side] = (a[w.side] || 0) + 1; return a; }, {}), vis: beamPool.filter((b) => b.mesh.visible).length, indoor: P.indoor, day: ENV.day }),
      crowdSim: (sec) => { for (let k = 0; k < sec * 20; k++) crowd.update(0.05, elapsed + k * 0.05); },
      plazaTest: () => { let n = 0; for (const p of people) if (p.fin && p.trail !== undefined) { p.zz = 879.5; n++; } return n; },
      liftTest: { fx: () => ({ vents: VENTS.map((v) => [+v.x.toFixed(1), +v.y.toFixed(1), +v.z.toFixed(1)]), boards: BOARDS.out.map((b) => [b.title, +b.G.position.x.toFixed(1), +b.G.position.y.toFixed(1), +b.G.position.z.toFixed(1), +b.G.rotation.y.toFixed(2)]), gear: GEAR.map(([k, g]) => [k, +g.x.toFixed(1), +g.y.toFixed(2), +g.z.toFixed(1)]), cats: CATS.list.map((c) => [c.G.visible, +c.G.position.x.toFixed(0), +c.G.position.z.toFixed(0)]), photo: PHOTO.on }),
        look: (x, y, z, tx, ty, tz) => { P.onFoot = true; P.riding = null; P.vel.set(0, 0, 0); P.pos.set(x, y, z); P.yaw = Math.atan2(-(tx - x), -(tz - z)); P.lookPitch = P.camPitch = Math.atan2(ty - y - 1.7, Math.hypot(tx - x, tz - z)); },
        trkDemo: (x, z, len = 70) => { // carve a synthetic S-turn line down from (x, z) to check the track ribbons
          const y0 = sampleHeight(x, z); let px = x, pz = z; TRK.drop("demo");
          for (let d = 0; d <= len; d += 0.33) { const nx = x + Math.sin(d * 0.12) * 6, nz = z + d, dx = nx - px, dz = nz - pz, L = Math.hypot(dx, dz) || 1; TRK.feed("demo", nx, sampleHeight(nx, nz), nz, dx / L, dz / L, 1, 0.8, 0, true); px = nx; pz = nz; }
          return y0;
        },
        audit: () => { const r = { ...ctl.audit }; delete r.below; return r; },
        cpd: (fl, lx, lz) => { const w = COMPOUND.fr[fl].world(lx, 0, lz); return [w.x, w.y, w.z]; },
        cpdCam: (fl, lx, lz, tx, tz, pitch = -0.05) => { const a = COMPOUND.fr[fl].world(lx, 0, lz), b = COMPOUND.fr[fl].world(tx, 0, tz); P.onFoot = true; P.riding = null; P.vel.set(0, 0, 0); P.pos.set(a.x, a.y + 0.05, a.z); P.yaw = Math.atan2(-(b.x - a.x), -(b.z - a.z)); P.lookPitch = P.camPitch = pitch; return [a.x, a.y, a.z]; },
        trkInfo: () => { const g = TRK.mesh.geometry, p = g.attributes.position.array, c = g.attributes.color.array, bb = g.attributes.aBirth.array; let nz = 0, first = -1; for (let i = 0; i < p.length; i += 12) if (p[i] || p[i + 2]) { nz++; if (first < 0) first = i / 12; } return { nz, first, p: first >= 0 ? Array.from(p.slice(first * 12, first * 12 + 12)).map((v) => +v.toFixed(2)) : null, c: first >= 0 ? Array.from(c.slice(first * 16, first * 16 + 4)) : null, b: first >= 0 ? bb[first * 4] : null, now: TRK.uNow.value, inScene: TRK.mesh.parent === scene, vis: TRK.mesh.visible, layers: TRK.mesh.layers.mask, prog: !!renderer.properties.get(TRK.mesh.material).currentProgram }; },
        bathN: () => BATHS.length, bathCam: (i, lx, lz, tx, tz, eye = 1.6, pitch = -0.08) => { // stand in bathroom i at local (lx, lz) looking toward (tx, tz)
          const B = BATHS[i]; if (!B) return null; const a = B.F.world(B.X(lx), 0, lz), b = B.F.world(B.X(tx), 0, tz);
          P.onFoot = true; P.riding = null; P.vel.set(0, 0, 0); P.airborne = false; P.pos.set(a.x, a.y + 0.05, a.z); P.yaw = Math.atan2(-(b.x - a.x), -(b.z - a.z)); P.lookPitch = pitch; P.camPitch = pitch; return [a.x, a.y, a.z];
        }, alp: () => ALP, zfix: () => ctl.zfix, h: (x, z) => sampleHeight(x, z), modes: () => liftSys.lifts.map((l) => [l.D.name, l.plaza && l.plaza.mode, l.plaza && Math.round(l.plaza.flank * 10) / 10]), lf: (i) => { const l = liftSys.lifts[i]; return [l.A.x, l.A.y, l.A.z, l.B.x, l.B.y, l.B.z, l.u.x, l.u.z, l.lat.x, l.lat.z, l.g, l.L, l.unloadD, l.D.hb]; }, board: (i) => { const l = liftSys.lifts[i]; liftSys.board(l); return [l.D.name, l.loadPt.x, l.loadPt.z, l.unloadD]; }, rideAt: (dOff) => { const r = P.riding; if (!r) return null; r.c.d = r.l.unloadD + dOff; return r.c.d; }, state: () => { const r = P.riding; return r ? { cg: sampleHeight(r.c.pos.x, r.c.pos.z), By: r.l.B.y, cpos: [r.c.pos.x, r.c.pos.y, r.c.pos.z], cam: [camera.position.x, camera.position.y, camera.position.z, camera.rotation.x, camera.rotation.y], pp: [P.pos.x, P.pos.y, P.pos.z], ex: (() => { const e = liftSys.exitInfo(r.l); return [e.pnt.x, e.pnt.y, e.pnt.z, e.gx, e.gz]; })(), d: r.c.d, ud: r.l.unloadD, un: r.un ? { ...r.un } : null, bubble: r.c.bubble } : null; }, info: () => liftSys.lifts.map((l) => [l.D.name, l.loadPt.x, l.loadPt.z, l.plaza ? l.plaza.f.rot : null]) },
      riderInfo: () => { const r = people.filter((p) => p.rider); return { n: r.length, seated: r.filter((p) => p.rider.st === 1).length, off: r.filter((p) => p.rider.st === 2).length, plaza: people.filter((p) => p.mode).map((p) => p.mode).join(',') }; },
      plazaDump: () => people.filter((p) => p.mode).slice(0, 3).map((p) => ({ m: p.mode, mt: p.mt, x: p.x, z: p.z, rx: p.rx, rz: p.rz, y: p.y, pose: p.pose })),
      riderSample: () => people.filter((p) => p.rider && p.rider.st === 1).slice(0, 6).map((p) => ({ lift: p.rider.l.D.name, rel: [p.x - p.rider.c.pos.x, p.y - p.rider.c.pos.y, p.z - p.rider.c.pos.z].map((v) => +v.toFixed(2)), hip: +(p.y + p.hipH - p.rider.c.pos.y).toFixed(2), ground: +(p.y - sampleHeight(p.x, p.z)).toFixed(1), d: +p.rider.c.d.toFixed(0), L: +p.rider.l.L.toFixed(0), ld: +p.rider.l.loadD.toFixed(0), ud: +p.rider.l.unloadD.toFixed(0) })),
      setTod: (v) => applyEnv(v, ENV.wx), setWeather: (v) => applyEnv(ENV.tod, v),
      setAdaptive: (v) => { ADAPT.on = !!v; if (!v && ADAPT.cur !== ADAPT.ceil) { ADAPT.cur = ADAPT.ceil; renderer.setPixelRatio(ADAPT.cur); resize(); } }, adaptInfo: () => ({ on: ADAPT.on, cur: ADAPT.cur, ceil: ADAPT.ceil, ref: ADAPT.refMs }),
      setQuality: (t) => setQuality(t), setFpsCap: (n) => { ctl.capMs = n > 0 ? 1000 / n : 0; }, setSpeedMode: (m) => { SPD.d = SPD_MODES[m] || SPD_MODES.real; },
      setPaused: (v) => { ctl.paused = v; if (v) { Object.keys(keys).forEach((k) => (keys[k] = false)); if (document.pointerLockElement) document.exitPointerLock(); } },
      toggleBindings: () => setKey({ code: "KeyT", repeat: false, preventDefault() {} }, true),
      toggleClimb: () => { keys.climb = !keys.climb; return keys.climb; }, toggleFree: () => toggleFree(), skipLift: () => liftSys.skipToTop(),
      getState: () => net.local, get net() { return net; },
      mapData: () => ({ sampleHeight, elevFt, lodges: LODGES, patrol: patrolSpot, summitY: SUMMIT_Y, pianoPos: pianoRig ? pianoRig.g.position : null, restPos: RESTLOT ? { x: RESTLOT.cx, z: RESTLOT.cz - RESTLOT.hz - 4 } : null, shopPos: SHOPLOT ? { x: SHOPLOT.cx - SHOPLOT.hz - 3, z: SHOPLOT.cz } : null, pos: P.pos, yaw: P.yaw }),
      perfFrame: () => { // draw calls / triangles for ONE full frame (shadow + scene + post), counted across every pass
        renderer.info.autoReset = false; renderer.info.reset(); SH.force = true; updateWorld(0.016); const t0 = performance.now();
        if (ctl.post > 0 && POST.c) POST.c.render(0.016); else renderer.render(scene, camera);
        const r = { calls: renderer.info.render.calls, tris: renderer.info.render.triangles, ms: Math.round(performance.now() - t0), prog: renderer.info.programs ? renderer.info.programs.length : 0, tex: renderer.info.memory.textures, geo: renderer.info.memory.geometries }; renderer.info.autoReset = true; return r;
      },
      perfPass: () => { // main colour pass vs shadow pass, and what is actually in view
        const out = {}; TLOD.last.set(1e9, 0, 0); TLOD.pending = false; for (let k = 0; k < 600; k++) lodTick(P.pos); // finish a whole LOD sweep first
        out.lod = TLOD.cells.reduce((a, c) => { for (let k = 0; k < 4; k++) a[k] += c.ims[k].count; return a; }, [0, 0, 0, 0]); out.far = FARCULL.filter((f) => !f.im.visible).length + "/" + FARCULL.length; out.cells = TLOD.cells.length; out.auto = ctl.autoCull;
        renderer.info.autoReset = false;
        renderer.shadowMap.needsUpdate = false; renderer.info.reset(); renderer.render(scene, camera); out.main = [renderer.info.render.calls, renderer.info.render.triangles];
        renderer.info.reset(); renderer.shadowMap.needsUpdate = true; renderer.render(scene, camera); out.mainPlusShadow = [renderer.info.render.calls, renderer.info.render.triangles]; // (shadow pass = the difference)
        const fr = new THREE.Frustum(), pm = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse); fr.setFromProjectionMatrix(pm);
        const bs = new THREE.Sphere(), cls = { mesh: 0, meshTris: 0, inst: 0, instN: 0, instTris: 0, points: 0, sprites: 0, byMat: new Map() };
        scene.traverseVisible((m) => {
          if (m.isPoints) { cls.points++; return; } if (m.isSprite) { cls.sprites++; return; } if (!m.isMesh) return;
          const g = m.geometry; if (!g) return;
          if (m.frustumCulled) { if (!g.boundingSphere) g.computeBoundingSphere(); bs.copy(m.isInstancedMesh && m.boundingSphere ? m.boundingSphere : g.boundingSphere).applyMatrix4(m.matrixWorld); if (!fr.intersectsSphere(bs)) return; }
          const t = (g.index ? g.index.count : g.attributes.position.count) / 3;
          if (m.isInstancedMesh) { if (!m.count) return; cls.inst++; cls.instN += m.count; cls.instTris += t * m.count; } else { cls.mesh++; cls.meshTris += t; }
          const mat = Array.isArray(m.material) ? m.material[0] : m.material; const k = mat.uuid; const e = cls.byMat.get(k) || { n: 0, nm: mat.name || mat.type, c: m.isInstancedMesh ? 1 : 0, t: 0, inst: 0, gt: Math.round(t), col: mat.color ? mat.color.getHexString() : (mat.vertexColors ? "vc" : "?") }; e.inst += m.isInstancedMesh ? m.count : 0; e.n++; e.t += t * (m.isInstancedMesh ? m.count : 1); cls.byMat.set(k, e);
        });
        out.view = { mesh: cls.mesh, meshTris: Math.round(cls.meshTris), instMeshes: cls.inst, instInstances: cls.instN, instTris: Math.round(cls.instTris), points: cls.points, sprites: cls.sprites, topMat: [...cls.byMat.values()].sort((a, b) => b.t - a.t).slice(0, 12).map((e) => [e.nm, e.n, e.c, Math.round(e.t), e.inst, e.gt, e.col]) };
        renderer.info.autoReset = true; return out;
      },
      perfMeshes: () => { // what are the many non-instanced meshes? grouped by geometry / colour / nearest named ancestor
        const fr = new THREE.Frustum(), pm = new THREE.Matrix4().multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse); fr.setFromProjectionMatrix(pm);
        const bs = new THREE.Sphere(), g = new Map(); let tot = 0;
        scene.traverseVisible((m) => {
          if (!m.isMesh || m.isInstancedMesh) return; const ge = m.geometry; if (!ge.boundingSphere) ge.computeBoundingSphere(); bs.copy(ge.boundingSphere).applyMatrix4(m.matrixWorld); if (!fr.intersectsSphere(bs)) return; tot++;
          let a = m.parent, nm = ""; for (let k = 0; k < 4 && a && !nm; k++, a = a.parent) nm = a.name || (a.userData && a.userData.name) || "";
          const mat = Array.isArray(m.material) ? m.material[0] : m.material; const key = ge.type + "|" + (mat.color ? mat.color.getHexString() : "-") + "|" + (nm || (m.parent === scene ? "<scene>" : "<grp>")) + "|" + (m.castShadow ? "C" : "-") + (mat.transparent ? "T" : "-");
          const e = g.get(key) || { n: 0, tris: 0, r: 0 }; e.n++; e.tris += (ge.index ? ge.index.count : ge.attributes.position.count) / 3; e.r = Math.max(e.r, bs.radius); g.set(key, e);
        });
        return { total: tot, groups: g.size, top: [...g.entries()].sort((a, b) => b[1].n - a[1].n).slice(0, 22).map(([k, e]) => [k, e.n, Math.round(e.tris), +e.r.toFixed(1)]) };
      },
      perfShadow: () => { // which shadow casters actually fall inside the sun's shadow frustum right now, and how many triangles they cost
        renderer.shadowMap.needsUpdate = true; renderer.render(scene, camera);
        const sc2 = sun.shadow.camera, fr = new THREE.Frustum(), pm = new THREE.Matrix4().multiplyMatrices(sc2.projectionMatrix, sc2.matrixWorldInverse); fr.setFromProjectionMatrix(pm);
        const bs = new THREE.Sphere(), g = new Map(); let tot = 0, calls = 0;
        scene.traverseVisible((m) => {
          if (!m.isMesh || !m.castShadow) return; const ge = m.geometry; if (!ge.boundingSphere) ge.computeBoundingSphere();
          bs.copy(m.isInstancedMesh && m.boundingSphere ? m.boundingSphere : ge.boundingSphere).applyMatrix4(m.matrixWorld); if (m.frustumCulled && !fr.intersectsSphere(bs)) return;
          const t = (ge.index ? ge.index.count : ge.attributes.position.count) / 3 * (m.isInstancedMesh ? m.count : 1); if (!t) return; tot += t; calls++;
          const key = ge.type + (m.isInstancedMesh ? "|inst x" + m.count + " @" + Math.round((ge.index ? ge.index.count : ge.attributes.position.count) / 3) : "|r" + Math.round(bs.radius)); const e = g.get(key) || { n: 0, t: 0 }; e.n++; e.t += t; g.set(key, e);
        });
        return { tris: Math.round(tot), calls, top: [...g.entries()].sort((a, b) => b[1].t - a[1].t).slice(0, 10).map(([k, e]) => [k, e.n, Math.round(e.t)]) };
      },
      perfScan: () => { // read-only scene census used for profiling
        const o = { meshes: 0, inst: 0, instCount: 0, instNoCull: 0, instNoCullCount: 0, casters: 0, casterInst: 0, byMat: new Map(), lights: 0, shadowLights: 0, points: 0 };
        scene.traverse((m) => {
          if (m.isLight) { o.lights++; if (m.castShadow) o.shadowLights++; if (m.isPointLight) o.points++; }
          if (!(m.isMesh || m.isPoints || m.isLine)) return;
          o.meshes++; if (m.castShadow) o.casters++;
          if (m.isInstancedMesh) { o.inst++; o.instCount += m.count; if (m.castShadow) o.casterInst += m.count; if (!m.frustumCulled) { o.instNoCull++; o.instNoCullCount += m.count; } }
          const mat = Array.isArray(m.material) ? m.material[0] : m.material; if (!mat) return;
          const e = o.byMat.get(mat.uuid) || { name: mat.name || mat.type, n: 0, inst: 0, tris: 0 }; e.n++; if (m.isInstancedMesh) e.inst += m.count;
          const g = m.geometry; if (g) e.tris += (g.index ? g.index.count : g.attributes.position ? g.attributes.position.count : 0) / 3 * (m.isInstancedMesh ? m.count : 1); o.byMat.set(mat.uuid, e);
        });
        const top = [...o.byMat.values()].sort((a, b) => b.n - a.n).slice(0, 14);
        const topT = [...o.byMat.values()].sort((a, b) => b.tris - a.tris).slice(0, 8).map((e) => [e.name, e.n, e.inst, Math.round(e.tris)]);
        return { meshes: o.meshes, inst: o.inst, instCount: o.instCount, instNoCull: o.instNoCull, instNoCullCount: o.instNoCullCount, casters: o.casters, casterInst: o.casterInst, lights: o.lights, shadowLights: o.shadowLights, points: o.points, mats: o.byMat.size, top: top.map((e) => [e.name, e.n, e.inst]), topTris: topT, calls: ctl.calls, tris: ctl.tris, fps: ctl.fps, pr: renderer.getPixelRatio(), tier: ctl.tier };
      },
      sampleHeight,
    };
    window.__alpine = apiRef.current; // multiplayer-ready hooks: getState(), net.subs, net.midi
    const resize = () => {
      const w = mount.clientWidth, h = mount.clientHeight;
      if (!w || !h) return;
      renderer.setSize(w, h);
      if (POST.c) { POST.c.setPixelRatio(renderer.getPixelRatio()); POST.c.setSize(w, h); }
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      pMat.uniforms.uScale.value = (h * renderer.getPixelRatio()) / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
    };
    /* ---------- render controls: quality tier, FPS cap, pause, multiplayer-ready player state ---------- */
    const ctl = { capMs: 0, fps: 0, calls: 0, tris: 0, paused: false, tier: "ultra", post: 0 };
    const ADAPT = { on: true, ceil: 1, floor: 0.5, cur: 1, lock: 0, good: 0, acc: 0, n: 0, refMs: 16.7, wmin: 99, coolT: 0, startT: 0, block: 0, lastDown: 0, hi: 9, up: false }; // adaptive resolution controller (see loop)
    const TIERS = { low: { pr: 1.0, shadow: 1024, beams: 0.35, post: 0 }, medium: { pr: 1.5, shadow: 2048, beams: 0.6, post: 1 }, high: { pr: 1.5, shadow: 2048, beams: 0.85, post: 2 }, ultra: { pr: 2.5, shadow: 3072, beams: 1, post: 3 } }; // pixel-ratio caps: 1.0 Low, 1.5 Medium/High, native only on Ultra
    /* ---------- cinema post stack: RenderPass -> contact AO -> bloom -> SMAA -> OutputPass (ACES), wired to the quality tiers ---------- */
    // The world uses a logarithmic depth buffer, so the AO pass decodes that depth itself: view distance w = (far + 1)^depth - 1
    const AO_SHADER = {
      uniforms: { tDiffuse: { value: null }, tDepth: { value: null }, uFar: { value: 14000 }, uTan: { value: new THREE.Vector2(1, 1) }, uN: { value: 8 }, uRadius: { value: 0.9 }, uInt: { value: 0.65 } },
      vertexShader: "varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
      fragmentShader: `uniform sampler2D tDiffuse; uniform sampler2D tDepth; uniform float uFar; uniform vec2 uTan; uniform int uN; uniform float uRadius; uniform float uInt; varying vec2 vUv;
        float linW(vec2 uv){ return pow(uFar + 1.0, texture2D(tDepth, uv).x) - 1.0; }
        float ign(vec2 p){ return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
        void main(){
          vec4 col = texture2D(tDiffuse, vUv);
          float w = linW(vUv);
          if (w > 150.0) { gl_FragColor = col; return; }
          vec3 P = vec3((vUv * 2.0 - 1.0) * uTan * w, -w);
          vec3 Nc = cross(dFdx(P), dFdy(P)); if (dot(Nc, Nc) < 1e-12) { gl_FragColor = col; return; }
          vec3 N = normalize(Nc);
          vec3 T = normalize(cross(abs(N.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0), N)), B = cross(N, T);
          float nz = ign(gl_FragCoord.xy), occ = 0.0;
          for (int i = 0; i < 16; i++) {
            if (i >= uN) break;
            float fi = float(i) + 0.5, rr = fi / float(uN), a = fi * 2.39996 + nz * 6.2832, s = sqrt(1.0 - rr);
            vec3 d = T * (cos(a) * s) + B * (sin(a) * s) + N * sqrt(rr);
            vec3 sp = P + d * uRadius * mix(0.25, 1.0, rr);
            if (sp.z > -0.12) continue;
            vec2 suv = vec2(sp.x / (-sp.z * uTan.x), sp.y / (-sp.z * uTan.y)) * 0.5 + 0.5;
            if (!(suv.x >= 0.0 && suv.x <= 1.0 && suv.y >= 0.0 && suv.y <= 1.0)) continue;
            float diff = (-sp.z) - linW(suv);
            if (!(diff == diff)) continue;
            occ += step(0.04, diff) * (1.0 - smoothstep(uRadius * 0.5, uRadius * 1.6, diff));
          }
          float ao = 1.0 - uInt * occ / float(uN);
          if (!(ao >= 0.0 && ao <= 1.0)) ao = 1.0;
          ao = mix(ao, 1.0, smoothstep(55.0, 150.0, w));
          gl_FragColor = vec4(col.rgb * ao, col.a);
        }`,
    };
    const SAFE_SHADER = { uniforms: { tDiffuse: { value: null } }, vertexShader: "varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
      // NaN / Inf pixels become black before bloom can smear them over the whole screen; HDR is capped at 12 (snow sits near 4, so the sun stays bright)
      fragmentShader: "uniform sampler2D tDiffuse; varying vec2 vUv; bool bad(vec3 v){ return any(isnan(v)) || any(isinf(v)); } void main(){ vec4 c = texture2D(tDiffuse, vUv); if (bad(c.rgb)) { vec2 px = 1.0 / vec2(textureSize(tDiffuse, 0)); vec3 a = vec3(0.0); float n = 0.0; for (int i = 0; i < 8; i++) { float ang = float(i) * 0.785398; for (int k = 1; k <= 3; k++) { vec3 t = texture2D(tDiffuse, vUv + vec2(cos(ang), sin(ang)) * px * float(k * k * 4)).rgb; if (!bad(t)) { a += t; n += 1.0; } } } c.rgb = n > 0.0 ? a / n : vec3(0.0); } gl_FragColor = vec4(clamp(c.rgb, 0.0, 12.0), 1.0); }" };
    // Screen-space light scattering: radial march toward the projected sun. Samples count as light only where the depth buffer shows open sky/far terrain
    // (window glass is never drawn into depth as an occluder), so mullions, walls, rafters and furniture block the shafts naturally.
    const GR_SHADER = {
      uniforms: { tDiffuse: { value: null }, tDepth: { value: null }, uFar: { value: 14000 }, uSun: { value: new THREE.Vector2(0.5, 0.5) }, uInt: { value: 0 }, uN: { value: 20 }, uTint: { value: new THREE.Color(1.0, 0.84, 0.58) } },
      vertexShader: "varying vec2 vUv; void main(){ vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
      fragmentShader: `uniform sampler2D tDiffuse; uniform sampler2D tDepth; uniform float uFar; uniform vec2 uSun; uniform float uInt; uniform int uN; uniform vec3 uTint; varying vec2 vUv;
        float linW(vec2 uv){ return pow(uFar + 1.0, texture2D(tDepth, uv).x) - 1.0; }
        float ign(vec2 p){ return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715)))); }
        void main(){
          vec4 col = texture2D(tDiffuse, vUv);
          vec2 d = (uSun - vUv); float dist = length(d);
          vec2 stp = d / float(uN) * min(1.0, 0.55 / max(dist, 0.001)) ;
          vec2 uv = vUv + stp * ign(gl_FragCoord.xy);
          float acc = 0.0, decay = 1.0;
          for (int i = 0; i < 24; i++) {
            if (i >= uN) break;
            uv += stp;
            if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) { decay *= 0.94; continue; }
            float w = linW(uv);
            float sky = smoothstep(400.0, 1800.0, w);
            acc += sky * decay;
            decay *= 0.94;
          }
          acc /= float(uN);
          float here = smoothstep(400.0, 1800.0, linW(vUv));
          float amt = acc * uInt * (1.0 - here * 0.9) * (1.0 - smoothstep(0.55, 1.1, dist) * 0.5);
          if (!(amt >= 0.0 && amt < 8.0)) amt = 0.0;
          gl_FragColor = vec4(col.rgb + uTint * amt, col.a);
        }`,
    };
    class DepthCapturePass extends RenderPass {
      render(r, writeBuffer, readBuffer, dt, mask) { super.render(r, writeBuffer, readBuffer, dt, mask); POST.depthTex = readBuffer.depthTexture; }
    }
    class GodRayPass extends ShaderPass {
      render(r, writeBuffer, readBuffer, dt, mask) {
        this.uniforms.tDepth.value = POST.depthTex; this.uniforms.uFar.value = camera.far;
        super.render(r, writeBuffer, readBuffer, dt, mask);
      }
    }
    class AOPass extends ShaderPass {
      render(r, writeBuffer, readBuffer, dt, mask) {
        this.uniforms.tDepth.value = readBuffer.depthTexture; this.uniforms.uFar.value = camera.far;
        const th = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)); this.uniforms.uTan.value.set(th * camera.aspect, th);
        super.render(r, writeBuffer, readBuffer, dt, mask);
      }
    }
    const POST = { c: null, thr: 4.2 }; window.__post = POST; // HDR threshold (pre-exposure): sunlit snow sits just below it, so only glints, lamps and sun discs bloom
    const buildPost = () => {
      const size = renderer.getDrawingBufferSize(new THREE.Vector2());
      const rt = new THREE.WebGLRenderTarget(size.x, size.y, { type: THREE.HalfFloatType, samples: 4, depthTexture: new THREE.DepthTexture(size.x, size.y) });
      const c = new EffectComposer(renderer, rt);
      c.setPixelRatio(renderer.getPixelRatio());
      POST.render = new DepthCapturePass(scene, camera);
      POST.ao = null; // contact-AO pass removed (it flashed against the log depth buffer)
      POST.gr = new GodRayPass(GR_SHADER); POST.gr.enabled = false;
      POST.safe = new ShaderPass(SAFE_SHADER); POST.safe2 = new ShaderPass(SAFE_SHADER);
      POST.bloom = new UnrealBloomPass(new THREE.Vector2(size.x, size.y), 0.25, 0.5, 1.8); // strength, radius; threshold is kept at 0.90 in exposed terms every frame
      POST.smaa = new SMAAPass(size.x, size.y);
      POST.out = new OutputPass();
      for (const p of [POST.render, POST.gr, POST.safe, POST.bloom, POST.safe2, POST.out, POST.smaa]) c.addPass(p);
      POST.c = c;
      return c;
    };
    const applyPost = (lvl) => {
      if (lvl > 0 && !POST.c) buildPost();
      if (!POST.c) return;
      
      POST.bloom.enabled = lvl >= 1; POST.bloom.strength = lvl >= 3 ? 0.25 : 0.2;
      // one anti-aliaser at a time: High / Ultra use the 4x MSAA scene target (SMAA off, saving three full-screen passes); Medium drops MSAA (half-float 4x is the costly part) and uses SMAA instead
      { const ms = lvl >= 2 ? 4 : 0; if (POST.c.renderTarget1.samples !== ms) { POST.c.renderTarget1.samples = POST.c.renderTarget2.samples = ms; POST.c.renderTarget1.dispose(); POST.c.renderTarget2.dispose(); } POST.msaa = ms > 0; }
      POST.smaa.enabled = lvl >= 1 && !POST.msaa; POST.grN = lvl >= 3 ? 24 : 16; POST.grOn = lvl >= 2; if (!POST.grOn) POST.gr.enabled = false;
    };
    const setQuality = (tier) => {
      const t = TIERS[tier] || TIERS.ultra; ctl.tier = tier; ctl.beamQ = t.beams; ctl.post = t.post; applyPost(t.post);
      ADAPT.ceil = Math.min(window.devicePixelRatio || 1, t.pr); ADAPT.floor = Math.max(0.5, ADAPT.ceil * 0.55); ADAPT.cur = ADAPT.ceil; ADAPT.hi = 9; ADAPT.lastDown = 0; ADAPT.block = 0; ADAPT.good = 0; ADAPT.coolT = performance.now(); // Ultra = native, tack-sharp pixels
      renderer.setPixelRatio(ADAPT.cur); SH.force = true;
      const ms = Math.min(t.shadow, renderer.capabilities.maxTextureSize);
      if (sun.shadow.mapSize.x !== ms) { sun.shadow.mapSize.set(ms, ms); if (sun.shadow.map) { sun.shadow.map.dispose(); sun.shadow.map = null; } }
      resize();
    };
    const net = { // clean player state so WebSockets / WebRTC can be wired in later
      local: { position: { x: 0, y: 0, z: 0 }, rotation: { yaw: 0, pitch: 0, roll: 0 }, speed: 0, isSkiing: true, currentZone: "", riding: null, inside: null },
      midi: [], subs: new Set(),
      emit(ev) { this.midi.push(ev); if (this.midi.length > 256) this.midi.shift(); this.subs.forEach((f) => f(ev)); },
    };
    const syncNet = () => {
      const L = net.local; L.position.x = P.pos.x; L.position.y = P.pos.y; L.position.z = P.pos.z;
      L.rotation.yaw = P.yaw; L.rotation.pitch = P.camPitch; L.rotation.roll = P.camRoll; L.speed = P.vel.length();
      L.isSkiing = !P.onFoot && !P.riding; L.riding = P.riding ? P.riding.l.D.name : null; L.inside = P.inside ? P.inside.name : null; L.currentZone = ctl.zone || "";
    };
    const ro = new ResizeObserver(resize);
    ro.observe(mount);
    { // pick a sensible starting tier from the GPU (the player can change it in Settings; the adaptive-resolution controller does the fine tuning)
      let t0 = "high";
      try { const gl = renderer.getContext(), ext = gl.getExtension("WEBGL_debug_renderer_info"), gpu = ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)) : "";
        if (/RTX|GTX 1[0-9]{2}|RX ?(5[5-9]|[6-9])\d|Radeon Pro W|Apple M\d[^,]*(Pro|Max|Ultra)|Arc A[5-9]/i.test(gpu)) t0 = "ultra"; else if (/Mali|Adreno|PowerVR|SwiftShader|Software|Basic Render|Intel.*(HD|UHD) Graphics/i.test(gpu)) t0 = "medium"; } catch (e) { /* keep high */ }
      setQuality(t0); setQualityS(t0);
    }

    // ---- global automated anti-z-fighting pass: runs once, right after everything has finished building ----
    const antiZFight = () => {
      const t0z = performance.now(), rep = { meshes: 0, tiers: {}, front: 0, nudged: 0 };
      scene.updateMatrixWorld(true);
      // (3) depth-buffer sanity: log depth, near / far, and no SSAO / SAO pass anywhere in the composer
      camera.near = 0.35; camera.far = 4200; camera.updateProjectionMatrix();
      rep.log = !!renderer.capabilities.logarithmicDepthBuffer; rep.ssao = (POST.c ? POST.c.passes : []).some((q) => /SSAO|SAO/i.test(q.constructor.name)); if (rep.ssao) POST.c.passes = POST.c.passes.filter((q) => !/SSAO|SAO/i.test(q.constructor.name));
      const box = new THREE.Box3(), sz = new THREE.Vector3(), ctr = new THREE.Vector3(), matInfo = new Map(), nud = [];
      const CLOSED = /^(BoxGeometry|RoundedBoxGeometry|CylinderGeometry|ExtrudeGeometry|SphereGeometry|CapsuleGeometry|LatheGeometry)$/;
      const tierOf = (m, bx) => { // surface role -> tier magnitude; 0 terrain, 1 plazas/roads, 2 floors, 3 walls/roofs, 4 rugs/carpets/trims/signs, 5 decals/tracks
        bx.getSize(sz); const mn = Math.min(sz.x, sz.y, sz.z), flatY = sz.y <= mn + 1e-6, big = Math.max(sz.x, sz.z);
        if (big > 600) return 0;
        const decal = (m.transparent || m.alphaTest > 0) && m.depthWrite === false && mn < 0.08;
        if (decal) return 5;
        if (mn < 0.07 && big < 12) return 4; // rugs, carpets, trim strips, sign faces
        if (mn < 0.45 && big > 1.5) { if (flatY) { bx.getCenter(ctr); const gh = sampleHeight(ctr.x, ctr.z); return ctr.y - gh < 0.6 ? 1 : 2; } return 3; }
        return -1;
      };
      scene.traverse((o) => {
        if (!o.isMesh || o.isSkinnedMesh) return; rep.meshes++;
        const mats = Array.isArray(o.material) ? o.material : [o.material]; if (!o.geometry.boundingBox) o.geometry.computeBoundingBox();
        box.copy(o.geometry.boundingBox).applyMatrix4(o.matrixWorld);
        const inst = !!o.isInstancedMesh, closed = CLOSED.test(o.geometry.type), tr = inst ? -1 : tierOf(mats[0] || {}, box);
        for (const m of mats) {
          if (!m) continue; let r = matInfo.get(m); if (!r) matInfo.set(m, r = { tier: -1, allClosed: true, glass: !!(m.transparent || m.alphaTest > 0 || m.transmission > 0 || m.opacity < 1) });
          if (tr > r.tier) r.tier = tr; if (!closed) r.allClosed = false;
        }
        // nudge candidates: small standalone static boxes (merged shells, instances and giant meshes are excluded)
        if (!inst && o.parent === scene && closed && !mats[0].transparent) { box.getSize(sz); if (Math.max(sz.x, sz.y, sz.z) < 40) nud.push({ o, b: box.clone() }); }
      });
      for (const [m, r] of matInfo) {
        if (r.tier >= 0 && !m.userData?.noOffset) { // deterministic polygon-offset tiers: only ever strengthen an offset, never remove one
          const f = -r.tier, cur = m.polygonOffset ? m.polygonOffsetFactor : 0;
          if (r.tier === 0) { /* terrain stays at 0 */ } else if (f < cur || !m.polygonOffset) { m.polygonOffset = true; m.polygonOffsetFactor = f; m.polygonOffsetUnits = f; m.needsUpdate = true; }
          rep.tiers[r.tier] = (rep.tiers[r.tier] || 0) + 1;
        }
        if (r.allClosed && !r.glass && m.side === THREE.DoubleSide) { m.side = THREE.FrontSide; m.needsUpdate = true; rep.front++; } // closed solids never self-clip; DoubleSide stays on glass + foliage
      }
      // sibling static boxes whose same-facing faces lie on the same plane (within 5 mm) and overlap: separate them by 8 mm along that axis
      const cell = 8, grid = new Map(), key = (i, j) => i * 100003 + j, AX = ["x", "y", "z"];
      nud.forEach((n, idx) => { const i0 = Math.floor(n.b.min.x / cell), i1 = Math.floor(n.b.max.x / cell), j0 = Math.floor(n.b.min.z / cell), j1 = Math.floor(n.b.max.z / cell); for (let i = i0; i <= i1; i++) for (let j = j0; j <= j1; j++) { const k = key(i, j); (grid.get(k) || grid.set(k, []).get(k)).push(idx); } });
      const done = new Set(), moved = new Map();
      for (const list of grid.values()) for (let a = 0; a < list.length; a++) for (let c2 = a + 1; c2 < list.length; c2++) {
        const A = nud[list[a]], B = nud[list[c2]], pk = list[a] * 65536 + list[c2]; if (done.has(pk)) continue; done.add(pk);
        if (!A.b.intersectsBox(B.b)) continue;
        for (let ax = 0; ax < 3; ax++) {
          const an = AX[ax], o1 = AX[(ax + 1) % 3], o2 = AX[(ax + 2) % 3];
          if (Math.min(A.b.max[o1], B.b.max[o1]) - Math.max(A.b.min[o1], B.b.min[o1]) < 0.02 || Math.min(A.b.max[o2], B.b.max[o2]) - Math.max(A.b.min[o2], B.b.min[o2]) < 0.02) continue;
          for (const side of ["max", "min"]) {
            if (Math.abs(A.b[side][an] - B.b[side][an]) > 0.005) continue;
            const mv = list[c2], mvN = nud[mv], sgn = side === "max" ? 1 : -1, tag = mv + an + side; if (moved.has(tag)) continue; moved.set(tag, 1);
            mvN.o.position[an] += sgn * 0.008; mvN.o.updateMatrixWorld(true); mvN.b[side][an] += sgn * 0.008; rep.nudged++;
          }
        }
      }
      rep.ms = Math.round(performance.now() - t0z); console.info("[anti-z-fight]", JSON.stringify(rep)); return rep;
    };
    /* ================= spatial audit (runs once after the build): cluster-aware Box3 surface snapping, wall snapping, clearance + guard-rail checks ================= */
    const runAudit = function* (fix) {
      const T0 = performance.now(); scene.updateMatrixWorld(true);
      const lodSet = new Set(); for (const c of TLOD.cells) for (const im of c.ims) lodSet.add(im);
      // ---- 1. a world-space box for every static mesh and every instance (flat typed storage) ----
      let n = 0, cap = 1 << 16, BX = new Float32Array(cap * 6); const OWN = [], IID = [];
      const push = (o, i, b) => { if (n >= cap) { cap *= 2; const nb = new Float32Array(cap * 6); nb.set(BX); BX = nb; } const k = n * 6; BX[k] = b.min.x; BX[k + 1] = b.min.y; BX[k + 2] = b.min.z; BX[k + 3] = b.max.x; BX[k + 4] = b.max.y; BX[k + 5] = b.max.z; OWN.push(o); IID.push(i); n++; };
      const M = new THREE.Matrix4(), B = new THREE.Box3(), ID = new THREE.Matrix4();
      const allObj = []; scene.traverse((o) => allObj.push(o));
      const visit = (o) => {
        if (!o.isMesh || o === terrain || o.isSkinnedMesh || o.userData.noProbe || lodSet.has(o) || !o.visible) return;
        const grouped = o.parent !== scene; // door leaves, flames, lift parts, sign assemblies: they support things but are never moved
        const g = o.geometry; if (!g || !g.attributes.position) return; if (!g.boundingBox) g.computeBoundingBox();
        // sky domes, terrain-like sheets (corduroy ribbons, village ground, water) are not furniture supports: their boxes would swallow everything
        const sheet = (b) => { const sx = b.max.x - b.min.x, sy = b.max.y - b.min.y, sz = b.max.z - b.min.z; return Math.max(sx, sy, sz) > 200 || ((sx > 30 || sz > 30) && sy > 3); };
        if (o.isInstancedMesh) { const W = o.matrixWorld; for (let i = 0; i < o.count; i++) { o.getMatrixAt(i, M); M.premultiply(W); B.copy(g.boundingBox).applyMatrix4(M); if (!sheet(B)) push(o, (grouped || o.instanceMatrix.usage !== THREE.StaticDrawUsage || !W.equals(ID)) ? -2 : i, B); } }
        else { B.copy(g.boundingBox).applyMatrix4(o.matrixWorld); if (!sheet(B)) push(o, grouped ? -2 : -1, B); }
      };
      for (let k = 0; k < allObj.length; k++) { visit(allObj[k]); if ((k & 127) === 0) yield; }
      const mnx = (i) => BX[i * 6], mny = (i) => BX[i * 6 + 1], mnz = (i) => BX[i * 6 + 2], mxx = (i) => BX[i * 6 + 3], mxy = (i) => BX[i * 6 + 4], mxz = (i) => BX[i * 6 + 5];
      // ---- 2. spatial hashes: 3D (touch tests) and 2D (what is underneath a point) ----
      const C3 = 1.5, C2 = 2, H3 = new Map(), H2 = new Map(), huge = [];
      for (let i = 0; i < n; i++) {
        if ((i & 1023) === 0) yield;
        const ax = Math.floor(mnx(i) / C3), bx = Math.floor(mxx(i) / C3), ay = Math.floor(mny(i) / C3), by = Math.floor(mxy(i) / C3), az = Math.floor(mnz(i) / C3), bz = Math.floor(mxz(i) / C3);
        if ((bx - ax + 1) * (by - ay + 1) * (bz - az + 1) > 4000) { huge.push(i); continue; }
        for (let x = ax; x <= bx; x++) for (let y = ay; y <= by; y++) for (let z = az; z <= bz; z++) { const k = (x + 4000) * 268435456 + (y + 2000) * 65536 + (z + 4000); let a = H3.get(k); if (!a) H3.set(k, (a = [])); a.push(i); }
        const cx0 = Math.floor(mnx(i) / C2), cx1 = Math.floor(mxx(i) / C2), cz0 = Math.floor(mnz(i) / C2), cz1 = Math.floor(mxz(i) / C2);
        if ((cx1 - cx0 + 1) * (cz1 - cz0 + 1) <= 2500) for (let x = cx0; x <= cx1; x++) for (let z = cz0; z <= cz1; z++) { const k = (x + 4000) * 8192 + (z + 4000); let a = H2.get(k); if (!a) H2.set(k, (a = [])); a.push(i); }
      }
      // highest top surface under (x, z) at or below y (boxes only; ignores `skip`), falling back to the terrain
      const below = (x, z, y, skip, minArea = 0) => {
        let best = sampleHeight(x, z), src = -1; const a = H2.get((Math.floor(x / C2) + 4000) * 8192 + (Math.floor(z / C2) + 4000)) || [];
        for (const arr of [a, huge]) for (const i of arr) {
          if (skip && skip.has(i)) continue; if (x < mnx(i) || x > mxx(i) || z < mnz(i) || z > mxz(i)) continue;
          const t = mxy(i); if (t > y + 0.002 || t <= best) continue; if (minArea && (mxx(i) - mnx(i)) * (mxz(i) - mnz(i)) < minArea) continue; best = t; src = i;
        }
        return { y: best, src };
      };
      const near = (i, tol, cb) => { // every box whose tol-expanded volume meets box i
        const ax = Math.floor((mnx(i) - tol) / C3), bx = Math.floor((mxx(i) + tol) / C3), ay = Math.floor((mny(i) - tol) / C3), by = Math.floor((mxy(i) + tol) / C3), az = Math.floor((mnz(i) - tol) / C3), bz = Math.floor((mxz(i) + tol) / C3);
        const seen = new Set();
        const test = (j) => { if (j === i || seen.has(j)) return; seen.add(j); if (mnx(j) > mxx(i) + tol || mxx(j) < mnx(i) - tol || mny(j) > mxy(i) + tol || mxy(j) < mny(i) - tol || mnz(j) > mxz(i) + tol || mxz(j) < mnz(i) - tol) return; cb(j); };
        for (let x = ax; x <= bx; x++) for (let y = ay; y <= by; y++) for (let z = az; z <= bz; z++) { const a = H3.get((x + 4000) * 268435456 + (y + 2000) * 65536 + (z + 4000)); if (a) for (const j of a) test(j); }
        for (const j of huge) test(j);
      };
      // ---- 3. candidates: small static solids (not flat decals / rugs / panes, which float a few mm on purpose) ----
      const cand = new Uint8Array(n), par = new Int32Array(n), sup = new Uint8Array(n);
      let nc = 0;
      for (let i = 0; i < n; i++) { par[i] = i; if (IID[i] === -2) continue; const sx = mxx(i) - mnx(i), sy = mxy(i) - mny(i), sz = mxz(i) - mnz(i); if (Math.max(sx, sy, sz) < 2.5 && Math.min(sx, sy, sz) > 0.004) { cand[i] = 1; nc++; } }
      const find = (i) => { while (par[i] !== i) { par[i] = par[par[i]]; i = par[i]; } return i; };
      const TOL = 0.02;
      for (let i = 0; i < n; i++) { if ((i & 511) === 0) yield; if (cand[i]) near(i, TOL, (j) => { if (cand[j]) { const a = find(i), b = find(j); if (a !== b) par[a] = b; } else sup[i] = 1; }); }
      // ---- 4. unsupported clusters: drop onto the surface below, or push thin wall pieces back onto their wall ----
      const clusters = new Map();
      for (let i = 0; i < n; i++) if (cand[i]) { const r = find(i); let c = clusters.get(r); if (!c) clusters.set(r, (c = { m: [], sup: false })); c.m.push(i); if (sup[i]) c.sup = true; }
      const rep = { items: n, cand: nc, clusters: clusters.size, floating: 0, dropped: 0, walled: 0, strays: [], ms: 0 };
      const moves = []; // [cluster members, dx, dy, dz]
      rep.dropS = []; rep.wallS = [];
      const desc = (m, x0, y0, z0, x1, y1, z1, g) => { const o = OWN[m[0]], mt = Array.isArray(o.material) ? o.material[0] : o.material; let col = "-"; if (o.isInstancedMesh && o.instanceColor) { const cc = new THREE.Color(); o.getColorAt(IID[m[0]], cc); col = cc.getHexString(); } else if (mt && mt.color) col = mt.color.getHexString();
        return { at: [+((x0 + x1) / 2).toFixed(2), +y0.toFixed(2), +((z0 + z1) / 2).toFixed(2)], size: [+(x1 - x0).toFixed(2), +(y1 - y0).toFixed(2), +(z1 - z0).toFixed(2)], gap: +g.toFixed(3), geo: o.geometry.type.replace("Geometry", ""), col, parts: m.length, inst: o.isInstancedMesh ? o.count : 0 }; };
      let cy = 0;
      for (const c of clusters.values()) {
        if ((++cy & 255) === 0) yield;
        if (c.sup) continue;
        let x0 = 1e9, y0 = 1e9, z0 = 1e9, x1 = -1e9, y1 = -1e9, z1 = -1e9; for (const i of c.m) { x0 = Math.min(x0, mnx(i)); y0 = Math.min(y0, mny(i)); z0 = Math.min(z0, mnz(i)); x1 = Math.max(x1, mxx(i)); y1 = Math.max(y1, mxy(i)); z1 = Math.max(z1, mxz(i)); }
        const skip = new Set(c.m); let gap = 1e9, onTerrain = true;
        for (const i of c.m) { if (mny(i) > y0 + 0.01) continue; const b = below((mnx(i) + mxx(i)) / 2, (mnz(i) + mxz(i)) / 2, y0, skip); const g = y0 - b.y; if (g < gap) { gap = g; onTerrain = b.src < 0; } }
        const tol = onTerrain ? 0.035 : 0.012;
        if (gap <= tol) continue; // resting (or sunk) on its support
        rep.floating++;
        // auto-fix only what is unambiguous: indoors, a small hover over a real surface, and not a shape that hangs on purpose (icicles, crystals, rings, sign faces)
        const cx = (x0 + x1) / 2, cz = (z0 + z1) / 2, indoor = inZones.some((zb) => cx > zb.x0 && cx < zb.x1 && cz > zb.z0 && cz < zb.z1 && y0 > zb.y0 - 0.3 && y0 < zb.y1);
        const gt = OWN[c.m[0]].geometry.type, hangs = /Cone|Octahedron|Torus|Ring|Plane|Circle/.test(gt);
        const plate = Math.min(x1 - x0, z1 - z0) < 0.08 && (y1 - y0) > 2 * Math.min(x1 - x0, z1 - z0); // thin wall-hung plates (key boxes, frames) keep their designed spacing
        const safe = indoor && !hangs && !onTerrain && !plate;
        const tx = x1 - x0, tz = z1 - z0, th = y1 - y0, thin = Math.min(tx, tz);
        if (thin < 0.12 && th > 0.12 && Math.max(tx, tz) > 0.12) { // a frame / sign / sconce plate: find the wall plane behind it
          const ax = tx < tz ? 0 : 2; let best = null;
          const probeIdx = []; near(c.m[0], 0.7, (j) => { if (!skip.has(j)) probeIdx.push(j); });
          for (const j of probeIdx) {
            if (mxy(j) - mny(j) < 2.0 || Math.max(mxx(j) - mnx(j), mxz(j) - mnz(j)) < 1.0) continue; if (mny(j) > y1 || mxy(j) < y0) continue;
            const o2 = ax === 0 ? [mnz(j), mxz(j), z0, z1] : [mnx(j), mxx(j), x0, x1]; if (o2[0] > o2[3] || o2[1] < o2[2]) continue;
            const lo = ax === 0 ? x0 : z0, hi = ax === 0 ? x1 : z1, jl = ax === 0 ? mnx(j) : mnz(j), jh = ax === 0 ? mxx(j) : mxz(j);
            const gp = jl - hi, gm = lo - jh;
            if (gp >= 0 && gp < 0.6 && (!best || gp < best.g)) best = { g: gp, s: 1 }; if (gm >= 0 && gm < 0.6 && (!best || gm < best.g)) best = { g: gm, s: -1 };
          }
          if (best && best.g > 0.012 && indoor) { const d = (best.g - 0.004) * best.s; moves.push([c.m, ax === 0 ? d : 0, 0, ax === 2 ? d : 0]); rep.walled++; if (rep.wallS.length < 60) rep.wallS.push(desc(c.m, x0, y0, z0, x1, y1, z1, best.g)); continue; }
        }
        if (gap < 0.1 && safe) { moves.push([c.m, 0, -gap, 0]); rep.dropped++; rep.dropS.push(desc(c.m, x0, y0, z0, x1, y1, z1, gap)); continue; }
        if (gap < 0.6) { rep.hover = (rep.hover || 0) + 1; continue; } // outdoors / hanging pieces: reported, left alone
        if (rep.strays.length < 60) rep.strays.push({ at: [+((x0 + x1) / 2).toFixed(2), +y0.toFixed(2), +((z0 + z1) / 2).toFixed(2)], size: [+tx.toFixed(2), +th.toFixed(2), +tz.toFixed(2)], gap: gap > 1e8 ? null : +gap.toFixed(2), mat: (OWN[c.m[0]].material && OWN[c.m[0]].material.name) || OWN[c.m[0]].geometry.type, parts: c.m.length });
      }
      // ---- 5. door swings + landings (furniture only: walls and the door's own leaf are expected) ----
      const furnitureAt = (x, z, rad, y, self) => {
        const gx = Math.floor(x / OBS_CELL), gz = Math.floor(z / OBS_CELL);
        for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) { const arr = obsGrid.get((gx + a + 1000) * 4096 + (gz + b + 1000)); if (!arr) continue;
          for (const t of arr) { if (!t.box || t === self || t.y1 - t.y0 > 2.2 || t.y0 > y + 1.6 || t.y1 < y + 0.15) continue;
            const ex = x - t.cx, ez = z - t.cz, lx = ex * t.c - ez * t.s, lz = ex * t.s + ez * t.c, qx = Math.max(-t.hx, Math.min(t.hx, lx)) - lx, qz = Math.max(-t.hz, Math.min(t.hz, lz)) - lz; if (qx * qx + qz * qz < rad * rad) return t; } }
        return null;
      };
      rep.doors = doorList.length; rep.doorBlocked = []; rep.doorFlipped = 0;
      const swingHitA = (d, l, wl, sg, amp) => { const hp = l.g.position; for (const e of [0.35, 0.7, 1.0]) for (const t of [0.45, 0.75, 0.97]) { const ry = l.base + sg * e * amp, h = furnitureAt(hp.x + Math.cos(ry) * l.dir * wl * t, hp.z - Math.sin(ry) * l.dir * wl * t, 0.06, hp.y, d.col); if (h) return h; } return null; };
      const swingHit = (d, l, wl, sg) => { const hp = l.g.position; for (const e of [0.35, 0.7, 1.0]) for (const t of [0.45, 0.75, 0.97]) { const ry = l.base + sg * e * 1.75, h = furnitureAt(hp.x + Math.cos(ry) * l.dir * wl * t, hp.z - Math.sin(ry) * l.dir * wl * t, 0.06, hp.y, d.col); if (h) return h; } return null; };
      doorList.forEach((d, di) => {
        if (d.slide) return; const wl = d.w / d.leaves.length - 0.02;
        const blocked = d.leaves.map((l) => swingHit(d, l, wl, l.sg));
        if (!blocked.some(Boolean)) return;
        // a leaf that would sweep through a column / planter / table swings the other way, if that side is clear (the whole door flips together)
        if (fix && d.leaves.every((l) => !swingHit(d, l, wl, -l.sg))) { for (const l of d.leaves) l.sg = -l.sg; rep.doorFlipped++; return; }
        // still blocked both ways (a potted plant tucked beside the jamb): open a little less, to the widest angle that clears (never below ~72 degrees)
        if (fix) {
          let ok = true;
          for (const l of d.leaves) { let amp = 1.75; while (amp > 1.25 && swingHitA(d, l, wl, l.sg, amp)) amp -= 0.1; if (swingHitA(d, l, wl, l.sg, amp)) ok = false; else l.amp = amp; }
          if (ok) { rep.doorEased = (rep.doorEased || 0) + 1; return; }
        }
        const hit = blocked.find(Boolean), hp = d.leaves[0].g.position;
        if (rep.doorBlocked.length < 40) rep.doorBlocked.push({ door: di, at: [+hp.x.toFixed(1), +hp.y.toFixed(1), +hp.z.toFixed(1)], by: [+hit.cx.toFixed(2), +hit.cz.toFixed(2), +(hit.hx * 2).toFixed(2), +(hit.hz * 2).toFixed(2)] });
      });
      if (fix) {
        const touched = new Set();
        for (const [mem, dx, dy, dz] of moves) for (const i of mem) {
          const o = OWN[i];
          if (o.isInstancedMesh) { o.getMatrixAt(IID[i], M); M.elements[12] += dx; M.elements[13] += dy; M.elements[14] += dz; o.setMatrixAt(IID[i], M); touched.add(o); }
          else { o.position.x += dx; o.position.y += dy; o.position.z += dz; o.updateMatrixWorld(true); }
          BX[i * 6] += dx; BX[i * 6 + 3] += dx; BX[i * 6 + 1] += dy; BX[i * 6 + 4] += dy; BX[i * 6 + 2] += dz; BX[i * 6 + 5] += dz;
        }
        for (const o of touched) { o.instanceMatrix.needsUpdate = true; if (o.boundingSphere) o.computeBoundingSphere(); }
      }
      if (pianoRig) { const ap = pianoRig.approach, t = furnitureAt(ap.x, ap.z, 0.45, ap.y, null); rep.pianoClear = !t; }
      // ---- 6. unguarded drops on upper floors (atrium galleries, landings, balconies) ----
      rep.edges = []; let edgeN = 0;
      for (const zb of inZones) {
        if (zb.y1 - zb.y0 < 6) continue;
        for (let x = zb.x0 + 0.4; x < zb.x1 - 0.3; x += 0.5) for (let z = zb.z0 + 0.4; z < zb.z1 - 0.3; z += 0.5) {
          if ((++cy & 255) === 0) yield;
          const f = below(x, z, zb.y1, null, 3.0); if (f.src < 0 || f.y < zb.y0 + 2.5) continue;
          for (const [dx, dz] of [[0.5, 0], [0, 0.5]]) {
            for (const sgn of [1, -1]) {
              const nx = x + dx * sgn, nz = z + dz * sgn, nb = below(nx, nz, f.y + 0.3, null, 0.5); if (f.y - nb.y < 1.0) continue;
              const mx2 = (x + nx) / 2, mz2 = (z + nz) / 2; let guarded = false;
              const a = H2.get((Math.floor(mx2 / C2) + 4000) * 8192 + (Math.floor(mz2 / C2) + 4000)) || [];
              for (const i of a) { if (mxy(i) < f.y + 0.45 || mny(i) > f.y + 0.95) continue; if (mx2 + 0.2 < mnx(i) || mx2 - 0.2 > mxx(i) || mz2 + 0.2 < mnz(i) || mz2 - 0.2 > mxz(i)) continue; guarded = true; break; }
              if (!guarded) { edgeN++; if (rep.edges.length < 400) rep.edges.push([+mx2.toFixed(2), +f.y.toFixed(2), +mz2.toFixed(2), dx ? 0 : 1]); }
            }
          }
        }
      }
      rep.edgeN = edgeN; rep.ms = Math.round(performance.now() - T0);
      { const g = new Map(); for (const e of rep.edges) { const k = Math.round(e[0] / 4) + "," + Math.round(e[1]) + "," + Math.round(e[2] / 4); const q = g.get(k) || { n: 0, x: 0, y: e[1], z: 0 }; q.n++; q.x += e[0]; q.z += e[2]; g.set(k, q); } rep.edgeGroups = [...g.values()].map((q) => [+(q.x / q.n).toFixed(1), q.y, +(q.z / q.n).toFixed(1), q.n]).sort((a, b) => b[3] - a[3]).slice(0, 30); }
      { const g = new Map(); for (const st of rep.strays) { const k = Math.round(st.at[0] / 5) + "," + Math.round(st.at[1] / 3) + "," + Math.round(st.at[2] / 5); g.set(k, (g.get(k) || 0) + 1); } rep.strayGroups = g.size; }
      rep.below = below; // kept for the railing builder
      return rep;
    };
    ctl.zfix = antiZFight();
    // ---- post-launch work (prop placement, spatial audit): runs after the first frames in ~8 ms slices, so the page never stalls while it loads ----
    ctl.audit = { pending: true };
    {
      const t0 = performance.now(); let gen = null, task = 0;
      const tasks = [buildVents, buildBoards, buildGear];
      const slice = () => {
        if (disposed) return; const ts = performance.now();
        try {
          while (performance.now() - ts < 8) {
            if (task < tasks.length) { tasks[task++](); BOOT["t" + task] = Math.round(performance.now() - ts); break; } // one placement job per slice
            if (!gen) gen = runAudit(true);
            const r = gen.next(); if (r.done) { ctl.audit = r.value; BOOT.total = Math.round(performance.now() - t0); window.__boot = BOOT; return; }
          }
        } catch (e) { console.warn("post-launch build step failed", e); ctl.audit = { error: String(e) }; return; }
        setTimeout(slice, 0);
      };
      setTimeout(slice, 1200);
    } // conservative fixes applied (indoor hovering props dropped flush, thin plates pushed to their wall, blocked door swings flipped); the rest is reported
    // ---- static scene-level InstancedMeshes (bamboo, markers, props...) that were never culled: give them a bounding sphere and a size-based draw distance (a 1 m prop is < 3 px past 400 m) ----
    ctl.autoCull = (() => {
      const have = new Set(FARCULL.map((f) => f.im)), rep = { n: 0, inst: 0 };
      for (const ch of scene.children) {
        if (!ch.isInstancedMesh || have.has(ch) || ch.instanceMatrix.usage !== THREE.StaticDrawUsage || !ch.count || ch.userData.keepAlways) continue;
        let isLod = false; for (const c of TLOD.cells) if (c.ims.includes(ch)) { isLod = true; break; } if (isLod) continue;
        const g = ch.geometry; if (!g.boundingSphere) g.computeBoundingSphere();
        const e = ch.instanceMatrix.array, st = Math.max(1, Math.floor(ch.count / 64)); let ms = 0;
        for (let i = 0; i < ch.count; i += st) { const o = i * 16; ms = Math.max(ms, Math.hypot(e[o], e[o + 1], e[o + 2]), Math.hypot(e[o + 4], e[o + 5], e[o + 6]), Math.hypot(e[o + 8], e[o + 9], e[o + 10])); }
        const far = THREE.MathUtils.clamp(g.boundingSphere.radius * ms * 450, 380, 2000); if (far >= 2000) continue;
        ch.computeBoundingSphere(); ch.frustumCulled = true;
        FARCULL.push({ im: ch, far, c: ch.boundingSphere.center, r: ch.boundingSphere.radius, ver: ch.instanceMatrix.version }); rep.n++; rep.inst += ch.count;
      }
      scene.traverse((o) => { // plain small meshes
        if (!o.isMesh || o.isInstancedMesh || o.isSkinnedMesh || o.userData.keepAlways || !o.geometry) return;
        const g = o.geometry; if (!g.boundingSphere) g.computeBoundingSphere(); const e = o.matrixWorld.elements;
        const R = g.boundingSphere.radius * Math.max(Math.hypot(e[0], e[1], e[2]), Math.hypot(e[4], e[5], e[6]), Math.hypot(e[8], e[9], e[10]));
        if (!(R > 0) || R > 5) return; MESHCULL.push({ o, bs: g.boundingSphere.center, far: Math.max(260, R * 300), R }); rep.meshes = (rep.meshes || 0) + 1;
      });
      return rep;
    })();
    let raf = 0, lastDraw = 0, fpsAcc = 0, fpsN = 0;
    const loop = (ts) => {
      if (disposed) return;
      raf = requestAnimationFrame(loop);
      if (ctl.capMs > 0 && ts - lastDraw < ctl.capMs - 1.2) return; // frame-rate limiter: skip this vsync
      lastDraw = ts;
      const rawDt = tick(), dt = Math.min(rawDt, 0.05);
      fpsAcc += rawDt; fpsN++;
      if (fpsAcc >= 0.5) { ctl.fps = fpsN / fpsAcc; fpsAcc = 0; fpsN = 0; }
      // ---- adaptive resolution: if frames run long, shed pixels (render scale) in small steps; when there is headroom, win them back; never touches geometry or lighting ----
      if (ADAPT.on && running && !ctl.paused && rawDt < 0.25 && !document.hidden) {
        if (!ADAPT.startT) ADAPT.startT = ts;
        if (rawDt > 0.003) { ADAPT.acc += rawDt; ADAPT.n++; if (rawDt * 1000 < ADAPT.wmin) ADAPT.wmin = rawDt * 1000; }
        if (ADAPT.acc >= 1.0 && ADAPT.n >= 12) {
          const avg = (ADAPT.acc / ADAPT.n) * 1000; ADAPT.refMs = Math.max(4.2, Math.min(ADAPT.refMs, ADAPT.wmin)); ADAPT.acc = 0; ADAPT.n = 0; ADAPT.wmin = 99;
          const tgt = Math.max(ADAPT.refMs, 11.1) * (ctl.capMs > 0 ? 1 : 1); // aim for the display's refresh rate, but never ask for more than ~90 fps
          const settled = ts - ADAPT.startT > 4000 && ts - ADAPT.coolT > 1500;
          if (avg > tgt * 1.15 && settled && ts > ADAPT.block) {
            if (ADAPT.cur > ADAPT.floor + 0.01) {
              if (ADAPT.lastDown > 0 && avg > ADAPT.lastDown * 0.96 && ADAPT.cur < ADAPT.ceil - 0.01) { ADAPT.block = ts + 20000; } // fewer pixels no longer helps: CPU-bound, stop shedding
              else { ADAPT.lastDown = avg; const nv = Math.max(ADAPT.floor, Math.round(ADAPT.cur * Math.min(0.97, Math.max(0.78, Math.sqrt(tgt / avg))) * 20) / 20); ADAPT.hi = ADAPT.up ? nv : ADAPT.hi; ADAPT.cur = nv; renderer.setPixelRatio(nv); resize(); ADAPT.coolT = ts; ADAPT.up = false; }
            }
            ADAPT.good = 0;
          } else if (avg < tgt * 1.05) {
            if (++ADAPT.good >= 4 && settled && ADAPT.cur < Math.min(ADAPT.ceil, ADAPT.hi) - 0.01) { ADAPT.cur = Math.min(ADAPT.ceil, ADAPT.hi, ADAPT.cur + 0.1); renderer.setPixelRatio(ADAPT.cur); resize(); ADAPT.coolT = ts; ADAPT.good = 0; ADAPT.up = true; ADAPT.lastDown = 0; }
          } else ADAPT.good = 0;
        }
      }
      if (running && !ctl.paused && !PHOTO.on) {
        const n = Math.max(1, Math.ceil(dt / (1 / 120)));
        for (let i = 0; i < n; i++) step(dt / n);
      }
      const wdt = PHOTO.on && PH.freeze ? 0 : dt; // photo mode can stop the clock: lifts, crowd and snow hold still
      if (wdt) fxClock += wdt;
      updateParticles(wdt);
      lodTick(camera.position);
      updateView(wdt);
      photoCam(dt);
      netTick(dt); // network keeps flowing even while photo mode freezes the clock
      updateWorld(wdt);
      fxTick(wdt, fxClock);
      pMat.uniforms.uScale.value = (mount.clientHeight * renderer.getPixelRatio()) / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
      updateAudio();
      updateHUD(dt);
      const expo0 = renderer.toneMappingExposure; if (PHOTO.on && PH.ev) renderer.toneMappingExposure = expo0 * Math.pow(2, PH.ev);
      if (ctl.post > 0 && POST.c) { POST.bloom.threshold = POST.thr; POST.c.render(dt); } else renderer.render(scene, camera);
      renderer.toneMappingExposure = expo0;
      ctl.calls = renderer.info.render.calls; ctl.tris = renderer.info.render.triangles;
    };
    loop(0);
    setReady(true);

    return () => {
      disposed = true;
      netDispose(); fxDispose();
      cancelAnimationFrame(raf);
      ro.disconnect();
      window.removeEventListener("keydown", onDown); doorHint.remove();
      window.removeEventListener("keyup", onUp);
      window.removeEventListener("blur", onBlur);
      cv.removeEventListener("mousedown", onMouseDown);
      cv.removeEventListener("click", onClick);
      window.removeEventListener("mouseup", stopDrag);
      window.removeEventListener("blur", stopDrag);
      document.removeEventListener("mouseleave", stopDrag);
      window.removeEventListener("mousemove", onMouseMove);
      if (document.pointerLockElement === cv) document.exitPointerLock();
      if (audio.ctx) audio.ctx.close();
      scene.traverse((o) => {
        if (o.geometry) o.geometry.dispose();
        if (o.material) (Array.isArray(o.material) ? o.material : [o.material]).forEach((m) => {
          Object.values(m).forEach((v) => v && v.isTexture && v.dispose());
          m.dispose();
        });
      });
      envSky.geometry.dispose(); envSky.material.dispose();
      pTex.dispose();
      renderer.domElement.removeEventListener("webglcontextlost", onContextLost);
      envRT.dispose(); pmrem.dispose();
      renderer.dispose();
      if (renderer.domElement.parentNode) renderer.domElement.parentNode.removeChild(renderer.domElement);
    };
  }, []);

  const startRun = () => { apiRef.current.start(); setStarted(true); };

  const hudFont = "'Inter', 'Helvetica Neue', Arial, sans-serif";
  return (
    <div className="alp-root" style={{ position: "relative", width: "100%", height: "100vh", overflow: "hidden", background: "#cfdbe8", fontFamily: hudFont, userSelect: "none" }}>
      <div ref={mountRef} className="alp-keep" style={{ position: "absolute", inset: 0 }} />
      <button ref={liftBtnRef} onClick={(e) => { apiRef.current.skipLift(); e.currentTarget.blur(); }} title="Jump to the top of this lift (Z)" style={{ display: "none", position: "absolute", right: 12, top: "46%", zIndex: 6, background: "rgba(14,20,30,0.38)", color: "rgba(244,239,228,0.85)", border: "1px solid rgba(232,192,106,0.35)", borderRadius: 14, padding: "4px 10px", fontSize: 11, fontWeight: 600, cursor: "pointer", backdropFilter: "blur(4px)" }}>⇡ Top <span style={{ opacity: 0.6 }}>[Z]</span></button>
      {goggles && started && (
        <svg viewBox="0 0 100 100" preserveAspectRatio="none" style={{ position: "absolute", inset: 0, width: "100%", height: "100%", pointerEvents: "none", zIndex: 4 }}>
          <defs>
            <linearGradient id="gLens" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#ff9a3c" stopOpacity="0.16" /><stop offset="0.55" stopColor="#ffb866" stopOpacity="0.05" /><stop offset="1" stopColor="#6f8fe0" stopOpacity="0.1" /></linearGradient>
            <radialGradient id="gVig" cx="0.5" cy="0.5" r="0.62"><stop offset="0.55" stopColor="#000" stopOpacity="0" /><stop offset="1" stopColor="#05070c" stopOpacity="0.5" /></radialGradient>
            <linearGradient id="gFrame" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#1b1f26" /><stop offset="1" stopColor="#0a0c10" /></linearGradient>
            <linearGradient id="gGlare" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stopColor="#fff" stopOpacity="0" /><stop offset="0.5" stopColor="#fff" stopOpacity="0.09" /><stop offset="1" stopColor="#fff" stopOpacity="0" /></linearGradient>
            <clipPath id="gClip"><path d="M1.2 15Q1.2 4 12 3.4L44 2.6Q50 2.5 56 2.6L88 3.4Q98.8 4 98.8 15L98.8 82Q98.8 97 86 97.6L60.5 98.2Q56 97.8 54.6 94Q50 91.2 45.4 94Q44 97.8 39.5 98.2L14 97.6Q1.2 97 1.2 82Z" /></clipPath>
          </defs>
          <g><rect width="100" height="100" fill="url(#gLens)" /><rect width="100" height="100" fill="url(#gVig)" /><path d="M14 8L40 8L22 92L0 92Z" fill="url(#gGlare)" /><path d="M64 8L74 8L58 92L48 92Z" fill="url(#gGlare)" /></g>
          </svg>
      )}

      {/* HUD: collapsed telemetry strip + menu pill */}
      <div style={{ position: "absolute", top: 14, left: 14, display: "flex", flexDirection: "column", gap: 8, alignItems: "flex-start", zIndex: 12 }}>
        <div style={{ display: "flex", gap: 8, alignItems: "stretch" }}>
          <button onClick={(e) => { setSideOpen((v) => !v); e.currentTarget.blur(); }} title="Menu [Tab]" style={{ ...glass, borderRadius: 12, padding: "0 14px", cursor: "pointer", fontFamily: hudFont, fontSize: 13, fontWeight: 700, letterSpacing: 1, color: GOLD }}>☰ MENU</button>
          <div style={{ ...glass, borderRadius: 12, padding: "7px 14px", display: "flex", gap: 16, alignItems: "center", pointerEvents: "none", fontVariantNumeric: "tabular-nums" }}>
            <div><span ref={speedRef} style={{ fontSize: 26, fontWeight: 800, color: GOLD }}>0</span> <span style={{ fontSize: 10, letterSpacing: 1.5, opacity: 0.75 }}>MPH</span></div>
            <div><span ref={elevRef} style={{ fontSize: 16, fontWeight: 700 }}>0</span> <span style={{ fontSize: 10, letterSpacing: 1.5, opacity: 0.75 }}>FT</span></div>
            <div ref={zoneRef} style={{ fontSize: 13, fontWeight: 600, minWidth: 120, maxWidth: 230, whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>—</div>
            <div><span ref={fpsRef} style={{ fontSize: 13, fontWeight: 700, color: "#9fe0a8" }}>0</span> <span style={{ fontSize: 10, letterSpacing: 1.5, opacity: 0.75 }}>FPS</span></div>
          </div>
        </div>
        <div style={{ color: "#fff", textShadow: "0 1px 6px rgba(0,30,60,0.55)", pointerEvents: "none", paddingLeft: 4 }}>
          <div style={{ fontSize: 12, letterSpacing: 1.4, opacity: 0.9 }}>VERT DROP <span ref={vertRef} style={{ fontWeight: 700 }}>0</span> FT · TRICKS <span ref={scoreRef} style={{ fontWeight: 700 }}>0</span></div>
          <div ref={modeRef} style={{ marginTop: 4, fontSize: 12, letterSpacing: 1.5, fontWeight: 700, color: "#ffd27a", display: "none" }}>ON FOOT · WASD WALK · CLICK + MOUSE TO LOOK · SHIFT BRISK WALK · F TO CLICK IN</div>
        </div>
      </div>

      {/* top bar: map + settings */}
      <div style={{ position: "absolute", top: 14, right: 14, display: "flex", gap: 8, zIndex: 12, alignItems: "flex-start" }}>
        <button onClick={(e) => { uiRef.current.toggleMap(); e.currentTarget.blur(); }} style={{ ...glass, borderRadius: 12, padding: "11px 16px", cursor: "pointer", fontFamily: hudFont, fontSize: 13, fontWeight: 700, letterSpacing: 0.8 }}>🗺 Trail Map <span style={{ color: GOLD }}>[M]</span></button>
        <div style={{ position: "relative" }}>
          <button onClick={(e) => { setSetOpen((v) => !v); e.currentTarget.blur(); }} style={{ ...glass, borderRadius: 12, padding: "11px 16px", cursor: "pointer", fontFamily: hudFont, fontSize: 13, fontWeight: 700, letterSpacing: 0.8 }}>⚙ Settings ▾</button>
          {setOpen && (
            <div style={{ ...glass, position: "absolute", top: 48, right: 0, width: 300, borderRadius: 14, padding: 16, fontFamily: hudFont, display: "grid", gap: 16 }} onMouseDown={(e) => e.stopPropagation()}>
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, fontWeight: 700, letterSpacing: 1, color: GOLD }}><span>TIME OF DAY</span><span style={{ color: "#f4efe4", opacity: 0.85 }}>{tod < 0.28 ? "Morning Bluebird" : tod < 0.55 ? "Midday" : tod < 0.78 ? "Golden Hour Alpenglow" : "Alpine Dusk / Night"}</span></div>
                <input type="range" min="0" max="1" step="0.005" value={tod} onChange={(e) => { const v = +e.target.value; setTodS(v); apiRef.current.setTod && apiRef.current.setTod(v); }} style={{ width: "100%", accentColor: GOLD }} />
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, opacity: 0.6 }}><span>Bluebird</span><span>Alpenglow</span><span>Night</span></div>
              </div>
              <div>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, fontWeight: 700, letterSpacing: 1, color: GOLD }}><span>SNOW &amp; WEATHER</span><span style={{ color: "#f4efe4", opacity: 0.85 }}>{weather < 0.08 ? "Clear" : weather < 0.5 ? "Light Flurries" : weather < 0.85 ? "Steady Snowfall" : "Wasatch Powder Storm"}</span></div>
                <input type="range" min="0" max="1" step="0.01" value={weather} onChange={(e) => { const v = +e.target.value; setWeatherS(v); apiRef.current.setWeather && apiRef.current.setWeather(v); }} style={{ width: "100%", accentColor: GOLD }} />
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, opacity: 0.6 }}><span>Clear</span><span>Flurries</span><span>Powder Storm</span></div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* collapsible sidebar */}
      <div style={{ position: "absolute", top: 0, left: 0, bottom: 0, width: 318, zIndex: 20, transform: sideOpen ? "translateX(0)" : "translateX(-330px)", transition: "transform .28s cubic-bezier(.2,.8,.2,1)", ...glass, borderRadius: "0 18px 18px 0", borderLeft: "none", fontFamily: hudFont, overflowY: "auto", padding: "16px 14px 20px" }} onMouseDown={(e) => e.stopPropagation()}>
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 12 }}>
          <div style={{ fontSize: 17, fontWeight: 800, letterSpacing: 2, color: GOLD }}>SNOWLI VALLEY</div>
          <button onClick={(e) => { setSideOpen(false); e.currentTarget.blur(); }} style={{ background: "none", border: "none", color: "#f4efe4", fontSize: 20, cursor: "pointer" }}>✕</button>
        </div>
        <SecTitle>QUICK-TRAVEL</SecTitle>
        <div style={{ display: "grid", gap: 5, marginBottom: 16 }}>
          {[["summit", "Summit Station", "11,500 ft"], ["chutes", "Peruvian Cirque Chute Gate", "11,200 ft"], ["bowl", "Mineral Basin Bowl", "10,800 ft"], ["mid", "Mid-Mountain Lodge", "9,200 ft"], ["patrol", "Ski Patrol Outpost", "8,900 ft"], ["bunny", "Bunny Hill Meadow", "8,100 ft"], ["base", "Base Plaza", "7,850 ft"], ["steak", "Matterhorn Fondue & Steakhouse", "Base Plaza"], ["shop", "Wasatch Powder Works", "Base Plaza"], ["hotel", "Luxury Hotel Lobby", "Inside"], ["court", "Grand Hotel Courtyard", "Arrival"], ["skyview", "Skyview Lounge", "Level 3"], ["spa", "Spa & Swim-Through Pool", "Ground"], ["penthouse", "Penthouse 400", "Level 4"], ["piano", "Main Lodge · Clavinova Piano", "Inside"]].map(([k, label, tag]) => (
            <button key={k} onClick={(e) => { apiRef.current.teleport(k); setSideOpen(false); e.currentTarget.blur(); }} style={navBtn}><span>{label}</span><span style={{ color: GOLD, fontSize: 11, fontWeight: 700 }}>{tag}</span></button>
          ))}
        </div>
        <SecTitle>MODE &amp; GEAR</SecTitle>
        <div style={{ display: "grid", gap: 5, marginBottom: 16 }}>
          <Toggle on={gear.bind} label="Bindings (skis on)" k="T" onClick={() => { apiRef.current.toggleBindings(); setGear((g) => ({ ...g, bind: !g.bind })); }} />
          <Toggle on={freeCam} label="Free Camera (mouse look)" k="C" onClick={() => apiRef.current.toggleFree()} />
        <Toggle on={goggles} label="Ski Goggles" k="V" onClick={() => setGoggles((v) => !v)} />
          <Toggle on={gear.skins} label="Uphill Climbing Skins" k="X" onClick={() => { const v = apiRef.current.toggleClimb(); setGear((g) => ({ ...g, skins: v })); }} />
          <Toggle on={gear.mute} label="Mute In-Game Piano Audio" onClick={() => { apiRef.current.piano && apiRef.current.piano.toggleMute(); setGear((g) => ({ ...g, mute: !g.mute })); }} />
        </div>
        <SecTitle>GRAPHICS QUALITY</SecTitle>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(4,1fr)", gap: 5, marginBottom: 12 }}>
          {["low", "medium", "high", "ultra"].map((q) => <Chip key={q} on={quality === q} onClick={() => { setQualityS(q); apiRef.current.setQuality(q); }}>{q[0].toUpperCase() + q.slice(1)}</Chip>)}
        </div>
        <div style={{ marginBottom: 12 }}><Toggle on={adapt} label="Auto resolution (keeps frame rate smooth)" onClick={() => { const v = !adapt; setAdaptS(v); apiRef.current.setAdaptive(v); }} /></div>
        <SecTitle>SKI SPEED</SecTitle>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(2,1fr)", gap: 5, marginBottom: 12 }}>
          {[["real", "Realistic"], ["fast", "Fast"]].map(([v, l]) => <Chip key={v} on={spdMode === v} onClick={() => { setSpdMode(v); apiRef.current.setSpeedMode(v); }}>{l}</Chip>)}
        </div>
        <SecTitle>FPS CAP</SecTitle>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(3,1fr)", gap: 5, marginBottom: 12 }}>
          {[[60, "60"], [120, "120"], [144, "144"], [240, "240"], [0, "Unlimited"]].map(([v, l]) => <Chip key={v} on={fpsCap === v} onClick={() => { setFpsCapS(v); apiRef.current.setFpsCap(v); }}>{l}</Chip>)}
        </div>
        <div ref={gfxRef} style={{ fontSize: 11.5, opacity: 0.8, fontVariantNumeric: "tabular-nums", background: "rgba(0,0,0,0.25)", borderRadius: 8, padding: "7px 10px" }}>—</div>
        <div style={{ marginTop: 14, fontSize: 11, opacity: 0.6, lineHeight: 1.5 }}>Tab menu · M map · T bindings · X climb · C free camera · F doors · E lift / grab / piano</div>
      </div>
      {mapOpen && <TrailMapOverlay api={apiRef} onClose={() => setMapOpen(false)} />}
      <div ref={trickRef} style={{ position: "absolute", top: "16%", left: "50%", transform: "translateX(-50%)", textAlign: "center", color: "#fff", opacity: 0, pointerEvents: "none", textShadow: "0 2px 10px rgba(0,20,40,0.6)", width: "min(80vw, 640px)" }}>
        <div style={{ fontSize: 34, fontWeight: 800, letterSpacing: 0.5 }} />
        <div style={{ fontSize: 16, fontWeight: 600, marginTop: 4, letterSpacing: 1 }} />
      </div>
      <div ref={promptRef} style={{ position: "absolute", bottom: 44, left: "50%", transform: "translateX(-50%)", padding: "9px 18px", borderRadius: 10, background: "rgba(10,25,40,0.62)", color: "#fff", fontSize: 15, fontWeight: 700, letterSpacing: 0.5, opacity: 0, pointerEvents: "none", transition: "opacity 0.15s", whiteSpace: "nowrap", backdropFilter: "blur(4px)" }} />
      <div ref={pianoUiRef} style={{ position: "absolute", bottom: 14, left: "50%", transform: "translateX(-50%)", width: "min(94vw, 900px)", padding: "10px 12px 12px", borderRadius: 14, background: "rgba(12,10,8,0.72)", backdropFilter: "blur(6px)", color: "#fff", opacity: 0, pointerEvents: "none", transition: "opacity 0.25s", boxShadow: "0 6px 30px rgba(0,0,0,0.35)" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10, marginBottom: 8, fontSize: 12, fontWeight: 700, letterSpacing: 0.6 }}>
          <button ref={midiRef} onClick={() => apiRef.current.piano && apiRef.current.piano.connectMidi()} style={{ background: "rgba(255,255,255,0.08)", border: "1px solid rgba(255,255,255,0.18)", color: "#ffd27a", borderRadius: 8, padding: "5px 10px", fontSize: 12, fontWeight: 700, cursor: "pointer", fontFamily: hudFont }}>Connect MIDI</button>
          <button ref={muteRef} onClick={(e) => { apiRef.current.piano && apiRef.current.piano.toggleMute(); e.currentTarget.blur(); }} style={{ background: "rgba(255,255,255,0.08)", border: "1px solid rgba(255,255,255,0.18)", color: "#fff", borderRadius: 8, padding: "5px 10px", fontSize: 12, fontWeight: 700, cursor: "pointer", fontFamily: hudFont }}>🔊 In-game piano on</button>
          <div ref={chordRef} style={{ marginLeft: "auto", fontSize: 22, fontWeight: 800, letterSpacing: 0.5, color: "#ffcf7a", minWidth: 120, textAlign: "right", fontFamily: "Georgia, serif" }}>&nbsp;</div>
        </div>
        <canvas ref={vizRef} width={1040} height={70} style={{ width: "100%", height: 58, display: "block", borderRadius: 6 }} />
      </div>
      <div ref={liveRef} style={{ position: "absolute", top: "27%", left: "50%", transform: "translateX(-50%)", color: "#fff", fontSize: 18, fontWeight: 700, opacity: 0, pointerEvents: "none", textShadow: "0 1px 6px rgba(0,20,40,0.6)", whiteSpace: "nowrap", transition: "opacity 0.15s" }} />
      {started && (
        <div style={{ position: "absolute", bottom: 14, left: "50%", transform: "translateX(-50%)", color: "rgba(255,255,255,0.85)", fontSize: 12, letterSpacing: 1, textShadow: "0 1px 4px rgba(0,0,0,0.5)", pointerEvents: "none", whiteSpace: "nowrap" }}>
          A/D carve · SHIFT+A/D sharp turn · W skate / tuck · V goggles · S plow · S+SHIFT+A/D hockey stop · SPACE ollie · F unclip / walk  ·  Air: S/W flip · A/D spin · E grab
        </div>
      )}

      {glError && (
        <div style={{ position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center", background: "#13314a", color: "#fff", padding: 24, textAlign: "center", zIndex: 10 }}>
          <div style={{ maxWidth: 440, fontSize: 16, lineHeight: 1.5 }}>
            <div style={{ fontSize: 26, fontWeight: 800, marginBottom: 10 }}>Can't start the 3D view</div>
            {glError}
          </div>
        </div>
      )}

      {/* start overlay (needed to unlock Web Audio) */}
      {!started && !glError && (
        <div style={{ position: "absolute", inset: 0, display: "flex", alignItems: "center", justifyContent: "center", background: "rgba(8,22,40,0.45)", backdropFilter: "blur(3px)" }}>
          <div style={{ color: "#fff", textAlign: "center", maxWidth: 420, padding: 28 }}>
            <div style={{ fontSize: 13, letterSpacing: 4, opacity: 0.8 }}>FIRST-PERSON SKI SIMULATOR</div>
            <div style={{ fontSize: 44, fontWeight: 800, margin: "6px 0 18px", letterSpacing: 1 }}>Snowli Valley Ski Resort</div>
            <div style={{ display: "grid", gridTemplateColumns: "auto 1fr", gap: "6px 16px", textAlign: "left", fontSize: 14, margin: "0 auto 24px", width: "fit-content", opacity: 0.95 }}>
              <b>A / D</b><span>Carve left / right</span>
              <b>W</b><span>Slow: skate forward with poles · fast: aero tuck</span>
              <b>S</b><span>Snowplow brake</span>
              <b>SPACE</b><span>Ollie</span>
              <b>SHIFT + A/D</b><span>Sharp turn (big powder spray)</span>
              <b>S + SHIFT + A/D</b><span>Hockey stop (skis swing across and skid to a halt)</span>
              <b>F / T</b><span>Unclip and walk / click back in</span>
              <b>WALK</b><span>Straight through the open doors of the Snowli Valley Lodge, the Ski &amp; Boot café and the mid-mountain lodge</span>
              <b style={{ gridColumn: "1 / -1", marginTop: 8, opacity: 0.8, letterSpacing: 2, fontSize: 12 }}>IN THE AIR</b>
              <b>S / W</b><span>Backflip / frontflip (let go to spot the landing)</span>
              <b>A / D</b><span>Spin: 180s, 360s, corks with a flip</span>
              <b>E</b><span>Grab (Mute, Japan, Safety, Truck Driver…)</span>
            </div>
            <button onClick={startRun} disabled={!ready} style={{ padding: "12px 34px", fontSize: 16, fontWeight: 700, letterSpacing: 2, borderRadius: 10, border: "none", background: "#fff", color: "#0d1b2a", cursor: ready ? "pointer" : "wait", opacity: ready ? 1 : 0.6, fontFamily: hudFont }}>
              {ready ? "DROP IN" : "BUILDING THE RESORT…"}
            </button>
            <div style={{ fontSize: 11, marginTop: 12, opacity: 0.7 }}>Sound on for wind audio</div>
          </div>
        </div>
      )}
    </div>
  );
}
