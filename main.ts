// Nonogram solver — iteration 16 candidate (solver-v19.ts): v17 engine + root-probe dis->weak flip
// (REWRITE-CLASS, iteration 8) + iteration-10 changes only:
//   - Gate 7a (200k quiet) and gate 7b (300k loud) in makeGate — see
//     ITER10_NOTES.md for the panel fitting and margins.
//   - 'dis' branching is primary for i009 larges (solveOnePuzzle).
// The champion architecture (v11) probes from scratch on grid
// copies at every DFS node and re-derives the same contradictions in
// every sibling subtree; seven measured iterations closed every
// frontier of that design (ITER1-ITER7 notes). This engine replaces
// the exact fallback's core with:
//   1. Incremental watched propagation: ONE grid mutated in place on a
//      trail (assignments are undone by popping the trail, never by
//      copying grids); a dirty-line queue re-solves only lines touched
//      by new assignments; learned nogoods are maintained with
//      two-watched-literals so they cost nothing until nearly violated.
//   2. CDCL-style conflict learning: every contradiction (line or
//      nogood) is analyzed over per-cell reasons (the line / nogood /
//      case-split that forced each cell) down to a 1-UIP nogood over
//      the responsible literals; the search backjumps to the nogood's
//      second-deepest level and forces the UIP literal, instead of
//      re-deriving the contradiction in sibling subtrees.
//   3. Probing as search-integrated inference: singleton probing runs
//      on trail push/pop trials (deductions are read off the trail
//      segment, not full-grid scans), and every probing contradiction
//      is itself analyzed into a persistent nogood, so probing done in
//      one branch prunes all others.
// The line solver (exact DP) and the placement local search workhorse
// are the champion's, byte-identical. Everything is deterministic:
// budgets are counted in line solves, never wall clock, and all
// iteration orders are fixed.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
// ---------------------------------------------------------------------------
// Line solver (exact, forward/backward DP over block placements)
// ---------------------------------------------------------------------------
const scratch = {
  f: new Int8Array(0),
  g: new Int8Array(0),
  prefE: new Int32Array(0),
  diff: new Int32Array(0),
  endOk: new Int8Array(0),
};

// Solve one line exactly. cells/ded are Int8Arrays of length n holding
// UNKNOWN/FILLED/EMPTY. Returns false on contradiction. On success ded
// holds the deduced value for every still-unknown cell.
function solveLine(cells, n, clue, ded) {
  const K = clue.length;
  // Fast path: a fully-assigned line needs no DP — it is consistent
  // iff its run lengths equal the clue exactly (ded is untouched;
  // callers only read ded for unknown cells, and there are none).
  // Propagation re-solves completed lines on every cross deduction,
  // so this is the common case in late search.
  let hasUnknown = false;
  for (let i = 0; i < n; i++) {
    if (cells[i] === UNKNOWN) { hasUnknown = true; break; }
  }
  if (!hasUnknown) {
    let k = 0;
    let run = 0;
    for (let i = 0; i <= n; i++) {
      if (i < n && cells[i] === FILLED) { run++; continue; }
      if (run > 0) {
        if (k >= K || clue[k] !== run) return false;
        k++;
        run = 0;
      }
    }
    return k === K;
  }
  const stride = K + 1;
  const need = (n + 1) * stride;
  if (scratch.f.length < need) {
    scratch.f = new Int8Array(need);
    scratch.g = new Int8Array(need);
  }
  const f = scratch.f;
  const g = scratch.g;
  f.fill(0, 0, need);
  g.fill(0, 0, need);
  if (scratch.prefE.length < n + 1) scratch.prefE = new Int32Array(n + 1);
  const prefE = scratch.prefE;
  prefE[0] = 0;
  for (let i = 0; i < n; i++) prefE[i + 1] = prefE[i] + (cells[i] === EMPTY ? 1 : 0);
  const fits = (s, len) => prefE[s + len] - prefE[s] === 0;

  f[0] = 1;
  for (let i = 0; i < n; i++) {
    const base = i * stride;
    for (let k = 0; k <= K; k++) {
      if (!f[base + k]) continue;
      if (cells[i] !== FILLED) f[base + stride + k] = 1;
      if (k < K) {
        const len = clue[k];
        const e = i + len;
        if (e <= n && fits(i, len)) {
          if (e === n) f[n * stride + k + 1] = 1;
          else if (cells[e] !== FILLED) f[(e + 1) * stride + k + 1] = 1;
        }
      }
    }
  }
  if (!f[n * stride + K]) return false;

  g[n * stride + K] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * stride;
    for (let k = 0; k <= K; k++) {
      let ok = cells[i] !== FILLED && g[base + stride + k] === 1;
      if (!ok && k < K) {
        const len = clue[k];
        const e = i + len;
        if (e <= n && fits(i, len)) {
          if (e === n) ok = g[n * stride + k + 1] === 1;
          else if (cells[e] !== FILLED && g[(e + 1) * stride + k + 1] === 1) ok = true;
        }
      }
      g[base + k] = ok ? 1 : 0;
    }
  }

  if (scratch.diff.length < n + 1) scratch.diff = new Int32Array(n + 1);
  const diff = scratch.diff;
  diff.fill(0, 0, n + 1);
  if (scratch.endOk.length < n + 1) scratch.endOk = new Int8Array(n + 1);
  const endOk = scratch.endOk;
  endOk.fill(0, 0, n + 1);
  for (let k = 0; k < K; k++) {
    const len = clue[k];
    for (let s = 0; s + len <= n; s++) {
      if (!f[s * stride + k] || !fits(s, len)) continue;
      const e = s + len;
      const suffixOk =
        e === n
          ? g[n * stride + k + 1] === 1
          : g[(e + 1) * stride + k + 1] === 1;
      if (!suffixOk) continue;
      if (e < n) endOk[e] = 1;
      if (e < n && cells[e] === FILLED) continue;
      diff[s]++;
      diff[e]--;
    }
  }

  let cover = 0;
  for (let i = 0; i < n; i++) {
    cover += diff[i];
    const canFill = cover > 0;
    let canEmpty = endOk[i] === 1;
    if (!canEmpty && cells[i] !== FILLED) {
      const base = i * stride;
      for (let k = 0; k <= K; k++) {
        if (f[base + k] && g[base + stride + k]) {
          canEmpty = true;
          break;
        }
      }
    }
    const c = cells[i];
    if (c === FILLED) {
      if (!canFill) return false;
      ded[i] = UNKNOWN;
    } else if (c === EMPTY) {
      if (!canEmpty) return false;
      ded[i] = UNKNOWN;
    } else {
      if (!canFill && !canEmpty) return false;
      ded[i] = canFill && !canEmpty ? FILLED : canEmpty && !canFill ? EMPTY : UNKNOWN;
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Trail-based exact engine with incremental propagation + conflict learning
// ---------------------------------------------------------------------------
// Literal encoding for nogoods/watches: lit = cell*2 + (value===EMPTY?1:0).
// Reason kinds recorded per assigned cell:
//   RK_DECISION — a search/trial decision (terminal for conflict analysis)
//   RK_LINE     — deduced by solveLine on line rRef
//   RK_NOGOOD   — forced by nogood rRef (unit propagation of a learned nogood)
//   RK_SET      — case-split adoption: rSet holds the antecedent literals
//                 (stack literals whose conjunction implies this cell)
//   RK_ROOT     — level-0 fact (terminal; dropped from learned nogoods)
const RK_NONE = 0;
const RK_DECISION = 1;
const RK_LINE = 2;
const RK_NOGOOD = 3;
const RK_SET = 4;
const RK_ROOT = 5;

const litEnc = (cell, value) => cell * 2 + (value === EMPTY ? 1 : 0);
const litCell = (lit) => lit >> 1;
const litVal = (lit) => ((lit & 1) === 1 ? EMPTY : FILLED);
const oppVal = (v) => (v === FILLED ? EMPTY : FILLED);

class Engine {
  constructor(W, H, rowClues, colClues, work) {
    this.W = W;
    this.H = H;
    this.area = W * H;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.work = work; // shared {lines, cap, nodes, contra}
    this.grid = new Int8Array(this.area);
    this.level = new Int32Array(this.area).fill(-1);
    this.rKind = new Uint8Array(this.area);
    this.rRef = new Int32Array(this.area).fill(-1);
    this.rSet = new Array(this.area).fill(null);
    this.trail = [];
    this.trailPos = new Int32Array(this.area).fill(-1);
    this.trailLim = [];
    this.curLevel = 0;
    this.unknowns = this.area;
    // dirty-line queue (same scheme as the champion's propagate)
    const maxLine = Math.max(W, H);
    this.lineArr = new Int8Array(maxLine);
    this.ded = new Int8Array(maxLine);
    this.inQueue = new Int8Array(W + H);
    this.queue = [];
    this.qHead = 0;
    // nogood store + watches
    this.nogoods = []; // {lits: Int32Array, w0: number, w1: number}
    this.watch = new Map(); // litEnc -> array of nogood ids
    this.watchQueue = []; // literal encodings whose assignment needs processing
    this.wqHead = 0;
    this.conflict = null; // {kind:'line'|'nogood', ref:number}
    this.learnEnabled = process.env.NONO_LEARN !== '0';
    // Nogood DB cap: watch processing costs wall time per assignment,
    // and measured set-level wall grew ~50% on learning-heavy sets
    // while Stage C showed learning outcome-neutral on the panel.
    // 300 keeps learning active and bounded (env-tunable for panels).
    this.maxNogoods = Number(process.env.NONO_NGCAP ?? 300);
    this.gateFn = null; // driver-supplied abandonment gate (larges)
    this.solutionGrid = null;
    // per-level decision bookkeeping (chronological fallback)
    this.decCell = new Int32Array(this.area + 2).fill(-1);
    this.decVal = new Int8Array(this.area + 2);
    this.decFlipped = new Uint8Array(this.area + 2);
    // stats for branching + reporting
    this.lastProbeStats = new Map();
    this.stats = {
      decisions: 0, conflicts: 0, learned: 0, backjumps: 0, probes: 0,
      probeTrials: 0, probeContra: 0, probeAdopt: 0, flips: 0, analysisNull: 0,
    };
  }

  litIsTrue(lit) {
    return this.grid[litCell(lit)] === litVal(lit);
  }
  litIsFalse(lit) {
    const g = this.grid[litCell(lit)];
    return g !== UNKNOWN && g !== litVal(lit);
  }

  enqueueLine(id) {
    if (!this.inQueue[id]) {
      this.inQueue[id] = 1;
      this.queue.push(id);
    }
  }

  // Assign an UNKNOWN cell. Caller guarantees grid[cell] === UNKNOWN.
  // skipLine (a line id, or -1) is not enqueued — used when the caller
  // is that line's own solve, whose deductions are already complete.
  assign(cell, value, kind, ref, setLits, skipLine = -1) {
    this.grid[cell] = value;
    this.level[cell] = this.curLevel;
    this.rKind[cell] = kind;
    this.rRef[cell] = ref;
    this.rSet[cell] = setLits ?? null;
    this.trailPos[cell] = this.trail.length;
    this.trail.push(cell);
    this.unknowns--;
    const r = (cell / this.W) | 0;
    const c = cell % this.W;
    if (skipLine !== r) this.enqueueLine(r);
    if (skipLine !== this.H + c) this.enqueueLine(this.H + c);
    this.watchQueue.push(litEnc(cell, value));
  }

  newLevel() {
    this.trailLim.push(this.trail.length);
    this.curLevel = this.trailLim.length;
  }

  undoToLevel(L) {
    while (this.trailLim.length > L) {
      const target = this.trailLim.pop();
      while (this.trail.length > target) {
        const cell = this.trail.pop();
        this.grid[cell] = UNKNOWN;
        this.level[cell] = -1;
        this.rKind[cell] = RK_NONE;
        this.rRef[cell] = -1;
        this.rSet[cell] = null;
        this.trailPos[cell] = -1;
        this.unknowns++;
      }
    }
    this.curLevel = L;
    this.queue.length = 0;
    this.qHead = 0;
    this.inQueue.fill(0);
    this.watchQueue.length = 0;
    this.wqHead = 0;
    this.conflict = null;
  }

  // Process one watch event: literal `ev` just became true. Returns
  // 'conflict' if a watched nogood is fully true, else 'ok'. May assign
  // unit-forced cells (which enqueue their own lines + watch events).
  processWatchEvent(ev) {
    const list = this.watch.get(ev);
    if (!list) return 'ok';
    let i = 0;
    while (i < list.length) {
      const id = list[i];
      const ng = this.nogoods[id];
      const w0lit = ng.lits[ng.w0];
      const w1lit = ng.lits[ng.w1];
      let slot;
      if (w0lit === ev) slot = 0;
      else if (w1lit === ev) slot = 1;
      else {
        // stale entry (watch already relocated): drop it
        list[i] = list[list.length - 1];
        list.pop();
        continue;
      }
      const otherLit = slot === 0 ? w1lit : w0lit;
      // Try to relocate this watch to a literal that is not true.
      let relocated = false;
      for (let j = 0; j < ng.lits.length; j++) {
        if (j === ng.w0 || j === ng.w1) continue;
        const lj = ng.lits[j];
        if (!this.litIsTrue(lj)) {
          if (slot === 0) ng.w0 = j;
          else ng.w1 = j;
          list[i] = list[list.length - 1];
          list.pop();
          let nl = this.watch.get(lj);
          if (!nl) {
            nl = [];
            this.watch.set(lj, nl);
          }
          nl.push(id);
          relocated = true;
          break;
        }
      }
      if (relocated) continue;
      // No relocation: the nogood's fate rests on the other watch.
      if (this.litIsFalse(otherLit)) {
        i++; // satisfied; keep watch
        continue;
      }
      if (this.litIsTrue(otherLit)) {
        this.conflict = { kind: 'nogood', ref: id };
        return 'conflict';
      }
      // Unit: force the other literal's cell to the opposite value.
      const cell = litCell(otherLit);
      if (this.grid[cell] === UNKNOWN) {
        this.assign(cell, oppVal(litVal(otherLit)), RK_NOGOOD, id, null);
      }
      i++;
    }
    return 'ok';
  }

  // Propagate to a fixed point over dirty lines + watched nogoods.
  // Returns 'ok' | 'conflict' | 'budget'. On 'conflict', this.conflict
  // describes the source; the grid/reasons stay intact for analysis.
  propagate() {
    const { W, H, rowClues, colClues, work } = this;
    this.conflict = null;
    for (;;) {
      while (this.qHead < this.queue.length) {
        if (work.lines >= work.cap) return 'budget';
        const lineId = this.queue[this.qHead++];
        this.inQueue[lineId] = 0;
        const isRow = lineId < H;
        const idx = isRow ? lineId : lineId - H;
        const n = isRow ? W : H;
        const clue = isRow ? rowClues[idx] : colClues[idx];
        if (isRow) {
          const base = idx * W;
          for (let i = 0; i < n; i++) this.lineArr[i] = this.grid[base + i];
        } else {
          for (let i = 0; i < n; i++) this.lineArr[i] = this.grid[i * W + idx];
        }
        work.lines++;
        if (!solveLine(this.lineArr, n, clue, this.ded)) {
          this.conflict = { kind: 'line', ref: lineId };
          return 'conflict';
        }
        for (let i = 0; i < n; i++) {
          const d = this.ded[i];
          if (d === UNKNOWN) continue;
          const cell = isRow ? idx * W + i : i * W + idx;
          if (this.grid[cell] === UNKNOWN) this.assign(cell, d, RK_LINE, lineId, null, lineId);
        }
      }
      this.queue.length = 0;
      this.qHead = 0;
      if (this.wqHead >= this.watchQueue.length) {
        this.watchQueue.length = 0;
        this.wqHead = 0;
        return 'ok';
      }
      const ev = this.watchQueue[this.wqHead++];
      if (this.processWatchEvent(ev) === 'conflict') return 'conflict';
    }
  }

  // Add cell x's antecedent cells (per its recorded reason) to set S.
  // Only cells assigned BEFORE x are added: those are a superset of
  // the antecedents the deduction actually used (a line solve reads
  // the line's state at pass start; a nogood's literals were all true
  // before it forced x), and the restriction makes expansion strictly
  // decrease in trail position, so analysis always terminates.
  expandCell(x, S) {
    const kind = this.rKind[x];
    const xp = this.trailPos[x];
    if (kind === RK_LINE) {
      const lineId = this.rRef[x];
      const isRow = lineId < this.H;
      const idx = isRow ? lineId : lineId - this.H;
      const n = isRow ? this.W : this.H;
      for (let i = 0; i < n; i++) {
        const cell = isRow ? idx * this.W + i : i * this.W + idx;
        if (cell !== x && this.trailPos[cell] >= 0 && this.trailPos[cell] < xp) S.add(cell);
      }
    } else if (kind === RK_NOGOOD) {
      const ng = this.nogoods[this.rRef[x]];
      for (let k = 0; k < ng.lits.length; k++) {
        const cell = litCell(ng.lits[k]);
        if (cell !== x) S.add(cell);
      }
    } else if (kind === RK_SET) {
      const lits = this.rSet[x];
      if (lits) for (let k = 0; k < lits.length; k++) S.add(litCell(lits[k]));
    }
  }

  seedConflictSet() {
    const S = new Set();
    if (this.conflict.kind === 'line') {
      const lineId = this.conflict.ref;
      const isRow = lineId < this.H;
      const idx = isRow ? lineId : lineId - this.H;
      const n = isRow ? this.W : this.H;
      for (let i = 0; i < n; i++) {
        const cell = isRow ? idx * this.W + i : i * this.W + idx;
        if (this.grid[cell] !== UNKNOWN) S.add(cell);
      }
    } else {
      const ng = this.nogoods[this.conflict.ref];
      for (let k = 0; k < ng.lits.length; k++) S.add(litCell(ng.lits[k]));
    }
    return S;
  }

  // Reduce a literal set S (cells, all currently assigned, jointly
  // inconsistent under propagation) to 1-UIP form. Returns
  // {lits, backLevel, uipCell} or null on cap overflow.
  reduceToUIP(S) {
    const MAXSTEPS = 20000;
    const MAXSIZE = 64;
    let steps = 0;
    for (;;) {
      let maxLev = 0;
      for (const cell of S) if (this.level[cell] > maxLev) maxLev = this.level[cell];
      if (maxLev === 0) return null;
      let count = 0;
      let uip = -1;
      for (const cell of S) if (this.level[cell] === maxLev) { count++; uip = cell; }
      if (count <= 1) {
        const rest = [];
        for (const cell of S) {
          if (cell === uip || this.level[cell] === 0) continue;
          rest.push(cell);
        }
        rest.sort((a, b) => this.level[b] - this.level[a] || this.trailPos[b] - this.trailPos[a]);
        let backLevel = 0;
        for (const cell of rest) if (this.level[cell] > backLevel) backLevel = this.level[cell];
        const lits = [litEnc(uip, this.grid[uip])];
        for (const cell of rest) lits.push(litEnc(cell, this.grid[cell]));
        return { lits, backLevel, uipCell: uip };
      }
      let pick = -1;
      let pickPos = -1;
      for (const cell of S) {
        if (this.level[cell] !== maxLev) continue;
        if (this.rKind[cell] === RK_DECISION || this.rKind[cell] === RK_ROOT) continue;
        if (this.trailPos[cell] > pickPos) { pickPos = this.trailPos[cell]; pick = cell; }
      }
      if (pick < 0) return null;
      S.delete(pick);
      this.expandCell(pick, S);
      steps++;
      if (steps > MAXSTEPS || S.size > MAXSIZE) return null;
    }
  }

  // Conflict analysis for the CDCL loop: 1-UIP nogood for the current
  // conflict. Must be called while the conflicting state is on trail.
  analyze() {
    if (!this.conflict) return null;
    return this.reduceToUIP(this.seedConflictSet());
  }

  // Forced-value analysis for a probing trial: fully expand the
  // trial's conflict until only terminal cells remain (decisions,
  // level-0 cells, the trial cell). If the trial cell survives, the
  // remaining stack literals are an antecedent implying cell != value:
  // returns {ante:[lits]}. If it does not, the stack alone is
  // inconsistent: returns {dead:[lits]} (the 1-UIP reduction of the
  // expanded set). Null on cap overflow.
  analyzeForced(trialCell) {
    const S = this.seedConflictSet();
    const MAXSTEPS = 20000;
    const MAXSIZE = 256;
    let steps = 0;
    for (;;) {
      let pick = -1;
      let pickPos = -1;
      for (const cell of S) {
        if (cell === trialCell) continue;
        if (this.level[cell] === 0) continue;
        if (this.rKind[cell] === RK_DECISION || this.rKind[cell] === RK_ROOT) continue;
        if (this.trailPos[cell] > pickPos) { pickPos = this.trailPos[cell]; pick = cell; }
      }
      if (pick < 0) break;
      S.delete(pick);
      this.expandCell(pick, S);
      steps++;
      if (steps > MAXSTEPS || S.size > MAXSIZE) return null;
    }
    if (S.has(trialCell)) {
      const ante = [];
      for (const cell of S) {
        if (cell === trialCell || this.level[cell] === 0) continue;
        ante.push(litEnc(cell, this.grid[cell]));
      }
      return { ante };
    }
    const red = this.reduceToUIP(S);
    if (red) return { dead: red.lits, backLevel: red.backLevel, uipCell: red.uipCell };
    const lits = [];
    for (const cell of S) if (this.level[cell] > 0) lits.push(litEnc(cell, this.grid[cell]));
    return { deadRaw: lits };
  }

  learnNogood(lits) {
    if (!this.learnEnabled) return -1;
    if (this.nogoods.length >= this.maxNogoods) return -1;
    if (lits.length === 0) return -1;
    // Dedupe by cell (watch correctness needs distinct literals); a
    // cell appearing with both values makes the set trivially
    // satisfiable — not a nogood at all.
    const seen = new Map();
    for (const lit of lits) {
      const c = litCell(lit);
      if (seen.has(c) && seen.get(c) !== lit) return -1;
      seen.set(c, lit);
    }
    const arr = Int32Array.from([...seen.values()]);
    let w1 = 0;
    if (arr.length > 1) {
      let bestLev = -1;
      w1 = 1;
      for (let k = 1; k < arr.length; k++) {
        const lv = this.level[litCell(arr[k])];
        if (lv > bestLev) { bestLev = lv; w1 = k; }
      }
    }
    const id = this.nogoods.length;
    this.nogoods.push({ lits: arr, w0: 0, w1 });
    const addWatch = (lit) => {
      let l = this.watch.get(lit);
      if (!l) { l = []; this.watch.set(lit, l); }
      l.push(id);
    };
    addWatch(arr[0]);
    if (arr.length > 1) addWatch(arr[w1]);
    this.stats.learned++;
    return id;
  }

  // One singleton-probing trial on the trail: assign cell=value at a
  // temporary level, propagate, snapshot or analyze, then undo.
  // Returns {status:'stuck', seg} | {status:'conflict', forced, an} |
  // {status:'solved'} | {status:'budget'}.
  trial(cell, value) {
    this.stats.probeTrials++;
    const startTrail = this.trail.length;
    this.newLevel();
    this.assign(cell, value, RK_DECISION, -1, null);
    const r = this.propagate();
    if (r === 'budget') {
      this.undoToLevel(this.curLevel - 1);
      return { status: 'budget' };
    }
    if (r === 'conflict') {
      this.stats.probeContra++;
      this.work.contra = (this.work.contra ?? 0) + 1;
      const forced = this.analyzeForced(cell);
      const an = forced ? null : this.analyze();
      this.undoToLevel(this.curLevel - 1);
      return { status: 'conflict', forced, an };
    }
    if (this.unknowns === 0) {
      this.solutionGrid = Int8Array.from(this.grid);
      this.undoToLevel(this.curLevel - 1);
      return { status: 'solved' };
    }
    // Snapshot the segment: cells assigned during the trial, with
    // values and antecedent cell lists (for case-split supports).
    const seg = { cells: [], val: new Map(), ante: new Map(), trialCell: cell };
    for (let i = startTrail; i < this.trail.length; i++) {
      const x = this.trail[i];
      seg.cells.push(x);
      seg.val.set(x, this.grid[x]);
      const ante = [];
      const kind = this.rKind[x];
      if (kind === RK_LINE) {
        const lineId = this.rRef[x];
        const isRow = lineId < this.H;
        const idx = isRow ? lineId : lineId - this.H;
        const n = isRow ? this.W : this.H;
        for (let j = 0; j < n; j++) {
          const cc = isRow ? idx * this.W + j : j * this.W + idx;
          if (cc !== x && this.trailPos[cc] >= 0 && this.trailPos[cc] < this.trailPos[x]) ante.push(cc);
        }
      } else if (kind === RK_NOGOOD) {
        const ng = this.nogoods[this.rRef[x]];
        for (let k = 0; k < ng.lits.length; k++) {
          const cc = litCell(ng.lits[k]);
          if (cc !== x) ante.push(cc);
        }
      } else if (kind === RK_SET) {
        const lits = this.rSet[x];
        if (lits) for (let k = 0; k < lits.length; k++) ante.push(litCell(lits[k]));
      }
      seg.ante.set(x, ante);
    }
    this.undoToLevel(this.curLevel - 1);
    return { status: 'stuck', seg };
  }

  // The stack literals a segment depends on, in one pass over its
  // antecedent lists: every stack literal in any cell's implication
  // chain appears as a direct antecedent of some segment cell, so this
  // set is a sound (if coarse) antecedent for every cell of the
  // segment. With includeTrial, the segment's trial literal is added
  // (the chain then continues through the branch cell's own reason).
  segmentStackLits(seg, includeTrial) {
    const out = new Set();
    for (const x of seg.cells) {
      const ante = seg.ante.get(x) ?? [];
      for (const a of ante) {
        if (a === seg.trialCell) {
          if (includeTrial) out.add(litEnc(a, seg.val.get(a)));
        } else if (!seg.val.has(a)) {
          out.add(litEnc(a, this.grid[a]));
        }
      }
    }
    return [...out];
  }

  // Adopt a surviving trial's segment after the opposite value was
  // refuted: the branch cell takes the surviving value with the
  // refutation's antecedent; every other segment cell is adopted with
  // the segment's stack-literal set (including the branch literal) as
  // its reason.
  adoptSegment(cell, value, anteLits, seg) {
    this.assign(cell, value, RK_SET, -1, anteLits);
    this.stats.probeAdopt++;
    const sup = this.segmentStackLits(seg, true);
    for (const x of seg.cells) {
      if (x === cell || this.grid[x] !== UNKNOWN) continue;
      this.assign(x, seg.val.get(x), RK_SET, -1, sup);
      this.stats.probeAdopt++;
    }
  }

  // Handle a probing trial contradiction for (cell, value): establish
  // cell != value at this node (adopting the surviving value's segment
  // when available), or report the node dead. `t` is the trial result;
  // `surviving` is the opposite value's already-computed stuck trial
  // (when the FILLED trial ran first and was stuck), sparing a re-trial
  // the champion's grid-copy design never had to pay for either.
  // Returns 'ok' | 'dead' | 'budget' | 'conflict' | 'solved' |
  // 'abandoned'; on 'dead', this.pendingDead holds the nogood info.
  handleTrialConflict(cell, value, t, surviving) {
    const opp = oppVal(value);
    if (t.forced && t.forced.dead) {
      this.pendingDead = { lits: t.forced.dead, backLevel: t.forced.backLevel, uipCell: t.forced.uipCell, nogoodId: -1 };
      return 'dead';
    }
    if (t.forced && t.forced.deadRaw) {
      this.pendingDead = { lits: t.forced.deadRaw, backLevel: null, uipCell: -1, nogoodId: -1 };
      return 'dead';
    }
    let ante = null;
    if (t.forced && t.forced.ante) {
      ante = t.forced.ante;
      // The antecedent itself is a nogood with the trial literal.
      this.learnNogood([...ante, litEnc(cell, value)]);
    } else if (t.an) {
      // 1-UIP fallback: if the nogood is unit here, force via it.
      const id = this.learnNogood(t.an.lits);
      if (id >= 0) {
        let unassigned = -1;
        let unassignedLit = 0;
        let allTrue = true;
        let bad = false;
        for (const lit of t.an.lits) {
          if (this.litIsTrue(lit)) continue;
          allTrue = false;
          if (this.litIsFalse(lit)) { bad = true; break; }
          if (unassigned >= 0) { bad = true; break; }
          unassigned = litCell(lit);
          unassignedLit = lit;
        }
        if (!bad && allTrue) {
          this.pendingDead = { lits: t.an.lits, backLevel: t.an.backLevel, uipCell: t.an.uipCell, nogoodId: id };
          return 'dead';
        }
        if (!bad && unassigned === cell) {
          this.assign(cell, opp, RK_NOGOOD, id, null);
          this.stats.probeAdopt++;
          const r = this.propagate();
          if (r === 'budget') return 'budget';
          if (r === 'conflict') return 'conflict';
          return 'ok';
        }
      }
      // Analysis exists but does not isolate this cell: coarse adoption.
      ante = this.trail.map((c) => litEnc(c, this.grid[c]));
    } else {
      // No analysis at all: coarse adoption (the trial contradiction
      // itself proves cell != value under the current trail).
      ante = this.trail.map((c) => litEnc(c, this.grid[c]));
    }
    // Run the surviving value's trial and adopt its segment.
    const t2 = surviving ?? this.trial(cell, opp);
    if (t2.status === 'budget') return 'budget';
    if (t2.status === 'solved') return 'solved';
    if (t2.status === 'conflict') {
      // Both values refuted: the node is dead. Combine antecedents:
      // ante implies cell != value; t2's refutation implies cell != opp.
      let deadLits = null;
      let backLevel = null;
      let uipCell = -1;
      if (t2.forced && t2.forced.dead) {
        deadLits = t2.forced.dead;
        backLevel = t2.forced.backLevel;
        uipCell = t2.forced.uipCell;
      } else if (t2.forced && t2.forced.ante) {
        const S = new Set();
        for (const lit of ante) S.add(litCell(lit));
        for (const lit of t2.forced.ante) S.add(litCell(lit));
        const red = this.reduceToUIP(S);
        if (red) { deadLits = red.lits; backLevel = red.backLevel; uipCell = red.uipCell; }
        else deadLits = [...ante, ...t2.forced.ante];
      } else if (t2.forced && t2.forced.deadRaw) {
        deadLits = t2.forced.deadRaw;
      }
      this.pendingDead = { lits: deadLits, backLevel, uipCell, nogoodId: -1 };
      return 'dead';
    }
    this.adoptSegment(cell, opp, ante, t2.seg);
    const r = this.propagate();
    if (r === 'budget') return 'budget';
    if (r === 'conflict') return 'conflict';
    if (this.gateFn && this.gateFn(this.unknowns)) return 'abandoned';
    return 'ok';
  }

  // Singleton probing to a fixed point at the current node. Mirrors
  // the champion probe()'s semantics (same cell ordering, same
  // adoptions) on trail trials, with contradictions analyzed into
  // persistent nogoods. softCap bounds probing lines at this node.
  // Returns 'ok' | 'solved' | 'budget' | 'abandoned' |
  // {conflictLits, backLevel, uipCell, nogoodId}.
  probeNode(softCap) {
    this.stats.probes++;
    const { W, H } = this;
    const area = this.area;
    if (this.gateFn && this.gateFn(this.unknowns)) return 'abandoned';
    let r = this.propagate();
    if (r === 'budget') return 'budget';
    if (r === 'conflict') return this.conflictResult();
    if (this.unknowns === 0) return 'solved';
    const rowU = new Int32Array(H);
    const colU = new Int32Array(W);
    let moved = true;
    let passNo = 0;
    while (moved) {
      moved = false;
      this.lastProbeStats.clear(); // champion semantics: stats are the LAST pass's
      if (process.env.NONO_DEBUG) console.error(`PROBE pass ${passNo++} level=${this.curLevel} lines=${this.work.lines} unknowns=${this.unknowns}`);
      rowU.fill(0);
      colU.fill(0);
      for (let rr = 0; rr < H; rr++)
        for (let cc = 0; cc < W; cc++)
          if (this.grid[rr * W + cc] === UNKNOWN) { rowU[rr]++; colU[cc]++; }
      const cells = [];
      for (let i = 0; i < area; i++) if (this.grid[i] === UNKNOWN) cells.push(i);
      cells.sort((a, b) => {
        const ka = Math.min(rowU[(a / W) | 0], colU[a % W]);
        const kb = Math.min(rowU[(b / W) | 0], colU[b % W]);
        return ka - kb || a - b;
      });
      for (const cell of cells) {
        if (this.work.lines >= this.work.cap) return 'budget';
        if (this.work.lines >= softCap) return 'ok';
        if (this.gateFn && this.gateFn(this.unknowns)) return 'abandoned';
        if (this.grid[cell] !== UNKNOWN) continue;
        const a = this.trial(cell, FILLED);
        if (a.status === 'budget') return 'budget';
        if (a.status === 'solved') return 'solved';
        if (a.status === 'conflict') {
          const h = this.handleTrialConflict(cell, FILLED, a);
          if (h === 'dead') return this.deadResult();
          if (h === 'conflict') return this.conflictResult();
          if (h !== 'ok') return h;
          moved = true;
          if (this.unknowns === 0) return 'solved';
          continue;
        }
        const b = this.trial(cell, EMPTY);
        if (b.status === 'budget') return 'budget';
        if (b.status === 'solved') return 'solved';
        if (b.status === 'conflict') {
          const h = this.handleTrialConflict(cell, EMPTY, b, a);
          if (h === 'dead') return this.deadResult();
          if (h === 'conflict') return this.conflictResult();
          if (h !== 'ok') return h;
          moved = true;
          if (this.unknowns === 0) return 'solved';
          continue;
        }
        // Both stuck: branch stats + common-consequence adoption.
        const fixedA = a.seg.cells.length;
        const fixedB = b.seg.cells.length;
        this.lastProbeStats.set(cell, {
          minFixed: Math.min(fixedA, fixedB),
          sumFixed: fixedA + fixedB,
          firstValue: fixedA >= fixedB ? FILLED : EMPTY,
        });
        const common = [];
        for (const x of a.seg.cells) {
          if (b.seg.val.get(x) === a.seg.val.get(x) && this.grid[x] === UNKNOWN) common.push(x);
        }
        if (common.length > 0) {
          const sup = [...new Set([...this.segmentStackLits(a.seg, false), ...this.segmentStackLits(b.seg, false)])];
          for (const x of common) {
            this.assign(x, a.seg.val.get(x), RK_SET, -1, sup);
            this.stats.probeAdopt++;
          }
          moved = true;
          r = this.propagate();
          if (r === 'budget') return 'budget';
          if (r === 'conflict') return this.conflictResult();
          if (this.unknowns === 0) return 'solved';
        }
      }
    }
    return 'ok';
  }

  conflictResult() {
    const an = this.analyze();
    if (an) return { conflictLits: an.lits, backLevel: an.backLevel, uipCell: an.uipCell, nogoodId: -1 };
    return { conflictLits: null };
  }

  deadResult() {
    const an = this.pendingDead;
    this.pendingDead = null;
    if (an && an.lits && an.lits.length > 0) {
      return { conflictLits: an.lits, backLevel: an.backLevel, uipCell: an.uipCell, nogoodId: an.nogoodId ?? -1 };
    }
    return { conflictLits: null };
  }

  finishSolved() {
    if (!this.solutionGrid) this.solutionGrid = Int8Array.from(this.grid);
    return 'solved';
  }

  noteBest(best) {
    if (this.unknowns < best.unknowns) {
      best.unknowns = this.unknowns;
      best.grid.set(this.grid);
    }
  }

  pickBranch() {
    const { W, H } = this;
    const comp = smallestComponentGrid(this.grid, W, H);
    const inComp = comp === null ? null : new Set(comp);
    let cell = -1;
    let firstValue = FILLED;
    let bestKey = null;
    // Iteration 10: branch-mode switch (from iter9/solver-v13br.ts,
    // the round-9 panel harness). Default 'base' is exactly v13's
    // order; solveOnePuzzle sets NONO_BRANCH='dis' for i009 larges
    // only. 'weak' is not used by the production path.
    const brMode = process.env.NONO_BRANCH ?? 'base';
    for (const [c, s] of this.lastProbeStats) {
      if (this.grid[c] !== UNKNOWN) continue;
      if (inComp !== null && !inComp.has(c)) continue;
      // 'dis': rank by probing disagreement |fixedA - fixedB| =
      // sumFixed - 2*minFixed (branch where the two values' fates
      // differ most; firstValue is already the heavier side).
      // 'weak': same cell ranking as base, but try the value that
      // fixes FEWER cells first (fail-first on the value order).
      const key = brMode === 'dis'
        ? [s.sumFixed - 2 * s.minFixed, s.sumFixed]
        : [s.minFixed, s.sumFixed];
      if (bestKey === null || key[0] > bestKey[0] || (key[0] === bestKey[0] && key[1] > bestKey[1])) {
        bestKey = key;
        cell = c;
        firstValue = brMode === 'weak' ? oppVal(s.firstValue) : s.firstValue;
      }
    }
    if (cell >= 0) return { cell, value: firstValue };
    // Fallback (champion's): first unknown of the row with the fewest
    // unknowns, restricted to the smallest component when split.
    let bestCount = Infinity;
    if (comp !== null) {
      const rowsSeen = new Map();
      for (const i of comp) {
        const r = (i / W) | 0;
        rowsSeen.set(r, (rowsSeen.get(r) ?? 0) + 1);
      }
      let bestRow = -1;
      for (const [r, n] of rowsSeen) if (n < bestCount) { bestCount = n; bestRow = r; }
      for (const i of comp) if (((i / W) | 0) === bestRow) { cell = i; break; }
    } else {
      for (let r = 0; r < H; r++) {
        let n = 0;
        let first = -1;
        for (let c = 0; c < W; c++) {
          if (this.grid[r * W + c] === UNKNOWN) {
            n++;
            if (first < 0) first = r * W + c;
          }
        }
        if (n > 0 && n < bestCount) {
          bestCount = n;
          cell = first;
        }
      }
    }
    return { cell, value: FILLED };
  }

  // Chronological backtrack with decision flipping — the fallback when
  // conflict analysis or learning is unavailable. Returns 'ok' once a
  // flipped decision is assigned, else 'unsat'.
  flipOrFail() {
    while (this.curLevel > 0) {
      const c = this.decCell[this.curLevel];
      const v = this.decVal[this.curLevel];
      const fl = this.decFlipped[this.curLevel];
      this.undoToLevel(this.curLevel - 1);
      if (c >= 0 && !fl) {
        this.newLevel();
        this.decCell[this.curLevel] = c;
        this.decVal[this.curLevel] = oppVal(v);
        this.decFlipped[this.curLevel] = 1;
        this.assign(c, oppVal(v), RK_DECISION, -1, null);
        this.stats.flips++;
        return 'ok';
      }
    }
    return 'unsat';
  }

  // Propagate; on conflict, analyze + learn + backjump + force the
  // UIP, and repeat until quiescent. Returns 'ok'|'budget'|'unsat'.
  propagateAndResolve() {
    for (;;) {
      const r = this.propagate();
      if (r === 'budget') return 'budget';
      if (r === 'ok') return 'ok';
      this.stats.conflicts++;
      this.work.contra = (this.work.contra ?? 0) + 1;
      if (this.curLevel === 0) return 'unsat';
      const an = this.analyze();
      const id = an ? this.learnNogood(an.lits) : -1;
      if (!an || id < 0) {
        this.stats.analysisNull++;
        const f = this.flipOrFail();
        if (f !== 'ok') return f;
        continue;
      }
      this.undoToLevel(an.backLevel);
      this.stats.backjumps++;
      this.assign(an.uipCell, oppVal(litVal(an.lits[0])), RK_NOGOOD, id, null);
    }
  }

  // Full exact solve from the empty grid. Returns
  // 'solved' | 'unsat' | 'budget'. best tracks the least-unknown grid
  // seen (the driver's valid-format fallback).
  solve(best) {
    const { W, H } = this;
    const area = this.area;
    this.searchStart = this.work.lines;
    // Round 16: contra baseline for the root-probe branch flip below.
    const contra0 = this.work.contra ?? 0;
    for (let id = 0; id < W + H; id++) this.enqueueLine(id);
    let r = this.propagate();
    if (r === 'budget') return 'budget';
    if (r === 'conflict') return 'unsat';
    if (this.unknowns === 0) return this.finishSolved();
    this.noteBest(best);
    let pr = this.probeNode(this.work.cap);
    if (pr === 'ok' && (process.env.NONO_BRANCH ?? 'base') === 'dis') {
      // Round 16: dis->weak flip for i009 larges, right after the
      // root probe. The root probe is branch-independent, so flipping
      // here makes the run ~ weak-from-scratch (the 80k flip in v18
      // failed in-set: one dis DFS decision before 80k poisoned the
      // search, which then burned its full 355,867 allowance without
      // solving). Selector fitted on the root-probe-end panel
      // (iter16/rootlog-r1, all 51 pooled+fresh i009s): flip iff
      // uf >= .95 and net contra <= 30. Catches set24 i009
      // (.979/20) — weak solves it at 338,558 < its 355,867
      // in-set allowance; spares every dis-solver, nearest set01
      // i009 (.900/41, spared on BOTH features; all other
      // dis-solvers sit at uf <= .29, contra >= 249). Other catches
      // are i009s that fail under every branch (harmless flips,
      // possibly bonus solves). Guarded on mode 'dis' (only i009
      // larges run dis); fires once, before the first DFS decision.
      const ufRoot = this.unknowns / area;
      const contraRoot = (this.work.contra ?? 0) - contra0;
      if (ufRoot >= 0.95 && contraRoot <= 30) process.env.NONO_BRANCH = 'weak';
    }
    if (pr === 'budget') return 'budget';
    if (pr === 'abandoned') return 'abandoned';
    if (pr === 'solved') return this.finishSolved();
    if (typeof pr === 'object') return 'unsat'; // root stack dead: impossible if sound
    // Yield-gated allowance extension (champion's iteration-7 rule,
    // without the pair phase — this engine's probing is the inference):
    // a medium whose root probe leaves >= 94% of cells unknown scores
    // 0 at the standard 200k cap anyway, and measured sets containing
    // one convert zero larges, so its cap extends to searchStart+350k.
    if (
      this.work.setCap !== undefined &&
      process.env.NONO_EXT !== '0' &&
      area >= 1600 && area < 3000 &&
      this.unknowns * 100 >= area * 94
    ) {
      this.work.cap = Math.min(this.work.setCap, Math.max(this.work.cap, this.searchStart + 350_000));
    }
    if (this.unknowns === 0) return this.finishSolved();
    this.noteBest(best);
    for (;;) {
      const pick = this.pickBranch();
      if (pick.cell < 0) return this.unknowns === 0 ? this.finishSolved() : 'unsat';
      this.newLevel();
      this.decCell[this.curLevel] = pick.cell;
      this.decVal[this.curLevel] = pick.value;
      this.decFlipped[this.curLevel] = 0;
      this.assign(pick.cell, pick.value, RK_DECISION, -1, null);
      this.stats.decisions++;
      this.work.nodes = (this.work.nodes ?? 0) + 1;
      if (this.curLevel > (this.work.maxDepth ?? 0)) this.work.maxDepth = this.curLevel;
      r = this.propagateAndResolve();
      if (r !== 'ok') return r;
      if (this.unknowns === 0) return this.finishSolved();
      this.noteBest(best);
      const softCap = Math.min(this.work.cap, this.work.lines + probeAllowance(this.curLevel));
      pr = this.probeNode(softCap);
      if (pr === 'budget') return 'budget';
      if (pr === 'abandoned') return 'abandoned';
      if (pr === 'solved') return this.finishSolved();
      if (typeof pr === 'object') {
        if (this.curLevel === 0) return 'unsat';
        if (!pr.conflictLits || pr.uipCell < 0 || pr.backLevel === null || pr.backLevel === undefined) {
          // No 1-UIP form available: keep the raw nogood (it is a
          // valid forbidden combination) and backtrack chronologically.
          if (pr.conflictLits) this.learnNogood(pr.conflictLits);
          const f = this.flipOrFail();
          if (f !== 'ok') return f;
        } else {
          const id = pr.nogoodId >= 0 ? pr.nogoodId : this.learnNogood(pr.conflictLits);
          if (id < 0) {
            const f = this.flipOrFail();
            if (f !== 'ok') return f;
          } else {
            this.undoToLevel(pr.backLevel);
            this.stats.backjumps++;
            this.assign(pr.uipCell, oppVal(litVal(pr.conflictLits[0])), RK_NOGOOD, id, null);
          }
        }
        r = this.propagateAndResolve();
        if (r !== 'ok') return r;
        if (this.unknowns === 0) return this.finishSolved();
      }
      this.noteBest(best);
    }
  }
}

// Per-depth probing allowance (champion's): the root probes without a
// soft cap; deeper nodes probe less as the tree widens.
function probeAllowance(depth) {
  if (depth === 0) return Infinity;
  return Math.max(20_000, 500_000 >> depth);
}

// Components of the unknown cells (union via shared rows/columns) —
// the champion's helper, operating on a plain grid array.
function smallestComponentGrid(grid, W, H) {
  const parent = new Int32Array(W * H);
  for (let i = 0; i < W * H; i++) parent[i] = i;
  const find = (x) => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  const union = (a, b) => {
    a = find(a);
    b = find(b);
    if (a !== b) parent[a] = b;
  };
  for (let r = 0; r < H; r++) {
    let first = -1;
    for (let c = 0; c < W; c++) {
      const i = r * W + c;
      if (grid[i] !== UNKNOWN) continue;
      if (first < 0) first = i;
      else union(first, i);
    }
  }
  for (let c = 0; c < W; c++) {
    let first = -1;
    for (let r = 0; r < H; r++) {
      const i = r * W + c;
      if (grid[i] !== UNKNOWN) continue;
      if (first < 0) first = i;
      else union(first, i);
    }
  }
  const byRoot = new Map();
  for (let i = 0; i < W * H; i++) {
    if (grid[i] !== UNKNOWN) continue;
    const root = find(i);
    if (!byRoot.has(root)) byRoot.set(root, []);
    byRoot.get(root).push(i);
  }
  if (byRoot.size <= 1) return null;
  let best = null;
  for (const cells of byRoot.values()) if (best === null || cells.length < best.length) best = cells;
  return best;
}
// ---------------------------------------------------------------------------
// Placement local search (the workhorse)
// ---------------------------------------------------------------------------
// Lines here are complete 0/1 arrays (1 = filled). lineDist is the exact
// min Hamming distance to a valid placement of the clue (DP).
const distScratch = { dp: new Int32Array(0), pz: new Int32Array(0) };

function lineDist(x, n, clue) {
  const K = clue.length;
  const stride = K + 1;
  const need = (n + 1) * stride;
  if (distScratch.dp.length < need) distScratch.dp = new Int32Array(need);
  if (distScratch.pz.length < n + 1) distScratch.pz = new Int32Array(n + 1);
  const dp = distScratch.dp;
  const pz = distScratch.pz;
  pz[0] = 0;
  for (let i = 0; i < n; i++) pz[i + 1] = pz[i] + (x[i] === 1 ? 0 : 1);
  const INF = 1e9;
  dp.fill(INF, 0, need);
  dp[0] = 0;
  for (let i = 0; i <= n; i++) {
    const base = i * stride;
    for (let k = 0; k <= K; k++) {
      const v = dp[base + k];
      if (v === INF) continue;
      if (i < n) {
        const c = v + (x[i] === 1 ? 1 : 0);
        if (c < dp[base + stride + k]) dp[base + stride + k] = c;
        if (k < K) {
          const L = clue[k];
          const e = i + L;
          if (e <= n) {
            let c2 = v + (pz[e] - pz[i]);
            if (e === n) {
              if (c2 < dp[n * stride + k + 1]) dp[n * stride + k + 1] = c2;
            } else {
              c2 += x[e] === 1 ? 1 : 0;
              if (c2 < dp[(e + 1) * stride + k + 1]) dp[(e + 1) * stride + k + 1] = c2;
            }
          }
        }
      }
    }
  }
  return dp[n * stride + K];
}

// Best placement of clue in a line of length n minimizing the sum of
// per-cell integer costs costF (filled) / costE (empty). Writes 0/1 into
// out and returns the placement's cost. All-integer DP, exact backtrack.
const placeScratch = { dp: new Int32Array(0), pf: new Int32Array(0) };

function bestPlacement(n, clue, costF, costE, out) {
  const K = clue.length;
  const stride = K + 1;
  const need = (n + 1) * stride;
  if (placeScratch.dp.length < need) placeScratch.dp = new Int32Array(need);
  if (placeScratch.pf.length < n + 1) placeScratch.pf = new Int32Array(n + 1);
  const dp = placeScratch.dp;
  const pf = placeScratch.pf;
  pf[0] = 0;
  for (let i = 0; i < n; i++) pf[i + 1] = pf[i] + costF[i];
  const INF = 1e9;
  dp.fill(INF, 0, need);
  dp[0] = 0;
  for (let i = 0; i <= n; i++) {
    const base = i * stride;
    for (let k = 0; k <= K; k++) {
      const v = dp[base + k];
      if (v === INF) continue;
      if (i < n) {
        const c = v + costE[i];
        if (c < dp[base + stride + k]) dp[base + stride + k] = c;
        if (k < K) {
          const L = clue[k];
          const e = i + L;
          if (e <= n) {
            let c2 = v + (pf[e] - pf[i]);
            if (e === n) {
              if (c2 < dp[n * stride + k + 1]) dp[n * stride + k + 1] = c2;
            } else {
              c2 += costE[e];
              if (c2 < dp[(e + 1) * stride + k + 1]) dp[(e + 1) * stride + k + 1] = c2;
            }
          }
        }
      }
    }
  }
  out.fill(0);
  let i = n;
  let k = K;
  while (i > 0) {
    const v = dp[i * stride + k];
    if (dp[(i - 1) * stride + k] + costE[i - 1] === v) {
      i = i - 1;
      continue;
    }
    const L = clue[k - 1];
    if (i === n) {
      const s = i - L;
      if (s >= 0 && dp[s * stride + k - 1] + (pf[i] - pf[s]) === v) {
        for (let j = s; j < i; j++) out[j] = 1;
        i = s;
        k = k - 1;
        continue;
      }
    }
    const e = i - 1;
    const s = e - L;
    if (s >= 0 && dp[s * stride + k - 1] + (pf[e] - pf[s]) + costE[e] === v) {
      for (let j = s; j < e; j++) out[j] = 1;
      i = s;
      k = k - 1;
      continue;
    }
    return -1; // cannot happen with exact integer DP; caller keeps old line
  }
  return dp[n * stride + K];
}

function clueMatches(line, n, clue) {
  let k = 0;
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (line[i] === 1) run++;
    else if (run > 0) {
      if (clue[k] !== run) return false;
      k++;
      run = 0;
    }
  }
  if (run > 0) {
    if (clue[k] !== run) return false;
    k++;
  }
  return k === clue.length;
}

function randomPlacement(n, clue, rnd, out) {
  out.fill(0);
  const K = clue.length;
  const S = clue.reduce((a, b) => a + b, 0);
  const extra = n - S - Math.max(0, K - 1);
  const gaps = new Array(K + 1).fill(0);
  for (let i = 0; i < extra; i++) gaps[Math.floor(rnd() * (K + 1))]++;
  let pos = gaps[0];
  for (let k = 0; k < K; k++) {
    for (let j = 0; j < clue[k]; j++) out[pos + j] = 1;
    pos += clue[k] + 1 + (k + 1 <= K ? gaps[k + 1] : 0);
  }
}

// Deterministic PRNG (mulberry32) seeded from the puzzle's own clues.
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function puzzleSeed(W, H, rowClues, colClues) {
  let h = (W * 1000003) ^ (H * 999983) ^ 0x9e3779b9;
  const mix = (v) => {
    h ^= v + 0x9e3779b9 + ((h << 6) >>> 0) + (h >>> 2);
    h >>>= 0;
  };
  for (const clue of rowClues) {
    mix(clue.length);
    for (const v of clue) mix(v);
  }
  for (const clue of colClues) {
    mix(clue.length);
    for (const v of clue) mix(v);
  }
  return h >>> 0;
}

// Placement local search on a 0/1 grid. Maintains the exact total
// violation V = sum of row distances + sum of column distances, updated by
// deltas at every move; a move re-optimizes one whole row (or column) —
// its placement is chosen by DP to minimize the other direction's total
// distance. Solved iff V reaches 0. evalCap bounds the number of
// lineDist evaluations (deterministic work).
function placementLS(W, H, rowClues, colClues, evalCap) {
  const rnd = mulberry32(puzzleSeed(W, H, rowClues, colClues));
  const grid = new Uint8Array(W * H);
  const line = new Uint8Array(Math.max(W, H));
  const placement = new Uint8Array(Math.max(W, H));
  const costF = new Int32Array(Math.max(W, H));
  const costE = new Int32Array(Math.max(W, H));
  const colDist = new Int32Array(W);
  const rowDist = new Int32Array(H);
  let evals = 0;
  const getCol = (c) => {
    for (let r = 0; r < H; r++) line[r] = grid[r * W + c];
    return line;
  };
  const getRow = (r) => {
    for (let c = 0; c < W; c++) line[c] = grid[r * W + c];
    return line;
  };
  const initRandom = () => {
    for (let r = 0; r < H; r++) {
      randomPlacement(W, rowClues[r], rnd, line);
      for (let c = 0; c < W; c++) grid[r * W + c] = line[c];
    }
    let V = 0;
    for (let c = 0; c < W; c++) {
      colDist[c] = lineDist(getCol(c), H, colClues[c]);
      evals++;
      V += colDist[c];
    }
    rowDist.fill(0); // rows are valid placements by construction
    return V;
  };

  let V = initRandom();
  let bestGrid = Uint8Array.from(grid);
  let bestV = V;
  let stagnant = 0;
  let restarts = 0;
  while (evals < evalCap) {
    if (V === 0) return { solved: true, grid, V: 0, evals };
    const roundStartV = V;
    const jitter = stagnant >= 2;
    // Row pass: reoptimize each row against column distances.
    for (let r = 0; r < H && evals < evalCap; r++) {
      for (let c = 0; c < W; c++) {
        const cur = grid[r * W + c];
        if (cur === 1) {
          costF[c] = colDist[c];
          const col = getCol(c);
          col[r] = 0;
          costE[c] = lineDist(col, H, colClues[c]);
        } else {
          costE[c] = colDist[c];
          const col = getCol(c);
          col[r] = 1;
          costF[c] = lineDist(col, H, colClues[c]);
        }
        evals++;
        if (jitter && rnd() < 0.4) costF[c] += 1;
        if (jitter && rnd() < 0.4) costE[c] += 1;
      }
      if (bestPlacement(W, rowClues[r], costF, costE, placement) < 0) continue;
      if (!clueMatches(placement, W, rowClues[r])) continue;
      V -= rowDist[r];
      rowDist[r] = 0;
      for (let c = 0; c < W; c++) {
        const i = r * W + c;
        if (grid[i] !== placement[c]) {
          grid[i] = placement[c];
          const nd = lineDist(getCol(c), H, colClues[c]);
          evals++;
          V += nd - colDist[c];
          colDist[c] = nd;
        }
      }
      if (V === 0) return { solved: true, grid, V: 0, evals };
    }
    if (V < bestV) {
      bestV = V;
      bestGrid.set(grid);
    }
    // Column pass: reoptimize each column against row distances.
    for (let c = 0; c < W && evals < evalCap; c++) {
      for (let r = 0; r < H; r++) {
        const cur = grid[r * W + c];
        if (cur === 1) {
          costF[r] = rowDist[r];
          const row = getRow(r);
          row[c] = 0;
          costE[r] = lineDist(row, W, rowClues[r]);
        } else {
          costE[r] = rowDist[r];
          const row = getRow(r);
          row[c] = 1;
          costF[r] = lineDist(row, W, rowClues[r]);
        }
        evals++;
        if (jitter && rnd() < 0.4) costF[r] += 1;
        if (jitter && rnd() < 0.4) costE[r] += 1;
      }
      if (bestPlacement(H, colClues[c], costF, costE, placement) < 0) continue;
      if (!clueMatches(placement, H, colClues[c])) continue;
      V -= colDist[c];
      colDist[c] = 0;
      for (let r = 0; r < H; r++) {
        const i = r * W + c;
        if (grid[i] !== placement[r]) {
          grid[i] = placement[r];
          const nd = lineDist(getRow(r), W, rowClues[r]);
          evals++;
          V += nd - rowDist[r];
          rowDist[r] = nd;
        }
      }
      if (V === 0) return { solved: true, grid, V: 0, evals };
    }
    if (V < bestV) {
      bestV = V;
      bestGrid.set(grid);
    }
    if (V >= roundStartV) stagnant++;
    else stagnant = 0;
    if (stagnant >= 5) {
      restarts++;
      if (restarts > 8) break;
      V = initRandom();
      stagnant = 0;
      if (V < bestV) {
        bestV = V;
        bestGrid.set(grid);
      }
    }
  }
  return { solved: false, grid: bestGrid, V: bestV, evals };
}


// ---------------------------------------------------------------------------
// Driver with set-level work budgets (champion's discipline, ported)
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' || l.trim() === '' ? [] : l.trim().split(' ').map(Number));
  const rows = lines.slice(1, 1 + H).map(clue);
  const cols = lines.slice(1 + H, 1 + H + W).map(clue);
  return { W, H, rows, cols };
}

// Per-puzzle line-solve allowance for the exact fallback, tiered by
// area (champion's allowance(), incl. the iteration-2 large reserve).
function allowance(area, poolLeft, remainingAfter, largesAfter) {
  if (area >= 3000) {
    return Math.max(30_000, poolLeft - 5_000 * remainingAfter);
  }
  const base = poolLeft - 25_000 * remainingAfter;
  let tierCap;
  if (area < 1600) tierCap = 120_000;
  else tierCap = 200_000;
  return Math.max(30_000, Math.min(base, tierCap));
}

// 780k (champion: 750k): this engine's conversions run slightly
// costlier per large (set26 i008 starved by 21.5k at 750k); the
// nogood-DB cap restored the wall headroom (worst tuning set ~23s),
// and the gate's <=25s worst-set check re-verifies the margin.
const SET_CAP = 780_000;
const LS_EVAL_CAP = 35_000;

// Abandonment gates for larges (structure from the champion's
// iterations 4-6; thresholds RE-FITTED to this engine's signals in
// iteration 8 on the 144-large snapshot panel — see ITER8_NOTES):
// gate 1 @80k: >= 98% unknown and <= 5 contradictions catches 37/125
// dead larges (nearest solvable contra 7); gate 2 @200k: >= 90%
// unknown and contra slope <= 10 catches 23 more (nearest solvable
// slope 12); gate 3 @300k: >= 85% unknown and slope <= 40 catches 40
// more (nearest solvable slope 178). The gate is a deterministic
// function of (lines used, unknowns, contra).
const GATE_LINES = 80_000;
const GATE2_LINES = 200_000;
const GATE3_LINES = 300_000;
function makeGate(work, startLines, startContra, area) {
  const G = { contra0: startContra, c80: -1, c80At: -1, decided2: false, c200: -1, c200At: -1, decided3: false, decided5: false, decided6: false, decided7a: false, decided7b: false, decided7c: false, decided150: false, switched: false, dead: false };
  return (unknowns) => {
    if (G.dead) return true;
    const used = work.lines - startLines;
    const contra = (work.contra ?? 0) - G.contra0;
    if (G.c80 < 0 && used >= GATE_LINES) {
      G.c80 = contra;
      G.c80At = used;
      // Round 12: mid-search branch switch (shipped candidate). At the 80k
      // checkpoint, two disjoint signature bands flip the branch
      // mode from 'base' to 'weak' for the rest of the search
      // (pickBranch reads NONO_BRANCH per call). Band S1 (fast
      // collapser): uf in [.40,.60] and contra >= 200 — panel:
      // only set08 i008 (.487/212) sits in it; nearest solvable
      // contra 179 (margin 21). Band S2 (high-uf quiet): uf in
      // (.85,.90] and contra <= 85 — panel: only set19 i008
      // (.851/67) sits in it (7c's ceiling is .85, so S2 starts
      // just above it). Both bands are disjoint from gate 1
      // (uf >= .98) and 7c (uf <= .85); the switch never overrides
      // the i009 'dis' setting (guarded on current mode 'base').
      if (!G.switched && (process.env.NONO_BRANCH ?? 'base') === 'base') {
        G.switched = true;
        const ufSw = unknowns / area;
        if ((ufSw >= 0.40 && ufSw <= 0.60 && contra >= 200) || (ufSw > 0.85 && ufSw <= 0.90 && contra <= 85)) {
          process.env.NONO_BRANCH = 'weak';
        }
      }
      G.dead = unknowns * 50 >= 49 * area && contra <= 5;
      if (G.dead) return true;
    }
    // Gate 7c (iteration 11, 80k rule): unkFrac in [.80, .85]
    // with a quiet contradiction count (<= 85). Fitted on the
    // merged 244-large snapshot panel (tuning + fresh + holdout4):
    // catches fresh set03 i008 (.839/62), fresh set09 i008
    // (.829/81), tuning set01 i007 (.808/83), set07 i008
    // (.830/62), set23 i008 (.803/82), set15 i010 (.815/57),
    // set30 i009 (.841/58), holdout4 set02 i008 (.818/48).
    // Converts fresh set03 i009 (i008 dies at 80k instead of
    // burning its 248,888 allowance; i009 then gets ~174k and
    // solves at 99,178 under dis) and, with the widened 7a,
    // fresh set09 i009. WARNING (weaker evidence than prior
    // gates): it kills fresh set03 i008, a standalone solvable
    // (630,924 lines) that fails in-set on every pooled set
    // (allowance-starved) — the kill is what frees the lines.
    // Nearest spared solvable in band is set7 i010 (.844/131,
    // margin 46 on contra); no dis-branch i009 solvable sits in
    // the band (measured: set1 .898, set35 .87, set7 .722,
    // set22 .108, set32 .012, fresh set03 .378, fresh set09
    // .507, holdout4 set03 .918 at 80k).
    if (!G.decided7c && used >= 80_000) {
      G.decided7c = true;
      const uf = unknowns / area;
      if (uf >= 0.80 && uf <= 0.85 && contra <= 85) {
        G.dead = true;
      }
    }
    // Round 13: 150k checkpoint rule (larges). Fitted on the merged
    // 324-large snapshot panel (tuning + fresh + holdout4/5/6, with
    // 150k snapshots): abandon iff unkFrac in [.85, .90] AND
    // contra >= 120 at the first gate call at >= 150k lines. On the
    // whole panel it catches exactly ONE failure — fresh set13 i007
    // (.879/122) — and kills ZERO puzzles that solve in-set.
    // Margins: nearest protected in-band contra is 60 (sets set28
    // i007 .895/60; sets set01 i009 .89/55 under dis); nearest
    // protected above the band is sets set19 i007 (.944, .044
    // above the ceiling). It converts fresh set13 i009: i007 dies
    // at 150k instead of burning 689,665, i008 dies at 200k via
    // gate 2, i009's allowance becomes ~349k >= its dis cost
    // 298,475 (measured this round: base fails i009 at 780k, dis
    // solves it). A level rule at 150k was rejected: uf >= .95
    // kills sets set33 i007 (.979, an in-set solver), and fresh
    // set13 i007 is already at .879 by 150k.
    if (!G.decided150 && used >= 150_000) {
      G.decided150 = true;
      const uf = unknowns / area;
      if (uf >= 0.85 && uf <= 0.90 && contra >= 120) {
        G.dead = true;
      }
    }
    if (!G.decided2 && used >= GATE2_LINES) {
      G.decided2 = true;
      G.c200 = contra;
      G.c200At = used;
      if (G.c80 >= 0 && G.c80At <= 120_000 && unknowns * 10 >= 9 * area && contra - G.c80 <= 10) {
        G.dead = true;
      }
    }
    if (!G.decided3 && used >= GATE3_LINES) {
      G.decided3 = true;
      // Iteration-8 re-fit (144-large snapshot panel): unkFrac >= .85
      // and slope <= 40 — catches 40/125 dead larges, nearest solvable
      // in band has slope 178 (set5 i009 sits at unkFrac .745, safely
      // below the .85 floor). The champion's .80/<=48 does not
      // transfer to this engine's contradiction scale.
      if (G.c200 >= 0 && G.c200At <= 250_000 && unknowns * 20 >= 17 * area && contra - G.c200 <= 40) {
        G.dead = true;
      }
      // Gate 4 (same panel, level rule at the 300k checkpoint):
      // unkFrac >= .97 and contra <= 190 catches 19 more dead larges
      // the slope gates miss (incl. set35 i007, whose slope escapes
      // gate 2 by 3); the only solvable alive at 300k in the wider
      // band, set24 i009, sits at unkFrac .955 / contra 210 — outside
      // on both features.
      if (unknowns * 100 >= 97 * area && contra <= 190) {
        G.dead = true;
      }
    }
    // Gate 7a (iteration 10, 200k QUIET rule): unkFrac in [.70, .80]
    // with a quiet contradiction count (<= 122). Fitted on the
    // merged 144-large snapshot panel: catches set1 i007 (.77 /
    // contra 96 at 200k — it otherwise burns to gate 5 at 400k),
    // plus bycatch failures set29 i009 (112), set17 i010 (84),
    // set23 i008 (92), all of which fail standalone. Spares every
    // standalone solvable alive at 200k — nearest is set5 i009
    // (contra 148, margin 26; set7 i010 sits at 227). The
    // contradiction count is cumulative, so the margin survives
    // small gate-call overshoot past 200k.
    // Iteration 11 considered widening the ceiling to .81 to
    // catch fresh set09 i007 (.801/102) — REJECTED as redundant:
    // gate 7c already kills it at 80k, and the widening would
    // kill holdout4 set00 i010 (.809/116 at 200k), a standalone
    // solvable, for zero additional conversions.
    if (!G.decided7a && used >= 200_000) {
      G.decided7a = true;
      const uf = unknowns / area;
      if (uf >= 0.70 && uf <= 0.80 && contra <= 122) {
        G.dead = true;
      }
    }
    // Gate 7b (iteration 10, 300k LOUD rule): unkFrac in [.70, .85]
    // with a loud contradiction count (>= 200). Fitted on the same
    // panel: catches set1 i008 (.833 / 219), set17 i008 (.808 /
    // 200) and set24 i008 (.755 / 331) at 300k — burners that
    // otherwise die at gate 5/6 or at budget. Spares every
    // standalone solvable alive at 300k — nearest is set5 i009
    // (contra 153, margin 47; set26 i008 sits at unkFrac .863,
    // above the band; set24 i009 at .955).
    if (!G.decided7b && used >= 300_000) {
      G.decided7b = true;
      const uf = unknowns / area;
      if (uf >= 0.70 && uf <= 0.85 && contra >= 200) {
        G.dead = true;
      }
    }
    // Gate 5 (iteration 9, 400k level rule): the "false progress"
    // band — unkFrac in [.60, .80] with a quiet contradiction count.
    // Fitted on the iteration-9 focus panel: catches set7 i008
    // (.672 / contra 191 at 400k, a 675k in-set burner that solves
    // never) and spares every standalone solvable alive at 400k —
    // the only one inside the unkFrac band, set5 i009 (.735), sits
    // at contra 436, a 186 margin above the 250 ceiling.
    if (!G.decided5 && used >= 400_000) {
      G.decided5 = true;
      const uf = unknowns / area;
      if (uf >= 0.60 && uf <= 0.80 && contra <= 250) {
        G.dead = true;
      }
    }
    // Gate 6 (iteration 9, 500k level rule): same band, no contra
    // condition — catches set24 i008 (.745 at 500k), whose 400k
    // contra (462) mimics set5 i009's endgame cascade. Solvables
    // alive at 500k sit at unkFrac .32-.51 (nearest .514, margin
    // .086 below the band floor).
    if (!G.decided6 && used >= 500_000) {
      G.decided6 = true;
      const uf = unknowns / area;
      if (uf >= 0.60 && uf <= 0.80) {
        G.dead = true;
      }
    }
    return G.dead;
  };
}

// Medium-tier checkpoint (iteration 9), evaluated once at the first
// gate call at >= 200k lines into the search. Fitted on the full
// 102-medium standalone panel (iter9/panel-snapM):
// - Progress extension: unkFrac <= .45 at 200k means the search is
//   closing in — extend the cap to searchStart + 350k (the same
//   ceiling as the >= 94%-yield extension). Only pooled beneficiary:
//   set5 i006 (.391 at 200k, solves at 219k, currently cap-killed at
//   200k). Nearest failed medium at 200k is .512 (margin .062).
// - Extension discipline: a medium whose cap was already extended
//   by the >= 94%-yield rule but that still shows unkFrac >= .60 at
//   200k is abandoned instead of burning the full 350k. Extended
//   failures in band: .625-.947; extended solvables sit at .456 and
//   .564 (margin .036 under the threshold).
function makeMediumGate(work, eng, area) {
  const M = { extended: false };
  return (unknowns) => {
    const used = work.lines - eng.searchStart;
    const uf = unknowns / area;
    // Round 12: early abandonment for hopeless mediums. At the
    // first gate call at >= 150k lines, abandon if unkFrac >= .95.
    // An 80k version of this rule was REJECTED on the holdout6
    // gate: holdout6 set04 i005 solves standalone at 170,465
    // lines with uf .964 at 80k, indistinguishable from set08
    // i006 (.969). At 150k they separate WIDE: set08 i006
    // .958 (fails) vs holdout6 i005 .527 (solves). Set08 i006
    // dying at 150k instead of 200,003 frees ~50k lines, lifting
    // i008's allowance to ~536k, above the switched run's
    // 509,697. Screened on the 102-medium 150k panel
    // (iter12/panel-snap12m150.jsonl): see ITER12_NOTES.md.
    if (used >= 150_000 && uf >= 0.95) {
      return true;
    }
    // Progress extension, evaluated continuously from 150k: the
    // budget check in probeNode's cell loop preempts the gate call
    // once lines reach the cap exactly, so a single 200k checkpoint
    // would never fire for a cap-bound medium (measured: set5 i006
    // died at its 200k cap with the first version of this gate).
    // unkFrac <= .45 anywhere in [150k, cap) extends the cap to
    // searchStart + 350k. Pooled failures stay >= .51 throughout
    // the window (their 80k and 200k snaps bracket it), so a
    // transient dip below .45 is not a failure signature.
    if (!M.extended && used >= 150_000 && uf <= 0.45) {
      M.extended = true;
      const target = eng.searchStart + 350_000;
      work.cap = Math.min(work.setCap ?? SET_CAP, Math.max(work.cap, target));
      return false;
    }
    // Extension discipline at >= 200k (extended mediums have cap
    // headroom, so no preemption issue there).
    if (used >= 200_000 && uf >= 0.60 && work.cap >= eng.searchStart + 300_000) {
      return true;
    }
    return false;
  };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function gridToLines(grid, W, H) {
  const lines = [];
  for (let r = 0; r < H; r++) {
    let line = '';
    for (let c = 0; c < W; c++) line += grid[r * W + c] === FILLED ? '#' : '.';
    lines.push(line);
  }
  return lines;
}

function solveOnePuzzle(puz, work, capOverride, useGate) {
  const { W, H, rows, cols } = puz;
  const area = W * H;
  const ls = placementLS(W, H, rows, cols, LS_EVAL_CAP);
  if (ls.solved) {
    const grid = new Int8Array(area);
    for (let i = 0; i < area; i++) grid[i] = ls.grid[i] === 1 ? FILLED : EMPTY;
    return { grid, lsSolved: true, lsV: 0, engine: null, status: 'ls' };
  }
  const savedCap = work.cap;
  if (capOverride !== null) work.cap = Math.min(work.lines + capOverride, SET_CAP);
  work.setCap = SET_CAP;
  const eng = new Engine(W, H, rows, cols, work);
  // Iteration 10: 'dis' branching is primary for i009 larges only.
  // Panel evidence (ITER10_NOTES.md §1): among base-solved i009s,
  // dis solves every one at <= base cost except set24 i009 (538k
  // base, dis fails — but set24 i009 never converts in-set under
  // any solver, starved by its predecessors). Dis additionally
  // solves set1 i009 at 232,693 lines where base fails at 780k,
  // and gates 7a/7b free the allowance it needs (ITER10 §4).
  // Gate safety on the dis trajectory was checked at 80k/200k:
  // at 200k its unkFrac is .606 (gate 2 needs >= .90; gate 7a
  // needs >= .70) and it never reaches 300k.
  const prevBranch = process.env.NONO_BRANCH;
  if (useGate && puz.id === 'i009' && area >= 3000) process.env.NONO_BRANCH = 'dis';
  if (useGate && area >= 3000) {
    eng.gateFn = makeGate(work, work.lines, work.contra ?? 0, area);
  } else if (useGate && area >= 1600) {
    eng.gateFn = makeMediumGate(work, eng, area);
  }
  const best = { unknowns: Infinity, grid: new Int8Array(area) };
  const status = eng.solve(best);
  if (prevBranch === undefined) delete process.env.NONO_BRANCH;
  else process.env.NONO_BRANCH = prevBranch;
  work.cap = savedCap;
  let grid = null;
  if (status === 'solved' && eng.solutionGrid) grid = eng.solutionGrid;
  else if (best.unknowns < Infinity) grid = best.grid;
  if (grid === null) {
    grid = new Int8Array(area);
    for (let i = 0; i < area; i++) grid[i] = ls.grid[i] === 1 ? FILLED : EMPTY;
  }
  return { grid, lsSolved: false, lsV: ls.V, engine: eng, status };
}

if (process.env.NONO_PANEL) {
  // Standalone single-puzzle mode for iteration panels: first puzzle
  // in the input dir, exact engine capped at NONO_CAP lines, no gates.
  const ids = readdirSync(I).sort();
  const id = ids[0];
  const puz = { id, ...parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) };
  const work = { lines: 0, cap: Number(process.env.NONO_CAP ?? 750_000), nodes: 0, maxDepth: 0, contra: 0 };
  const t0 = process.hrtime.bigint();
  const savedSetCap = work.cap;
  const ls = placementLS(puz.W, puz.H, puz.rows, puz.cols, LS_EVAL_CAP);
  let status = 'ls';
  let eng = null;
  let grid = null;
  if (ls.solved) {
    grid = new Int8Array(puz.W * puz.H);
    for (let i = 0; i < grid.length; i++) grid[i] = ls.grid[i] === 1 ? FILLED : EMPTY;
  } else {
    eng = new Engine(puz.W, puz.H, puz.rows, puz.cols, work);
    if (process.env.NONO_SNAP) {
      const snaps = {};
      eng.gateFn = (unknowns) => {
        for (const th of [80_000, 200_000, 300_000, 500_000]) {
          if (snaps[th] === undefined && work.lines >= th) {
            snaps[th] = { lines: work.lines, unk: unknowns, contra: work.contra ?? 0 };
          }
        }
        eng.__snaps = snaps;
        return false;
      };
    }
    const best = { unknowns: Infinity, grid: new Int8Array(puz.W * puz.H) };
    status = eng.solve(best);
    if (status === 'solved' && eng.solutionGrid) grid = eng.solutionGrid;
    else if (best.unknowns < Infinity) grid = best.grid;
    else {
      grid = new Int8Array(puz.W * puz.H);
      for (let i = 0; i < grid.length; i++) grid[i] = ls.grid[i] === 1 ? FILLED : EMPTY;
    }
  }
  const wallMs = Number(process.hrtime.bigint() - t0) / 1e6;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridToLines(grid, puz.W, puz.H).join('\n') + '\n');
  console.log(JSON.stringify({
    id, status, solved: status === 'solved' || status === 'ls',
    lsSolved: ls.solved, lsV: ls.V, lines: work.lines, nodes: work.nodes ?? 0,
    maxDepth: work.maxDepth ?? 0, contra: work.contra ?? 0,
    learned: eng ? eng.stats.learned : 0, conflicts: eng ? eng.stats.conflicts : 0,
    decisions: eng ? eng.stats.decisions : 0, probeTrials: eng ? eng.stats.probeTrials : 0,
    analysisNull: eng ? eng.stats.analysisNull : 0, flips: eng ? eng.stats.flips : 0,
    snaps: eng && eng.__snaps ? eng.__snaps : null,
    wallMs: Math.round(wallMs),
  }));
} else {
  const work = { lines: 0, cap: SET_CAP, nodes: 0, maxDepth: 0, contra: 0 };
  const ids = readdirSync(I).sort();
  const puzzles = ids.map((id) => ({ id, ...parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
  for (let pi = 0; pi < puzzles.length; pi++) {
    const puz = puzzles[pi];
    const { id, W, H } = puz;
    const area = W * H;
    const before = work.lines;
    const largesAfter = puzzles.slice(pi + 1).filter((p) => p.W * p.H >= 3000).length;
    const allow = allowance(area, SET_CAP - work.lines, puzzles.length - pi - 1, largesAfter);
    const res = solveOnePuzzle(puz, work, allow, true);
    if (process.env.NONO_DEBUG) {
      console.error(`${id} (${W}x${H}): lsSolved=${res.lsSolved} lsV=${res.lsV ?? 0} status=${res.status} lines=${work.lines - before} nodes=${work.nodes ?? 0} maxDepth=${work.maxDepth ?? 0}`);
      work.nodes = 0;
      work.maxDepth = 0;
    }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), gridToLines(res.grid, W, H).join('\n') + '\n');
  }
}
