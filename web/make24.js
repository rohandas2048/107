/* make24 — client-side engine.
 *
 * A faithful JavaScript port of the Python `make24` package (solver, verifier,
 * difficulty, generator, hard mode, visualize). It exists so the web UI works on a
 * static host (GitHub Pages) with no backend. When the Python server IS reachable
 * (localhost), the frontend prefers it — it parallelizes across CPU cores and is
 * faster for large n. This engine is the fallback.
 *
 * Design goal: produce the SAME solutions and difficulty scores as Python. To that
 * end it reuses the exact precomputed tree shapes/sign-tables (fetched from
 * ./tree_cache/trees_N.json) and mirrors Python's iteration order, so the set of
 * de-duplicated solutions is identical. See make24/tree_solver.py for the original.
 *
 * Loadable via <script> in a page or importScripts() in a worker. Exposes globals:
 *   Make24  — { solve, isSolvable, verify, difficultyScore, generate,
 *               findHardest, findHardestMultiTarget, buildTrace,
 *               loadShapeTable, solutionShape, shapeRarity }
 *   LocalApi — { handle(path, body) } mirroring web/server.py's JSON API.
 */
(function (root) {
  "use strict";

  // ----- exact rational arithmetic (mirrors fractions.Fraction) -----------

  function bgcd(a, b) {
    if (a < 0n) a = -a;
    if (b < 0n) b = -b;
    while (b) {
      const t = a % b;
      a = b;
      b = t;
    }
    return a;
  }

  class Frac {
    constructor(n, d = 1n) {
      n = BigInt(n);
      d = BigInt(d);
      if (d === 0n) throw new Error("zero denominator");
      if (d < 0n) {
        n = -n;
        d = -d;
      }
      const g = bgcd(n, d) || 1n;
      this.n = n / g;
      this.d = d / g;
    }
    add(o) { return new Frac(this.n * o.d + o.n * this.d, this.d * o.d); }
    sub(o) { return new Frac(this.n * o.d - o.n * this.d, this.d * o.d); }
    mul(o) { return new Frac(this.n * o.n, this.d * o.d); }
    div(o) {
      if (o.n === 0n) throw new Error("division by zero");
      return new Frac(this.n * o.d, this.d * o.n);
    }
    eq(o) { return this.n === o.n && this.d === o.d; }
    cmp(o) {
      const l = this.n * o.d, r = o.n * this.d;
      return l < r ? -1 : l > r ? 1 : 0;
    }
    isZero() { return this.n === 0n; }
    isOne() { return this.n === 1n && this.d === 1n; }
    abs() { return this.n < 0n ? new Frac(-this.n, this.d) : this; }
    toString() {
      return this.d === 1n ? this.n.toString() : this.n.toString() + "/" + this.d.toString();
    }
  }

  const F0 = new Frac(0n);
  const F1 = new Frac(1n);

  // ----- small helpers -----------------------------------------------------

  function range(n) {
    const out = new Array(n);
    for (let i = 0; i < n; i++) out[i] = i;
    return out;
  }

  function popcount(z) {
    let c = 0;
    while (z) {
      c += z & 1;
      z >>= 1;
    }
    return c;
  }

  // Lexicographic permutations of a sorted array (mirrors itertools.permutations).
  function* lexPerms(arr) {
    const n = arr.length;
    if (n <= 1) {
      yield arr.slice();
      return;
    }
    for (let i = 0; i < n; i++) {
      const rest = arr.slice(0, i).concat(arr.slice(i + 1));
      for (const p of lexPerms(rest)) yield [arr[i], ...p];
    }
  }

  // Compare canon "tuples" the way Python compares nested tuples element-wise.
  function cmpCanon(a, b) {
    const aArr = Array.isArray(a), bArr = Array.isArray(b);
    if (aArr || bArr) {
      const la = a.length, lb = b.length, m = Math.min(la, lb);
      for (let i = 0; i < m; i++) {
        const c = cmpCanon(a[i], b[i]);
        if (c) return c;
      }
      return la - lb;
    }
    if (typeof a === "number" && typeof b === "number") return a < b ? -1 : a > b ? 1 : 0;
    // strings ("n"/"+"/"*") compared lexicographically like Python
    return a < b ? -1 : a > b ? 1 : 0;
  }

  const canonKey = (canon) => JSON.stringify(canon);

  // ----- tree set loading (mirrors make24.trees) ---------------------------

  function _sizes(n, partitions) {
    const sizes = [n];
    for (const z of partitions) sizes.push(popcount(z) + 1);
    return sizes;
  }

  function _parents(partitions, sizes) {
    const parents = [];
    for (let i = 0; i < partitions.length; i++) {
      const z = partitions[i];
      const row = new Array(sizes[i]);
      row[0] = 0;
      for (let j = 1; j < sizes[i]; j++) row[j] = row[j - 1] + ((z >> (j - 1)) & 1);
      parents.push(row);
    }
    return parents;
  }

  function _treeSetFromJson(data) {
    const n = data.n;
    const trees = data.trees.map((entry) => {
      const partitions = entry.partitions.slice();
      const sizes = _sizes(n, partitions);
      const parents = _parents(partitions, sizes);
      const constraints = entry.constraints.map((c) => c.slice());
      return {
        partitions,
        sizes,
        parents,
        constraints,
        n: sizes[0],
        num_layers: partitions.length,
      };
    });
    // signs[op] keyed by "size,z" -> array of masks (Python: signs[op][(size, z)]).
    const signs = {};
    for (const opStr of Object.keys(data.signs)) {
      const table = {};
      const src = data.signs[opStr];
      for (const key of Object.keys(src)) table[key] = src[key];
      signs[Number(opStr)] = table;
    }
    return { n, trees, signs };
  }

  const _treeSetCache = new Map();
  const _treeSetPending = new Map();
  const MAX_N = 8;

  // Resolve data files relative to this script (works in page and worker).
  function _assetUrl(path) {
    let base = "";
    if (typeof document !== "undefined" && document.currentScript) {
      base = document.currentScript.src;
    } else if (typeof self !== "undefined" && self.location) {
      base = self.location.href;
    }
    try {
      return new URL(path, base).href;
    } catch (e) {
      return path;
    }
  }

  function _cacheUrl(n) {
    return _assetUrl("tree_cache/trees_" + n + ".json");
  }

  async function getTreeSet(n) {
    if (n < 1 || n > MAX_N) throw new Error("n must be in 1.." + MAX_N + ", got " + n);
    if (_treeSetCache.has(n)) return _treeSetCache.get(n);
    if (_treeSetPending.has(n)) return _treeSetPending.get(n);
    const p = (async () => {
      const res = await fetch(_cacheUrl(n));
      if (!res.ok) throw new Error("could not load tree cache for n=" + n);
      const ts = _treeSetFromJson(await res.json());
      _treeSetCache.set(n, ts);
      _treeSetPending.delete(n);
      return ts;
    })();
    _treeSetPending.set(n, p);
    return p;
  }

  // ----- solver (mirrors make24.tree_solver) -------------------------------

  function* valueDistinctPerms(numbers) {
    const seen = new Set();
    for (const perm of lexPerms(range(numbers.length))) {
      const key = perm.map((i) => numbers[i]).join(",");
      if (seen.has(key)) continue;
      seen.add(key);
      yield perm;
    }
  }

  function satisfiesConstraints(cons, perm, numbers) {
    for (const c of cons) {
      const aLo = c[0], aHi = c[1], bLo = c[2], bHi = c[3];
      let maxA = -Infinity;
      for (let k = aLo; k <= aHi; k++) maxA = Math.max(maxA, numbers[perm[k]]);
      let maxB = -Infinity;
      for (let k = bLo; k <= bHi; k++) maxB = Math.max(maxB, numbers[perm[k]]);
      if (maxA > maxB) return false;
    }
    return true;
  }

  // x + 0 and x * 1 can usually move to the root, so identities are only kept unsigned in the
  // final layer. keepOne marks the exceptions for an unsigned 1 in a product: it's the only
  // numerator (1 / 5), or the product has a zero numerator (0 * 1, since a spare 0 and a
  // spare 1 can't both sit at the root). Mirrors make24.tree_solver._identity_pruned.
  function identityPruned(value, bit, op, isFinal, keepOne) {
    const isId = op === 0 ? value.isZero() : value.isOne();
    if (!isId) return false;
    if (bit === 1) return true;
    return !isFinal && !(op === 1 && keepOne);
  }

  function foldValues(values, mask, op, parentsLvl, nextSize) {
    const isFinal = nextSize === 1;
    const groupSize = new Array(nextSize).fill(0);
    for (const p of parentsLvl) groupSize[p]++;
    if (op === 0) {
      const nxt = new Array(nextSize);
      for (let i = 0; i < nextSize; i++) nxt[i] = F0;
      for (let i = 0; i < values.length; i++) {
        const p = parentsLvl[i];
        const bit = (mask >> i) & 1;
        const v = values[i];
        if (groupSize[p] >= 2 && identityPruned(v, bit, op, isFinal)) return null;
        nxt[p] = bit ? nxt[p].sub(v) : nxt[p].add(v);
      }
      return nxt.map((v) => v.abs());
    } else {
      // Only layers holding a 1 need the keepOne bookkeeping.
      const anyOne = values.some((v) => v.isOne());
      const numerators = anyOne ? new Array(nextSize).fill(0) : null;
      const hasZero = anyOne ? new Array(nextSize).fill(false) : null;
      if (anyOne) {
        for (let i = 0; i < parentsLvl.length; i++) {
          if ((mask >> i) & 1) continue;
          numerators[parentsLvl[i]]++;
          if (values[i].isZero()) hasZero[parentsLvl[i]] = true;
        }
      }
      const nxt = new Array(nextSize);
      for (let i = 0; i < nextSize; i++) nxt[i] = F1;
      for (let i = 0; i < values.length; i++) {
        const p = parentsLvl[i];
        const bit = (mask >> i) & 1;
        const v = values[i];
        const keepOne = anyOne && (numerators[p] === 1 || hasZero[p]);
        if (groupSize[p] >= 2 && identityPruned(v, bit, op, isFinal, keepOne)) return null;
        if (bit) {
          if (v.isZero()) return null;
          nxt[p] = nxt[p].div(v);
        } else {
          nxt[p] = nxt[p].mul(v);
        }
      }
      return nxt;
    }
  }

  function search(tree, base, startOp, target, ts) {
    const signs = ts.signs;
    const s = tree.num_layers;
    const hits = [];
    const masks = [];
    function rec(lvl, values, op) {
      if (lvl === s) {
        if (values[0].eq(target)) hits.push(masks.slice());
        return;
      }
      const key = tree.sizes[lvl] + "," + tree.partitions[lvl];
      const choices = signs[op][key];
      for (let m = 0; m < choices.length; m++) {
        const mask = choices[m];
        const nxt = foldValues(values, mask, op, tree.parents[lvl], tree.sizes[lvl + 1]);
        if (nxt === null) continue;
        masks.push(mask);
        rec(lvl + 1, nxt, 1 - op);
        masks.pop();
      }
    }
    rec(0, base, startOp);
    return hits;
  }

  function paren(node, parentKind) {
    if (parentKind === "prod" && node.kind === "sum") return "(" + node.expr + ")";
    return node.expr;
  }

  function makeSum(children) {
    const added = [], subbed = [];
    for (const [node, bit] of children) (bit ? subbed : added).push(node);
    let pos = F0;
    for (const n of added) pos = pos.add(n.value);
    let neg = F0;
    for (const n of subbed) neg = neg.add(n.value);
    let front, back, value;
    if (pos.cmp(neg) >= 0) {
      front = added; back = subbed; value = pos.sub(neg);
    } else {
      front = subbed; back = added; value = neg.sub(pos);
    }
    const parts = [paren(front[0], "sum")];
    for (let i = 1; i < front.length; i++) parts.push("+ " + paren(front[i], "sum"));
    for (const n of back) parts.push("- " + paren(n, "sum"));
    const canon = [
      "+",
      front.map((n) => n.canon).sort(cmpCanon),
      back.map((n) => n.canon).sort(cmpCanon),
    ];
    return { value, expr: parts.join(" "), kind: "sum", canon };
  }

  function makeProd(children) {
    const nums = [], dens = [];
    for (const [node, bit] of children) (bit ? dens : nums).push(node);
    let value = F1;
    for (const n of nums) value = value.mul(n.value);
    for (const n of dens) value = value.div(n.value);
    const parts = [paren(nums[0], "prod")];
    for (let i = 1; i < nums.length; i++) parts.push("* " + paren(nums[i], "prod"));
    for (const n of dens) parts.push("/ " + paren(n, "prod"));
    const canon = [
      "*",
      nums.map((n) => n.canon).sort(cmpCanon),
      dens.map((n) => n.canon).sort(cmpCanon),
    ];
    return { value, expr: parts.join(" "), kind: "prod", canon };
  }

  function reconstruct(tree, perm, numbers, startOp, masks) {
    let nodes = range(tree.n).map((i) => ({
      value: new Frac(BigInt(numbers[perm[i]])),
      expr: String(numbers[perm[i]]),
      kind: "num",
      canon: ["n", numbers[perm[i]]],
    }));
    let op = startOp;
    for (let lvl = 0; lvl < tree.num_layers; lvl++) {
      const groups = Array.from({ length: tree.sizes[lvl + 1] }, () => []);
      const mask = masks[lvl];
      for (let i = 0; i < nodes.length; i++) {
        groups[tree.parents[lvl][i]].push([nodes[i], (mask >> i) & 1]);
      }
      const nxt = [];
      for (const group of groups) {
        if (group.length === 1) nxt.push(group[0][0]);
        else if (op === 0) nxt.push(makeSum(group));
        else nxt.push(makeProd(group));
      }
      nodes = nxt;
      op = 1 - op;
    }
    return nodes[0];
  }

  // Exact-target solve over one set of trees; returns Map(canonKey -> expr).
  function solveChunk(numbers, target, trees, ts, firstOnly) {
    const found = new Map();
    for (const tree of trees) {
      const cons = tree.constraints;
      for (const perm of valueDistinctPerms(numbers)) {
        if (cons.length && !satisfiesConstraints(cons, perm, numbers)) continue;
        const base = range(numbers.length).map((i) => new Frac(BigInt(numbers[perm[i]])));
        for (const startOp of [0, 1]) {
          for (const masks of search(tree, base, startOp, target, ts)) {
            const node = reconstruct(tree, perm, numbers, startOp, masks);
            const key = canonKey(node.canon);
            if (!found.has(key)) {
              found.set(key, node.expr);
              if (firstOnly) return found;
            }
          }
        }
      }
    }
    return found;
  }

  function solveSync(numbers, target, ts, firstOnly) {
    if (numbers.length < 1) throw new Error("need at least one number");
    const t = new Frac(BigInt(target));
    return [...solveChunk(numbers, t, ts.trees, ts, !!firstOnly).values()];
  }

  async function solve(numbers, target) {
    const ts = await getTreeSet(numbers.length);
    return solveSync(numbers, target, ts, false);
  }

  async function isSolvable(numbers, target) {
    const ts = await getTreeSet(numbers.length);
    return solveSync(numbers, target, ts, true).length > 0;
  }

  // ----- verifier (mirrors make24.verifier) --------------------------------

  // Recursive-descent parser for integer arithmetic with + - * / and parens.
  // Rejects anything else (names, calls, floats, unary ops) like the AST verifier.
  function parseExpr(src) {
    const tokens = [];
    let i = 0;
    while (i < src.length) {
      const ch = src[i];
      if (ch === " " || ch === "\t" || ch === "\n" || ch === "\r") { i++; continue; }
      if (ch >= "0" && ch <= "9") {
        let j = i;
        while (j < src.length && src[j] >= "0" && src[j] <= "9") j++;
        let isFloat = false;
        if (src[j] === ".") {
          isFloat = true;
          j++;
          while (j < src.length && src[j] >= "0" && src[j] <= "9") j++;
        }
        tokens.push({ t: "num", v: src.slice(i, j), float: isFloat });
        i = j;
      } else if ("+-*/()".includes(ch)) {
        tokens.push({ t: ch });
        i++;
      } else {
        throw new Error("could not parse expression: unexpected character " + JSON.stringify(ch));
      }
    }
    let pos = 0;
    const peek = () => tokens[pos];
    const next = () => tokens[pos++];

    function parseFactor() {
      const tk = peek();
      if (!tk) throw new Error("could not parse expression: unexpected end of input");
      if (tk.t === "(") {
        next();
        const e = parseAdd();
        if (!peek() || peek().t !== ")") throw new Error("could not parse expression: expected ')'");
        next();
        return e;
      }
      if (tk.t === "num") {
        next();
        if (tk.float) {
          const err = new Error("only integer literals are allowed, got " + tk.v);
          err.validation = true;
          throw err;
        }
        return { type: "num", value: Number(tk.v) };
      }
      // A leading +/-/*// where a value is expected mirrors Python's UnaryOp/parse errors.
      if (tk.t === "-" || tk.t === "+") {
        const err = new Error("disallowed syntax: UnaryOp");
        err.validation = true;
        throw err;
      }
      throw new Error("could not parse expression: unexpected token " + JSON.stringify(tk.t));
    }

    function parseMul() {
      let left = parseFactor();
      while (peek() && (peek().t === "*" || peek().t === "/")) {
        const op = next().t;
        const right = parseFactor();
        left = { type: "op", op, left, right };
      }
      return left;
    }

    function parseAdd() {
      let left = parseMul();
      while (peek() && (peek().t === "+" || peek().t === "-")) {
        const op = next().t;
        const right = parseMul();
        left = { type: "op", op, left, right };
      }
      return left;
    }

    const tree = parseAdd();
    if (pos < tokens.length) throw new Error("could not parse expression: trailing tokens");
    return tree;
  }

  function collectLeaves(node, leaves) {
    if (node.type === "num") leaves.push(node.value);
    else {
      collectLeaves(node.left, leaves);
      collectLeaves(node.right, leaves);
    }
  }

  function evalAst(node) {
    if (node.type === "num") return new Frac(BigInt(node.value));
    const l = evalAst(node.left), r = evalAst(node.right);
    switch (node.op) {
      case "+": return l.add(r);
      case "-": return l.sub(r);
      case "*": return l.mul(r);
      case "/":
        if (r.isZero()) throw new Error("__ZERO_DIV__");
        return l.div(r);
    }
    throw new Error("unexpected operator");
  }

  function counter(arr) {
    const m = new Map();
    for (const x of arr) m.set(x, (m.get(x) || 0) + 1);
    return m;
  }
  function countersEqual(a, b) {
    if (a.size !== b.size) return false;
    for (const [k, v] of a) if (b.get(k) !== v) return false;
    return true;
  }
  function sortedList(arr) {
    return "[" + arr.slice().sort((x, y) => x - y).join(", ") + "]";
  }

  function verify(expr, numbers, target) {
    let tree;
    try {
      tree = parseExpr(expr);
    } catch (e) {
      if (e.validation) return { valid: false, value: null, error: e.message };
      return { valid: false, value: null, error: e.message };
    }
    const leaves = [];
    collectLeaves(tree, leaves);
    if (!countersEqual(counter(leaves), counter(numbers))) {
      return {
        valid: false,
        value: null,
        error: "numbers used " + sortedList(leaves) + " do not match the given " + sortedList(numbers),
      };
    }
    let value;
    try {
      value = evalAst(tree);
    } catch (e) {
      if (e.message === "__ZERO_DIV__") return { valid: false, value: null, error: "division by zero" };
      throw e;
    }
    const t = new Frac(BigInt(target));
    if (!value.eq(t)) {
      return {
        valid: false,
        value: value.toString(),
        error: "evaluates to " + value.toString() + ", not " + target,
      };
    }
    return { valid: true, value: value.toString(), error: null };
  }

  // ----- shapes (mirrors make24.shapes) ------------------------------------

  // Flatten chains of + / - into one sum and * / / into one product; "x" is a number.
  function flattenAst(node) {
    if (node.type === "num") return "x";
    const kind = node.op === "+" || node.op === "-" ? "S" : "P";
    const children = [];
    for (const side of [node.left, node.right]) {
      const sub = flattenAst(side);
      if (typeof sub !== "string" && sub.kind === kind) children.push(...sub.children);
      else children.push(sub);
    }
    return { kind, children };
  }

  function shapeSignature(flat) {
    if (typeof flat === "string") return flat;
    return flat.kind + "(" + flat.children.map(shapeSignature).sort().join(",") + ")";
  }

  function flatDepth(flat) {
    if (typeof flat === "string") return 0;
    return 1 + Math.max(...flat.children.map(flatDepth));
  }

  function shapeDepth(shape) {
    let depth = 0, best = 0;
    for (const ch of shape) {
      if (ch === "(") best = Math.max(best, ++depth);
      else if (ch === ")") depth--;
    }
    return best;
  }

  function solutionShape(solution) {
    return shapeSignature(flattenAst(parseExpr(solution)));
  }

  // n -> { freq, top, rarest }, from shape_freq.json (null until loaded).
  let _shapeTable = null;
  let _shapeTablePending = null;

  function loadShapeTable() {
    if (_shapeTable) return Promise.resolve(_shapeTable);
    if (!_shapeTablePending) {
      _shapeTablePending = (async () => {
        const table = new Map();
        try {
          const res = await fetch(_assetUrl("shape_freq.json"));
          if (res.ok) {
            const raw = await res.json();
            for (const [key, entry] of Object.entries(raw.n)) {
              if (!entry.solvable) continue;
              const freq = new Map();
              const seen = [];
              for (const [shape, c] of Object.entries(entry.counts)) {
                const f = c / entry.solvable;
                freq.set(shape, f);
                if (f > 0 && shapeDepth(shape) >= 2) seen.push(f);
              }
              if (seen.length) table.set(Number(key), { freq, top: Math.max(...seen), rarest: Math.min(...seen) });
            }
          }
        } catch (e) {
          /* no table: rarity counts as 0 */
        }
        _shapeTable = table;
        return table;
      })();
    }
    return _shapeTablePending;
  }

  function shapeRarity(n, shape) {
    if (shapeDepth(shape) <= 1) return 0.0;
    const entry = _shapeTable && _shapeTable.get(n);
    if (!entry || entry.top <= entry.rarest) return 0.0;
    const f = Math.min(entry.top, Math.max(entry.freq.get(shape) || 0, entry.rarest));
    return Math.log(entry.top / f) / Math.log(entry.top / entry.rarest);
  }

  // ----- difficulty (mirrors make24.difficulty) ----------------------------

  const DEPTH_BASE = 1.5;
  const DIVISION_WEIGHT = 0.5;
  const RARITY_WEIGHT = 0.5;

  function walkAst(node, fn) {
    fn(node);
    if (node.type === "op") {
      walkAst(node.left, fn);
      walkAst(node.right, fn);
    }
  }

  function divisionCount(tree) {
    let count = 0;
    walkAst(tree, (node) => {
      if (node.type === "op" && node.op === "/") {
        let num, den;
        try {
          num = evalAst(node.left);
          den = evalAst(node.right);
        } catch (e) {
          count += 1;
          return;
        }
        if (num.eq(den) || den.isOne()) return;
        count += 1;
      }
    });
    return count;
  }

  // Needs the shape table loaded (loadShapeTable) for rarity; without it rarity is 0.
  function solutionHardness(solution, n) {
    const tree = parseExpr(solution);
    const flat = flattenAst(tree);
    const depth = flatDepth(flat);
    const divisions = divisionCount(tree);
    const rarity = n == null ? 0.0 : shapeRarity(n, shapeSignature(flat));
    return (
      Math.pow(DEPTH_BASE, depth) * (1 + DIVISION_WEIGHT * divisions) * (1 + RARITY_WEIGHT * rarity)
    );
  }

  function difficultyScore(numbers, target, solutions) {
    if (!solutions.length) return 0.0;
    let easiest = Infinity;
    for (const sol of solutions) easiest = Math.min(easiest, solutionHardness(sol, numbers.length));
    const raw = easiest / (1 + solutions.length);
    return raw / (1 + raw);
  }

  // ----- generator (mirrors make24.generator) ------------------------------

  function randint(lo, hi) {
    return lo + Math.floor(Math.random() * (hi - lo + 1));
  }

  async function generate(n, targetLo, targetHi, lo, hi, maxAttempts) {
    n = n == null ? 5 : n;
    targetLo = targetLo == null ? 107 : targetLo;
    targetHi = targetHi == null ? 107 : targetHi;
    lo = lo == null ? 1 : lo;
    hi = hi == null ? 13 : hi;
    maxAttempts = maxAttempts == null ? 10000 : maxAttempts;
    if (n < 1) throw new Error("n must be >= 1, got " + n);
    if (lo > hi) throw new Error("lo (" + lo + ") must be <= hi (" + hi + ")");
    if (targetLo > targetHi)
      throw new Error("target_lo (" + targetLo + ") must be <= target_hi (" + targetHi + ")");
    const ts = await getTreeSet(n);
    for (let a = 0; a < maxAttempts; a++) {
      const numbers = Array.from({ length: n }, () => randint(lo, hi)).sort((a, b) => a - b);
      const target = randint(targetLo, targetHi);
      const solutions = solveSync(numbers, target, ts, false);
      if (solutions.length) return { numbers, target, solutions };
    }
    throw new Error(
      "no solvable instance for target in [" + targetLo + ", " + targetHi + "] with n=" + n +
        " in [" + lo + ", " + hi + "] after " + maxAttempts + " attempts"
    );
  }

  // ----- hard mode (mirrors make24.hard_mode; serial, single-threaded) -----

  async function _findHardest(nInstances, n, sampleTarget, lo, hi) {
    if (nInstances < 1) throw new Error("n_instances must be >= 1, got " + nInstances);
    const ts = await getTreeSet(n);
    await loadShapeTable();
    let best = null;
    let nSolvable = 0;
    for (let i = 0; i < nInstances; i++) {
      const target = sampleTarget();
      const numbers = Array.from({ length: n }, () => randint(lo, hi)).sort((a, b) => a - b);
      const solutions = solveSync(numbers, target, ts, false);
      if (!solutions.length) continue;
      nSolvable++;
      const score = difficultyScore(numbers, target, solutions);
      if (best === null || score > best.score) best = { numbers, target, solutions, score };
    }
    if (best === null) throw new Error("none of the " + nInstances + " sampled states were solvable");
    return {
      numbers: best.numbers,
      target: best.target,
      solutions: best.solutions,
      score: best.score,
      n_states: nInstances,
      n_solvable: nSolvable,
    };
  }

  function findHardest(nInstances, n, target, lo, hi) {
    return _findHardest(nInstances, n, () => target, lo, hi);
  }

  function findHardestMultiTarget(nInstances, n, targetLo, targetHi, lo, hi) {
    return _findHardest(nInstances, n, () => randint(targetLo, targetHi), lo, hi);
  }

  // ----- visualize (mirrors make24.visualize) ------------------------------

  const _MAX_PANELS = 8;
  const fmt = (v) => v.toString();

  function layout(tree) {
    const sizes = tree.sizes;
    const n = sizes[0];
    const xs = [range(n).map((i) => (n > 1 ? i / (n - 1) : 0.5))];
    for (let i = 1; i < sizes.length; i++) {
      const parentRow = tree.parents[i - 1];
      const groups = {};
      parentRow.forEach((par, child) => {
        (groups[par] = groups[par] || []).push(child);
      });
      const row = [];
      for (let j = 0; j < sizes[i]; j++) {
        if (groups[j]) {
          let s = 0;
          for (const k of groups[j]) s += xs[i - 1][k];
          row.push(s / groups[j].length);
        } else {
          row.push(0.5);
        }
      }
      xs.push(row);
    }
    return {
      xs,
      parents: tree.parents.map((p) => p.slice()),
      sizes: sizes.slice(),
    };
  }

  function frameValues(tree, perm, numbers, startOp, masks) {
    let vals = range(tree.n).map((i) => new Frac(BigInt(numbers[perm[i]])));
    const values = [vals.map(fmt)];
    const ops = [];
    const signs = [];
    let op = startOp;
    for (let lvl = 0; lvl < tree.num_layers; lvl++) {
      const nxt = foldValues(vals, masks[lvl], op, tree.parents[lvl], tree.sizes[lvl + 1]);
      if (nxt === null) return null;
      ops.push(op === 0 ? "add" : "mul");
      signs.push(range(tree.sizes[lvl]).map((i) => (masks[lvl] >> i) & 1));
      values.push(nxt.map(fmt));
      vals = nxt;
      op = 1 - op;
    }
    return { values, ops, signs };
  }

  function randomMasks(tree, startOp, ts) {
    const signs = ts.signs;
    const masks = [];
    let op = startOp;
    for (let lvl = 0; lvl < tree.num_layers; lvl++) {
      const choices = signs[op][tree.sizes[lvl] + "," + tree.partitions[lvl]];
      masks.push(choices[Math.floor(Math.random() * choices.length)]);
      op = 1 - op;
    }
    return masks;
  }

  function hitFrames(trees, numbers, target, maxHits, ts) {
    const hits = [];
    for (const tree of trees.slice(0, 24)) {
      const cons = tree.constraints;
      let tried = 0;
      for (const perm of valueDistinctPerms(numbers)) {
        if (cons.length && !satisfiesConstraints(cons, perm, numbers)) continue;
        tried++;
        if (tried > 8) break;
        const base = range(tree.n).map((i) => new Frac(BigInt(numbers[perm[i]])));
        for (const startOp of [0, 1]) {
          const found = search(tree, base, startOp, target, ts);
          if (found.length) {
            hits.push([tree, perm, startOp, found[0]]);
            if (hits.length >= maxHits) return hits;
          }
        }
      }
    }
    return hits;
  }

  function shuffleInPlace(arr) {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    return arr;
  }

  function buildWorker(workerId, trees, numbers, target, framesPerWorker, maxHits, ts) {
    const layoutIndex = new Map();
    const layouts = [];
    function localIdx(tree) {
      if (!layoutIndex.has(tree)) {
        layoutIndex.set(tree, layouts.length);
        layouts.push(layout(tree));
      }
      return layoutIndex.get(tree);
    }
    const frames = [];
    for (const [tree, perm, startOp, masks] of hitFrames(trees, numbers, target, maxHits, ts)) {
      const fv = frameValues(tree, perm, numbers, startOp, masks);
      if (!fv) continue;
      frames.push({ tree: localIdx(tree), values: fv.values, ops: fv.ops, signs: fv.signs, hit: true });
    }
    let attempts = 0;
    const targetStr = fmt(target);
    while (frames.length < framesPerWorker && attempts < framesPerWorker * 6) {
      attempts++;
      const tree = trees[Math.floor(Math.random() * trees.length)];
      const perm = shuffleInPlace(range(numbers.length));
      const startOp = Math.floor(Math.random() * 2);
      const masks = randomMasks(tree, startOp, ts);
      const fv = frameValues(tree, perm, numbers, startOp, masks);
      if (!fv) continue;
      frames.push({
        tree: localIdx(tree),
        values: fv.values,
        ops: fv.ops,
        signs: fv.signs,
        hit: fv.values[fv.values.length - 1][0] === targetStr,
      });
    }
    shuffleInPlace(frames);
    return { id: workerId, tree_count: trees.length, trees: layouts, frames };
  }

  function resolvePanels(nTrees, panels) {
    if (panels != null) return Math.max(1, Math.min(panels, nTrees));
    const cores = (typeof navigator !== "undefined" && navigator.hardwareConcurrency) || 4;
    return Math.max(1, Math.min(cores, nTrees, _MAX_PANELS));
  }

  async function buildTrace(numbers, target, opts) {
    opts = opts || {};
    const n = numbers.length;
    if (n < 1) throw new Error("need at least one number");
    const ts = await getTreeSet(n);
    const t = new Frac(BigInt(target));
    const npanels = resolvePanels(ts.trees.length, opts.panels);
    const framesPerWorker = opts.framesPerWorker || 28;
    const maxHits = opts.maxHitsPerWorker || 4;
    const workers = [];
    for (let w = 0; w < npanels; w++) {
      const owned = ts.trees.filter((_, idx) => idx % npanels === w);
      workers.push(buildWorker(w, owned, numbers, t, framesPerWorker, maxHits, ts));
    }
    const solvable = solveSync(numbers, target, ts, true).length > 0;
    return { numbers, target, n, solvable, panels: npanels, workers };
  }

  // ----- server-shaped JSON API (mirrors web/server.py) --------------------

  function asInts(arr) {
    return (arr || []).map((x) => Math.trunc(Number(x)));
  }

  const LocalApi = {
    async handle(path, data) {
      data = data || {};
      switch (path) {
        case "/api/verify": {
          const expr = String(data.expr == null ? "" : data.expr);
          const numbers = asInts(data.numbers);
          const target = Math.trunc(Number(data.target == null ? 24 : data.target));
          return verify(expr, numbers, target);
        }
        case "/api/solve": {
          const numbers = asInts(data.numbers);
          const target = Math.trunc(Number(data.target == null ? 24 : data.target));
          const solutions = await solve(numbers, target);
          return { numbers, target, solutions };
        }
        case "/api/generate": {
          const n = Math.trunc(Number(data.n == null ? 4 : data.n));
          const lo = Math.trunc(Number(data.lo == null ? 1 : data.lo));
          const hi = Math.trunc(Number(data.hi == null ? 13 : data.hi));
          let tLo, tHi;
          if (data.target_range) {
            tLo = Math.trunc(Number(data.target_range[0]));
            tHi = Math.trunc(Number(data.target_range[1]));
          } else {
            tLo = tHi = Math.trunc(Number(data.target == null ? 24 : data.target));
          }
          const res = await generate(n, tLo, tHi, lo, hi);
          return { numbers: res.numbers, target: res.target, solutions: res.solutions };
        }
        case "/api/hard": {
          const sets = Math.trunc(Number(data.sets == null ? 50 : data.sets));
          const n = Math.trunc(Number(data.n == null ? 6 : data.n));
          const lo = Math.trunc(Number(data.lo == null ? 1 : data.lo));
          const hi = Math.trunc(Number(data.hi == null ? 13 : data.hi));
          if (data.target_range) {
            const tLo = Math.trunc(Number(data.target_range[0]));
            const tHi = Math.trunc(Number(data.target_range[1]));
            return await findHardestMultiTarget(sets, n, tLo, tHi, lo, hi);
          }
          const target = Math.trunc(Number(data.target == null ? 24 : data.target));
          return await findHardest(sets, n, target, lo, hi);
        }
        case "/api/visualize": {
          const numbers = asInts(data.numbers);
          const target = Math.trunc(Number(data.target == null ? 24 : data.target));
          if (!(numbers.length >= 1 && numbers.length <= 8)) {
            throw new Error("visualize supports 1–8 numbers (intended for 7–8)");
          }
          const panels = data.panels != null ? Math.trunc(Number(data.panels)) : null;
          return await buildTrace(numbers, target, { panels });
        }
        default:
          throw new Error("not found");
      }
    },
  };

  const Make24 = {
    Frac,
    getTreeSet,
    solve,
    isSolvable,
    verify,
    difficultyScore,
    generate,
    findHardest,
    findHardestMultiTarget,
    buildTrace,
    // sync helpers (require a loaded TreeSet) — used by tests
    loadShapeTable,
    solutionShape,
    shapeRarity,
    _solveSync: solveSync,
    _solutionHardness: solutionHardness,
  };

  root.Make24 = Make24;
  root.LocalApi = LocalApi;
  if (typeof module !== "undefined" && module.exports) module.exports = { Make24, LocalApi };
})(typeof self !== "undefined" ? self : this);
