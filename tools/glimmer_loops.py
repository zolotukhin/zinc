"""Write src/shaders/cuda/glimmer_loops.cu, the inner loops of glimmer.cu's matrix products.

usage: python3 tools/glimmer_loops.py [--check]

--check only compares the file in the tree with what this script writes.

A block of 8 waves multiplies 8 or 16 panels of 16 matrix rows with 4 tiles of 16 tokens. The compiler's version of the
loop spends about a third of its time beside the matrix instruction. This one keeps that to a quarter or less:

* Weights are 4-bit codes, 256 columns to a group. Inputs are 8-bit codes q = 16 h + l in two planes of 4 bits, so both sides
  go into the 4-bit matrix instruction as they lie in memory. For a group, a panel and a tile a "chain" is 8 matrix
  instructions with the high plane, a shift by 4, and 8 with the low plane.
* A chain starts at 0x3e22f983, an inline constant. After the shift its value is C0 + I, with C0 = 0xe22f9830 and I the whole
  number wanted. Read as a float, C0 - (C0 + I) is I x 2^46 without rounding, so the step to a float is one subtraction,
  and the input's scale comes with the factor 2^-46 in it.
* A result is F += d (I sx + z so): a multiplication and two fused ones for each of a chain's 8 values. They run as second
  halves of dual instructions, beside the next chain's shift and subtractions. That needs the registers of a pair in
  different banks (register number modulo 4); `match` finds which value goes with which.
* Every memory instruction takes the matrix unit's time too, whatever its size. With two panels a wave the inputs, which all
  panels share, are read once for both.
* Inputs reach the waves through shared memory, one half for the group at work and one for the next. Two split barriers a
  group keep the halves apart: "stored" before the first read and "read" before the next store.

Nothing in the text checks itself, so `Loop.run` does: it runs one wave of a block on made-up numbers, modulo a prime, with
loads that stay unusable until something waits for them, and raises if a sum is wrong, a register is used too early, a
half of the shared memory is overwritten before every wave has read it, or a load goes past the last group.
"""

import pathlib
import sys

TARGET = pathlib.Path(__file__).resolve().parent.parent / "src/shaders/cuda/glimmer_loops.cu"
TILES = 4
PAIR = 4224  # bytes of a panel for two groups: 128 of scales, then 2 x 2,048 of codes
HALF = TILES * 4096  # bytes of a half of the shared memory
PRIME = (1 << 61) - 1


def made_up(*key):
    """A number for a piece of data."""
    value = 1469598103934665603
    for part in key:
        for c in repr(part):
            value = ((value ^ ord(c)) * 1099511628211) & ((1 << 64) - 1)
    return value % PRIME


def names(first, count=1):
    return "v%d" % first if count == 1 else "v[%d:%d]" % (first, first + count - 1)


class Loop:
    """The loop for `panels` panels a wave. One turn does two groups, 2 m and 2 m + 1."""

    def __init__(self, panels):
        self.panels = panels
        self.staged = TILES // panels  # tiles whose inputs a thread carries to shared memory at a time
        self.rounds = TILES // self.staged
        self.items = []
        self.allocate()
        self.parts = []
        for piece in (self.prologue, self.turns, self.epilogue):
            self.items = []
            piece()
            self.parts.append(self.items)

    # ---- registers

    def allocate(self):
        P = self.panels
        self.sums = [[1 + 8 * (p * TILES + t) for t in range(TILES)] for p in range(P)]  # bank 1
        n = 1 + 8 * P * TILES
        self.stage = n
        n += 4 * self.staged
        self.planes = [n, n + 16]  # the tile's inputs: high plane, low plane
        n += 32
        self.weights = [[n + 16 * (u * P + p) for p in range(P)] for u in range(2)]
        n += 32 * P
        self.free = [[] for _ in range(4)]
        self.free[0].append(0)
        while n % 4:
            self.free[n % 4].append(n)
            n += 1
        self.chains = [n, n + 8]  # bank 0
        n += 16
        self.scales = [n, n + 4]  # bank 0: a tile's so, so, sx, sx
        self.top = n + 8
        # fmac(chain[i], z[i], so) goes with a shift of the other chain's m, fmac(sum[i], d[i], chain[i]) with a subtraction.
        self.with_z = self.match(self.banks_z)
        self.with_d = self.match(self.banks_d)
        self.z, self.d = [], []
        for _ in range(P):
            self.z.append([self.take(self.with_z[i][1][0]) for i in range(8)])
            self.d.append([self.take(self.with_d[i][1][0]) for i in range(8)])
        self.own = [(self.take(), self.take()) for _ in range(P)]  # d and z of this lane's row of the matrix
        self.packed = [self.take() for _ in range(P)]  # the same for the next two groups, still F16
        self.lane16, self.thread16, self.token16, self.lane4 = (self.take() for _ in range(4))
        self.count = self.top

    def take(self, bank=None):
        if bank is None:
            banks = [b for b in range(4) if self.free[b]]
            if banks:
                return self.free[min(banks, key=lambda b: self.free[b][0])].pop(0)
        elif self.free[bank]:
            return self.free[bank].pop(0)
        for i in range(4):
            self.free[i].append(self.top + i)
        self.top += 4
        return self.take(bank)

    @staticmethod
    def banks_z(i, m):
        """Banks for (z[i], so) if fmac(chain[i], z[i], so) can go with shift(other[m])."""
        a, b = i % 4, m % 4
        if (a ^ b) & 1:
            for so in (0, 1):
                if so not in (a, b):
                    return 6 - a - b - so, so
        return None

    @staticmethod
    def banks_d(i, m):
        """The bank for d[i] if fmac(sum[i], d[i], chain[i]) can go with subtract(other[m])."""
        value, total, other = i % 4, (1 + i) % 4, m % 4
        if (total ^ other) & 1 == 0 or other in (value, total):
            return None
        return (6 - value - total - other,)

    @staticmethod
    def match(banks):
        """Pair the 8 values of one chain with the other's, with the new registers spread evenly over the banks."""
        best = None

        def go(i, used, got):
            nonlocal best
            if i == 8:
                counts = [0] * 4
                for _, way in got:
                    counts[way[0]] += 1
                if best is None or max(counts) < best[0]:
                    best = (max(counts), list(got))
                return
            for m in range(8):
                way = None if used >> m & 1 else banks(i, m)
                if way is not None:
                    go(i + 1, used | 1 << m, got + [(m, way)])

        go(0, 0, [])
        return best[1]

    # ---- instructions. `last`: false when the loop's last turn leaves it out.

    def emit(self, kind, text, reads=(), writes=(), last=True, **more):
        self.items.append(dict(kind=kind, text=text, reads=list(reads), writes=list(writes), last=last, **more))

    def matrix(self, chain, a, b, start, signed):
        source = "0.15915494" if start else names(chain, 8)
        reads = [a, a + 1, b, b + 1] + ([] if start else list(range(chain, chain + 8)))
        text = "v_wmma_i32_16x16x32_iu4 %s, %s, %s, %s neg_lo:[0,%d,0]" % (names(chain, 8), names(a, 2), names(b, 2), source, signed)
        self.emit("matrix", text, reads, range(chain, chain + 8), chain=chain, a=a, b=b, start=start, weight=3 if signed else 5)

    def dual(self, x, y):
        """Two operations (name, destination, source 0, source 1) in one instruction; sources are registers or text."""
        bank = lambda v: v % 4 if isinstance(v, int) else None
        assert (x[1] ^ y[1]) & 1 and x[1] not in y[2:], (x, y)
        assert all(bank(x[k]) is None or bank(x[k]) != bank(y[k]) for k in (2, 3)), (x, y)
        reads = [v for op in (x, y) for v in (op[2:] + op[1:2] if op[0] == "fmac_f32" else op[2:]) if isinstance(v, int)]
        assert len(set(reads)) == len({v % 4 for v in reads}), ("two reads in one bank", x, y)
        text = " :: ".join("v_dual_%s %s, %s, %s" % (op[0], names(op[1]), *(names(v) if isinstance(v, int) else v for v in op[2:])) for op in (x, y))
        self.emit("float", text, reads, [x[1], y[1]], ops=(x, y))

    def fmac(self, to, a, b):
        self.emit("float", "v_fmac_f32_e32 v%d, v%d, v%d" % (to, a, b), [to, a, b], [to], ops=(("fmac_f32", to, a, b),))

    def load(self, to, count, address, base, offset, what, last=True):
        kind = {1: "b32", 4: "b128"}[count]
        text = "global_load_%s %s, %s, %%[%s] offset:%d" % (kind, names(to, count), names(address), base, offset)
        self.emit("load", text, [address], range(to, to + count), last, what=what, base=base, offset=offset)

    def scalar(self, text, last=True, **more):
        self.emit("scalar", text, last=last, **more)

    def signal(self, what, last=True):
        self.emit("signal", "s_barrier_signal -1", last=last, what=what)

    def wait(self, last=True):
        self.emit("wait", "s_barrier_wait -1", last=last)

    # ---- pieces. g is a group counted from this turn's first; its parity says which registers and which half it uses.

    def load_inputs(self, plane, t, g, last=True):
        for c in range(4):
            to, offset = self.planes[plane] + 4 * c, (g & 1) * HALF + t * 4096 + plane * 2048 + c * 512
            self.emit("read", "ds_load_b128 %s, %s offset:%d" % (names(to, 4), names(self.lane16), offset), [self.lane16], range(to, to + 4), last, offset=offset)

    def load_weights(self, p, g, ahead=1, last=True):  # the loop's pointers are two groups on
        for c in range(4):
            offset = 128 + (g & 1) * 2048 + c * 512 + (g // 2 - ahead) * PAIR
            self.load(self.weights[g & 1][p] + 4 * c, 4, self.lane16, "w%d" % p, offset, "weights", last)

    def load_packed(self, p, g, ahead=1, last=True):
        self.load(self.packed[p], 1, self.lane4, "w%d" % p, (g // 2 - ahead) * PAIR, "packed", last)

    def load_scales(self, t, g, last=True):
        self.load(self.scales[t & 1], 4, self.token16, "s%d" % (g & 1), t * 256, "scales", last)

    def load_stage(self, r, g, last=True):
        for i in range(self.staged):
            self.load(self.stage + 4 * i, 4, self.thread16, "x%d" % (g & 1), (r * self.staged + i) * 4096, "inputs", last)

    def store_stage(self, r, g, last=True):
        for i in range(self.staged):
            source, offset = self.stage + 4 * i, (g & 1) * HALF + (r * self.staged + i) * 4096
            self.emit("store", "ds_store_b128 %s, %s offset:%d" % (names(self.thread16), names(source, 4), offset), [self.thread16, *range(source, source + 4)], [], last, offset=offset)

    def unpack(self, p):
        for k, what in enumerate("dz"):
            text = "v_fma_mix_f32 v%d, v%d, 1.0, 0 %sop_sel_hi:[1,0,0]" % (self.own[p][k], self.packed[p], "op_sel:[1,0,0] " if k else "")
            self.emit("unpack", text, [self.packed[p]], [self.own[p][k]], what=what)

    def spread(self, p, u, what):
        """Give every lane the 8 rows' values: row i's lies with lane 8 u + i of the half wave."""
        own, to = self.own[p]["dz".index(what)], (self.d if what == "d" else self.z)[p]
        for i in range(8):
            lane = 8 * u + i
            select = "0x%x" % (lane * 0x11111111) if lane else "0"
            self.emit("spread", "v_permlane16_b32 v%d, v%d, %s, %s" % (to[i], own, select, select), [own], [to[i]], lane=lane)

    def zero(self, registers):
        even, odd = ([r for r in sorted(registers) if r % 2 == k] for k in (0, 1))
        while even and odd:
            x, y = even.pop(0), odd.pop(0)
            self.emit("zero", "v_dual_mov_b32 v%d, 0 :: v_dual_mov_b32 v%d, 0" % (x, y), [], [x, y])
        for r in even + odd:
            self.emit("zero", "v_mov_b32_e32 v%d, 0" % r, [], [r])

    def before(self, k):
        """The chain before chain k of a group: its registers, the running chain's, its panel and its tile."""
        t, p = divmod((k - 1) % (TILES * self.panels), self.panels)
        return self.chains[k & 1 ^ 1], self.chains[k & 1], p, t

    def add_zero_points(self, k, shift=True):
        old, new, p, t = self.before(k)
        for i, (m, (_, so)) in enumerate(self.with_z):
            to, z, sum_scale = old + i, self.z[p][i], self.scales[t & 1] + so
            if shift:
                self.dual(("fmac_f32", to, z, sum_scale), ("lshlrev_b32", new + m, "4", new + m))
            else:
                self.fmac(to, z, sum_scale)

    def add_to_sums(self, k, subtract=True):
        old, new, p, t = self.before(k)
        for i, (m, _) in enumerate(self.with_d):
            to, d = self.sums[p][t] + i, self.d[p][i]
            if subtract:
                self.dual(("fmac_f32", to, d, old + i), ("sub_f32", new + m, "%[c0]", new + m))
            else:
                self.fmac(to, d, old + i)

    def scale(self, k):
        new, scales = self.chains[k & 1], self.scales[k // self.panels & 1]
        for x, y, copy in ((0, 3, 2), (2, 1, 3), (4, 7, 2), (6, 5, 3)):
            self.dual(("mul_f32", new + x, new + x, scales + copy), ("mul_f32", new + y, scales + copy, new + y))

    def advance(self, *pointers, turn=False):
        for name in pointers:
            step = str(PAIR) if name[0] == "w" else "%%[%sstep]" % name[0]
            self.scalar("s_add_nc_u64 %%[%s], %%[%s], %s" % (name, name, step), pointer=name)
        if turn:
            self.scalar("s_sub_co_i32 %[n], %[n], 1")
        # Vector instructions have read these registers, or may have before the loop: a new value must be waited for.
        self.scalar("s_wait_alu depctr_sa_sdst(0)")

    # ---- the program

    def prologue(self):
        P = self.panels
        # The compiler does not see that these instructions read scalar registers it may have just written.
        self.scalar("s_wait_alu depctr_sa_sdst(0)")
        self.load_stage(0, 0)
        for p in range(P):
            self.load_weights(p, 0, ahead=0)
        for p in range(P):
            self.load_packed(p, 0, ahead=0)
        self.load_scales(0, 0)
        # The first chain finishes one that never ran: zeros.
        self.zero(list(range(self.chains[1], self.chains[1] + 8)) + list(range(self.scales[1], self.scales[1] + 4)) + self.z[-1] + self.d[-1])
        for r in range(self.rounds):
            self.store_stage(r, 0)
            self.load_stage(*((r + 1, 0) if r + 1 < self.rounds else (0, 1)))
        for p in range(P):
            self.load_weights(p, 1, ahead=0)
        self.advance("x0", *("w%d" % p for p in range(P)))
        self.signal("stored")
        self.wait()
        self.signal("read")
        self.load_inputs(0, 0, 0)
        self.load_inputs(1, 0, 0)

    def turns(self):
        self.group(0)
        self.advance("x1", "s0")
        self.group(1)
        self.advance("x0", "s1", *("w%d" % p for p in range(self.panels)), turn=True)

    def group(self, u):
        P, more = self.panels, u == 0  # more: another group follows this one even in the last turn
        chains = TILES * P
        stores = {1: [1], 2: [1, 4]}[self.rounds]  # the chains that begin with a round of stores for the next group
        for k in range(chains):
            t, p = divmod(k, P)
            chain, (_, _, old_p, old_t) = self.chains[k & 1], self.before(k)
            if k == 0:
                if u == 0:
                    for q in range(P):
                        self.unpack(q)
                    for q in range(P):
                        self.load_packed(q, 2, last=False)
                if P == 2:
                    self.spread(0, u, "z")
                    self.spread(0, u, "d")
            if k in stores:
                r = stores.index(k)
                if r == 0:
                    self.wait(last=more)
                self.store_stage(r, u + 1, last=more)
                if r + 1 < self.rounds:
                    self.load_stage(r + 1, u + 1, last=more)
                else:
                    self.load_stage(0, u + 2, last=False)
            if k == stores[-1] + 1:
                self.signal("stored", last=more)
            for c in range(8):
                self.matrix(chain, self.weights[u][p] + 2 * c, self.planes[0] + 2 * c, c == 0, 1)
            if p == P - 1 and t < TILES - 1:
                self.load_inputs(0, t + 1, u)
            self.scalar("s_delay_alu instid0(VALU_DEP_1)")
            self.add_zero_points(k)
            if old_p == P - 1:  # the last chain was its tile's last: its scales' registers are free
                if k == 0:
                    self.load_scales(1, u)
                elif old_t + 2 < TILES:
                    self.load_scales(old_t + 2, u)
                else:
                    self.load_scales(0, u + 1, last=more)
            if k == 0:
                self.spread(P - 1, u, "z")
            if k == chains - 1:
                self.wait(last=more)
                self.signal("read", last=False)
                self.load_inputs(0, 0, u + 1, last=more)
            for c in range(8):
                self.matrix(chain, self.weights[u][p] + 2 * c, self.planes[1] + 2 * c, False, 0)
            if t == TILES - 1:
                self.load_weights(p, u + 2, last=False)
            if p == P - 1:
                self.load_inputs(1, (t + 1) % TILES, u + (t == TILES - 1), last=more or t < TILES - 1)
            self.scalar("s_delay_alu instid0(VALU_DEP_1)")
            self.add_to_sums(k)
            if k == 0:
                self.spread(P - 1, u, "d")
            self.scale(k)

    def epilogue(self):
        self.add_zero_points(0, shift=False)
        self.add_to_sums(0, subtract=False)
        self.emit("end", "")

    # ---- a wave of the block, run

    def trace(self, groups):
        """(number, instruction) as a run over `groups` groups meets them."""
        number = 0
        for part, items in enumerate(self.parts):
            for turn in range(groups // 2 if part == 1 else 1):
                for i, item in enumerate(items):
                    if part != 1 or item["last"] or turn + 1 < groups // 2:
                        yield number + i, item
            number += len(items)

    def run(self, groups, waits=None, need=None):
        """Run a wave. waits: {number: {queue: n}}: all but the youngest n loads of the queue have arrived. Returns the first
        (number, queue) at which that is not enough. Without `waits` everything arrives in time, and `need` collects the n
        that each instruction allows."""
        value, pending, half = {}, {}, {}
        issued, arrived = {"load": 0, "ds": 0}, {"load": 0, "ds": 0}
        newest = {(what, h): 0 for what in ("read", "store") for h in (0, 1)}
        signalled, passed, step = None, None, {}
        inputs = lambda name: 2 * step.get(name, 0) + int(name[1])
        constants = {"4": 16, "%[c0]": 16 * 987654321}
        value.update((first + j, made_up("before", first + j)) for panel in self.sums for first in panel for j in range(8))
        for number, item in self.trace(groups):
            kind = item["kind"]
            if waits is not None:
                for queue, n in waits.get(number, {}).items():
                    arrived[queue] = max(arrived[queue], issued[queue] - n)
            wanted = {"load": 0, "ds": 0}
            for r in item["reads"] + item["writes"]:
                if r in pending:
                    queue, count = pending[r]
                    wanted[queue] = max(wanted[queue], count)
                    if waits is None or arrived[queue] >= count:
                        del pending[r]
            if kind == "signal":  # what the signal promises must have happened
                what = "read" if item["what"] == "read" else "store"
                wanted["ds"] = max(newest[what, 0], newest[what, 1], wanted["ds"])
            if kind == "end":
                wanted = dict(issued)
            for queue, count in wanted.items():
                if count == 0:
                    continue
                if need is not None:
                    allowed = need.setdefault(number, {})
                    allowed[queue] = min(allowed.get(queue, 1 << 30), issued[queue] - count)
                if waits is None:
                    arrived[queue] = max(arrived[queue], count)
                elif arrived[queue] < count:
                    return number, queue
            if kind == "signal":
                assert signalled is None, "two signals without a wait"
                signalled = arrived["ds"]
            elif kind == "wait":
                assert signalled is not None, "a wait without a signal"
                passed, signalled = signalled, None
            elif kind == "scalar" and "pointer" in item:
                step[item["pointer"]] = step.get(item["pointer"], 0) + 1
            elif kind == "matrix":
                chain, a, b = item["chain"], item["a"], item["b"]
                product = sum((w + 1) * value[a + w] * value[b + w] for w in (0, 1))
                start = [987654321] * 8 if item["start"] else [value[chain + j] for j in range(8)]
                for j in range(8):
                    value[chain + j] = (start[j] + item["weight"] * (j + 1) * product) % PRIME
            elif kind == "float":
                results = []
                for op, to, a, b in item["ops"]:
                    x, y = (value[v] if isinstance(v, int) else constants[v] for v in (a, b))
                    results.append((to, {"fmac_f32": lambda: value[to] + x * y, "mul_f32": lambda: x * y, "lshlrev_b32": lambda: x * y, "sub_f32": lambda: x - y}[op]() % PRIME))
                value.update(results)
            elif kind == "zero":
                value.update((r, 0) for r in item["writes"])
            elif kind == "unpack":
                value[item["writes"][0]] = (item["what"], *value[item["reads"][0]])
            elif kind == "spread":
                what, p, pair = value[item["reads"][0]]
                value[item["writes"][0]] = made_up(what, p, 2 * pair + item["lane"] // 8, item["lane"] % 8)
            elif kind == "load":
                issued["load"] += 1
                what, name, offset = item["what"], item["base"], item["offset"]
                if what in ("weights", "packed"):
                    pair, place = step.get(name, 0) + offset // PAIR, offset % PAIR
                    group = 2 * pair + (place - 128) // 2048 if what == "weights" else 2 * pair
                    new = [made_up("W", int(name[1]), group, (place - 128) % 2048 // 512, w) for w in range(4)] if what == "weights" else [(int(name[1]), pair)]
                elif what == "scales":
                    group = inputs(name)
                    new = [made_up("so", group, offset // 256)] * 2 + [made_up("sx", group, offset // 256)] * 2
                else:
                    group = inputs(name)
                    new = [(group, offset // 4096)] * 4
                assert group < groups, "a load past the last group"
                for r, v in zip(item["writes"], new):
                    value[r], pending[r] = v, ("load", issued["load"])
            elif kind == "store":
                h, t = divmod(item["offset"] // 4096, TILES)
                assert passed is not None and passed >= newest["read", h] or newest["read", h] == 0, "stored over inputs that others may still read"
                issued["ds"] += 1
                newest["store", h] = issued["ds"]
                group, tile = value[item["reads"][1]]
                assert tile == t
                half[h, t] = group
            elif kind == "read":
                h, t = divmod(item["offset"] // 4096, TILES)
                assert passed is not None and passed >= newest["store", h], "read before others have stored"
                issued["ds"] += 1
                newest["read", h] = issued["ds"]
                for w, r in enumerate(item["writes"]):
                    value[r] = made_up("X", half[h, t], t, item["offset"] // 2048 % 2, item["offset"] // 512 % 4, w)
                    pending[r] = "ds", issued["ds"]
        assert signalled is None, "a signal is left over"
        for p in range(self.panels):
            for t in range(TILES):
                products = [[sum((w % 2 + 1) * made_up("W", p, g, c, w) * made_up("X", g, t, plane, c, w) for c in range(4) for w in range(4)) for plane in (0, 1)] for g in range(groups)]
                for j in range(8):
                    want = made_up("before", self.sums[p][t] + j)
                    for g, (high, low) in enumerate(products):
                        whole = (j + 1) * (16 * 3 * high + 5 * low)
                        want += made_up("d", p, g, j) * (made_up("z", p, g, j) * made_up("so", g, t) - whole * made_up("sx", g, t))
                    assert value[self.sums[p][t] + j] == want % PRIME, "a wrong sum"
        return None

    def waits(self):
        """The fewest waits for loads: where a run needs one, the count that suits every run."""
        need, waits = {}, {}
        for groups in (4, 6, 16, 26, 78):
            self.run(groups, need=need)
        while True:
            short = next(filter(None, (self.run(groups, waits) for groups in (4, 6, 16))), None)
            if short is None:
                break
            number, queue = short
            waits.setdefault(number, {})[queue] = need[number][queue]
        for groups in (4, 6, 8, 16, 26, 78, 130):
            assert self.run(groups, waits) is None, groups
        return waits

    # ---- the text

    def lines(self):
        waits, out, number, labels = self.waits(), [], 0, 0
        for part, items in enumerate(self.parts):
            if part == 1:
                out += [".p2align 6", ".Lglp_next_%=:"]
            skipping = False
            for item in items:
                if not item["last"] and not skipping:
                    labels += 1
                    out += ["s_cmp_eq_u32 %[n], 1", "s_cbranch_scc1 .Lglp_%d_%%=" % labels]
                elif item["last"] and skipping:
                    out.append(".Lglp_%d_%%=:" % labels)
                skipping = not item["last"]
                for queue, n in sorted(waits.get(number, {}).items()):
                    out.append("s_wait_%scnt 0x%x" % (queue, min(n, 63)))
                if item["text"]:
                    out.append(item["text"])
                number += 1
            if skipping:
                out.append(".Lglp_%d_%%=:" % labels)
            if part == 1:
                out += ["s_cmp_lg_u32 %[n], 0", "s_cbranch_scc1 .Lglp_next_%="]
        return out

    def macros(self):
        """The text, and the operands that must sit where it expects them."""
        name = "GLIMMER_LOOP_%d" % self.panels
        sums = [("[%d]" % p if self.panels > 1 else "") + "[%d]" % t for p in range(self.panels) for t in range(TILES)]
        results = ", ".join('"+&{%s}"(F%s)' % (names(first, 8), at) for first, at in zip((r for panel in self.sums for r in panel), sums))
        lanes = ((self.lane16, "lane16"), (self.thread16, "thread16"), (self.token16, "token16"), (self.lane4, "lane4"))
        inputs = ", ".join('"{v%d}"((A).%s)' % lane for lane in lanes)
        kept = {r for r, _ in lanes} | {r for bank in self.free for r in bank} | {r for panel in self.sums for first in panel for r in range(first, first + 8)}
        used = [r for r in range(self.count) if r not in kept]
        rows = [", ".join('"v%d"' % r for r in used[i : i + 16]) for i in range(0, len(used), 16)]
        text = "#define %s_SUMS(F) %s\n#define %s_LANES(A) %s\n" % (name, results, name, inputs)
        text += "#define %s_CLOBBERS \\\n%s\n" % (name, ", \\\n".join("    " + row for row in rows))
        text += "#if __HIP_DEVICE_COMPILE__\n#define %s \\\n" % name
        text += " \\\n".join('    "%s\\n"' % line for line in self.lines())
        return text + '\n#else\n#define %s ""\n#endif\n' % name


HEADER = """// The inner loops of glimmer.cu's products with four tiles of tokens a wave: GLIMMER_LOOP_1 for one panel of 16 matrix rows
// a wave, GLIMMER_LOOP_2 for two, and the registers they expect their operands in.
// Written by tools/glimmer_loops.py, which explains them and tests them on made-up numbers. Do not edit.
"""


def source():
    return HEADER + "".join("\n" + Loop(panels).macros() for panels in (1, 2))


def main(arguments):
    if arguments not in ([], ["--check"]):
        sys.exit(__doc__)
    text = source()
    if not arguments:
        TARGET.write_text(text)
    elif TARGET.read_text() != text:
        sys.exit("%s is not what tools/glimmer_loops.py writes" % TARGET.name)


if __name__ == "__main__":
    main(sys.argv[1:])
