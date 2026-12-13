#!/usr/bin/env python3
"""Write src/compute/fixtures/dflash2/vectors.txt.

A tiny DFlash2 drafter, with weights from a seeded generator, run the way
z-lab/dflash `dflash/model.py` (MIT) runs `DFlash2DraftModel`: the context
features through `fc` and `hidden_norm`, five-step decoder layers with grouped
dynamic convolutions, non-causal attention over context and block keys, the
final norm, the target's LM head, and the candidate selector's greedy path.
Pure Python in double precision, written separately from the Zig reference it
checks (`src/compute/dflash2_ref.zig`). Both sides generate the same weights:
every tensor's values come from xorshift32 seeded with the FNV-1a hash of its
name, as `(x >> 8) / 2^24 - 0.5` times a power of two, which is exact in f32.

Run: python3 scripts/dflash2_vectors.py > src/compute/fixtures/dflash2/vectors.txt
"""

import math

CFG = dict(
    hidden=32, layers=2, heads=4, kv_heads=2, head_dim=8, ff=48, block=4,
    conv_k=2, conv_group=8, rank=6, top_k=3, vocab=40, taps=3,
    rope_theta=10000.0, eps=1e-6, mask_id=39,
)


def fnv1a(name):
    h = 0x811C9DC5
    for b in name.encode():
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def values(name, n, scale, offset=0.0):
    x = fnv1a(name) or 1
    out = []
    for _ in range(n):
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        out.append(offset + scale * ((x >> 8) / 16777216.0 - 0.5))
    return out


def matrix(name, rows, cols, scale):
    v = values(name, rows * cols, scale)
    return [v[r * cols:(r + 1) * cols] for r in range(rows)]


def matvec(w, x):
    return [sum(a * b for a, b in zip(row, x)) for row in w]


def rms(x, w, eps):
    s = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [v * s * g for v, g in zip(x, w)]


def silu(v):
    return v / (1.0 + math.exp(-v))


class Model:
    def __init__(self, c):
        self.c = c
        H, Q, KV = c["hidden"], c["heads"] * c["head_dim"], c["kv_heads"] * c["head_dim"]
        G = H // c["conv_group"]
        self.fc = matrix("dflash.fc.weight", H, c["taps"] * H, 0.125)
        self.hidden_norm = values("dflash.hidden_norm.weight", H, 0.25, 1.0)
        self.out_norm = values("output_norm.weight", H, 0.25, 1.0)
        self.hproj = matrix("dflash.selector.hproj.weight", c["rank"], H, 0.25)
        self.pred = matrix("dflash.selector.pred_cb", c["vocab"], c["rank"], 1.0)
        self.succ = matrix("dflash.selector.succ_cb", c["vocab"], c["rank"], 1.0)
        self.embd = matrix("token_embd.weight", c["vocab"], H, 1.0)
        self.output = matrix("output.weight", c["vocab"], H, 0.5)
        self.layers = []
        for l in range(c["layers"]):
            p = f"blk.{l}."
            self.layers.append(dict(
                attn_norm=values(p + "attn_norm.weight", H, 0.25, 1.0),
                ffn_norm=values(p + "ffn_norm.weight", H, 0.25, 1.0),
                q=matrix(p + "attn_q.weight", Q, H, 0.25),
                k=matrix(p + "attn_k.weight", KV, H, 0.25),
                v=matrix(p + "attn_v.weight", KV, H, 0.25),
                o=matrix(p + "attn_output.weight", H, Q, 0.25),
                q_norm=values(p + "attn_q_norm.weight", c["head_dim"], 0.25, 1.0),
                k_norm=values(p + "attn_k_norm.weight", c["head_dim"], 0.25, 1.0),
                gate=matrix(p + "ffn_gate.weight", c["ff"], H, 0.25),
                up=matrix(p + "ffn_up.weight", c["ff"], H, 0.25),
                down=matrix(p + "ffn_down.weight", H, c["ff"], 0.25),
                # base[t][k][h], stored t-major like the GGUF's [H, K, 2].
                attn_base=values(p + "attn_conv.base", 2 * c["conv_k"] * H, 0.5),
                ffn_base=values(p + "ffn_conv.base", 2 * c["conv_k"] * H, 0.5),
                attn_proj=matrix(p + "attn_conv.proj.weight", 2 * c["conv_k"] * G, H, 0.25),
                ffn_proj=matrix(p + "ffn_conv.proj.weight", 2 * c["conv_k"] * G, H, 0.25),
            ))

    # Qwen3 rotary embedding, rotate_half form: pairs (i, i + d/2).
    def rope(self, x, pos):
        d = self.c["head_dim"]
        h = d // 2
        out = list(x)
        for i in range(h):
            f = pos * self.c["rope_theta"] ** (-2.0 * i / d)
            cs, sn = math.cos(f), math.sin(f)
            out[i] = x[i] * cs - x[i + h] * sn
            out[i + h] = x[i + h] * cs + x[i] * sn
        return out

    def heads(self, x, n, norm, pos):
        d = self.c["head_dim"]
        return [self.rope(rms(x[j * d:(j + 1) * d], norm, self.c["eps"]), pos) for j in range(n)]

    # _grouped_dynamic_convolve: taps along the block rows only.
    def conv(self, rows, dyn, base, t):
        c = self.c
        H, K, gs = c["hidden"], c["conv_k"], c["conv_group"]
        G = H // gs
        out = []
        for i in range(len(rows)):
            o = [0.0] * H
            for k in range(min(K, len(rows))):
                if i - k < 0:
                    continue
                src = rows[i - k]
                for hh in range(H):
                    coef = base[(t * K + k) * H + hh] + dyn[i][(t * K + k) * G + hh // gs]
                    o[hh] += coef * src[hh]
            out.append(o)
        return out

    def context(self, feature):
        return rms(matvec(self.fc, feature), self.hidden_norm, self.c["eps"])

    def block(self, seed, start, features, positions):
        """Draft hidden rows for a block seeded with `seed` at `start`, over the
        context rows `features` at `positions` (already windowed)."""
        c = self.c
        B, d, nh, nkv = c["block"], c["head_dim"], c["heads"], c["kv_heads"]
        ctx = [self.context(f) for f in features]
        x = [list(self.embd[seed])] + [list(self.embd[c["mask_id"]]) for _ in range(B - 1)]
        for L in self.layers:
            n = [rms(r, L["attn_norm"], c["eps"]) for r in x]
            dyn = [matvec(L["attn_proj"], r) for r in n]
            n = self.conv(n, dyn, L["attn_base"], 0)
            keys = [self.heads(matvec(L["k"], r), nkv, L["k_norm"], p) for r, p in zip(ctx, positions)]
            vals = [matvec(L["v"], r) for r in ctx]
            keys += [self.heads(matvec(L["k"], r), nkv, L["k_norm"], start + i) for i, r in enumerate(n)]
            vals += [matvec(L["v"], r) for r in n]
            attn = []
            for i, r in enumerate(n):
                q = self.heads(matvec(L["q"], r), nh, L["q_norm"], start + i)
                row = []
                for hq in range(nh):
                    kh = hq // (nh // nkv)
                    s = [sum(a * b for a, b in zip(q[hq], key[kh])) / math.sqrt(d) for key in keys]
                    m = max(s)
                    e = [math.exp(v - m) for v in s]
                    z = sum(e)
                    row += [sum(e[j] * vals[j][kh * d + t] for j in range(len(keys))) / z for t in range(d)]
                attn.append(row)
            a = self.conv([matvec(L["o"], r) for r in attn], dyn, L["attn_base"], 1)
            x = [[u + v for u, v in zip(r, s)] for r, s in zip(x, a)]
            n = [rms(r, L["ffn_norm"], c["eps"]) for r in x]
            dyn = [matvec(L["ffn_proj"], r) for r in n]
            n = self.conv(n, dyn, L["ffn_base"], 0)
            f = []
            for r in n:
                g, u = matvec(L["gate"], r), matvec(L["up"], r)
                f.append(matvec(L["down"], [silu(a) * b for a, b in zip(g, u)]))
            f = self.conv(f, dyn, L["ffn_base"], 1)
            x = [[u + v for u, v in zip(r, s)] for r, s in zip(x, f)]
        return [rms(r, self.out_norm, c["eps"]) for r in x]

    # CandidateSelector.select at temperature 0, on raw logits.
    def select(self, y, seed):
        c = self.c
        prev, drafts, tops, proj, margins = seed, [], [], [], []
        for row in y[1:]:
            logits = matvec(self.output, row)
            order = sorted(range(c["vocab"]), key=lambda t: -logits[t])[:c["top_k"]]
            hp = matvec(self.hproj, row)
            scores = [logits[t] + sum(self.pred[prev][r] * hp[r] * self.succ[t][r] for r in range(c["rank"]))
                      for t in order]
            best = max(range(len(order)), key=lambda j: scores[j])
            ranked = sorted(scores, reverse=True)
            margins.append(ranked[0] - ranked[1])
            margins.append(logits[order[c["top_k"] - 1]] - sorted(logits, reverse=True)[c["top_k"]])
            tops.append((order, [logits[t] for t in order], scores))
            proj.append(hp)
            prev = order[best]
            drafts.append(prev)
        return drafts, tops, proj, min(margins)


def fmt(xs):
    return " ".join("%.9g" % v for v in xs)


def main():
    c = CFG
    m = Model(c)
    feats = matrix("features", 8, c["taps"] * c["hidden"], 2.0)
    print("config " + " ".join(f"{k} {v}" for k, v in CFG.items()))
    cases = [
        ("first", 7, 6, 0, 6),      # context positions 0..5
        ("second", 11, 8, 0, 8),    # two more rows folded in
        ("window", 11, 8, 3, 8),    # the last five positions only
    ]
    for name, seed, start, lo, hi in cases:
        y = m.block(seed, start, feats[lo:hi], list(range(lo, hi)))
        drafts, tops, proj, margin = m.select(y, seed)
        assert margin > 1e-3, (name, margin)
        print(f"case {name} seed {seed} start {start} ctx {lo} {hi}")
        for i, r in enumerate(y):
            print(f"y {i} {fmt(r)}")
        for i, (ids, lg, sc) in enumerate(tops):
            print(f"top {i + 1} " + " ".join(map(str, ids)) + " logits " + fmt(lg) + " scores " + fmt(sc))
            print(f"hproj {i + 1} {fmt(proj[i])}")
        print("drafts " + " ".join(map(str, drafts)))
        print("margin %.6g" % margin)


if __name__ == "__main__":
    main()
