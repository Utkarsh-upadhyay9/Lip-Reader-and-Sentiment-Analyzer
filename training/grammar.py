"""Grammar-constrained CTC decoding for GRID.

Every GRID sentence is six slots: command, colour, preposition, letter, digit, adverb, e.g. "bin blue at f two now".
Greedy decoding may produce words outside that grammar ("bin blu at f tw now"). This finds the single most likely
sentence inside the grammar with a Viterbi pass over the CTC graph of all 4*4*4*25*10*4 = 64,000 sentences at
once, which costs about as much as decoding one sentence. demo/app.js implements the same algorithm.
"""
import numpy as np

from vsr_model import CHAR2ID

SLOTS = [
    ["bin", "lay", "place", "set"],
    ["blue", "green", "red", "white"],
    ["at", "by", "in", "with"],
    [c for c in "abcdefghijklmnopqrstuvxyz"],  # GRID has no "w"
    ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"],
    ["again", "now", "please", "soon"],
]


def build_graph(slots=SLOTS):
    """Label nodes of the sentence graph: (label id, list of predecessor node ids, (slot, word) or None for a space)."""
    nodes, prev_ends = [], [None]  # None: sentence start
    for si, words in enumerate(slots):
        if si:
            nodes.append((CHAR2ID[" "], prev_ends, None))
            prev_ends = [len(nodes) - 1]
        ends = []
        for wi, w in enumerate(words):
            preds = prev_ends
            for c in w:
                nodes.append((CHAR2ID[c], preds, (si, wi)))
                preds = [len(nodes) - 1]
            ends.append(len(nodes) - 1)
        prev_ends = ends
    return nodes, prev_ends


_GRAPH = build_graph()


def decode(log_probs, slots=SLOTS, graph=None):
    """log_probs (T, V) numpy -> (best sentence in the grammar, its log score)."""
    nodes, finals = graph or (_GRAPH if slots is SLOTS else build_graph(slots))
    T, n = log_probs.shape[0], len(nodes)
    NEG = -1e30
    # state 2i: blank just before label node i; state 2i+1: label node i; state 2n: trailing blank
    S = 2 * n + 1
    score = np.full(S, NEG)
    back = np.zeros((T, S), np.int32)
    lab = np.array([l for l, _, _ in nodes])

    preds = []  # predecessor states for every state
    for i, (l, ps, _) in enumerate(nodes):
        blank_p = [2 * i]  # stay in own blank
        label_p = [2 * i + 1, 2 * i]  # repeat, or come from own blank
        for p in ps:
            if p is None:
                continue
            blank_p.append(2 * p + 1)
            if nodes[p][0] != l:
                label_p.append(2 * p + 1)
        preds.append(blank_p)
        preds.append(label_p)
    preds.append([2 * n] + [2 * f + 1 for f in finals])
    starts = [s for i, (_, ps, _) in enumerate(nodes) if None in ps for s in (2 * i, 2 * i + 1)]

    blank_lp = log_probs[:, 0]
    label_lp = log_probs[:, lab]  # (T, n)

    for s in starts:
        score[s] = blank_lp[0] if s % 2 == 0 else label_lp[0, s // 2]
    for t in range(1, T):
        new = np.full(S, NEG)
        for s in range(S):
            ps = preds[s]
            j = max(ps, key=lambda p: score[p])
            if score[j] <= NEG / 2:
                continue
            e = blank_lp[t] if (s % 2 == 0 or s == 2 * n) else label_lp[t, s // 2]
            new[s], back[t, s] = score[j] + e, j
        score = new
    ends = [2 * f + 1 for f in finals] + [2 * n]
    s = max(ends, key=lambda e: score[e])
    best = score[s]
    words = {}
    for t in range(T - 1, -1, -1):
        if s % 2 == 1 and s != 2 * n and nodes[s // 2][2] is not None:
            si, wi = nodes[s // 2][2]
            words[si] = wi
        if t:
            s = back[t, s]
    return " ".join(slots[si][words[si]] for si in range(len(slots))), float(best)
