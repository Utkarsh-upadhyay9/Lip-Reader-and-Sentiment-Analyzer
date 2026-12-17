"""Word and character error rates: total edit distance over total reference length."""


def _edits(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer(refs, hyps):
    e = sum(_edits(r.split(), h.split()) for r, h in zip(refs, hyps))
    return e / max(1, sum(len(r.split()) for r in refs))


def cer(refs, hyps):
    e = sum(_edits(r, h) for r, h in zip(refs, hyps))
    return e / max(1, sum(len(r) for r in refs))
