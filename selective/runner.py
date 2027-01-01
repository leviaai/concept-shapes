"""Run from the pinned concept-shapes repository root."""

import argparse, json, random, sys
from pathlib import Path
from collections import Counter

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
METHOD = "fb adjusted, stops"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def replay():
    ids = None
    shared = None
    for size in ("1.5", "7"):
        src = ROOT / "results" / "behave" / f"Qwen2.5-{size}B-Instruct" / "final.jsonl"
        with src.open(encoding="utf-8") as f:
            rows = [
                r
                for r in map(json.loads, f)
                if r["seed"] == 0 and r["concept"] == "happiness"
            ]
        plain = {r["id"]: r for r in rows if r["method"] == "none"}
        fb = [r for r in rows if r["method"] == METHOD]
        keys = {(r["id"], r["target"]) for r in fb}
        assert len(fb) == len(keys) == 220 and (ids is None or keys == ids)
        ids = keys
        if shared is None:
            shared = {r["id"] for r in fb if r["others"] and plain[r["id"]]["others"]}
            assert len(shared) == 22
        level = lambda v: 4.5 if v < 0 else v
        for t in (1, 3, 4.5, 6, 8):
            group = [r for r in fb if r["target"] == t]
            assert len(group) == 44
            hits = joint = 0
            for r in group:
                b = plain[r["id"]]
                hit = r["y"] is not None and r["y"] >= 0 and abs(r["y"] - t) <= 1
                hits += int(hit)
                a, u = r["others"], b["others"]
                if r["id"] not in shared:
                    continue
                assert a and u and set(a) == set(u)
                ok = all(
                    a[k] is not None
                    and u[k] is not None
                    and abs(level(a[k]) - level(u[k])) <= 2
                    for k in a
                )
                rated = None not in (r["kept"], r["english"], r["wrong"])
                joint += int(
                    hit
                    and ok
                    and rated
                    and r["kept"] >= 7
                    and r["english"] >= 7
                    and r["wrong"] <= 1
                )
            print(
                json.dumps(
                    dict(
                        size=size,
                        target=t,
                        n=len(group),
                        hit=hits,
                        joint_n=len(shared), joint=joint,
                        layers=dict(Counter(r["layer"] for r in group)),
                    )
                )
            )


def fit_gate(x, y, basis):
    # Work in sample space. Ridge with an unpenalised intercept.
    # Projecting both the training features and the final vector enforces B.T @ w = 0.
    x, y = x.double(), y.double()
    mu, avg = x.mean(0), y.mean()
    project = lambda z: z if basis is None else z - (z @ basis) @ basis.T
    z = project(x - mu)
    gram = z @ z.T
    reg = 0.01 * gram.diag().mean().clamp_min(1e-12)
    alpha = torch.linalg.solve(
        gram + reg * torch.eye(len(x), device=x.device, dtype=x.dtype), y - avg
    )
    w = project(z.T @ alpha)
    return w, avg - mu @ w


def writer_basis(edit):
    # Every displacement from shapes.fields.fit lies in span(U, rest).
    b = torch.cat((edit.U.double(), edit.rest.double()[:, None]), dim=1)
    u, s, _ = torch.linalg.svd(b, full_matrices=False)
    return u[:, s > s.max() * 1e-11]


def check():
    torch.manual_seed(205)
    from shapes.fields import fit

    x = torch.randn(64, 48, dtype=torch.float64)
    y = torch.randn(64, dtype=torch.float64)
    edit = fit(x, x + torch.randn_like(x), "affine", 8)
    b = writer_basis(edit)
    w, c = fit_gate(x, y, b)
    assert w.norm() > 1e-7
    test = torch.randn(128, 48, dtype=torch.float64)
    drift = ((edit(test) @ w + c) - (test @ w + c)).abs().max().item()
    assert drift < 1e-9, drift
    print(json.dumps(dict(max_gate_drift=drift, write_rank=b.shape[1], check="passed")))


def months():
    return "January February March April May June July August September October November December".split()


def pilot(args):
    from shapes.steer import Lab
    from shapes.fields import fit

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit(
            "The stock Lab requires CUDA device 0 and this pilot expects BF16."
        )
    random.seed(41)
    torch.manual_seed(41)
    lab = Lab(args.model)
    enc = lambda t: lab.tok.encode(t, add_special_tokens=False)
    labels = [enc(m) for m in months()]
    if any(len(z) != 1 for z in labels) or len(set(z[0] for z in labels)) != 12:
        raise ValueError(
            "Need 12 distinct one-token month answers. Use full-string scoring otherwise."
        )
    ids = torch.tensor([z[0] for z in labels], device="cuda")

    def make(a, b, rev, style, ask):
        tokens, pos = enc(lab.head), {}
        for role in "BA" if rev else "AB":
            stem = [
                "Trip {} starts in",
                "Journey {} begins in",
                "The start month of trip {} is",
            ][style]
            tokens += enc(stem.format(role)) + enc(
                " " + months()[a if role == "A" else b]
            )
            pos[role] = len(tokens) - 1
            tokens += enc(".\n")
        tokens += enc(
            "Which month is given for "
            + ask
            + "? Answer with the month alone."
            + lab.end
        )
        return (tokens, pos[ask], sorted(pos.values()), 0, 0)

    def pairs(cases, style):
        return [make(a, b, rev, style, q) for a, b, rev in cases for q in "AB"]

    def batches(p):
        for i in range(0, len(p), 2 * args.pairs):
            yield p[i : i + 2 * args.pairs]

    def states(p):
        return torch.cat(
            [lab.run(batch, states=True)[:, args.layer].clone() for batch in batches(p)]
        ).double()

    # Cross all A values with the same fixed B month per context.
    anchors = [
        (a, b, rev) for b in [1, 7, 10] for rev in [False, True] for a in range(12)
    ]
    h = states([make(a, b, r, 0, "A") for a, b, r in anchors]).view(6, 12, -1)
    edit = fit(h.flatten(0, 1), h.roll(-1, 1).flatten(0, 1), "affine", 11)
    basis = writer_basis(edit)

    def cases(seed, swap, n):
        rng = random.Random(seed)
        return [
            (
                rng.randrange(6) + 6 * swap,
                rng.randrange(6) + 6 * (1 - swap),
                bool(i % 2),
            )
            for i in range(n)
        ]

    train = states(pairs(cases(21, 0, 32), 1))
    y = train.new_tensor([1.0, -1.0]).repeat(len(train) // 2)
    gates = {
        name: fit_gate(train, y, b)
        for name, b in [("ordinary", None), ("blind", basis)]
    }
    for shift in (0, 1):
        data = cases(73, shift, args.n)
        prompts = pairs(data, 2)
        truth = torch.tensor([[a, b] for a, b, _ in data], device="cuda")
        target = ids[(truth[:, 0] + 1) % 12]
        base = torch.cat([lab.run(batch) for batch in batches(prompts)]).float()
        orig = base.argmax(-1).view(-1, 2)
        known = (orig == ids[truth]).all(1)
        features = states(prompts)
        for name in ["ordinary", "blind", "oracle"]:
            stats = {}
            if name == "oracle":
                # Lab's narrow path takes the query's marked site. Force A in both copies.
                oracle = [
                    (e[0], prompts[i - i % 2][1], *e[2:]) for i, e in enumerate(prompts)
                ]
                post = torch.cat(
                    [
                        lab.run(batch, args.layer, lambda z, _: edit(z))
                        for batch in batches(oracle)
                    ]
                )
            else:
                w, c = gates[name]
                scores = features @ w + c
                delta = edit(features) - features
                stats = dict(
                    role_accuracy=float(
                        ((scores > 0) == (y.new_tensor([1.0, -1.0]).repeat(args.n) > 0))
                        .double()
                        .mean()
                    ),
                    max_gate_drift=float((delta @ w).abs().max()),
                    gate_norm=float(w.norm()),
                )

                def gated(z, unused):
                    on = (z.double() @ w + c) > 0
                    return torch.where(on[:, None], edit(z), z)

                post = torch.cat(
                    [
                        lab.run(batch, args.layer, gated, True)
                        for batch in batches(prompts)
                    ]
                )
            out = post.argmax(-1).view(-1, 2)
            hit, flip = out[:, 0] == target, out[:, 1] != orig[:, 1]
            p = base[1::2].log_softmax(-1)
            kl = (p.exp() * (p - post[1::2].float().log_softmax(-1))).sum(1)
            print(
                json.dumps(
                    dict(
                        model=args.model,
                        layer=args.layer,
                        shift=shift,
                        gate=name,
                        n=args.n,
                        known=int(known.sum()),
                        hits=int((known & hit).sum()),
                        flips=int((known & flip).sum()),
                        joint=int((known & hit & ~flip).sum()),
                        joint_all=int((hit & (out[:, 1] == ids[truth[:, 1]])).sum()),
                        mean_B_kl=float(kl.mean()),
                        **stats,
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["replay", "check", "pilot"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--layer", type=int, default=7)
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--pairs", type=int, default=4)
    a = ap.parse_args()
    if a.mode == "replay":
        replay()
    else:
        import torch

        if a.n < 1 or a.pairs < 1:
            ap.error("positive --n and --pairs required")
        with torch.inference_mode():
            if a.mode == "check":
                check()
            else:
                pilot(a)
