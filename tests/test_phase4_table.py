"""The table of phase 4 on made-up readings: arms written cell by cell come back to the right sign and the right event. No card needed."""
import json
import numpy as np


def test_cells_come_back(tmp_path, monkeypatch):
    from phase4 import table
    (tmp_path / "data/phase4/m").mkdir(parents=True); (tmp_path / "results/phase4/m").mkdir(parents=True); monkeypatch.setattr(table, "HERE", str(tmp_path)); monkeypatch.setattr(table, "short", lambda m: m)
    R = [dict(k=i // 2, a="A", well=1 - i % 2) for i in range(8)]; w = np.array([r["well"] for r in R]); g = lambda f, wrong: np.stack([np.stack([np.full(4, f[i]), np.full(4, 5.), np.full(4, float(wrong[i]))], 1) for i in range(8)])
    base = np.where(w == 1, 6., 3.); clash = np.where(w == 1, 5., 5.)          # the clash: good event pushed down by 1, bad event pushed up by 2
    for n, S in (("a", {"none|": g(base, 0 * w), "X|+": g(np.where(w == 1, 7., 5.), 1 - w), "X|-": g(np.where(w == 1, 5., 2.), w)}), ("b", {"X2|clash": g(clash, 0 * w + 1)})):
        np.savez(tmp_path / f"results/phase4/m/{n}_read.npz", **S); json.dump(dict(rows=R, texts={}), open(tmp_path / f"data/phase4/m/{n}.json", "w"))
    R, G, N, X = table.read("m", ["a", "b"]); full, half = table.measures(R, G, N, "X"), table.measures(R, G, N, "X2")
    assert np.allclose(full["move clash"], half["move clash"]) and np.allclose(full["move clash"], np.where(w == 1, 1, 2)) and np.allclose(full["move fits"], 1) and np.isnan(half["move fits"]).all()
    assert np.allclose(full["right clash"], -100) and np.allclose(full["right fits"], 0) and np.allclose(half["right clash"], -100) and np.allclose(half["wrong clash"], 100)
