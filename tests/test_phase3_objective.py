"""The two claims about the objective of the brief, by numbers (CPU)."""
import numpy as np


def test_cost_of_protecting_what_hangs_together():
    """least KL for moving the target by d while the protected means stay = d^2 / (2 s^2 (1 - R^2)): it grows without limit as the protected features come to follow from the target"""
    g = np.random.default_rng(0); cost = []
    for noise in (2., .5, .1):
        A = g.normal(size=(3,)); S = np.zeros((4, 4)); S[0, 0] = 1.; S[0, 1:] = S[1:, 0] = A; S[1:, 1:] = np.outer(A, A) + noise * np.eye(3); d = np.array([1., 0, 0, 0]); kl = .5 * d @ np.linalg.solve(S, d); R2 = S[0, 1:] @ np.linalg.solve(S[1:, 1:], S[1:, 0]) / S[0, 0]; assert np.isclose(kl, .5 / (1 - R2)); cost.append(kl)
    assert cost[0] < cost[1] < cost[2] and cost[2] > 5 * .5


def test_the_tilt_selects_and_does_not_substitute():
    """a text = (what was read, what is written). Tilting the texts of a model that read "sad" keeps everything that model does when it happens to write "glad"; the model that reads "glad" does something else"""
    # features of a text: target t in {0, 1}, a turn in the story ("but then she cheered up") u in {0, 1}
    sad = np.array([[.80, .10], [.02, .08]])        # P(t, u | read sad): glad texts mostly need a turn
    glad = np.array([[.04, .06], [.85, .05]])       # P(t, u | read glad): glad texts hardly have one
    goal = glad[1].sum(); a = np.log(goal / (1 - goal) * sad[0].sum() / sad[1].sum()); Q = sad * np.exp(a * np.arange(2))[:, None]; Q /= Q.sum()
    assert np.isclose(Q[1].sum(), goal) and np.allclose(Q[1] / Q[1].sum(), sad[1] / sad[1].sum())       # the goal is met, and within the glad texts nothing has changed
    assert Q[1, 1] / Q[1].sum() > .7 and glad[1, 1] / glad[1].sum() < .1
