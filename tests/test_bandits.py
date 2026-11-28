"""Exact and independent numerical checks of the two bandits in Section 4.3."""

import unittest

import numpy as np
import sympy as sp
from scipy.optimize import brentq
from scipy.special import expit, logsumexp, softmax


class BanditTests(unittest.TestCase):
    def test_three_action_equilibrium(self):
        x = sp.symbols("x", positive=True)
        features = sp.Matrix([-2, -1, 3])
        rewards = sp.Matrix([13, 0, 2])
        one = sp.ones(3, 1)
        p = sp.Matrix([1, x, x**5]) / (1 + x + x**5)
        scores = features - one * p.dot(features)
        value = p.dot(rewards)
        advantage = rewards - one * value
        field = sum(p[i] * advantage[i] / scores[i] for i in range(3))
        # x = exp(theta), so d/dtheta = x d/dx.
        self.assertEqual(value.subs(x, 1), 5)
        self.assertEqual(sp.limit(value, x, 0, dir="+"), 13)
        self.assertEqual(field.subs(x, 1), 0)
        self.assertEqual((x * value.diff(x)).subs(x, 1), -sp.Rational(20, 3))
        self.assertEqual((x * field.diff(x)).subs(x, 1), -sp.Rational(70, 9))

    def test_contextual_bandit(self):
        x = sp.symbols("x", positive=True)
        probabilities = (x / (1 + x), x / (3 + x))
        gaps = (6, -7)
        value = sum(r * p / 2 for r, p in zip(gaps, probabilities))
        field = 0
        reward_field = 0
        for gap, p in zip(gaps, probabilities):
            f = p * (1 - p)
            for action, mass in enumerate((1 - p, p)):
                score = action - p
                direction = score / (f + sp.Rational(1, 4))
                field += mass * gap * (action - p) * direction / 2
                reward_field += mass * gap * action * direction / 2
        quotient = -6 * x * (x - 1) * (5 * x + 11) / ((x**2 + 6 * x + 1) * (x**2 + 18 * x + 9))
        self.assertEqual(sp.cancel(field - reward_field), 0)
        self.assertEqual(sp.cancel(field - quotient), 0)
        self.assertEqual(field.subs(x, 1), 0)
        self.assertEqual((x * value.diff(x)).subs(x, 1), sp.Rational(3, 32))
        self.assertEqual((x * field.diff(x)).subs(x, 1), -sp.Rational(3, 7))
        self.assertTrue(sp.cancel(-quotient / (x - 1)).is_positive)
        p = sp.symbols("p", real=True)
        self.assertEqual(
            sp.expand(sp.Rational(1, 4) - p * (1 - p) - (p - sp.Rational(1, 2)) ** 2), 0
        )

    def test_uniform_bernoulli_kl_bound(self):
        offsets = np.array([0, -np.log(3)])
        for theta in (-20, -2, 0, 2, 20):
            logits = theta + offsets
            for shift in (-10, -1, -0.05, 0, 0.05, 1, 10):
                divergences = (
                    np.logaddexp(0, logits + shift)
                    - np.logaddexp(0, logits)
                    - expit(logits) * shift
                )
                self.assertTrue(np.all(divergences <= shift**2 / 8 + 1e-14))

    def test_finite_step_return(self):
        g = np.array([-2.0, -1.0, 3.0])
        original = np.array([8.0, -5.0, -3.0])

        def kl(advantage, step):
            logits = np.outer(step * advantage / g, g)
            return np.mean(logsumexp(logits, axis=1) - np.log(3) - logits.mean(axis=1))

        step = brentq(lambda eta: kl(original, eta) - 0.01, 0, 0.1)
        advantage = original + 0.001 * np.array([4.0, -5.0, 1.0])
        new_p = softmax(np.outer(step * advantage / g, g), axis=1)
        first = step * np.mean(advantage * g) * np.mean(advantage / g)
        actual = np.mean(new_p @ advantage) - advantage.mean()
        np.testing.assert_allclose(
            [step, kl(advantage, step), first, actual],
            [0.01743740784, 0.01001581561, -0.00012916598, 0.00083363944],
            rtol=0,
            atol=1e-10,
        )


if __name__ == "__main__":
    unittest.main()
