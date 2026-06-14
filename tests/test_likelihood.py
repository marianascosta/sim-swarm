"""Tests for the core, backend-agnostic filtering math in pysimbay.likelihood."""

import numpy as np
import pytest

from pysimbay.likelihood import GaussianLikelihood, Likelihood


class _BareLikelihood(Likelihood):
    """Concrete subclass exposing only the shared update/resample helpers."""

    def score(self, particles, predicted, observed):  # pragma: no cover - unused
        return np.ones(particles.shape[0])


@pytest.fixture
def likelihood():
    return _BareLikelihood()


def test_update_weights_normalizes(likelihood):
    weights = np.full(4, 0.25)
    likelihoods = np.array([1.0, 2.0, 3.0, 4.0])
    updated = likelihood.update_weights(weights, likelihoods)
    assert updated.shape == (4,)
    assert updated.sum() == pytest.approx(1.0)
    # proportional to the likelihoods since weights were uniform
    np.testing.assert_allclose(updated, likelihoods / likelihoods.sum())


def test_update_weights_survives_underflow(likelihood):
    """Sharp likelihoods at ~1e-100 must not trigger a spurious uniform reset.

    In linear space ``weights * likelihoods`` underflows to all-zeros; the
    log-space update keeps the relative magnitudes and normalizes correctly.
    """
    weights = np.full(3, 1.0 / 3.0)
    likelihoods = np.array([1e-100, 2e-100, 1e-300])
    updated = likelihood.update_weights(weights, likelihoods)
    assert updated.sum() == pytest.approx(1.0)
    # Not a uniform reset: the second particle dominates the first.
    assert updated[1] > updated[0] > updated[2]
    assert not np.allclose(updated, 1.0 / 3.0)


def test_update_weights_resets_when_all_zero(likelihood):
    weights = np.full(3, 1.0 / 3.0)
    likelihoods = np.zeros(3)
    updated = likelihood.update_weights(weights, likelihoods)
    np.testing.assert_allclose(updated, 1.0 / 3.0)


def test_update_weights_resets_on_nonfinite(likelihood):
    weights = np.full(2, 0.5)
    likelihoods = np.array([np.inf, np.nan])
    updated = likelihood.update_weights(weights, likelihoods)
    np.testing.assert_allclose(updated, 0.5)


def test_should_resample_triggers_on_degenerate_weights(likelihood):
    degenerate = np.zeros(10)
    degenerate[0] = 1.0
    assert likelihood.should_resample(degenerate) is True


def test_should_resample_false_for_uniform(likelihood):
    uniform = np.full(10, 0.1)
    assert likelihood.should_resample(uniform) is False


def test_should_resample_uses_configured_ess_ratio():
    likelihood = _BareLikelihood(resample_ess_ratio=0.9)
    weights = np.array([0.4, 0.2, 0.2, 0.2])

    assert likelihood.should_resample(weights) is True


def test_should_resample_rejects_invalid_ess_ratio():
    with pytest.raises(ValueError, match="resample_ess_ratio"):
        _BareLikelihood(resample_ess_ratio=0.0)


def test_resample_returns_uniform_weights_within_bounds(likelihood):
    rng = np.random.default_rng(0)
    particles = rng.uniform(0.0, 1.0, size=(100, 2))
    weights = np.full(100, 1.0 / 100)
    bounds = (np.zeros(2), np.ones(2))
    new_particles, new_weights = likelihood.resample(particles, weights, bounds, rng)
    assert new_particles.shape == particles.shape
    np.testing.assert_allclose(new_weights, 1.0 / 100)
    assert np.all(new_particles >= bounds[0])
    assert np.all(new_particles <= bounds[1])


def test_resample_favors_high_weight_particle(likelihood):
    rng = np.random.default_rng(1)
    particles = np.array([[0.0, 0.0], [10.0, 10.0]], dtype=float)
    weights = np.array([0.001, 0.999])
    bounds = (np.array([-100.0, -100.0]), np.array([100.0, 100.0]))
    new_particles, _ = likelihood.resample(particles, weights, bounds, rng)
    # Both resampled particles should cluster near the high-weight one.
    assert np.all(np.abs(new_particles - particles[1]) < 5.0)


def test_gaussian_likelihood_peaks_at_match():
    lk = GaussianLikelihood(key="mass_from_force", sigma=0.1)
    particles = np.array([[1.0], [2.0], [3.0]], dtype=float)
    scores = lk.score(particles, predicted={}, observed={"measurement": 2.0})
    assert np.argmax(scores) == 1
