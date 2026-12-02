import numpy as np
import pytest

from solar_radar.monte_carlo import correlated_normal_samples


def test_independent_sampling_is_reproducible():
    mean = np.array([1.0, 2.0, 3.0])
    covariance = np.diag([0.1, 0.2, 0.3])

    first = correlated_normal_samples(mean, covariance, 1000, seed=42)
    second = correlated_normal_samples(mean, covariance, 1000, seed=42)

    assert first.shape == (1000, 3)
    assert np.all(np.isfinite(first))
    assert np.array_equal(first, second)
    assert np.mean(first, axis=0) == pytest.approx(mean, abs=0.06)


def test_sampling_preserves_correlation_structure():
    covariance = np.array([
        [4.0, 1.2, 0.4],
        [1.2, 2.0, 0.3],
        [0.4, 0.3, 1.0],
    ])

    samples = correlated_normal_samples(
        np.zeros(3), covariance, 30000, seed=123
    )

    empirical = np.cov(samples, rowvar=False)
    expected_correlation = covariance / np.outer(
        np.sqrt(np.diag(covariance)),
        np.sqrt(np.diag(covariance)),
    )
    empirical_correlation = empirical / np.outer(
        np.sqrt(np.diag(empirical)),
        np.sqrt(np.diag(empirical)),
    )

    assert empirical_correlation == pytest.approx(
        expected_correlation, abs=0.025
    )


def test_reproducibility():
    mean = np.array([1.0, 2.0])
    covariance = np.array([[1.0, 0.2], [0.2, 2.0]])

    first = correlated_normal_samples(mean, covariance, 100, seed=7)
    second = correlated_normal_samples(mean, covariance, 100, seed=7)

    assert np.array_equal(first, second)


def test_mixed_unit_covariance_is_supported():
    mean = np.zeros(3)
    covariance = np.diag([1e-18, 1e-6, 1e12])

    samples = correlated_normal_samples(mean, covariance, 100, seed=5)

    assert samples.shape == (100, 3)
    assert np.all(np.isfinite(samples))


@pytest.mark.parametrize(
    "mean,covariance,count",
    [
        ([1, 2], np.eye(3), 100),
        ([1, 2], np.eye(2), 3),
        ([1, 2], np.array([[1, 2], [2, 1]]), 100),
        ([1, 2], np.array([[1, np.nan], [np.nan, 1]]), 100),
    ],
)
def test_invalid_inputs_are_rejected(mean, covariance, count):
    with pytest.raises(ValueError):
        correlated_normal_samples(mean, covariance, count)


def test_samples_are_not_artificial_antithetic_pairs():
    mean = np.zeros(3)
    covariance = np.eye(3)

    samples = correlated_normal_samples(
        mean,
        covariance,
        100,
        seed=2026,
    )

    # The first and second halves must not be constructed as +/- pairs.
    assert not np.allclose(samples[:50] + samples[50:], 0.0)



def test_odd_sample_count_is_supported():
    samples = correlated_normal_samples(
        np.zeros(2),
        np.eye(2),
        99,
        seed=42,
    )

    assert samples.shape == (99, 2)
    assert np.all(np.isfinite(samples))


def test_non_integer_sample_count_is_rejected():
    with pytest.raises(ValueError, match="integer"):
        correlated_normal_samples(
            np.zeros(2),
            np.eye(2),
            99.5,
        )
