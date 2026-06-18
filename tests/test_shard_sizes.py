"""Tests for shard-size arithmetic used by the distributed (Ray) backend."""

import pytest

from pysimbay.filter.ray import _shard_sizes


def test_even_split():
    assert _shard_sizes(100, 25) == [25, 25, 25, 25]


def test_remainder_in_final_shard():
    sizes = _shard_sizes(100, 30)
    assert sizes == [30, 30, 30, 10]
    assert sum(sizes) == 100


def test_single_shard_when_actor_holds_all():
    assert _shard_sizes(50, 50) == [50]
    assert _shard_sizes(50, 1000) == [50]


def test_one_particle_per_actor():
    assert _shard_sizes(4, 1) == [1, 1, 1, 1]


@pytest.mark.parametrize("bad", [0, -1])
def test_rejects_nonpositive_particles(bad):
    with pytest.raises(ValueError):
        _shard_sizes(bad, 10)


@pytest.mark.parametrize("bad", [0, -5])
def test_rejects_nonpositive_actor_size(bad):
    with pytest.raises(ValueError):
        _shard_sizes(10, bad)


@pytest.mark.parametrize("n,per", [(100, 25), (101, 25), (7, 3), (1, 1), (999, 100)])
def test_sizes_always_sum_to_total(n, per):
    sizes = _shard_sizes(n, per)
    assert sum(sizes) == n
    assert all(1 <= s <= per for s in sizes)
