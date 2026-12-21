# A modified Clear BSD License
#
# Copyright (c) 2021, Praneeth S. Bhatt, Robert M. Flight, Hunter N.B. Moseley
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted (subject to the limitations in the disclaimer
# below) provided that the following conditions are met:
#
# * Redistributions of source code must retain the above copyright notice, this
#   list of conditions and the following disclaimer.
#
# * Redistributions in binary form must reproduce the above copyright notice,
#   this list of conditions and the following disclaimer in the documentation
#   and/or other materials provided with the distribution.
#
# * Neither the name of the copyright holder nor the names of its contributors
#   may be used to endorse or promote products derived from this software
#   without specific prior written permission.
#
# * If the source code is used in a published work, then proper citation of the
#   source code must be included with the published work.
#
# NO EXPRESS OR IMPLIED LICENSES TO ANY PARTY'S PATENT RIGHTS ARE GRANTED BY
# THIS LICENSE. THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND
# CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
# PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR
# CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
# EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
# PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
# BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER
# IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
#
import itertools
import math

import numpy as np
import pytest

from icikt import _moments
from icikt import _spearman


@pytest.mark.parametrize(
    "dtype",
    [
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.longlong,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.ulonglong,
        np.float16,
        np.float32,
        np.float64,
        np.longdouble,
    ],
)
def test_midranks(dtype) -> None:
    """Keep adjacent values distinct and average ties at both ends."""
    offsets = np.array([2, 0, 3, 0, 2, 1], dtype=dtype)
    if np.issubdtype(dtype, np.integer):
        values = offsets + dtype(np.iinfo(dtype).max - 3)
    else:
        values = dtype(1) + offsets * np.finfo(dtype).eps
    original = values.copy()
    values.flags.writeable = False
    ranks, tied = _moments.midranks(values[::-1])
    assert tied
    np.testing.assert_array_equal(ranks, [-0.5, 1, -2, 2.5, -2, 1])
    order = _moments.SpearmanOrder(values[::-1])
    mask = _moments.SpearmanOrder([1, np.nan, 4, 2, 3, 5])
    count, (left, right) = order.pair(mask)
    assert count == 5
    np.testing.assert_equal(left, (np.array([0, -1.5, 2, -1.5, 1]), True))
    np.testing.assert_equal(right, (np.array([-2, 1, -1, 0, 2]), False))
    np.testing.assert_array_equal(values, original)


def test_midranks_non_native_storage() -> None:
    values = np.ndarray(
        5,
        dtype=np.dtype(float).newbyteorder("S"),
        buffer=bytearray(41),
        offset=1,
    )
    values[:] = [0.0, np.inf, -np.inf, -0.0, 1.0]
    ranks, tied = _moments.midranks(values)
    assert tied
    np.testing.assert_array_equal(ranks, [-0.5, 2, -2, -0.5, 1])
    order = _moments.SpearmanOrder(values)
    values.fill(np.nan)
    count, (left, right) = order.pair(order)
    assert count == 5
    assert left is right
    np.testing.assert_equal(left, (ranks, tied))


def test_spearman_order_subsets() -> None:
    """A subset can lose an entire run, its final tie or all variation."""
    order = _moments.SpearmanOrder([1, 1, 1, 2, 2, 3, 4])
    for retained in ([0, 1], [0, 1, 2], [0, 5, 6], [0, 1, 5, 6]):
        values = np.full(7, np.nan)
        values[retained] = np.arange(len(retained))
        other = _moments.SpearmanOrder(values)
        count, (left, right) = order.pair(other)
        assert count == len(retained)
        if count < 3:
            assert left == right == (None, True)
        else:
            np.testing.assert_equal(
                left,
                _moments.midranks(np.array([1, 1, 1, 2, 2, 3, 4])[retained]),
            )
            assert right is other.pair(other)[1][0]
            assert right is other.pair(order)[1][0]


def test_spearman_order_validation() -> None:
    for sample in (np.ones((2, 3)), ["x", "y"]):
        with pytest.raises(ValueError, match="numeric vector"):
            _moments.SpearmanOrder(sample)
    with pytest.raises(ValueError, match="aligned sample vectors"):
        _moments.SpearmanOrder([]).pair(_moments.SpearmanOrder([1]))


def test_rank_cache_retains_only_repeated_columns() -> None:
    """Only a complete observation set may supply a later comparison."""
    cache = _moments.SpearmanRanks(
        2, np.array([4, 4], dtype=np.intp), np.array([True, False])
    )
    x = np.array([1, 1, 3, 4])
    y = np.array([1, 2, 3, 4])
    first, second = cache.pair(0, 1, x, y)
    short, _ = cache.pair(0, 1, x[1:], y[1:])
    assert not short[1]
    again, other = cache.pair(0, 1, x, y)
    assert first is again
    assert first[1]
    assert second is not other
    assert cache.pair(0, 0, x, x)[0] is first


def test_rank_cache_validation() -> None:
    counts = np.ones(2, dtype=np.intp)
    repeated = np.ones(2, dtype=bool)
    for size, observed, reuse in (
        (-1, None, None),
        (1, counts, None),
        (1, None, repeated),
    ):
        with pytest.raises(ValueError, match="one rank slot"):
            _moments.SpearmanRanks(size, observed, reuse)

    cache = _moments.SpearmanRanks(2, None, None)
    for i, j in [(-1, 0), (0, -1), (2, 0), (0, 2)]:
        with pytest.raises(IndexError, match="out of bounds"):
            cache.pair(i, j, counts, counts)
    for other in (counts[:1], counts[:, None], counts[0:1].reshape(())):
        with pytest.raises(ValueError, match="aligned sample vectors"):
            cache.pair(0, 1, counts, other)


def test_midranks_inputs() -> None:
    for values in (np.ones((2, 2)), np.array(["x", "y"])):
        with pytest.raises(ValueError, match="numeric vector"):
            _moments.midranks(values)
    for values in (np.array([]), np.ones(1), np.ones(2), np.array([np.nan, 2])):
        assert _moments.midranks(values) == (None, True)


@pytest.mark.parametrize("size", [3, 4, 511, 512, 513, 514, 515, 1_025])
def test_rank_products(size: int) -> None:
    """Check complete and partial blocks against exact doubled ranks."""
    x = 2 * np.arange(size, dtype=np.int64) - (size - 1)
    y = np.roll(x, 2)
    y[:2] = (y[0] + y[1]) // 2
    left, right = x / 2, y / 2
    left.flags.writeable = right.flags.writeable = False

    product, norm = _moments.rank_products(left, right, True)
    assert product == int(x @ y) / 4
    assert norm == math.sqrt(int(x @ x) * int(y @ y)) / 4


def test_long_untied_rank_product() -> None:
    """Retain the known squared norm when quarter units stop fitting exactly."""
    size = 500_000
    ranks = np.arange(size) - (size - 1) / 2
    product, norm = _moments.rank_products(ranks, ranks, False)
    assert product == size * (size**2 - 1) / 12
    assert norm is None


def test_rank_product_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        _moments.rank_products(np.zeros(3), np.zeros(4), False)


@pytest.mark.parametrize("size", range(3, 10))
def test_permutation_distribution(size: int) -> None:
    """Check the entire cached distribution against direct enumeration."""
    distances = [
        sum((i - rank) ** 2 for i, rank in enumerate(order))
        for order in itertools.permutations(range(size))
    ]
    expected = np.bincount(distances).cumsum() / math.factorial(size)
    table = _spearman._exact_cdf(size)
    np.testing.assert_array_equal(table, expected)
    assert _spearman._exact_cdf(size) is table


def test_spearman_probability_domains() -> None:
    for size in (2, 10):
        with pytest.raises(ValueError, match="3 to 9"):
            _moments.spearman_cdf(size)
    for size in (9, 1291):
        with pytest.raises(ValueError, match="10 to 1290"):
            _moments.spearman_as89(size, 0)
    for distance in (-2, 1, 332):
        with pytest.raises(ValueError, match="distance"):
            _moments.spearman_as89(10, distance)


@pytest.mark.parametrize(
    ("size", "rho", "two_sided", "less", "greater"),
    [
        (9, 0.5, 0.17766203703703703, 0.9190999779541447, 0.08883101851851852),
        (
            10,
            0.6363636363636362,
            0.054445067937541794,
            0.9754786841583117,
            0.027222533968770897,
        ),
        (
            1290,
            0.025919731939025265,
            0.3522188778629307,
            0.8238906130075364,
            0.17610943893146536,
        ),
    ],
)
def test_untied_inference(size, rho, two_sided, less, greater) -> None:
    """Match stats::cor.test(method = "spearman") at the AS 89 cutoffs."""
    x = np.arange(1, size + 1)
    y = (
        np.array([3, 6, 1, 4, 2, 9, 8, 7, 5, 10])[:size]
        if size <= 10
        else x * 37 % size
    )
    for continuity in (False, True):
        for alternative, probability in (
            ("two-sided", two_sided),
            ("less", less),
            ("greater", greater),
        ):
            result = _spearman.spearman(
                x, y, alternative=alternative, continuity=continuity
            )
            assert result == pytest.approx((rho, probability), abs=2e-15)


@pytest.mark.parametrize(
    ("x", "y", "rho", "uncorrected", "corrected"),
    [
        (
            np.array([5, 2, 8, 9, 2, 2]),
            np.array([3, 1, 2, 4, 4, 5]),
            -0.09240616554505461,
            (0.8617852751596029, 0.43089263757980145, 0.5691073624201986),
            (0.9070271944955829, 0.45351359724779144, 0.5464864027522085),
        ),
        (
            np.array([-np.inf, 0, np.inf, 1, 1]),
            np.array([1, 2, 4, 5, 3]),
            0.8207826816681233,
            (0.08858700531354387, 0.9557064973432281, 0.044293502656771934),
            (0.08244722976422023, 0.9587763851178899, 0.04122361488211011),
        ),
        (
            np.arange(1, 1292),
            np.arange(1, 1292) * 37 % 1291,
            0.02617179062567499,
            (0.34741494746070423, 0.8262925262696479, 0.17370747373035211),
            (0.34741489741735754, 0.8262925512913213, 0.17370744870867877),
        ),
    ],
)
def test_asymptotic_inference(x, y, rho, uncorrected, corrected) -> None:
    """Match R with ties in one or both samples and above 1,290 pairs."""
    for continuity, expected in ((False, uncorrected), (True, corrected)):
        for alternative, probability in zip(
            ("two-sided", "less", "greater"), expected, strict=True
        ):
            result = _spearman.spearman(
                y, x, alternative=alternative, continuity=continuity
            )
            assert result == pytest.approx((rho, probability), abs=3e-15)


def test_correction_crosses_zero() -> None:
    """R selects the two-sided tail before applying the correction."""
    x = np.array([1, 1, 2, 3])
    y = np.array([1, 2, 3, 1])
    result = _spearman.spearman(x, y, alternative="two-sided", continuity=True)
    assert result == pytest.approx((-1 / 18, 1.0), abs=1e-15)


@pytest.mark.parametrize(
    ("size", "expected"),
    [(8, 1 / math.factorial(8)), (10, 0), (25, 1.597836076501515e-7)],
)
def test_perfect_correlation(size, expected) -> None:
    """Preserve distinct ranks above 2**53 and R's approximate tail values."""
    x = (np.arange(size, dtype=np.uint64) + 2**63)[::-1]
    x.flags.writeable = False
    y = np.arange(size)
    for alternative, probability in (("less", expected), ("greater", 1.0)):
        result = _spearman.spearman(
            x, y, alternative=alternative, continuity=False
        )
        assert result == pytest.approx((-1.0, probability), rel=1e-12, abs=0)


@pytest.mark.parametrize("values", [[], [1], [0, 1], [2, 2, 2], [1, np.nan, 2]])
def test_undefined(values) -> None:
    x = np.array(values)
    y = np.arange(x.size)
    for pair in ((x, y), (y, x)):
        rho, pvalue = _spearman.spearman(
            *pair, alternative="two-sided", continuity=False
        )
        assert math.isnan(rho)
        assert math.isnan(pvalue)


def test_batch_validation() -> None:
    columns = np.arange(8).reshape(2, 4)
    ranks = _moments.SpearmanRanks(2, None, None)

    def run(
        i=0,
        j=1,
        *,
        cache=ranks,
        length=1,
        outputs=None,
        alternative="two-sided",
    ):
        _moments.spearman_batch(
            columns,
            np.full(length, i, dtype=np.intp),
            np.full(length, j, dtype=np.intp),
            np.empty(length if outputs is None else outputs),
            np.empty(length),
            np.empty(length, dtype=np.intp),
            cache,
            None,
            alternative,
            False,
            None,
            _spearman._exact_cdf,
            None,
        )

    run(length=0)
    with pytest.raises(ValueError, match="alternative"):
        run(alternative="unknown")
    with pytest.raises(ValueError, match="one rank slot"):
        run(cache=_moments.SpearmanRanks(1, None, None))
    with pytest.raises(ValueError, match="one entry"):
        run(outputs=0)
    for i, j in [(-1, 0), (2, 0), (0, -1), (0, 2)]:
        with pytest.raises(IndexError, match="sample index"):
            run(i, j)
    with pytest.raises(TypeError, match="prepared sample orders"):
        run(cache={0: None, 1: None})
    order = _moments.SpearmanOrder(np.arange(5))
    with pytest.raises(ValueError, match="one position"):
        run(cache={0: order, 1: order})
