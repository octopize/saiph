from typing import Any

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from toolz import concat

from saiph.reduction import DUMMIES_SEPARATOR
from saiph.reduction.utils.common import (
    column_multiplication,
    expand_column_weights,
    get_dummies_mapping,
    get_explained_variance,
    get_grouped_modality_values,
    row_division,
    row_multiplication,
)


@pytest.fixture
def df() -> pd.DataFrame:
    return pd.DataFrame([[1, 10], [2, 20]])


def test_row_multiplication(df: pd.DataFrame) -> None:
    expected = pd.DataFrame([[1, 10], [4, 40]])

    result = row_multiplication(df, np.array([1, 2]))

    assert_frame_equal(result, expected)


def test_column_multiplication(df: pd.DataFrame) -> None:
    expected = pd.DataFrame([[1, 20], [2, 40]])

    result = column_multiplication(df, np.array([1, 2]))
    assert_frame_equal(result, expected)


def test_row_division(df: pd.DataFrame) -> None:
    expected = pd.DataFrame([[1, 10], [1, 10]], dtype=float)

    result = row_division(df, np.array([1, 2]))

    assert_frame_equal(result, expected)


def test_get_dummies_mapping(quali_df: pd.DataFrame, mapping: dict[str, list[str]]) -> None:
    dummy_columns = pd.get_dummies(
        quali_df,
        prefix_sep=DUMMIES_SEPARATOR,
        dtype=np.uint8,
    ).columns
    result = get_dummies_mapping(quali_df.columns, dummy_columns)

    assert result == mapping


def test_get_grouped_modality_values(mapping: dict[str, list[str]]) -> None:
    """Verify that grouping modalities returns the correct groupings."""
    df = pd.DataFrame.from_dict({col: [10] for col in concat(mapping.values())}, orient="index")
    expected = pd.DataFrame.from_dict({col: [20] for col in mapping}, orient="index")
    grouped_df = get_grouped_modality_values(mapping, df)

    assert_frame_equal(grouped_df.sort_index(), expected.sort_index())


@pytest.mark.parametrize(
    "s,expected_variance,expected_ratio",
    [
        ([10, 10, 10], [50.0, 50.0], [1 / 3, 1 / 3]),  # nf < len(s), we don't get 100%.
        ([0.0, 0.0, 0.0], [0.0, 0.0], [np.nan, np.nan]),
    ],
)
def test_get_explained_variance_returns_correct_variance_and_ratio(
    s: Any, expected_variance: Any, expected_ratio: Any
) -> None:
    variance, ratio = get_explained_variance(np.array(s), nb_individuals=3, nf=2)
    np.testing.assert_array_equal(variance, expected_variance)
    np.testing.assert_array_equal(ratio, expected_ratio)


def test_expand_column_weights_repeats_a_weight_per_modality() -> None:
    sep = DUMMIES_SEPARATOR
    expanded = expand_column_weights(
        np.array([2.0, 3.0, 5.0]),
        columns=["num", "tool", "fruit"],
        quanti=["num"],
        quali=["tool", "fruit"],
        dummy_categorical=[
            f"tool{sep}hammer",
            f"tool{sep}wrench",
            f"fruit{sep}apple",
        ],
    )
    assert list(expanded) == [2.0, 3.0, 3.0, 5.0]


def test_expand_column_weights_ignores_modalities_without_a_dummy_column() -> None:
    """A null takes no dummy column, so it must not consume a weight slot."""
    sep = DUMMIES_SEPARATOR
    expanded = expand_column_weights(
        np.array([4.0]),
        columns=["tool"],
        quanti=[],
        quali=["tool"],
        dummy_categorical=[f"tool{sep}hammer", f"tool{sep}wrench"],
    )
    assert list(expanded) == [4.0, 4.0]


def test_get_dummies_mapping_keeps_the_order_and_the_ambiguous_prefixes() -> None:
    """A dummy belongs to every column whose name and the separator start its own name, in
    the order of the dummy columns; a column with no dummy maps to an empty list."""
    sep = DUMMIES_SEPARATOR
    columns = ["tool", f"tool{sep}kind", "fruit", "empty"]
    dummy_columns = [
        f"fruit{sep}pear",
        f"tool{sep}kind{sep}saw",
        f"tool{sep}hammer",
        f"fruit{sep}apple",
        f"other{sep}x",
    ]

    result = get_dummies_mapping(columns, dummy_columns)

    assert list(result) == columns
    assert result == {
        "tool": [f"tool{sep}kind{sep}saw", f"tool{sep}hammer"],
        f"tool{sep}kind": [f"tool{sep}kind{sep}saw"],
        "fruit": [f"fruit{sep}pear", f"fruit{sep}apple"],
        "empty": [],
    }


def test_get_dummies_mapping_reads_the_dummies_once() -> None:
    """Thousands of columns and of dummies cost their sum, not their product."""
    sep = DUMMIES_SEPARATOR
    nb_columns, nb_modalities = 3000, 3
    columns = [f"col{i}" for i in range(nb_columns)]
    dummy_columns = [f"col{i}{sep}{m}" for i in range(nb_columns) for m in range(nb_modalities)]

    result = get_dummies_mapping(columns, dummy_columns)

    assert len(result) == nb_columns
    assert all(len(dummies) == nb_modalities for dummies in result.values())
