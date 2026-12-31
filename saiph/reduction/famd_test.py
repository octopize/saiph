import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray
from pandas._testing.asserters import assert_series_equal
from pandas.testing import assert_frame_equal

from saiph.models import Model
from saiph.reduction import DUMMIES_SEPARATOR
from saiph.reduction.famd import (
    center,
    compute_categorical_cos2,
    fit,
    fit_transform,
    get_individual_coordinates,
    get_variable_contributions,
    scaler,
    transform,
)
from saiph.reduction.pca import center as center_pca
from saiph.reduction.pca import fit_transform as fit_pca
from saiph.reduction.pca import scaler as scaler_pca
from saiph.reduction.utils.common import (
    get_dummies_mapping,
    get_projected_column_names,
    row_division,
)
from saiph.reduction.utils.svd import get_svd


def test_fit_mix(mixed_df2: pd.DataFrame) -> None:
    df = mixed_df2.iloc[:, 0:3]

    result, model = fit_transform(df)
    model.mean = cast(pd.Series, model.mean)
    model.std = cast(pd.Series, model.std)
    model.s = cast(NDArray[np.float64], model.s)

    expected_result = pd.DataFrame(
        {
            "Dim. 1": [-1.73, 1.73],
            "Dim. 2": [0.0, 0.0],
        }
    )
    expected_v: NDArray[np.float64] = np.array(
        [
            [0.57735, 0.408248, -0.408248, -0.408248, 0.408248],
            [0.816497, -0.288675, 0.288675, 0.288675, -0.288675],
        ]
    )
    expected_s: NDArray[np.float64] = np.array([1.224745e00, 0.0])
    expected_explained_var: NDArray[np.float64] = np.array([1.5, 0.0])
    expected_explained_var_ratio: NDArray[np.float64] = np.array([1.0, 0.0])

    assert_frame_equal(result, expected_result, check_exact=False, atol=0.01)
    assert_allclose(model.V, expected_v, atol=0.01)
    assert_allclose(model.s, expected_s, atol=0.01)
    assert_allclose(model.explained_var, expected_explained_var, atol=0.01)
    (assert_allclose(model.explained_var_ratio, expected_explained_var_ratio, atol=0.01),)
    assert_allclose(model.variable_coord, model.V.T)
    assert np.array_equal(
        model._modalities,  # type: ignore
        [
            f"tool{DUMMIES_SEPARATOR}hammer",
            f"tool{DUMMIES_SEPARATOR}toaster",
            f"score{DUMMIES_SEPARATOR}aa",
            f"score{DUMMIES_SEPARATOR}ab",
        ],
    )
    # Pertinent ?
    # assert_allclose(model.D_c,np.array([[2.0, 0.0, 0.0],
    # [0.0, 2.0, 0.0], [0.0, 0.0, 1.41421356]]), atol=0.01)
    assert model.D_c is None

    assert_allclose(model.mean, np.array(2.5))
    assert_allclose(model.std, np.array(1.5))
    if model.prop is not None:
        assert_series_equal(
            model.prop.reset_index(drop=True),
            pd.Series([0.5, 0.5, 0.5, 0.5]).reset_index(drop=True),
            atol=0.01,
        )
    assert np.array_equal(
        model._modalities,  # type: ignore
        [
            f"tool{DUMMIES_SEPARATOR}hammer",
            f"tool{DUMMIES_SEPARATOR}toaster",
            f"score{DUMMIES_SEPARATOR}aa",
            f"score{DUMMIES_SEPARATOR}ab",
        ],
    )


def test_transform(mixed_df2: pd.DataFrame) -> None:
    df = mixed_df2

    _, model = fit_transform(df)

    df_transformed = transform(df, model)
    df_expected = pd.DataFrame(
        {
            "Dim. 1": [2.0, -2],
            "Dim. 2": [0.0, 0],
        }
    )

    assert_frame_equal(df_transformed.abs(), df_expected.abs())


def test_transform_vs_coord(mixed_df2: pd.DataFrame) -> None:
    df = mixed_df2

    coord, model = fit_transform(df)
    df_transformed = transform(df, model)

    assert_frame_equal(df_transformed, coord)


def test_fit_zero() -> None:
    df = pd.DataFrame(
        {
            "tool": ["toaster", "toaster"],
            "score": ["aa", "aa"],
        }
    )
    result, _ = fit_transform(df)

    expected = pd.DataFrame(
        {
            "Dim. 1": [0.0, 0.0],
            "Dim. 2": [0.0, 0.0],
        }
    )
    assert_frame_equal(result, expected, check_exact=False, atol=0.01)


def test_scaler_pca_famd(mixed_df2: pd.DataFrame) -> None:
    original_df = mixed_df2

    _, model = fit_transform(original_df)
    df = scaler(model, original_df)

    _, model_pca = fit_pca(original_df[model.original_continuous])
    df_pca = scaler_pca(model_pca, original_df)

    assert_frame_equal(df[model.original_continuous], df_pca[model.original_continuous])


def test_center_pca_famd(mixed_df2: pd.DataFrame) -> None:
    original_df = mixed_df2

    _, model = fit_transform(original_df)
    continous = model.original_continuous
    categorical = model.original_categorical
    df, mean1, std1, _, _ = center(original_df, quali=categorical, quanti=continous)

    df_pca, mean2, std2 = center_pca(original_df[continous])

    assert_frame_equal(df[continous], df_pca[continous])

    assert_series_equal(mean1, mean2)
    assert_series_equal(std1, std2)


def test_get_variable_contributions_same_as_factomineR(iris_df: pd.DataFrame) -> None:
    """Verify that we get the same contributions and cos2 with factormineR."""
    df = iris_df
    _, model = fit_transform(df, nf=5)

    contributions, cos2 = get_variable_contributions(model, df, explode=True)

    contributions_path = Path("tests/fixtures/iris_factomineR_contributions.csv")
    cos2_path = Path("tests/fixtures/iris_factomineR_cos2.csv")

    expected_contributions = pd.read_csv(contributions_path)
    expected_cos2 = pd.read_csv(cos2_path)

    np.testing.assert_array_almost_equal(contributions, expected_contributions)
    np.testing.assert_array_almost_equal(cos2, expected_cos2, decimal=4)


def test_get_variable_contributions(mixed_df: pd.DataFrame) -> None:
    """Verify that the contributions and cos2 are the ones expected."""
    df = mixed_df
    _, model = fit_transform(df, nf=3)

    contributions, cos2 = get_variable_contributions(model, df, explode=False)

    expected_contributions = pd.DataFrame.from_dict(
        data={
            "variable_1": [50, 50, 0],
            "tool": [50, 50, 100],
        },
        dtype=np.float64,
        orient="index",
        columns=get_projected_column_names(3),
    )

    expected_cos2 = pd.DataFrame.from_dict(
        data={
            "variable_1": [0.897214, 0.002786],
            "tool": [0.897214, 0.002786],
        },
        orient="index",
        columns=get_projected_column_names(2),
    )

    assert_frame_equal(contributions, expected_contributions, check_exact=False, atol=0.0001)
    assert_frame_equal(cos2.iloc[:, :2], expected_cos2, check_exact=False, atol=0.0001)
    # The third axis has a singular value of 2.7e-19, so every cos2 on it is built from
    # floating-point dust. The continuous one has that value as a factor and stays
    # negligible (1e-135); the categorical one divides one dust quadratic by another and
    # lands anywhere in [0, 1], so there is nothing to assert about it.
    assert cos2.loc["variable_1", "Dim. 3"] == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("col_weights", [[2.0, 3.0], None])
def test_get_variable_contributions_exploded_parameter(
    mixed_df: pd.DataFrame, col_weights: Any
) -> None:
    """Verify argument explode=False and explode=True in get_variable_contributions.

    Make sure that explode=False is the sum of explode=True for categorical variables.
    Also make sure that this remains true with any col_weights.
    """
    df = mixed_df
    variable = "tool"
    _, model = fit_transform(df, nf=3, col_weights=col_weights)

    contributions_exploded, _ = get_variable_contributions(model, df, explode=True)
    contributions_not_exploded, _ = get_variable_contributions(model, df, explode=False)

    dummies = filter(
        lambda name: f"{variable}{DUMMIES_SEPARATOR}" in name,
        contributions_exploded.index,
    )
    assert_series_equal(
        contributions_exploded.loc[list(dummies)].sum(),
        contributions_not_exploded.loc[variable],
        check_names=False,
    )


def test_get_variable_contributions_with_multiple_variables(
    quali_df: pd.DataFrame, quanti_df: pd.DataFrame
) -> None:
    """Verify that contributions can be computed using multiple categorical columns.

    This is a regression test.
    """
    # We have to combine quali_df and quanti_df (and not use mixed_df or mixed_df_2)
    # because the latter have perfectly correlated columns which yield a division by zero.
    df = pd.concat([quali_df, quanti_df], axis="columns")
    _, model = fit_transform(df, nf=4)
    get_variable_contributions(model, df, explode=True)


def test_get_variable_contributions_sum_is_100_with_col_weights_random_famd(
    mixed_df: pd.DataFrame,
) -> None:
    model = fit(mixed_df, col_weights=[3.0, 2.0])  # type: ignore
    contributions, _ = get_variable_contributions(model, mixed_df)
    summed_contributions = contributions.sum(axis=0)
    assert_series_equal(summed_contributions, pd.Series([100.0] * 3), check_index=False)


@pytest.mark.parametrize("explode", [False, True])
def test_get_variable_contributions_with_constant_variable(explode: bool) -> None:
    """Ensure it handles a constant variable in the df, hence with a null eigenvalue."""
    df = pd.DataFrame(
        {
            "quantitative_var": [1, 2, 3, 4],
            "quantitative_constant_var": [1, 1, 1, 1],
            "qualitative_var": ["a", "b", "c", "d"],
            "qualitative_constant_var": ["a", "a", "a", "a"],
        }
    )
    _, model = fit_transform(df, nf=None)

    contributions, _ = get_variable_contributions(model, df, explode=explode)

    assert np.isfinite(contributions).all().all()
    assert (contributions.loc["quantitative_constant_var"] == 0).all()
    assert contributions.loc["quantitative_var", "Dim. 1"] > 0


def test_only_varying_variable_has_full_contribution() -> None:
    """A single varying input accounts for the entire first dimension."""
    df = pd.DataFrame({"constant": [1] * 4, "varying": [1, 2, 3, 4], "label": ["a"] * 4})
    _, model = fit_transform(df, nf=1)

    contributions, _ = get_variable_contributions(model, df, explode=False)

    assert contributions["Dim. 1"].to_dict() == {"constant": 0, "varying": 100, "label": 0}


def test_transform_famd_absent_categories_no_performance_warning() -> None:
    """FAMD (mixed continuous + categorical) must not emit PerformanceWarning
    when >100 categories are absent from the transform batch.

    The existing MCA-only test covers pure-categorical input (mca.py).
    This test covers the mixed-type path through famd.scaler, which is the
    real-world call site in the avatar quality-metrics pipeline.

    pytest is configured to turn all warnings into errors, so this test
    currently *fails* with the fragmentation loop and will pass once the
    loop is replaced by a single vectorised operation.
    """
    rng = np.random.default_rng(42)
    n_categories = 150  # exceeds the pandas >100 block-fragmentation threshold
    n_rows = n_categories * 4

    df_train = pd.DataFrame(
        {
            "num": rng.normal(size=n_rows),
            "cat": [f"val_{i}" for i in range(n_categories)] * 4,
        }
    )
    _, model = fit_transform(df_train, nf=5)

    # Only the first 50 categories are present → 100 of 150 are absent.
    df_test = pd.DataFrame(
        {
            "num": rng.normal(size=50),
            "cat": [f"val_{i}" for i in range(50)],
        }
    )
    coord_test = transform(df_test, model)

    assert coord_test.shape == (50, 5)


def test_transform_coordinates_independent_of_batch_composition() -> None:
    """Coordinates for a row must not change depending on which other categories
    happen to appear in the same transform batch.

    This verifies the mathematical invariant: absent categories are filled with
    zero *before* centering and scaling, using the fitted model.prop values.
    The result for a given row is therefore a pure function of that row’s own
    values plus the fitted model, with no dependency on the batch.
    """
    rng = np.random.default_rng(0)
    n = 30
    df_train = pd.DataFrame(
        {
            "num": rng.normal(size=n),
            "cat": rng.choice(["a", "b", "c"], n),
        }
    )
    _, model = fit_transform(df_train)

    # Row under test: num=1.0, cat="a"
    # Batch A: only category "a" present — "b" and "c" are absent.
    coords_isolated = transform(pd.DataFrame({"num": [1.0], "cat": ["a"]}), model)

    # Batch B: all three categories present — the target row is still num=1.0 / cat="a".
    coords_mixed_batch = transform(
        pd.DataFrame({"num": [1.0, 2.0, 3.0], "cat": ["a", "b", "c"]}), model
    ).iloc[[0]]

    assert_frame_equal(
        coords_isolated.reset_index(drop=True),
        coords_mixed_batch.reset_index(drop=True),
    )


def test_transform_novel_category_not_seen_at_fit() -> None:
    """A category value that was not present during fit must be silently ignored.

    Rows containing an unknown category are treated as if all model-known dummy
    columns for that variable are zero — i.e., the same as an absent known
    category.  The transform must complete without error and return finite,
    non-NaN coordinates.
    """
    df_train = pd.DataFrame(
        {
            "num": [1.0, 2.0, 3.0, 4.0],
            "cat": ["a", "a", "b", "b"],
        }
    )
    _, model = fit_transform(df_train)

    df_novel = pd.DataFrame({"num": [1.5], "cat": ["unseen_value"]})
    coord = transform(df_novel, model)

    assert coord.shape == (1, model.nf)
    assert not coord.isnull().any().any()


# ---------------------------------------------------------------------------
# Non-string modality tests
# ---------------------------------------------------------------------------
# scaler() must one-hot encode a categorical column whatever the Python type of
# its values.  Reconstructing the fit-time categories by parsing them out of the
# dummy column names ("cat___True" -> "True") yields strings, which silently
# fail to match non-string values such as Python bools or ints: every dummy
# comes out zero and the individual is projected as if it had no modality at
# all.  See test_inverse_transform_preserves_bool_modality_proportions for the
# user-visible consequence.
# ---------------------------------------------------------------------------


def unscale_dummies(model: Model, df_scaled: pd.DataFrame) -> pd.DataFrame:
    """Undo the centering and scaling scaler() applies to the dummy block.

    Returns the raw 0/1 one-hot values, so a test can assert on the encoding
    itself rather than on a downstream projection.
    """
    prop = cast(pd.Series, model.prop)
    return (df_scaled[model.dummy_categorical] * np.sqrt(prop) + prop).round(6)


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(pd.array([True, False] * 10, dtype=object), id="object_bool"),
        pytest.param(pd.Series([True, False] * 10), id="native_bool"),
        pytest.param(pd.Series([True, False] * 10).astype("category"), id="category_bool"),
        pytest.param(pd.array([1, 2] * 10, dtype=object), id="object_int"),
        pytest.param(pd.array([1.5, 2.5] * 10, dtype=object), id="object_float"),
        pytest.param(pd.Series([1, 2] * 10).astype("category"), id="category_int"),
        pytest.param(pd.array(["a", "b"] * 10, dtype=object), id="object_str"),
        # Only the first value decides the type recorded in model.modalities_types,
        # so a column mixing types is where any type-casting scheme breaks down.
        pytest.param(pd.array([True, "unknown"] * 10, dtype=object), id="mixed_bool_str"),
        pytest.param(pd.array([1, "a"] * 10, dtype=object), id="mixed_int_str"),
        pytest.param(pd.array([1, 2.5] * 10, dtype=object), id="mixed_int_float"),
    ],
)
def test_scaler_one_hot_encodes_categories_of_any_value_type(values: Any) -> None:
    """Every individual must get exactly one hot dummy, for any modality type."""
    df = pd.DataFrame({"cat": values, "num": [float(i) for i in range(20)]})
    _, model = fit_transform(df)

    dummies = unscale_dummies(model, scaler(model, df))

    assert_series_equal(
        dummies.sum(axis=1),
        pd.Series(1.0, index=df.index),
        check_names=False,
    )
    # The hot dummy must be the one naming this row's own modality. Modality
    # names come from the category labels pandas derives from the column, which
    # is not always str(value) — a column mixing ints and floats is homogenised
    # to float, so the int 1 is labelled "1.0".
    labels = df["cat"].astype("category").astype(str)
    expected = [f"cat{DUMMIES_SEPARATOR}{label}" for label in labels]
    assert list(dummies.idxmax(axis=1)) == expected


def test_scaler_encodes_bool_column_identically_to_str_column() -> None:
    """A bool column and its stringified twin must produce the same encoding.

    Pins the invariant behind the whole family: the dummy block depends on which
    modality each row holds, not on the Python type used to spell it.
    """
    flags = [True, False] * 10
    num = [float(i) for i in range(20)]
    df_bool = pd.DataFrame({"cat": pd.array(flags, dtype=object), "num": num})
    df_str = pd.DataFrame({"cat": [str(flag) for flag in flags], "num": num})

    _, model_bool = fit_transform(df_bool)
    _, model_str = fit_transform(df_str)

    assert_frame_equal(
        unscale_dummies(model_bool, scaler(model_bool, df_bool)),
        unscale_dummies(model_str, scaler(model_str, df_str)),
    )


def test_fit_without_categorical_raises(quanti_df: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="FAMD requires at least one categorical variable"):
        fit(quanti_df)


def test_fit_with_null_categorical_value() -> None:
    """A null takes no dummy column, so it must not lengthen the weight vector."""
    df = pd.DataFrame(
        {
            "num": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "cat": ["a", "b", "a", None, "b", "a"],
        }
    )
    model = fit(df, nf=2, col_weights=np.array([2.0, 3.0]))

    assert list(model.column_weights) == [2.0, 3.0, 3.0]
    assert model.dummy_categorical == [f"cat{DUMMIES_SEPARATOR}a", f"cat{DUMMIES_SEPARATOR}b"]


def test_get_individual_coordinates_equals_the_left_singular_vectors() -> None:
    """The rebuilt coordinates must be the ones the decomposition produced.

    They are rebuilt from the scaled data rather than stored, because one row per
    individual is the one part of a decomposition whose size grows with the table.
    """
    rng = np.random.default_rng(4)
    n = 60
    df = pd.DataFrame(
        {
            "num_1": rng.normal(size=n),
            "num_2": rng.normal(size=n),
            "tool": rng.choice(["a", "b", "c"], size=n),
            "fruit": rng.choice(["x", "y"], size=n),
        }
    )
    # nf below 0.8 * min(shape) would take the randomized path, whose U and V are
    # an approximation and do not agree with each other to this tolerance.
    nf = 7

    for col_weights in (None, np.array([3.0, 1.0, 2.0, 1.0])):
        model = fit(df, nf=nf, col_weights=col_weights)
        assert model.s is not None

        # What fit decomposes, and what it does to the left singular vectors after.
        Z = (scaler(model, df) * model.column_weights).T.multiply(model.row_weights).T
        U, S, _ = get_svd(Z, nf=nf)
        expected = (U / np.sqrt(model.row_weights)[:, np.newaxis])[:, :nf] * S[:nf]

        rebuilt = get_individual_coordinates(model, df, nf)

        assert_allclose(rebuilt.to_numpy(), expected, atol=1e-14)


def _cos2_of_one_category_by_modality(
    single_category_df: pd.DataFrame, model: Model, coords: pd.DataFrame
) -> NDArray[np.float64]:
    """The categorical cos2 as it was computed before, one modality at a time."""
    _, n_cols = single_category_df.shape
    cos2 = []
    for coord_col in coords.columns:
        weighted_coord = coords[coord_col].values * model.row_weights
        p_values = np.zeros(n_cols)
        for i, col in enumerate(single_category_df.columns):
            dummy_values = single_category_df[col].values
            if model.prop is not None:
                p_values[i] = (dummy_values * weighted_coord).sum() ** 2 / model.prop[col]
        cos2.append(p_values.sum())
    all_weighted_coords = (coords.values**2).T * model.row_weights
    summed_weights = all_weighted_coords.sum(axis=1)
    summed_weights_without_zeros = np.where(
        summed_weights <= sys.float_info.min, 1, summed_weights
    )
    result: NDArray[np.float64] = np.array(cos2) / summed_weights_without_zeros
    return result


def test_compute_categorical_cos2_is_the_one_computed_modality_by_modality(
    wbcd_mixed_df: pd.DataFrame,
) -> None:
    """The cos2 read in one matrix product is the one of the loop over the modalities."""
    df = wbcd_mixed_df
    nf = 4
    _, model = fit_transform(df, nf=nf)
    cos2 = compute_categorical_cos2(model, df, nf)

    coords = get_individual_coordinates(model, df, nf)
    mapping = get_dummies_mapping(model.original_categorical, model.dummy_categorical)
    dummy = pd.get_dummies(
        df[model.original_categorical].astype("category"),
        prefix_sep=DUMMIES_SEPARATOR,
        dtype=np.uint8,
    )
    nb_modalities = df[model.original_categorical].nunique() - 1
    expected = pd.DataFrame.from_dict(
        {
            col: _cos2_of_one_category_by_modality(dummy[dummies], model, coords)
            for col, dummies in mapping.items()
        },
        orient="index",
        columns=get_projected_column_names(nf),
    )
    expected = row_division(expected**2, nb_modalities)

    assert_frame_equal(cos2, expected)
