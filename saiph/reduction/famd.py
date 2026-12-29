"""FAMD projection module."""

import sys
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pandas as pd
import scipy
from numpy.typing import NDArray

from saiph.models import Model
from saiph.reduction import DUMMIES_SEPARATOR
from saiph.reduction.utils.common import (
    column_multiplication,
    expand_column_weights,
    get_dummies_mapping,
    get_explained_variance,
    get_grouped_modality_values,
    get_modalities_types,
    get_projected_column_names,
    get_uniform_row_weights,
    row_division,
    row_multiplication,
)
from saiph.reduction.utils.svd import get_svd


def center(
    df: pd.DataFrame, quanti: list[str], quali: list[str]
) -> tuple[pd.DataFrame, NDArray[np.float64], NDArray[np.float64], NDArray[Any], NDArray[Any]]:
    """Center data, scale it, compute modalities and proportions of each categorical.

    Used as internal function during fit.

    **NB**: saiph.reduction.famd.scaler is better suited when a Model is already fitted.

    Parameters:
        df: DataFrame to center.
        quanti: Indices of continuous variables.
        quali: Indices of categorical variables.

    Returns:
        df_scale: The scaled DataFrame.
        mean: Mean of the input dataframe.
        std: Standard deviation of the input dataframe.
        prop: Proportion of each categorical.
        _modalities: Modalities for the MCA.
    """
    # Scale the continuous data
    df_quanti = df[quanti]
    mean = np.mean(df_quanti, axis=0)
    df_quanti -= mean
    std = np.std(df_quanti, axis=0)

    # Remove zeros to avoid division by zero when a df contains a constant variable
    std_without_zeros = np.where(std <= sys.float_info.min, 1, std)
    df_quanti /= std_without_zeros

    # scale the categorical data
    df_quali = pd.get_dummies(
        df[quali].astype("category"),
        prefix_sep=DUMMIES_SEPARATOR,
        dtype=np.uint8,
    )
    # .mean() is the same as counting 0s and 1s
    # This will only work if we stick with pd.get_dummies to encode the modalities
    # and we don't use `drop_first=True`
    prop = df_quali.mean()
    df_quali -= prop
    df_quali /= np.sqrt(prop)
    _modalities = df_quali.columns.values

    df_scale = pd.concat([df_quanti, df_quali], axis=1)

    return df_scale, mean, std, prop, _modalities


def fit(
    df: pd.DataFrame,
    nf: int | None = None,
    col_weights: NDArray[np.float64] | None = None,
    center: Callable[
        [pd.DataFrame, list[str], list[str]],
        tuple[
            pd.DataFrame,
            NDArray[np.float64],
            NDArray[np.float64],
            NDArray[Any],
            NDArray[Any],
        ],
    ] = center,
    seed: int | np.random.Generator | None = None,
) -> Model:
    """Fit a FAMD model on data.

    Parameters:
        df: Data to project.
        nf: Number of components to keep. default: min(df.shape)
        col_weights: Weight assigned to each variable in the projection
            (more weight = more importance in the axes). default: np.ones(df.shape[1])

    Returns:
        model: The model for transforming new data.
    """
    nf = nf or min(pd.get_dummies(df).shape)
    _col_weights = np.ones(df.shape[1]) if col_weights is None else col_weights
    # If seed is None or int, we fit a Generator, else we use the one provided.
    random_gen = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)

    # Select the categorical and continuous columns
    quanti = df.select_dtypes(include=["int", "float", "number"]).columns.to_list()
    quali = df.select_dtypes(exclude=["int", "float", "number"]).columns.to_list()
    if not quali:
        raise ValueError("FAMD requires at least one categorical variable. Use PCA instead.")
    dummy_categorical = pd.get_dummies(
        df[quali].astype("category"),
        prefix_sep=DUMMIES_SEPARATOR,
        dtype=np.uint8,
    ).columns.to_list()
    modalities_types = get_modalities_types(df[quali])

    row_w = get_uniform_row_weights(len(df))
    col_weights = expand_column_weights(
        _col_weights, df.columns.to_list(), quanti, quali, dummy_categorical
    )

    df_scaled, mean, std, prop, _modalities = center(df, quanti, quali)

    # Apply the weights
    Z = df_scaled.multiply(col_weights).T.multiply(row_w).T

    # Compute the svd
    _, S, _Vt = (
        get_svd(Z.todense(), nf=nf, random_gen=random_gen)
        if isinstance(Z, scipy.sparse.spmatrix)
        else get_svd(Z, nf=nf, random_gen=random_gen)
    )

    Vt = _Vt / np.sqrt(col_weights)

    explained_var, explained_var_ratio = get_explained_variance(S, df.shape[0], nf)

    # Retain only the nf higher singular values
    S = S[:nf]
    Vt = Vt[:nf, :]
    # we use the random generator to generate a new seed for the model
    new_seed = int(random_gen.integers(0, 2**32 - 1))
    model = Model(
        original_dtypes=df.dtypes,
        original_categorical=quali,
        original_continuous=quanti,
        dummy_categorical=dummy_categorical,
        V=Vt,
        s=S,
        explained_var=explained_var,
        explained_var_ratio=explained_var_ratio,
        variable_coord=pd.DataFrame(Vt.T),
        mean=mean,
        std=std,
        prop=prop,
        _modalities=_modalities,
        type="famd",
        is_fitted=True,
        nf=nf,
        column_weights=col_weights,
        row_weights=row_w,
        modalities_types=modalities_types,
        seed=new_seed,
    )

    return model


def fit_transform(
    df: pd.DataFrame,
    nf: int | None = None,
    col_weights: NDArray[np.float64] | None = None,
    seed: int | np.random.Generator | None = None,
) -> tuple[pd.DataFrame, Model]:
    """Fit a FAMD model on data and return transformed data.

    Parameters:
        df: Data to project.
        nf: Number of components to keep. default: min(df.shape)
        col_weights: Weight assigned to each variable in the projection
            (more weight = more importance in the axes). default: np.ones(df.shape[1])

    Returns:
        coord: The transformed data of size (n, min(n,p))
        or (n, nf) if nf is specified.
        model: The model for transforming new data.
    """
    # If seed is None or int, we fit a Generator, else we use the one provided.
    random_gen = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    model = fit(df, nf, col_weights, seed=random_gen)
    coord = transform(df, model)
    return coord, model


def scaler(model: Model, df: pd.DataFrame) -> pd.DataFrame:
    """Scale data using mean, std, modalities and proportions of each categorical from model.

    Parameters:
        model: Model computed by fit.
        df: DataFrame to scale.

    Returns:
        df_scaled: The scaled DataFrame.
    """
    if model.mean is None or model.std is None:
        raise ValueError(
            "Expected model to have mean and std attributes,",
            f"got {model.mean} and {model.std} instead.",
        )
    if model._modalities is None:
        raise ValueError(
            "Expected model to have a _modalities attribute to align the dummies on, "
            "got None instead. Call fit() to create a Model instance."
        )
    model.prop = cast(pd.Series, model.prop)

    df_quanti = df[model.original_continuous]

    # Remove zeros to avoid division by zero when a df contains a constant variable
    std_without_zeros = pd.Series(
        np.where(model.std <= sys.float_info.min, 1, model.std), index=model.std.index
    )
    df_quanti = (df_quanti - model.mean) / std_without_zeros

    # scale
    df_quali = pd.get_dummies(
        df[model.original_categorical].astype("category"),
        prefix_sep=DUMMIES_SEPARATOR,
        dtype=np.uint8,
    )
    # Align on the fit-time modalities: a modality absent from this batch becomes
    # an all-zero column, and a category unseen at fit is dropped.
    # `reindex` builds the result in a single allocation, unlike the one-by-one
    # `df_quali[mod] = 0` loop it replaces, which fragmented the DataFrame block
    # manager and emitted a PerformanceWarning after 100+ insertions.
    # `fill_value` must be a np.uint8 so that the filled columns keep the dtype
    # asked of get_dummies instead of being upcast to int64.
    df_quali = df_quali.reindex(columns=model._modalities, fill_value=np.uint8(0))
    df_quali = (df_quali - model.prop) / np.sqrt(model.prop)

    df_scaled = pd.concat([df_quanti, df_quali], axis=1)
    return df_scaled


def transform(
    df: pd.DataFrame,
    model: Model,
    *,
    scaler: Callable[[Model, pd.DataFrame], pd.DataFrame] = scaler,
) -> pd.DataFrame:
    """Scale and project into the fitted numerical space.

    Parameters:
        df: DataFrame to transform.
        model: Model computed by fit.

    Returns:
        coord: Coordinates of the dataframe in the fitted space of size (n, min(n,p))
        or (n, nf) if nf is specified.
    """
    df_scaled = scaler(model, df)
    coord = pd.DataFrame(df_scaled @ model.V.T)

    coord.columns = get_projected_column_names(len(coord.columns))
    return coord


def stats(model: Model, df: pd.DataFrame, explode: bool = False) -> Model:
    """Compute contributions and cos2.

    Parameters:
        model: Model computed by fit.
        df: dataframe to compute statistics from
        explode: whether to split the contributions of each modality (True)
            or sum them as the contribution of the whole variable (False)

    Returns:
        model: model populated with contribution and cos2.
    """
    if not model.is_fitted:
        raise ValueError("Model has not been fitted. Call fit() to create a Model instance.")

    contributions, cos2 = get_variable_contributions(model, df, explode=explode)
    model.contributions = contributions
    model.cos2 = cos2
    return model


def get_variable_contributions(
    model: Model, df: pd.DataFrame, explode: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute the contributions of the `df` variables within the fitted space.

    Parameters:
        model: Model computed by fit.
        df: dataframe to compute contributions from
        explode: whether to split the contributions of each modality (True)
            or sum them as the contribution of the whole variable (False)

    Returns:
        tuple of contributions and cos2.
    """
    scaled_df = pd.DataFrame(scaler(model, df))
    weighted_df = column_multiplication(scaled_df, np.sqrt(model.column_weights))
    weighted_df = row_multiplication(weighted_df, np.sqrt(model.row_weights))

    min_nf = min(min(weighted_df.shape), model.nf)
    s, U, eig = _compute_svd(model, weighted_df, min_nf=min_nf)
    contributions = _compute_contributions(
        model, s, U, eig, min_nf, scaled_df.columns, explode=explode
    )

    continuous_cos2 = compute_continuous_cos2(model, scaled_df, min_nf, s, U)
    categorical_cos2 = compute_categorical_cos2(model, df, min_nf)
    combined_cos2 = pd.concat([continuous_cos2, categorical_cos2])

    return contributions, combined_cos2


def _compute_contributions(
    model: Model,
    s: NDArray[np.float64],
    U: NDArray[np.float64],
    eig: NDArray[np.float64],
    min_nf: int,
    column_names: list[str],
    *,
    explode: bool = True,
) -> pd.DataFrame:
    # compute the contribution
    # Remove zeros to avoid division by zero when a df contains a constant variable
    eig_without_zeros = np.where(eig <= sys.float_info.min, 1, eig)
    raw_contributions = (U * s) ** 2 / eig_without_zeros

    raw_contributions = raw_contributions * model.column_weights[:, np.newaxis]
    # Near-null singular directions can give constant columns arbitrary loadings.
    # Exclude them before normalizing so the other variables retain their shares.
    if model.std is not None:
        constant = model.std.index[model.std == 0]
        raw_contributions[pd.Index(column_names).isin(constant)] = 0

    summed_contributions: NDArray[np.float64] = np.array(raw_contributions.sum(axis=0))

    # Remove zeros to avoid division by zero when a df contains a constant variable
    summed_contributions_without_zeros = np.where(
        summed_contributions <= sys.float_info.min, 1, summed_contributions
    )
    raw_contributions /= summed_contributions_without_zeros
    raw_contributions *= 100

    contributions = pd.DataFrame(
        raw_contributions,
        index=column_names,
        columns=get_projected_column_names(min_nf),
    )

    if explode:
        return contributions

    mapping = get_dummies_mapping(model.original_categorical, model.dummy_categorical)

    contributions = get_grouped_modality_values(mapping, contributions)

    return contributions


def compute_categorical_cos2(model: Model, df: pd.DataFrame, min_nf: int) -> pd.DataFrame:
    """Compute the cos2 statistic for categorical variables.

    Parameters
    ----------
    model :
        model
    df :
        dataframe
    min_nf :
        number of degrees of freedom

    Returns:
    -------
        dataframe of categorical cos2
    """
    model_coords = get_individual_coordinates(model, df, min_nf)

    mapping = get_dummies_mapping(model.original_categorical, model.dummy_categorical)
    dummy = pd.get_dummies(
        df[model.original_categorical].astype("category"),
        prefix_sep=DUMMIES_SEPARATOR,
        dtype=np.uint8,
    )
    all_category_cos = _compute_cos2_of_each_category(mapping, dummy, model, model_coords)

    # FIXME: Why - 1 ?
    nb_modalities = df[model.original_categorical].nunique() - 1

    categorical_cos2 = pd.DataFrame.from_dict(
        data=all_category_cos,
        orient="index",
        columns=get_projected_column_names(min_nf),
    )

    categorical_cos2 = row_division(categorical_cos2**2, nb_modalities)

    return categorical_cos2


def get_individual_coordinates(model: Model, df: pd.DataFrame, min_nf: int) -> pd.DataFrame:
    """`U * s` for the individuals of `df`, rebuilt rather than stored on the model.

    Not `transform(df, model)`: that divides the column weights out of the axes, so it
    agrees only up to a uniform factor, and only when every weight is one.
    """
    scaled = scaler(model, df)
    weighted = column_multiplication(scaled, model.column_weights**1.5)
    coords = weighted @ model.V[:min_nf].T
    coords = row_multiplication(coords, np.sqrt(model.row_weights))
    coords.columns = get_projected_column_names(min_nf)
    return pd.DataFrame(coords)


def compute_continuous_cos2(
    model: Model,
    scaled_df: pd.DataFrame,
    min_nf: int,
    s: NDArray[np.float64],
    U: NDArray[np.float64],
) -> pd.DataFrame:
    squared_values: NDArray[np.float64] = scaled_df.values**2

    weighted_values = squared_values * model.row_weights[:, np.newaxis]

    dist2 = np.sum(weighted_values, axis=0)
    dist2 = np.where(np.abs(dist2 - 1) < 0.001, 1, np.sqrt(dist2))

    dist2_without_zeros = np.where(dist2[:, np.newaxis] == 0, 1, dist2[:, np.newaxis])
    cos2 = np.divide(U * s, dist2_without_zeros) ** 2
    # FIXME: Why original_continuous, we have been computing cos2 for all the dummies for nothing?
    continuous_cos2 = pd.DataFrame(
        cos2[: len(model.original_continuous)],  # only keep continuous components
        index=model.original_continuous,
        columns=get_projected_column_names(min_nf),
    )
    continuous_cos2 = continuous_cos2**2
    return continuous_cos2


def _compute_svd(
    model: Model, weighted: NDArray[np.float64], min_nf: int
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    U, s, V = get_svd(weighted.T, svd_flip=False)

    # Only keep first nf components
    U = U[:, :min_nf]
    V = V.T[:, :min_nf]
    s = s[:min_nf]
    weights = model.column_weights[:min_nf]

    # FIXME: kept this here for legacy, don't know why we were doing it: U, V = V, U

    sign = np.sign(np.sum(U))
    signed_U = column_multiplication(pd.DataFrame(U), sign).to_numpy()

    # Divide diagonal values by weights
    min_shape = min(signed_U.shape)
    diagonal = np.diag_indices_from(signed_U[:min_shape, :min_shape])
    weighted_U = signed_U.copy()
    weighted_U[diagonal] = np.true_divide(signed_U[diagonal], weights)

    eigenvalues = np.power(s, 2)
    return s, weighted_U, eigenvalues


def _compute_cos2_of_each_category(
    mapping: dict[str, list[str]], dummy: pd.DataFrame, model: Model, coords: pd.DataFrame
) -> dict[str, NDArray[np.float64]]:
    """Compute the cos2 of each original categorical variable, for each axis.

    For one axis and one modality, the squared weighted sum of the coordinates of the
    individuals that hold the modality, over the proportion of the modality; summed over the
    modalities of a variable, over the weighted sum of the squared coordinates. Every modality
    is read in one matrix product, not one pandas column at a time.

    Parameters
    ----------
    mapping :
        the dummy columns of each original categorical variable, in order
    dummy :
        the dummy dataframe of the original categorical variables
    model :
        model
    coords :
        projections of the data used to create the axes

    Returns:
    -------
        the cos2 of each original categorical variable, one value per axis
    """
    row_weights = np.asarray(model.row_weights, dtype=np.float64)
    weighted_coords = coords.to_numpy(dtype=np.float64) * row_weights[:, None]

    summed_weights = ((coords.to_numpy(dtype=np.float64) ** 2) * row_weights[:, None]).sum(axis=0)
    # Remove zeros to avoid division by zero when a df contains a constant variable
    summed_weights_without_zeros = np.where(
        summed_weights <= sys.float_info.min, 1, summed_weights
    )

    dummy_columns = [col for columns in mapping.values() for col in columns]
    if model.prop is not None and dummy_columns:
        values = dummy[dummy_columns].to_numpy(dtype=np.float64)
        prop = model.prop[dummy_columns].to_numpy(dtype=np.float64)
        scores = (values.T @ weighted_coords) ** 2 / prop[:, None]
    else:
        scores = np.zeros((len(dummy_columns), coords.shape[1]), dtype=np.float64)

    all_category_cos: dict[str, NDArray[np.float64]] = {}
    start = 0
    for original_col, columns in mapping.items():
        end = start + len(columns)
        all_category_cos[original_col] = (
            scores[start:end].sum(axis=0) / summed_weights_without_zeros
        )
        start = end
    return all_category_cos
