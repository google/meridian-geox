# Copyright 2026 The Meridian GeoX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Library for generating design candidates."""

from collections.abc import Mapping, Sequence
import dataclasses
import functools
import itertools
import logging
import math
from typing import Any, Optional

import jax
import jax.numpy as jnp
from jaxkd import extras
from meridian_geox import api
from meridian_geox import util
from meridian_geox.methodology import base
from meridian_geox.methodology import registry
# Imported for its side effect of registering TbrMethodology with the registry.
from meridian_geox.methodology import tbr  # pylint: disable=unused-import
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa import stattools
from tslearn import metrics


@dataclasses.dataclass
class ClusteringResult:
  """The result of clustering geos.

  Attributes:
    means: (k, d) The cluster centers.
    labels: (n,) The cluster labels.
  """

  means: jax.Array
  labels: jax.Array


def linear_fit(x):
  non_nan_mask = ~np.isnan(x)
  return np.polyfit(np.arange(len(x))[non_nan_mask], x[non_nan_mask], 1)[0]


def autocorrelation(x):
  non_nan_mask = ~np.isnan(x)
  autocorr = stattools.acf(x[non_nan_mask], nlags=1, fft=False)
  return autocorr[1] if len(autocorr) > 1 else 0.0


def cluster_geos(
    processed_data: Any,
    design_config: api.DesignConfig,
    key: jax.Array,
) -> ClusteringResult:
  """Clusters geos based on distance.

  Args:
    processed_data: The processed data for experiment design.
    design_config: The design config.
    key: The JAX random key for clustering.

  Returns:
    A ClusteringResult object with cluster centers and labels. The labels are
    ordered by increasing geo labels.
  """
  conversions = processed_data.selection_train.T

  mean = jnp.nanmean(conversions, axis=1)
  coeff_of_variation = jnp.nanstd(conversions, axis=1) / mean

  trend_slope = np.apply_along_axis(linear_fit, axis=1, arr=conversions)  # pyrefly: ignore[no-matching-overload]
  autocorr = np.apply_along_axis(autocorrelation, axis=1, arr=conversions)  # pyrefly: ignore[no-matching-overload]

  reference_ts = jnp.nanmean(conversions, axis=0)
  dtw_distance = np.apply_along_axis(  # pyrefly: ignore[no-matching-overload]
      metrics.dtw, axis=1, arr=np.array(conversions), s2=np.array(reference_ts)
  )

  clustering_features = jnp.nan_to_num(
      jnp.stack(
          [
              mean,
              coeff_of_variation,
              trend_slope,
              autocorr,
              dtw_distance,
          ],
          axis=1,
      )
  )

  means, labels = extras.k_means(
      key,
      jax.nn.standardize(clustering_features, axis=0),
      k=design_config.num_strata,
      steps=design_config.k_means_iterations,
  )
  return ClusteringResult(means=means, labels=labels)


@jax.jit
def _get_intervals(stratum_counts: jnp.ndarray):
  """Maps stratum counts to the unit interval.

    For example, if the input is [50, 25, 50, 75], this function will return
    [0.25, 0.375, 0.625, 1.0].

  Args:
    stratum_counts: An array of integers representing the number of geos per
      stratum.
  """
  norm_counts = stratum_counts / jnp.sum(stratum_counts)
  return jnp.cumsum(norm_counts)


@jax.jit
def _float_to_label(floats: jnp.ndarray, intervals: jnp.ndarray):
  """Maps floats within the unit interval to the appropriate stratum label."""
  return jnp.argmax(floats < intervals)


@functools.partial(jax.jit, static_argnames=['seq_length'])
def get_minimal_discrepancy_stratum_labels(
    offset: int,
    stratum_counts: jnp.ndarray,
    sobol_seq: jnp.ndarray,
    seq_length: int,
):
  """Generates quasirandom sequences of stratum labels with minimal discrepancy.

  A low discrepancy sequence of stratum labels is one where the frequency of a
  stratum label is close to the actual proportion of geos with that label. This
  allows us to perform stratified sampling in a parallelized manner. We use
  Sobol sequences to generate quasirandom sequences of floats between 0 and 1,
  and then map these floats to the appropriate stratum label. We use a random
  offset value to increase the diversity of the generated sequences.

  Args:
    offset: An integer offset used to increase the diversity of the generated
      sequences.
    stratum_counts: An array of integers representing the number of geos per
      stratum. stratum_count[i] is the number of geos in stratum i.
    sobol_seq: A pre-generated Sobol sequence of floats between 0 and 1.
    seq_length: An integer representing the desired length of the sequence of
      stratum labels.
  """
  quasi_random_seq = jax.lax.dynamic_slice(
      sobol_seq, start_indices=(offset,), slice_sizes=(seq_length,)
  )
  intervals = _get_intervals(stratum_counts)
  return jax.vmap(_float_to_label, in_axes=(0, None))(
      quasi_random_seq, intervals
  )


@jax.jit
def get_stratified_geo_sequence(
    stratum_seq: jnp.ndarray, geos: jnp.ndarray, geo_stratum_labels: jnp.ndarray
):
  """Generates a sequence of geo indices constrained to the stratum ordering.

  A typical random permutation of geo indices does not guarantee that any
  contiguous subsequence has low discrepancy with respect to the stratum counts.
  However, for the sampling to be stratified instead of just simply random, we
  require our random sequences to be of low discrepancy.

  Args:
    stratum_seq: A sequence of stratum labels of shape (n_geos,).
    geos: A sequence of geo indices of shape (n_geos,).
    geo_stratum_labels: An array representing the stratum label of each geo.
      geo_stratum_labels[i] is the stratum label of geo i.
  """
  # get indices for sorting stratum_seq first by the cluster labels, then by
  # their order of appearance. A stable sort preserves the order of appearance.
  # Ex. stratum_seq = [2, 2, 1, 0, 3, 2] -> [3, 2, 0, 1, 5, 4].
  clusters_lex_sort_indices = jnp.argsort(stratum_seq, stable=True)

  # get the geo cluster labels in order of the geo permutation.
  permuted_geo_stratum_labels = jnp.take(geo_stratum_labels, geos)
  # get indices for sorting the geo cluster labels.
  geo_strata_lex_sort_indices = jnp.argsort(
      permuted_geo_stratum_labels, stable=True
  )

  # get the list of geos sorted by cluster labels and order of appearance.
  geos_by_cluster_ordering = jnp.take(geos, geo_strata_lex_sort_indices)

  # returns geos constrained to the stratum_seq ordering. Scattering into the
  # sort indices inverts the sort in O(n_geos) without a third argsort.
  return (
      jnp.zeros_like(geos)
      .at[clusters_lex_sort_indices]
      .set(geos_by_cluster_ordering)
  )


@jax.jit
def _get_treatment_geos_for_one_cell_greedy(
    geos: jnp.ndarray,
    geo_strata: jnp.ndarray,
    geo_conversions: jnp.ndarray,
    max_conversions_per_cell: float,
):
  """Generates a list of treatment geos for one cell greedily.

  Args:
    geos: A sequence of geos of shape (n_geos,).
    geo_strata: A sequence of geo strata of shape (n_geos,). geo_strata[i] is
      the stratum label of geos[i].
    geo_conversions: An array representing the conversions of each geo.
      geo_conversions[i] is the conversions of geo i.
    max_conversions_per_cell: A float representing the max treatment
      conversions.

  Returns:
    An integer array of shape (n_geos,), aligned with `geos`. Element j is
    geos[j] if that geo is selected as a treatment geo, and len(geo_conversions)
    (an out-of-bounds geo index) otherwise. Callers must drop the out-of-bounds
    entries, e.g. `mask.at[treatment_geos].set(value, mode='drop')`.
  """
  geo_sorted_conversions = jnp.take(geo_conversions, geos)

  # Every geo is visited exactly once in order, so the greedy loop is a scan.
  def _step(carry, x):
    geo_cluster_index, conversions = carry
    geo_stratum, added_conversions = x
    required_cluster = geo_strata[geo_cluster_index]
    is_selected = (geo_stratum == required_cluster) & (
        conversions + added_conversions <= max_conversions_per_cell
    )
    conversions = jnp.where(
        is_selected, conversions + added_conversions, conversions
    )
    return (geo_cluster_index + is_selected, conversions), is_selected

  init = (jnp.int32(0), jnp.zeros((), geo_sorted_conversions.dtype))
  _, is_selected = jax.lax.scan(
      _step, init, (geo_strata, geo_sorted_conversions)
  )
  treatment_geos = jnp.where(is_selected, geos, len(geo_conversions))

  return treatment_geos


@functools.partial(jax.jit, static_argnames=['num_cells'])
def compute_mask_maximizing_conversions(
    geos: jnp.ndarray,
    geo_strata: jnp.ndarray,
    geo_conversions: jnp.ndarray,
    max_conversions_per_cell: float,
    num_cells: int = 1,
):
  """Generates a multicell mask of treatment geos maximizing conversions.

  The function splits geos and geo_strata into num_cells sub-sequences, and
  then applies a greedy algorithm for each sub-sequence. It follows two rules:
  it adds geos from strata in the order specified by geo_strata, and it
  maximizes the conversions while staying under max_conversions_per_cell.

  Args:
    geos: A sequence of geos of shape (n_geos,).
    geo_strata: A sequence of geo strata of shape (n_geos,). geo_strata[i] is
      the stratum label of geos[i].
    geo_conversions: An array representing the conversions of each geo.
      geo_conversions[i] is the conversions of geo i.
    max_conversions_per_cell: A float representing the max treatment
      conversions.
    num_cells: The number of treatment cells to generate.

  Returns:
    An integer mask of treatment geos of shape (n_geos,). The value at index i
    is 0 if geo i is a control geo, and c in {1, ..., num_cells} if geo i is a
    treatment geo in cell c.
  """
  mask = jnp.full(len(geos), 0)

  n_geos = len(geos)
  for i in range(1, num_cells + 1):
    lb, ub = (i - 1) * n_geos // num_cells, i * n_geos // num_cells
    treatment_geos = _get_treatment_geos_for_one_cell_greedy(
        geos[lb:ub],
        geo_strata[lb:ub],
        geo_conversions,
        max_conversions_per_cell,
    )
    mask = mask.at[treatment_geos].set(i, mode='drop')

  return mask.astype(jnp.int32)


def get_unconstrained_stratified_sampling_candidates(
    design_config: api.DesignConfig,
    stratum_counts: jnp.ndarray,
    geo_stratum_labels: jnp.ndarray,
    geo_conversions: jnp.ndarray,
    max_conversions: float,
    key: jax.Array,
    sobol_seq: jnp.ndarray,
    pad_length: int,
):
  """Generates stratified sampling study candidates.

  The steps to generate one stratified sampling candidate:
  1. Balance strata via Sobol sequence: The algorithm uses a Sobol sequence to
     generate a low-discrepancy sequence of stratum labels. Unlike pure
     randomness, this ensures that any [:k]-subsequence of the sequence has
     proportions consistent with the overall population, providing a balanced
     foundation for geo selection.
  2. Randomize geos: Available geos are independently shuffled into a random
     permutation.
  3. Align geos to the stratum sequence: The shuffled geos are reordered to
     match the stratum labels obtained from the Sobol sequence. If the sequence
     calls for a specific stratum, the next
     available geo from that stratum is selected. This results in a geo list
     that is randomized yet perfectly balanced across strata.
  4. Assign treatment geos: The algorithm greedily adds geos from the reordered
     list to the treatment group. A geo is assigned only if it matches the
     required stratum and its addition doesn't exceed the conversion limit.

  Args:
    design_config: The design config.
    stratum_counts: An array representing the number of geos in each stratum.
    geo_stratum_labels: An array representing the stratum label of each geo.
      geo_stratum_labels[i] is the stratum to which geo i belongs.
    geo_conversions: An array representing the conversions of each geo.
      geo_conversions[i] is the conversions of geo i.
    max_conversions: A float representing the max treatment conversions.
    key: The JAX PRNG key.
    sobol_seq: A pre-generated Sobol sequence of floats between 0 and 1.
    pad_length: An integer determining how many extra entries in the Sobol
      sequence to generate.

  Returns:
    An integer mask of treatment geos of shape (n_candidates, n_geos). For a
    fixed row (candidate), the value at index i is 0 if geo i is a control geo,
    and c in {1, ..., cell_count} if geo i is a treatment geo in cell c.
  """
  offset_key, permutation_key = jax.random.split(key)
  seq_length = np.sum(np.array(stratum_counts))
  # This is a random offset used to increase the diversity of the generated
  # sequences of stratum labels.
  offsets = jax.random.randint(
      offset_key,
      (design_config.n_candidates,),
      minval=0,
      maxval=pad_length - 1,
  )
  # Generate sequences of stratum labels, one per candidate, with minimal
  # discrepancy. This means that the frequency of each stratum label in the
  # sequence is close to the proportion of geos in that stratum, even if we
  # only take the first k (k < seq_length) elements of the sequence.
  stratum_seqs = jax.vmap(
      get_minimal_discrepancy_stratum_labels, in_axes=(0, None, None, None)
  )(offsets, stratum_counts, sobol_seq, seq_length)
  # Generate random permutations of geo indices, one per candidate.
  geo_permutations = jnp.full(
      (design_config.n_candidates, seq_length), jnp.arange(seq_length)
  )
  geo_permutations = jax.random.permutation(
      permutation_key,
      geo_permutations,
      axis=1,
      independent=True,
  )

  # This takes the random permutations and constrains them to the stratum
  # ordering. This means that for any left-to-right sequence of geos, the
  # stratum labels will be in the order specified by stratum_seqs.
  stratified_random_geos = jax.vmap(
      get_stratified_geo_sequence, in_axes=(0, 0, None)
  )(stratum_seqs, geo_permutations, geo_stratum_labels)
  stratified_random_geos_strata = jnp.take(
      geo_stratum_labels, stratified_random_geos
  )

  get_geo_masks = jax.vmap(
      functools.partial(
          compute_mask_maximizing_conversions,
          geo_conversions=geo_conversions,
          max_conversions_per_cell=max_conversions / design_config.cell_count,
          num_cells=design_config.cell_count,
      )
  )

  return get_geo_masks(stratified_random_geos, stratified_random_geos_strata)


def _get_expanded_mask(reduced_mask, expanded_mask_size, filtered_geo_indices):
  expanded_mask = np.zeros(expanded_mask_size).astype(jnp.int32)
  expanded_mask[filtered_geo_indices] = reduced_mask
  return expanded_mask


def _should_apply_compatibility_filter(
    experiment_type: api.ExperimentType,
    selection_train_spend: Optional[jnp.ndarray],
) -> bool:
  """Checks if the methodology compatibility filter should be applied."""
  return (
      util.is_go_dark_or_heavy_up(experiment_type)
      and selection_train_spend is not None
  )


def _get_compatibility_mask(
    candidates_batch: jnp.ndarray,
    selection_train: jnp.ndarray,
    selection_train_spend: Optional[Mapping[str, jnp.ndarray]],
    design_config: api.DesignConfig,
    methodology: base.CounterfactualMethodology,
) -> jnp.ndarray:
  """Returns a mask of candidates passing methodology compatibility checks.

  The compatibility check (e.g. TBR slope similarity between conversions and
  spend) is only applied to GO_DARK and HEAVY_UP cells with spend data.

  Args:
    candidates_batch: (N_designs, N_geos) Treatment masks.
    selection_train: (T, N_geos) Pre-period conversions data.
    selection_train_spend: The pre-period spend data, keyed by cell name.
    design_config: The design config.
    methodology: The counterfactual methodology used to check compatibility.

  Returns:
    mask: (N_designs,) Boolean mask where True indicates the design passed.
  """
  mask = jnp.ones(candidates_batch.shape[0], dtype=bool)
  if selection_train_spend is None:
    return mask
  # DesignConfig normalizes scalar experiment types into a per-cell dict at
  # construction, but guard against scalars assigned after construction.
  experiment_types = design_config.experiment_types
  if isinstance(experiment_types, api.ExperimentType):
    experiment_types = {api.CELL_1: experiment_types}
  for cell_name, experiment_type in experiment_types.items():
    if _should_apply_compatibility_filter(
        experiment_type, selection_train_spend.get(cell_name)
    ):
      compatibility_mask = methodology.check_candidate_compatibility(
          candidates=candidates_batch,
          conversion_data=selection_train,
          spend_data=selection_train_spend[cell_name],
          design_config=design_config,
          cell_id=util.cell_id_from_cell_name(cell_name),
      )
      mask = jnp.logical_and(mask, compatibility_mask)
  return mask


def _generate_sobol_sequence(
    key: jax.Array,
    num_samples: int,
) -> jnp.ndarray:
  """Generates a deterministic Sobol sequence using a JAX random key.

  Args:
    key: The JAX random key.
    num_samples: The number of samples to generate.

  Returns:
    A Sobol sequence of floats between 0 and 1.
  """
  sobol_seed = int(jax.random.randint(key, (), 0, jnp.iinfo(jnp.int32).max))
  sampler = stats.qmc.Sobol(d=1, scramble=True, rng=sobol_seed)
  return jnp.ravel(sampler.random(num_samples))


def _distinct_rows(masks: jnp.ndarray) -> jnp.ndarray:
  """Returns the distinct rows of `masks` in order of first occurrence."""
  masks_np = np.asarray(masks)
  # Comparing rows as uint8 bytes is much faster than np.unique(..., axis=0).
  # Cell IDs are below 256, so the cast is lossless.
  masks_u8 = np.ascontiguousarray(masks_np, dtype=np.uint8)
  rows = masks_u8.view(np.dtype((np.void, masks_u8.shape[1]))).ravel()
  _, first_indices = np.unique(rows, return_index=True)
  return jnp.asarray(masks_np[np.sort(first_indices)])


def _combine_valid_batches(
    valid_batches: Sequence[jnp.ndarray],
    n_designs: int,
    error_cls: type[ValueError] = ValueError,
) -> jnp.ndarray:
  """Returns the first `n_designs` distinct rows of the valid batches."""
  if not valid_batches:
    raise error_cls(
        'Could not find enough valid candidates satisfying design constraints'
        ' and/or methodology candidate compatibility criteria. Consider'
        ' relaxing constraints.'
    )
  candidates = _distinct_rows(jnp.concatenate(valid_batches, axis=0))
  if len(candidates) < n_designs:
    logging.warning(
        'Found %d distinct valid candidates, but requested %d. This is likely'
        ' due to a small number of geos, strict constraints and/or methodology'
        ' candidate compatibility criteria. Proceeding with fewer candidates.',
        len(candidates),
        n_designs,
    )
  return candidates[:n_designs]


def get_stratified_sampling_candidates(
    selection_train: jnp.ndarray,
    filtered_data: pd.DataFrame,
    design_config: api.DesignConfig,
    constraints: api.Constraints,
    geo_stratum_labels: jnp.ndarray,
    key: jax.Array,
    selection_train_spend: Optional[dict[str, jnp.ndarray]] = None,
    methodology: Optional[base.CounterfactualMethodology] = None,
    error_cls: type[ValueError] = ValueError,
) -> jnp.ndarray:
  """Generates distinct stratified sampling candidates subject to constraints.

  Args:
    selection_train: The pre-period conversions data.
    filtered_data: The filtered data used for design.
    design_config: The design config.
    constraints: The design constraints.
    geo_stratum_labels: An array representing the stratum label of each geo.
      geo_stratum_labels[i] is the stratum to which geo i belongs.
    key: The JAX PRNG key.
    selection_train_spend: The pre-period spend data, keyed by cell name.
    methodology: The counterfactual methodology used to filter incompatible
      candidates. Defaults to the methodology registered for
      `design_config.methodology`.
    error_cls: Exception class raised when no valid candidate is found. Defaults
      to `ValueError`.

  Returns:
    An int32 mask of treatment geos of shape (n, n_geos), whose
    1 <= n <= n_candidates rows are distinct. For a fixed row (candidate), the
    value at index i is 0 if geo i is a control geo, and c in
    {1, ..., cell_count} if geo i is a treatment geo in cell c. The geos are in
    increasing order of name.

  Raises:
    ValueError: If no candidate satisfies the constraints (raised as
      `error_cls` when provided).
  """
  if methodology is None:
    methodology = registry.get_methodology(design_config.methodology)
  conversions = selection_train
  geo_conversions = jnp.sum(conversions, axis=0)
  total_conversions = np.sum(geo_conversions)

  # Remove geos that are forced to be in control.
  geos = sorted(filtered_data['location'].unique())
  filtered_geo_indices = np.argwhere(
      ~np.isin(geos, list(constraints.included_control_geos))
  ).reshape(-1)
  strata, counts = np.unique(
      geo_stratum_labels[filtered_geo_indices], return_counts=True
  )
  sorted_strata_indices = np.argsort(strata)
  filtered_stratum_counts = np.take(counts, sorted_strata_indices)

  n_designs = design_config.n_candidates
  max_retries = design_config.max_candidate_generation_retries
  valid_candidates_list = []
  current_count = 0

  # Split keys for the loop.
  loop_keys = jax.random.split(key, max_retries)
  # TODO: Determine how to set the optimal pad length.
  pad_length = max(10000, design_config.n_candidates)

  for i in range(max_retries):
    if current_count >= n_designs:
      break

    # Split the loop key for sequence generation and candidate generation.
    sobol_key, candidates_key = jax.random.split(loop_keys[i])

    # Generate a deterministic Sobol sequence for this retry. The total length
    # of this sequence should be seq_length + pad_length, where pad_length is an
    # integer that determines how many extra entries in the Sobol sequence to
    # generate. This should be larger than the number of study candidates
    # generated for best results.
    sobol_seq = _generate_sobol_sequence(
        sobol_key, len(filtered_geo_indices) + pad_length
    )

    # Generate a batch of candidates.
    filtered_treatment_geo_candidates = (
        get_unconstrained_stratified_sampling_candidates(
            design_config,
            filtered_stratum_counts,  # pyrefly: ignore[bad-argument-type]
            geo_stratum_labels[filtered_geo_indices],
            geo_conversions[filtered_geo_indices],
            float(constraints.max_conversions_percent * total_conversions),
            candidates_key,
            sobol_seq,
            pad_length=pad_length,
        )
    )

    candidates_batch = np.apply_along_axis(  # pyrefly: ignore[no-matching-overload]
        _get_expanded_mask,
        axis=1,
        arr=filtered_treatment_geo_candidates,
        expanded_mask_size=len(geo_conversions),
        filtered_geo_indices=filtered_geo_indices,
    )
    candidates_batch = jnp.array(candidates_batch)

    # Ensure each candidate has at least 2 treated and 2 control geos per cell.
    def _check_min_geos_per_cell(mask):
      n_control = jnp.sum(mask == 0)
      cell_ids = jnp.arange(1, design_config.cell_count + 1)
      cell_counts = jnp.sum(mask == cell_ids[:, None], axis=1)
      return (n_control >= 2) & jnp.all(cell_counts >= 2)

    valid_indices = jax.vmap(_check_min_geos_per_cell)(candidates_batch)

    # Filter by methodology compatibility criteria if applicable.
    valid_indices = jnp.logical_and(
        valid_indices,
        _get_compatibility_mask(
            candidates_batch,
            selection_train,
            selection_train_spend,
            design_config,
            methodology,
        ),
    )

    valid_batch = candidates_batch[valid_indices]

    if len(valid_batch) > 0:
      valid_candidates_list.append(valid_batch)
      current_count += len(valid_batch)

  return _combine_valid_batches(
      valid_candidates_list, n_designs, error_cls=error_cls
  )


def _ranks_to_cells(
    ranks: jnp.ndarray, n_treated: int, n_cells: int
) -> jnp.ndarray:
  """Maps 0-based geo ranks to float32 cell IDs, where 0 is control."""
  return jnp.where(
      ranks >= n_treated, 0, (ranks * n_cells) // n_treated + 1
  ).astype(jnp.float32)


@functools.partial(
    jax.jit, static_argnames=['n_designs', 'n_geos', 'n_treated', 'n_cells']
)
def _generate_random_masks(
    n_designs: int,
    n_geos: int,
    n_treated: int,
    n_cells: int,
    forced_control_mask: jnp.ndarray,
    key: jax.Array,
) -> jnp.ndarray:
  """Generates random treatment masks with fixed group sizes."""

  def _generate_single_mask(single_key):
    # Generate random scores for shuffling. "Scores" here refers to random
    # values assigned to each geo, which are then used to determine the rank of
    # each geo for random assignment. By sorting these scores, we can randomly
    # select the top N geos for the treatment group.
    scores = jax.random.uniform(single_key, shape=(n_geos,))

    # Force control geos to have high scores (2.0) so they are ranked last.
    # Uniform scores are in [0, 1).
    scores = jnp.where(forced_control_mask, 2.0, scores)

    # argsort(scores) gives indices that sort the scores.
    # argsort(argsort(scores)) gives the rank of each original score (0 to N-1).
    # This allows us to select the top `n_treated` random scores efficiently.
    ranks = jnp.argsort(jnp.argsort(scores))

    # Ranks 0 to (n_treated/n_cells) - 1 -> Cell 1.
    # Ranks n_treated/n_cells to 2*n_treated/n_cells - 1 -> Cell 2.
    # ...
    # Ranks n_treated to n_geos-1 -> Control (0).
    return _ranks_to_cells(ranks, n_treated, n_cells)

  keys = jax.random.split(key, n_designs)
  return jax.vmap(_generate_single_mask)(keys)


def _get_random_cell_sizes(n_treated: int, n_cells: int) -> list[int]:
  """Returns the number of geos per cell in `_generate_random_masks` masks."""
  bounds = [
      (c * n_treated + n_cells - 1) // n_cells for c in range(n_cells + 1)
  ]
  return [bounds[c + 1] - bounds[c] for c in range(n_cells)]


def _count_random_masks(n_available: int, cell_sizes: Sequence[int]) -> int:
  """Returns the number of masks with the given cell sizes."""
  count = 1
  remaining = n_available
  for size in cell_sizes:
    count *= math.comb(remaining, size)
    remaining -= size
  return count


def _enumerate_random_masks(
    n_geos: int, available_geos: np.ndarray, cell_sizes: Sequence[int]
) -> jnp.ndarray:
  """Returns all masks assigning `cell_sizes[c]` available geos to cell c+1."""
  masks = np.zeros((1, n_geos), dtype=np.float32)
  for cell, size in enumerate(cell_sizes, start=1):
    blocks = []
    for mask in masks:
      remaining_geos = available_geos[mask[available_geos] == 0]
      chosen = np.fromiter(
          itertools.chain.from_iterable(
              itertools.combinations(remaining_geos, size)
          ),
          dtype=np.intp,
      ).reshape(-1, size)
      block = np.repeat(mask[None], len(chosen), axis=0)
      np.put_along_axis(block, chosen, cell, axis=1)
      blocks.append(block)
    masks = np.concatenate(blocks) if blocks else masks
  return jnp.asarray(masks)


def _get_valid_random_indices(
    candidates: jnp.ndarray,
    geo_weights: jnp.ndarray,
    design_config: api.DesignConfig,
    constraints: api.Constraints,
    selection_train: jnp.ndarray,
    selection_train_spend: Mapping[str, jnp.ndarray] | None,
    methodology: base.CounterfactualMethodology,
) -> jnp.ndarray:
  """Returns whether each candidate meets volume and compatibility criteria."""
  # Filter by volume constraint.
  treated_pcts = jnp.dot(candidates > 0, geo_weights) / jnp.sum(geo_weights)
  assert constraints.max_conversions_percent is not None
  valid_indices = treated_pcts <= constraints.max_conversions_percent
  return jnp.logical_and(
      valid_indices,
      _get_compatibility_mask(
          candidates,
          selection_train,
          selection_train_spend,
          design_config,
          methodology,
      ),
  )


def get_random_candidates(
    filtered_data: pd.DataFrame,
    design_config: api.DesignConfig,
    constraints: api.Constraints,
    key: jax.Array,
    selection_train: jnp.ndarray,
    selection_train_spend: Optional[dict[str, jnp.ndarray]] = None,
    methodology: Optional[base.CounterfactualMethodology] = None,
    error_cls: type[ValueError] = ValueError,
) -> jnp.ndarray:
  """Generates distinct random candidates for experiment design.

  Args:
    filtered_data: The filtered data used for design.
    design_config: The design config.
    constraints: The design constraints.
    key: The JAX PRNG key.
    selection_train: The pre-period conversions data.
    selection_train_spend: The pre-period spend data, keyed by cell name.
    methodology: The counterfactual methodology used to filter incompatible
      candidates. Defaults to the methodology registered for
      `design_config.methodology`.
    error_cls: Exception class raised when there are too few geos or no valid
      candidate is found. Defaults to `ValueError`.

  Returns:
    A float32 mask of treatment geos of shape (n, n_geos), whose
    1 <= n <= n_candidates rows are distinct. For a fixed row (candidate), the
    value at index i is 0 if geo i is a control geo, and c in
    {1, ..., cell_count} if geo i is a treatment geo in cell c. The geos are in
    increasing order of name. If there are at most n_candidates possible masks,
    all valid masks are enumerated in a deterministic order and `key` is
    unused.

  Raises:
    ValueError: If there are too few geos for 2 treatment geos per cell and 2
      control geos, or if no candidate satisfies the constraints (raised as
      `error_cls` when provided).
  """
  if methodology is None:
    methodology = registry.get_methodology(design_config.methodology)

  # Determine the number of geos.
  geos = sorted(filtered_data['location'].unique())
  n_geos = len(geos)

  # Number of candidates to generate.
  n_designs = design_config.n_candidates
  max_conversions_percent = constraints.max_conversions_percent

  # Identify forced control geos.
  forced_control_mask = np.zeros(n_geos, dtype=bool)
  if constraints.included_control_geos:
    geo_to_idx = {g: i for i, g in enumerate(geos)}
    for g in constraints.included_control_geos:
      if g in geo_to_idx:
        forced_control_mask[geo_to_idx[g]] = True

  # Use the max_conversions_percent as a proxy to determine the number of
  # treated units.
  n_treated = int(n_geos * max_conversions_percent)  # pyrefly: ignore[unsupported-operation]

  # Check availability after forcing controls.
  n_available = n_geos - np.sum(forced_control_mask)
  if n_treated > n_available:
    logging.warning(
        'Requested %d treated units but only %d are '
        'available after excluding forced control geos. Reducing n_treated to '
        '%d.',
        n_treated,
        n_available,
        n_available,
    )
    n_treated = int(n_available)

  if 2 * design_config.cell_count > n_treated:
    raise error_cls(
        'Not enough geos to satisfy minimum treatment geos per cell constraint.'
    )

  # Ensure at least 2 control units.
  if n_geos - n_treated < 2:
    raise error_cls('Not enough geos.')

  # Aggregate conversions per geo.
  geo_conversions = filtered_data.groupby('location')['conversions'].sum()
  # Reindex to ensure order matches 'geos'.
  geo_weights = jnp.array(geo_conversions.reindex(geos).fillna(0).values)

  # Enumerate all masks if there are at most `n_designs` of them.
  cell_sizes = _get_random_cell_sizes(n_treated, design_config.cell_count)
  available_geos = np.flatnonzero(~forced_control_mask)
  n_masks = _count_random_masks(len(available_geos), cell_sizes)
  if n_masks <= n_designs:
    candidates = _enumerate_random_masks(n_geos, available_geos, cell_sizes)
    candidates = candidates[
        _get_valid_random_indices(
            candidates,
            geo_weights,
            design_config,
            constraints,
            selection_train,
            selection_train_spend,
            methodology,
        )
    ]
    if len(candidates) == 0:
      raise error_cls(
          'Could not find enough valid candidates satisfying design constraints'
          ' and/or methodology candidate compatibility criteria. Consider'
          ' relaxing constraints.'
      )
    return candidates

  # Generate candidates in batches until we have enough.
  valid_candidates_list = []
  current_count = 0
  # Limit the number of retries to avoid infinite loops if constraints are too
  # tight.
  max_retries = design_config.max_candidate_generation_retries

  forced_control_mask_jax = jnp.array(forced_control_mask)

  # Split keys for the loop.
  loop_keys = jax.random.split(key, max_retries)

  for i in range(max_retries):
    if current_count >= n_designs:
      break

    # Generate a batch of candidates.
    candidates_batch = _generate_random_masks(
        n_designs,
        n_geos,
        n_treated,
        design_config.cell_count,
        forced_control_mask_jax,
        loop_keys[i],
    )

    valid_batch = candidates_batch[
        _get_valid_random_indices(
            candidates_batch,
            geo_weights,
            design_config,
            constraints,
            selection_train,
            selection_train_spend,
            methodology,
        )
    ]

    if len(valid_batch) > 0:
      valid_candidates_list.append(valid_batch)
      current_count += len(valid_batch)

  return _combine_valid_batches(
      valid_candidates_list, n_designs, error_cls=error_cls
  )
