"""Shared finite-contributor reducers for temporal image aggregation.

The selected inventory defines the nominal contributor count. A sum is missing
unless every selected source contributes; it never estimates unobserved counts.
"""
from dataclasses import dataclass
import warnings

import numpy as np

from .ob_support import first_control, footprint_state, ob_masks, target_area


@dataclass(frozen=True)
class ReductionResult:
    values: np.ndarray
    nominal_count: int
    valid_count: np.ndarray
    imputed_count: np.ndarray


COUNT_KINDS = {'reconstructed_counts', 'normalized_counts'}


def validate_reducer(method, quantity_kind=None, *, strict_quantity=False):
    method = str(method).lower()
    if method not in {'mean', 'median', 'sum'}:
        raise ValueError('Merge method must be mean, median or sum.')
    if strict_quantity and method == 'sum' and quantity_kind not in COUNT_KINDS:
        raise ValueError('QUANTITY_REDUCER_INCOMPATIBLE: temporal sum requires declared reconstructed_counts or normalized_counts.')
    return method


def reduce_stack(images, method='mean', *, eligible=None, imputed=None,
                 quantity_kind=None, strict_quantity=False, nominal_count=None):
    """Return values and support counts, reducing the first (source) axis."""
    method = validate_reducer(method, quantity_kind, strict_quantity=strict_quantity)
    stack = np.asarray(images, dtype=float)
    if stack.ndim < 1 or not len(stack):
        raise ValueError('At least one selected contributor is required.')
    nominal_count = len(stack) if nominal_count is None else int(nominal_count)
    if nominal_count < len(stack):
        raise ValueError('Nominal contributors cannot be fewer than observed sources.')
    supported = np.isfinite(stack)
    if eligible is not None:
        states = np.asarray(eligible, dtype=bool)
        if states.shape != stack.shape:
            raise ValueError('Eligibility masks must align with the contributor stack.')
        supported &= states
    imputed_mask = np.zeros(stack.shape, dtype=bool) if imputed is None else np.asarray(imputed, dtype=bool)
    if imputed_mask.shape != stack.shape:
        raise ValueError('Imputed masks must align with the contributor stack.')
    valid_count = supported.sum(axis=0)
    imputed_count = (supported & imputed_mask).sum(axis=0)
    selected = np.where(supported, stack, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # Missingness is explicit below.
        if method == 'mean':
            values = np.nanmean(selected, axis=0)
        elif method == 'median':
            values = np.nanmedian(selected, axis=0)
        else:
            values = np.sum(np.where(supported, stack, 0.), axis=0)
    required = valid_count == nominal_count if method == 'sum' else valid_count > 0
    values = np.where(required, values, np.nan)
    return ReductionResult(values, nominal_count, valid_count, imputed_count)


def pixel_support(image, state=None, *, include_imputed=True, include_ob_extrapolated=True):
    """Return eligible, imputed, masked and invalid masks for a saved frame.

    States may be string arrays or dictionaries of boolean masks. Finite data
    never override an invalid state. Without states, finite pixels are valid.
    """
    array = np.asarray(image, dtype=float)
    imputed = np.zeros(array.shape, bool)
    masked = np.zeros(array.shape, bool)
    invalid = ~np.isfinite(array)
    if state is not None:
        if isinstance(state, dict):
            for name, target in (('imputed', imputed), ('masked_out', masked), ('invalid', invalid)):
                if name in state:
                    values = np.asarray(state[name], dtype=bool)
                    if values.shape != array.shape:
                        raise ValueError(f'{name} mask must match the image shape.')
                    target |= values
        else:
            values = np.asarray(state).astype(str)
            if values.shape != array.shape:
                raise ValueError('Pixel states must match the image shape.')
            imputed |= np.char.startswith(values, 'imputed')
            masked |= values == 'masked_out'
            invalid |= np.char.startswith(values, 'invalid')
            known = np.char.startswith(values, 'imputed') | np.char.startswith(values, 'invalid') | (values == 'valid') | masked
            if not known.all():
                raise ValueError('Unknown pixel state; expected valid, imputed, invalid or masked_out.')
    footprint = ob_masks(state, array.shape)
    eligible_basis = True
    if footprint is not None:
        measured, estimated = footprint['ob_measured'], footprint['ob_extrapolated']
        invalid |= ~(measured | estimated)
        eligible_basis = measured | estimated if include_ob_extrapolated else measured
    eligible = ~invalid & ~masked & (include_imputed | ~imputed) & eligible_basis
    return eligible, imputed, masked, invalid


def area_support(image, state=None):
    """Native geometric area and incomplete scientific support after binning."""
    shape = np.shape(image)
    fraction = np.ones(shape, float)
    incomplete = np.zeros(shape, bool)
    if isinstance(state, dict):
        if 'spatial_area_fraction' in state:
            fraction = np.asarray(state['spatial_area_fraction'], dtype=float)
            if fraction.shape != shape or not np.isfinite(fraction).all() or np.any((fraction < 0) | (fraction > 1)):
                raise ValueError('Spatial area fractions must match the image and lie in [0,1].')
        if 'incomplete_area_support' in state:
            incomplete = np.asarray(state['incomplete_area_support'], dtype=bool)
            if incomplete.shape != shape:
                raise ValueError('Incomplete area-support mask must match the image.')
    _, _, masked, _ = pixel_support(image, state)
    return np.where(masked, 0., fraction), incomplete


def aggregate_frames(images, states, method='mean', *, quantity_kind=None, strict_quantity=True, nominal_count=None):
    """Reduce selected images while propagating scientific and geometric states."""
    supported, imputed, masks, area_fractions, incomplete = [], [], [], [], []
    for image, state in zip(images, states):
        eligible, imp, mask, _ = pixel_support(image, state)
        area, partial = area_support(image, state)
        supported.append(eligible); imputed.append(imp); masks.append(mask)
        area_fractions.append(area); incomplete.append(partial)
    areas = np.asarray(area_fractions)
    if np.any(np.ptp(areas, axis=0) > 1e-12):
        raise ValueError('GEOMETRIC_MASK_MISMATCH: selected temporal frames must represent the same geometric pixel areas.')
    result = reduce_stack(images, method, eligible=supported, imputed=imputed,
        quantity_kind=quantity_kind, strict_quantity=strict_quantity, nominal_count=nominal_count)
    masked = np.all(masks, axis=0)
    output_state = {'invalid':~np.isfinite(result.values) & ~masked,
        'imputed':(result.imputed_count > 0) & np.isfinite(result.values), 'masked_out':masked,
        'spatial_area_fraction':areas[0], 'incomplete_area_support':np.any(incomplete,axis=0)}
    detail_names={key for state in states if isinstance(state,dict) for key in state if key.startswith(('reason_','imputed_'))}
    for name in detail_names:
        output_state[name]=np.any([np.asarray(state.get(name,np.zeros(np.shape(images[0]),bool))) if isinstance(state,dict) else np.zeros(np.shape(images[0]),bool) for state in states],axis=0)
    shapes = np.shape(images[0])
    footprints = [ob_masks(state, shapes) for state in states]
    if any(mask is not None for mask in footprints):
        template = next((state, mask) for state, mask in zip(states, footprints) if mask is not None)
        target = target_area(*template)
        first_values, first_imputed, estimated, unchecked = [], [], [], []
        for image, state, mask, valid, geometric_mask in zip(images, states, footprints, supported, masks):
            if mask is None:
                if valid.any():
                    raise ValueError('OB_FOOTPRINT_SUPPORT_MIXED: cannot pool footprint and unclassified contributors.')
                first_values.append(np.full(shapes, np.nan))
                first_imputed.append(np.zeros(shapes, bool))
                estimated.append(np.zeros(shapes, bool))
                unchecked.append(np.zeros(shapes, bool))
            else:
                if not np.array_equal(target_area(state, mask), target):
                    raise ValueError('OB_FOOTPRINT_TARGET_MISMATCH: aggregated frames require the same target geometry.')
                control, generic_imputation = first_control(image, state, mask)
                first_values.append(np.where(geometric_mask, np.nan, control))
                first_imputed.append(generic_imputation)
                estimated.append(valid & mask['ob_extrapolated'])
                unchecked.append(estimated[-1] & ~mask['ob_externally_checked'])
        control = reduce_stack(first_values, method, imputed=first_imputed, nominal_count=nominal_count)
        finite = np.isfinite(result.values)
        estimated = np.any(estimated, axis=0) & finite
        output_state.update(footprint_state(target, control.values, control.imputed_count > 0,
                                            finite & ~estimated, estimated, externally_checked=~np.any(unchecked, axis=0)))
    return result, output_state


def spatial_average(image, state, factor, contributor_counts=None):
    """Average native blocks and retain their measured geometry/support.

    Finite block means remain available with partial-support warnings. Area
    integrals remain missing if any unmasked native support was invalid.
    """
    factor = int(factor)
    array = np.asarray(image, dtype=float)
    height, width = array.shape
    height, width = height-height%factor, width-width%factor
    if height < factor or width < factor:
        raise ValueError('Spatial factor is larger than the image shape.')
    shape = (height//factor, factor, width//factor, factor)
    block = lambda values: np.asarray(values)[:height,:width].reshape(shape)
    eligible, imputed, masked, invalid = pixel_support(array, state)
    fraction, incomplete = area_support(array, state)
    weights = np.where(eligible, fraction, 0.)
    total_weight = block(weights).sum(axis=(1,3))
    numerator = block(np.where(eligible,array,0.)*weights).sum(axis=(1,3))
    values = np.divide(numerator,total_weight,out=np.full(total_weight.shape,np.nan),where=total_weight>0)
    area_fraction = block(fraction).sum(axis=(1,3))/(factor*factor)
    output_masked = area_fraction == 0
    output_state = {'invalid':~np.isfinite(values) & ~output_masked,
        'imputed':block(eligible & imputed).any(axis=(1,3)), 'masked_out':output_masked,
        'spatial_area_fraction':area_fraction,
        'incomplete_area_support':block((invalid & ~masked) | incomplete).any(axis=(1,3))}
    if isinstance(state,dict):
        for name,value in state.items():
            if name.startswith(('reason_','imputed_')):
                output_state[name]=block(value).any(axis=(1,3))
    footprint = ob_masks(state, array.shape)
    if footprint is not None:
        # A stored pixel represents one spatial class. Mask blocks spanning
        # classes, an excluded detector pixel, or unrecovered support.
        axes = (1, 3)
        target = block(target_area(state, footprint)).mean(axis=axes)
        measured = block(eligible & footprint['ob_measured']).all(axis=axes)
        estimated = block(eligible & footprint['ob_extrapolated']).all(axis=axes)
        values[~(measured | estimated)] = np.nan
        output_state['invalid'] = ~np.isfinite(values) & ~output_masked
        output_state['imputed'] &= np.isfinite(values)
        first, first_imputed = first_control(array, state, footprint)
        first = np.where(masked, np.nan, first)
        first_values = block(first).mean(axis=axes)
        output_state.update(footprint_state(target, first_values, block(first_imputed).any(axis=axes),
                                            measured, estimated,
                                            externally_checked=block(footprint['ob_externally_checked']).all(axis=axes)))
    counts = contributor_counts or {'nominal_count':1,'valid_count':eligible.astype(int),'imputed_count':(eligible&imputed).astype(int)}
    output_counts = {'nominal_count':int(counts['nominal_count'])*factor*factor,
        'valid_count':block(counts['valid_count']).sum(axis=(1,3)),
        'imputed_count':block(counts['imputed_count']).sum(axis=(1,3)),
        'axes':'selected temporal sources and represented native pixels'}
    return values, output_state, output_counts
