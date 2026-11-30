"""
Multi-head w0 sampling for meta-policy training (Overcooked old layout convention).

Pass layout_name to select the reward preferences for that layout.
Each head has a fixed role; we sample a head then sample w0 from that head's ranges.
Returns (w0, lam0, head_id) so the policy can route to the correct expert head.

For specialist heads, w0[-1] is sampled from SPARSE_VALUES.
With a named layout, Head 3 uses fixed w1 = [0, ..., 0, 1].
w0[12] (STAY) and w0[13] (MOVEMENT) are sampled discretely from STAY_VALUES and MOVEMENT_VALUES.
"""

import numpy as np

W0_DIM_OLD = 18
SPARSE_VALUES = (0.1, 1.0)
# Discrete options for w0[12] STAY and w0[13] MOVEMENT (like SPARSE_VALUES)
STAY_VALUES = (-0.1, 0.0, 0.1)
MOVEMENT_VALUES = (-0.1, 0.0, 0.1)
NUM_HEADS = 4


def _sample_one_head(head_spec, w0_dim, rng, lam0_list):
    """Sample one w0 and lam0 from a head spec.
    For ranges[i]: if tuple of length 2 -> uniform(lo, hi); if length >= 3 -> discrete choice from those values.
    """
    w0 = np.zeros(w0_dim, dtype=np.float32)
    ranges = head_spec.get("ranges", [])
    fixed = head_spec.get("fixed", {})
    for i in range(w0_dim):
        if i in fixed:
            w0[i] = float(fixed[i])
        elif i == w0_dim - 1:
            w0[i] = float(rng.choice(SPARSE_VALUES))
        elif i == 12:
            w0[i] = float(rng.choice(head_spec.get("stay_values", STAY_VALUES)))
        elif i == 13:
            w0[i] = float(rng.choice(head_spec.get("movement_values", MOVEMENT_VALUES)))
        elif i < len(ranges) and ranges[i] is not None:
            r = ranges[i]
            if len(r) == 2:
                lo, hi = r
                w0[i] = float(rng.uniform(lo, hi))
            else:
                # discrete: e.g. (-20, 0, 10) -> sample one of -20, 0, 10
                w0[i] = float(rng.choice(r))
    lam0 = float(rng.choice(lam0_list)) if lam0_list else 0.0
    return w0, lam0


def _legacy_head_specs():
    """Head specs for Bothway Coordination"""
    head0 = {"ranges": [None] * W0_DIM_OLD, "fixed": {}}
    head0["ranges"][10] = (2.0, 5.0)
    head0["ranges"][11] = (15.0, 20.0)
    head0["fixed"][6] = 1.0
    head0["fixed"][4] = 1.0

  
    head1 = {"ranges": [None] * W0_DIM_OLD, "fixed": {}}
    head1["ranges"][4] = (2.0, 5.0)
    head1["ranges"][6] = (2.0, 5.0)
    head1["ranges"][10] = (-2.0 ,0.0, 2.0 )

    head2 = {"ranges": [None] * W0_DIM_OLD, "fixed": {}}
    head2["fixed"][10] = 12.0
    head2["fixed"][9] = 15.0
    head2["ranges"][6] = (-2.0 ,0.0, 2.0 ) 

    head3 = {"ranges": [None] * W0_DIM_OLD, "fixed": {}}

    return [head0, head1, head2, head3]



SELFPLAY_HEAD_PAIRS = [
(0, 1), (1, 0), 
(1, 2), (2, 1), 
(0, 3), (3,0),
(3, 2), (2, 3),
(1, 3), (3, 1)
]

# Layout-specific reward preferences. Two values mean uniform sampling;
# three or more values mean a discrete choice. Unspecified entries are zero.
_LAYOUT_HEAD_RULES = {
    "random1": (
        ({4: (3.0, 5.0), 6: (-5, 0, 2), 11: (-5, 0, 10)}, {10: 15.0}),
        ({6: (3.0, 5.0), 11: (20.0, 30.0), 4: (-5, 0, 10)}, {9: 15.0}),
        ({6: (3.0, 5.0), 11: (5.0, 10.0), 4: (-5, 0, 10)}, {9: 20.0}),
    ),
    "random0": (
        ({4: (1.0, 3.0)}, {10: 15.0}),
        ({6: (1.0, 3.0), 9: (5.0, 10.0)}, {}),
        ({4: (2.0, 5.0), 6: (2.0, 5.0), 11: (15.0, 20.0)}, {9: 10.0}),
    ),
    "unident_s": (
        ({4: (2.0, 5.0), 6: (0.5, 1.0)}, {10: 15.0}),
        ({4: (0.5, 1.0), 6: (2.0, 5.0), 9: (5.0, 10.0), 11: (15.0, 20.0)}, {}),
        ({4: (2.0, 3.0), 6: (2.0, 3.0), 10: (5.0, 8.0), 9: (5.0, 8.0)}, {}),
    ),
}
_LAYOUT_HEAD_RULES["random3"] = _LAYOUT_HEAD_RULES["random1"]
SUPPORTED_LAYOUTS = ("random0", "random0_medium", "random1", "random3", "small_corridor", "unident_s")
_LAYOUT_HEAD_PAIRS = {
    # Preserve the repeated (2, 0) in the supplied configuration: it has twice
    # the probability of the other pairs.
    "random0": [(0, 2), (2, 0), (1, 2), (2, 0), (0, 3), (3, 0), (1, 3), (3, 1), (3, 3)],
    "unident_s": [(0, 0), (1, 1), (0, 1), (1, 0), (2, 2), (3, 3), (0, 2), (2, 0), (1, 3), (3, 1)],
}


def _old_head_specs(layout_name=None):
    """Return layout rules; None preserves the legacy sampler API.

    random0_medium uses the former default rules. No small_corridor rules were
    supplied, so it also retains those rules. Other named layouts must be known.
    Head 3 uses the fixed w1 baseline (sparse weight 1); dense reward shaping is
    still applied separately by the environment.
    """
    if layout_name is None:
        return _legacy_head_specs()
    if layout_name not in SUPPORTED_LAYOUTS:
        raise ValueError(f"Unsupported multi-head layout {layout_name!r}; expected one of {SUPPORTED_LAYOUTS}")
    if layout_name in _LAYOUT_HEAD_RULES:
        specs = []
        for ranges, fixed in _LAYOUT_HEAD_RULES[layout_name]:
            spec = {"ranges": [None] * W0_DIM_OLD, "fixed": dict(fixed)}
            for index, values in ranges.items():
                spec["ranges"][index] = values
            specs.append(spec)
        specs.append({"ranges": [None] * W0_DIM_OLD, "fixed": {}})
    else:
        specs = _legacy_head_specs()
    for spec in specs:
        spec["stay_values"] = (-0.1, 0.0) if layout_name == "random1" else STAY_VALUES
        spec["movement_values"] = (0.0, 0.1) if layout_name == "random1" else MOVEMENT_VALUES
    specs[3]["fixed"] = {i: 0.0 for i in range(W0_DIM_OLD)}
    specs[3]["fixed"][W0_DIM_OLD - 1] = 1.0
    return specs


def _sampling_specs(layout_name, w0_dim):
    if layout_name is not None and w0_dim != W0_DIM_OLD:
        raise ValueError(f"Layout {layout_name!r} requires {W0_DIM_OLD}-dimensional weights, got {w0_dim}")
    return _old_head_specs(layout_name)


def get_generalist_weights(layout_name):
    """Fixed w1 for Head 3 and the S2 adaptive agent, selected by layout."""
    spec = _old_head_specs(layout_name)[3]
    # Legacy callers have no layout-specific fixed Generalist specification.
    return np.array([spec.get("fixed", {}).get(i, float(i == W0_DIM_OLD - 1))
                     for i in range(W0_DIM_OLD)], dtype=np.float32)


def get_layout_weight_bounds(layout_name):
    """Observation bounds covering every sampled head and the w1 baseline."""
    lower, upper = [], []
    for spec in _old_head_specs(layout_name):
        lo, hi = np.zeros(W0_DIM_OLD), np.zeros(W0_DIM_OLD)
        for i in range(W0_DIM_OLD):
            if i in spec["fixed"]:
                values = (spec["fixed"][i],)
            elif i == W0_DIM_OLD - 1:
                values = SPARSE_VALUES
            elif i == 12:
                values = spec.get("stay_values", STAY_VALUES)
            elif i == 13:
                values = spec.get("movement_values", MOVEMENT_VALUES)
            else:
                values = spec["ranges"][i] or (0.0,)
            lo[i], hi[i] = min(values), max(values)
        lower.append(lo)
        upper.append(hi)
    return np.min(lower, axis=0).astype(np.float32), np.max(upper, axis=0).astype(np.float32)


def sample_w0_lam0_multi_head(
    num_groups,
    w0_dim=18,
    lam0_list=None,
    seed=None,
    head_weights=None,
    layout_name=None,
):
    """
    Sample (w0, lam0, head_id) for meta-policy multi-head training.

    Returns:
        List of (w0, lam0, head_id) tuples; head_id in {0,1,2,3}.
    """
    if lam0_list is None:
        lam0_list = [0.0, 3.0]
    lam0_list = list(lam0_list)
    rng = np.random.default_rng(seed)
    specs = _sampling_specs(layout_name, w0_dim)
    head_weights = np.asarray(head_weights if head_weights is not None else [1.0] * NUM_HEADS, dtype=np.float64)
    head_weights = head_weights / head_weights.sum()
    params = []
    for _ in range(num_groups):
        head_id = int(rng.choice(NUM_HEADS, p=head_weights))
        w0, lam0 = _sample_one_head(specs[head_id], w0_dim, rng, lam0_list)
        params.append((w0, lam0, head_id))
    return params


def sample_w0_lam0_multi_head_selfplay(
    num_groups,
    w0_dim=18,
    lam0_list=None,
    seed=None,
    head_pairs=None,
    layout_name=None,
):
    """
    Returns:
        List of (w0_agent0, w0_agent1, lam0, head_agent0, head_agent1) tuples; lam0=0.
    """
    rng = np.random.default_rng(seed)
    specs = _sampling_specs(layout_name, w0_dim)
    pairs = head_pairs if head_pairs is not None else _LAYOUT_HEAD_PAIRS.get(layout_name, SELFPLAY_HEAD_PAIRS)
    lam0 = 0.0  # ignore lambda in multi-head meta-policy training
    params = []
    for _ in range(num_groups):
        h0, h1 = pairs[int(rng.integers(0, len(pairs)))]
        w0_agent0, _ = _sample_one_head(specs[h0], w0_dim, rng, [0.0])  # lam0_list unused
        w0_agent1, _ = _sample_one_head(specs[h1], w0_dim, rng, [0.0])
        params.append((w0_agent0, w0_agent1, lam0, int(h0), int(h1)))
    return params


def sample_head_then_w_for_test(
    num_groups,
    w0_dim=18,
    seed=None,
    head_ids=None,
    layout_name=None,
):
    """
    For testing HSP adaptive policy with multi-head: first sample which head to test,
    then sample the related w from that head's spec. Same head and same w for both
    agents (self-play with one head).

    Returns:
        List of (w0_agent0, w0_agent1, lam0, head_agent0, head_agent1) with
        head_agent0 == head_agent1 and w0_agent0 == w0_agent1, for use with
        env reset_hsp_dynamic_parameters / apply_hsp_dynamic_params (5-tuple).
        lam0 is always 0.
    """
    rng = np.random.default_rng(seed)
    specs = _sampling_specs(layout_name, w0_dim)
    if head_ids is None:
        head_ids = list(range(NUM_HEADS))
    head_ids = list(head_ids)
    lam0 = 0.0
    params = []
    for _ in range(num_groups):
        h = int(rng.choice(head_ids))
        w0, _ = _sample_one_head(specs[h], w0_dim, rng, [0.0])
        # Same head and same w for both agents (test one head at a time)
        params.append((np.array(w0, dtype=np.float32), np.array(w0, dtype=np.float32), lam0, h, h))
    return params


def sample_head_then_w_for_adaptive_training(
    num_groups,
    w0_dim=18,
    lam0_list=None,
    seed=None,
    head_weights=None,
    layout_name=None,
):
    """
    For S2 adaptive training with multi-head meta: first sample a head, then sample
    the related w from that head's spec. Used for agent 0 (multi-head meta); agent 1
    (adaptive) only sees grid and gets head-3 style reward.

    Returns:
        List of (w0_agent0, w0_agent1, lam0, head_agent0, head_agent1) with
        head_agent0 == head_agent1 and w0_agent0 == w0_agent1 (same head and w for
        the partner meta-policy). lam0 is 0 (multi-head meta convention).
    """
    if lam0_list is None:
        lam0_list = [0.0]
    lam0_list = list(lam0_list)
    rng = np.random.default_rng(seed)
    specs = _sampling_specs(layout_name, w0_dim)
    head_weights = np.asarray(head_weights if head_weights is not None else [1.0] * NUM_HEADS, dtype=np.float64)
    head_weights = head_weights / head_weights.sum()
    params = []
    for _ in range(num_groups):
        head_id = int(rng.choice(NUM_HEADS, p=head_weights))
        w0, lam0 = _sample_one_head(specs[head_id], w0_dim, rng, lam0_list)
        lam0 = 0.0  # multi-head meta training convention
        w0 = np.array(w0, dtype=np.float32)
        params.append((w0, np.copy(w0), lam0, head_id, head_id))
    return params

