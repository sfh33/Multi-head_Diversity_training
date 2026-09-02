"""
Multi-head w0 sampling for meta-policy training (Overcooked old layout convention).

Each head has a fixed role; we sample a head then sample w0 from that head's ranges.
Returns (w0, lam0, head_id) so the policy can route to the correct expert head.

- Head 0: The Chopper (切菜专家)
- Head 1: The Server (上菜专家)
- Head 2: The Plater (盘子经理)
- Head 3: The Generalist

w0[-1] (sparse reward weight) is sampled discretely from SPARSE_VALUES.
w0[12] (STAY) and w0[13] (MOVEMENT) are sampled discretely from STAY_VALUES and MOVEMENT_VALUES.
"""

import numpy as np

W0_DIM_OLD = 18
SPARSE_VALUES = (0.1, 1.0)
# Discrete options for w0[12] STAY and w0[13] MOVEMENT (like SPARSE_VALUES)
STAY_VALUES = (-0.1, 0.0, 0.1)
MOVEMENT_VALUES = (-0.1, 0.0, 0.1)
NUM_HEADS = 4


def _sample_one_head(head_spec, w0_dim, rng, lam0_list=None):
    """Sample one w0 from a head spec. Lambda is unused and always 0.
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
            w0[i] = float(rng.choice(STAY_VALUES))
        elif i == 13:
            w0[i] = float(rng.choice(MOVEMENT_VALUES))
        elif i < len(ranges) and ranges[i] is not None:
            r = ranges[i]
            if len(r) == 2:
                lo, hi = r
                w0[i] = float(rng.uniform(lo, hi))
            else:
                # discrete: e.g. (-20, 0, 10) -> sample one of -20, 0, 10
                w0[i] = float(rng.choice(r))
    return w0, 0.0


def _old_head_specs():
    """Head specs for Bothway Coordination with random spawn positions."""
    # 索引含义: 4(拿洋葱), 10(放锅里), 6(拿盘子), 9(盛汤), 11(上菜)

    # === Head 0: 激进流水线 (The Aggressive Pipeliner) ===
    # 逻辑：眼中只有“推进进度”。无论在哪边，都要做最核心的终结动作。
    # - 在右边：疯狂把洋葱扔进锅里（不管吧台上有没有多余的洋葱）。
    # - 在左边：疯狂上菜（一旦有装好汤的盘子，立刻端走）。
    head0 = {"ranges": [None] * W0_DIM_OLD, "fixed": {}}
    head0["ranges"][10] = (2.0, 5.0)  # 右侧发力点：放锅里 (高分)
    head0["ranges"][11] = (15.0, 20.0)  # 左侧发力点：上菜 (极高分)
    # 约束：为了防止它沉迷基础搬运，对拿洋葱(4)和拿盘子(6)保持中立或微弱正分，确保它不会挂机。
    head0["fixed"][6] = 1.0    # 左侧发力点：拿盘子 (高分)
    head0["fixed"][4] = 1.0

    # === Head 1: 极度备菜狂 / 吧台破坏者 (The Counter Clutterer) ===
    # 逻辑：极其喜欢“拿取基础物资”，这是为了给 Meta-policy 制造“环境拥堵”的压力测试。
    # - 在右边：疯狂拿洋葱，把中间吧台堆满，但不爱往锅里放。
    # - 在左边：疯狂拿空盘子，把中间吧台铺满。
    head1 = {"ranges": [None] * W0_DIM_OLD, "fixed": {}}
    head1["ranges"][4] = (2.0, 5.0)    # 右侧发力点：拿洋葱 (高分)
    head1["ranges"][6] = (2.0, 5.0)    # 左侧发力点：拿盘子 (高分)
    # 约束：略微惩罚最终动作，逼迫它把烂摊子留给 Meta-policy 队友。
    head1["ranges"][10] = (-2.0 ,0.0, 2.0 )         # 不爱煮汤
    # head1["fixed"][11] = -2.0           # 不爱上菜

    # === Head 2: 咽喉控制者 (The Bottleneck Monopolizer) ===
    # 逻辑：痴迷于“汤”这个中间形态，这是协作的最关键卡点。
    # - 在右边：一定要自己亲自把洋葱放进锅里（启动汤）。
    # - 在左边：一定要自己亲自用盘子去盛汤（终结汤）。
    head2 = {"ranges": [None] * W0_DIM_OLD, "fixed": {}}
    head2["fixed"][10] = 12.0           # 右侧发力点：放锅里 
    head2["fixed"][9] = 15.0            # 左侧发力点：盛汤 (关键!)
    # 不设负分，依靠高额的正分引导它在两侧都极度活跃于中间环节。
    head2["ranges"][6] = (-2.0 ,0.0, 2.0 ) 

    # === Head 3: 兜底通用策略 (The Generalist) ===
    # 逻辑：无任何人为干预，纯粹依靠环境的稀疏得分。
    head3 = {"ranges": [None] * W0_DIM_OLD, "fixed": {}}

    return [head0, head1, head2, head3]



SELFPLAY_HEAD_PAIRS = [
# 镜像对局：测试极端流派在双倍叠加时的全局得分能力
# (0, 0), # 双方都在疯狂备菜，看会不会因为满地洋葱而崩溃
# (1, 1), # 双方都在死守空锅等汤，看分数上限会有多低
# 异步对局：制造左右两侧完全不同的上菜节奏（微观多样性）
(0, 1), (1, 0), # 左边疯狂煮，右边慢吞吞等。这会让全局得分的频率变得极不规律
# 中庸兜底：确保模型依然能见到正常人类的通关方式
(1, 2), (2, 1), # 两个时间管理大师的完美配合
(0, 3), (3,0),# 纯粹的环境 baseline
# 混合训练：用黄牛/白板去适应极端节奏
(3, 2), (2, 3),
(1, 3), (3, 1)
]

def sample_w0_lam0_multi_head(
    num_groups,
    w0_dim=18,
    lam0_list=None,
    seed=None,
    head_weights=None,
):
    """
    Sample (w0, lam0, head_id) for meta-policy multi-head training.

    Returns:
        List of (w0, lam0, head_id) tuples; head_id in {0,1,2,3}.
    """
    if lam0_list is None:
        lam0_list = [0.0]
    lam0_list = list(lam0_list)
    rng = np.random.default_rng(seed)
    specs = _old_head_specs()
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
):
    """
    Shared-weight self-play: 双方用同一 multi-head 策略，每局为 agent0/agent1 分配不同 head。
    w0_agent0 按 agent0 的 head 采样，w0_agent1 按 agent1 的 head 采样。
    Head 3 (Generalist) 时该 agent 的 reward 用 w1，即 shaped = sparse + factor*dense。
    Multi-head meta-policy 训练时忽略 lambda，固定为 0（不做 pot 进度动态调权）。

    Returns:
        List of (w0_agent0, w0_agent1, lam0, head_agent0, head_agent1) tuples; lam0=0.
    """
    rng = np.random.default_rng(seed)
    specs = _old_head_specs()
    pairs = head_pairs if head_pairs is not None else SELFPLAY_HEAD_PAIRS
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
    specs = _old_head_specs()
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
    specs = _old_head_specs()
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
