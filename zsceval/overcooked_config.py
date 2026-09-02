import argparse
import json

from zsceval.config import scientific_notation

OLD_LAYOUTS = [
    "random0",
    "random0_medium",
    "random1",
    "random3",
    "small_corridor",
    "unident_s",
]


def get_overcooked_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--layout_name",
        type=str,
        default="cramped_room",
        help="Name of Submap, 40+ in choice. See /src/data/layouts/.",
    )
    parser.add_argument("--num_agents", type=int, default=1, help="number of players")
    parser.add_argument(
        "--use_timestep_feature",
        action="store_true",
        default=False,
        help="add timestep as a feature",
    )
    parser.add_argument(
        "--use_identity_feature",
        action="store_true",
        default=False,
        help="add id as a feature",
    )
    parser.add_argument(
        "--use_agent_policy_id",
        default=False,
        action="store_true",
        help="Add policy id into share obs, default False",
    )
    parser.add_argument(
        "--initial_reward_shaping_factor",
        type=float,
        default=1.0,
        help="Shaping factor of potential dense reward.",
    )
    parser.add_argument(
        "--reward_shaping_factor",
        type=float,
        default=1.0,
        help="Shaping factor of potential dense reward.",
    )
    parser.add_argument(
        "--reward_shaping_horizon",
        type=scientific_notation,
        default=2.5e6,
        help="Shaping factor of potential dense reward.",
    )
    parser.add_argument(
        "--random_start_prob",
        default=0.0,
        type=float,
        help="Probability to use a random start state, default 0.",
    )
    parser.add_argument("--use_random_terrain_state", default=False, action="store_true")
    parser.add_argument("--use_random_player_pos", default=False, action="store_true")
    parser.add_argument("--overcooked_version", default="old", type=str, choices=["new", "old"])
    parser.add_argument("--random_index", default=False, action="store_true")
    parser.add_argument("--use_hsp", default=False, action="store_true")
    #Shufan: bias and dynamic human perference --
    parser.add_argument("--use_hsp_dynamic",default=False, action="store_true")
    parser.add_argument(
        "--w0_max",
        type=str,
        default="1,1,1,1",
        help="Maximum weight vector of dense reward 0 in overcooked env"
        )
    parser.add_argument(
        "--w0_min",
        type=str,
        default="0,0,0,0",
        help="Minimum weight vector of dense reward 0 in overcooked env"
    )
    parser.add_argument(
        "--w0_list",
        type=json.loads,
        default=None,
        help="List of vaild w value of each subtasks"
    )
    parser.add_argument(
        "--lam0_list",
        type=float,
        nargs= '+',
        default=[0.0],
        help="Unused; lambda is fixed at 0 and is not part of observation or reward"
    )
    parser.add_argument(
        "--gamma_env",
        type=float,
        default=0.8,
        help="discounted factor for environment subtasks"
    )
    parser.add_argument("--continue_sample",default=False, action="store_true")
    #-- Shufan: bias and dynamic human perference
    parser.add_argument("--w0_offset", default=0, type=int)
    parser.add_argument(
        "--w0",
        type=str,
        default="1,1,1,1",
        help="Weight vector of dense reward 0 in overcooked env.",
    )
    parser.add_argument(
        "--w1",
        type=str,
        default="1,1,1,1",
        help="Weight vector of dense reward 1 in overcooked env.",
    )
    
    parser.add_argument("--num_initial_state", type=int, default=5)
    parser.add_argument("--replay_return_threshold", type=float, default=0.75)
    
    # Shufan: Stratified sampling arguments
    parser.add_argument(
        "--use_stratified_sampling",
        action="store_true",
        default=False,
        help="Use stratified sampling for meta-adaptive training"
    )
    parser.add_argument(
        "--sampling_stratum",
        type=str,
        default="baseline",
        choices=["baseline", "rule", "chao", "mixed"],
        help="Which stratum to use for sampling (baseline, rule, chao, or mixed)"
    )
    parser.add_argument(
        "--stratum_weights",
        type=str,
        default=None,
        help="Weights for mixed sampling, e.g., 'baseline:0.3,rule:0.3,chao:0.4'"
    )
    parser.add_argument(
        "--n_active_dims",
        type=int,
        default=2,
        choices=[2, 3],
        help="Number of active dimensions for edge/mix sampling (2 or 3)"
    )
    parser.add_argument(
        "--sampling_stage_strategy",
        type=str,
        default=None,
        help="Stage-based sampling strategy, e.g., '0-0.3:baseline,0.3-0.7:rule,0.7-1.0:chao'"
    )
    # Multi-head meta-policy: head-conditioned w0 sampling + 4 expert heads (Chopper, Server, Plater, Generalist)
    parser.add_argument(
        "--use_meta_multi_head",
        action="store_true",
        default=False,
        help="Sample (w0, lam0, head_id) per env; add head_id to dict obs; each head gets role-specific w0"
    )
    parser.add_argument(
        "--use_meta_policy_multi_head",
        action="store_true",
        default=False,
        help="Meta-policy network has 4 heads; route by head_id so only that head + backbone are used per sample"
    )
    parser.add_argument(
        "--use_meta_multi_head_selfplay",
        action="store_true",
        default=False,
        help="Shared-weight self-play: both agents use same multi-head policy; sample (head_agent0, head_agent1) per episode, e.g. (0,1),(2,0),(3,3)"
    )
    parser.add_argument(
        "--use_adaptive_s2_multi_head_meta",
        action="store_true",
        default=False,
        help="S2 adaptive training with multi-head meta: sample head then w per episode; agent1 (adaptive) gets head-3 reward and critic sees (grid, w, head_id)"
    )
    parser.add_argument(
        "--adaptive_partner_head3_only",
        action="store_true",
        default=False,
        help="Ablation: during adaptive training, partner is always head 3 (no heads 0,1,2). Default: sample from all heads."
    )
    parser.add_argument(
        "--adaptive_head_weights",
        type=str,
        default=None,
        help=(
            "Optional non-uniform head sampling weights for adaptive S2 multi-head meta training. "
            "Format: 'w0,w1,w2,w3' (e.g. '0.1,0.2,0.3,0.4'). "
            "If set, overrides uniform sampling; if --adaptive_partner_head3_only is set, head3-only still wins."
        ),
    )
    parser.add_argument(
        "--adaptive_obs_identity_plane",
        default=False,
        action="store_true",
        help=(
            "Training (separated runner): append one identity channel to adaptive (agent1) Box grid obs. "
            "Population eval: pass this when the checkpoint was trained with that plane so EvalPolicy pads "
            "env obs to match the actor (symmetric / no-identity runs leave this off)."
        ),
    )
    # Shufan: Stratified sampling arguments
    return parser
