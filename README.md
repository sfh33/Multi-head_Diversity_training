# Multi-head meta-policy for zero-shot coordination

This repository is the official implementation of [Multi-head meta-policy for zero-shot coordination].

Our code is based on the ZSC algorithm implementation of ZSC-EVAL codebase, which is available at [ZSC-EVAL](https://github.com/sjtu-marl/ZSC-Eval/tree/master).

## Installation

To install requirements:
```shell
conda env create -f environment.yml
```

## Train MHD
To train the MHD, please follow the guide below:

First, replace `"your wandb name"` with your wandb username for convenience experiments management.

**Stage 1**

1. train multi-head meta-policy
```shell
cd overcooked
bash shell/train_multi_head_meta.sh {layout}
```
2. extract models
```shell
bash shell/export_s1_meta_policy.sh {layout}
```
**Stage 2**
1.train collaborative agents
```shell
bash shell/train_adaptive_multi_head_meta.sh {layout}
```

## Human Experiment Data

We conduct a human-AI coordination experiment based on Overcooked environment. The trajectories data can be found on [data](https://huggingface.co/datasets/Sh5fah/MHD_human_exp/tree/main).

The dataset keeps the same format as the human-human interaction data offered by [Overcooked-ai](https://github.com/HumanCompatibleAI/overcooked_ai). Trajectories are stored as a pandas `DataFrame` pickle: **one row is one joint timestep** of a human–AI episode. Convert from Flask JSON with:

```shell
python zsceval/human_exp/json_trajs_to_hh2019.py --curated
```

Curated pickle: `zsceval/human_exp/data/human_exp_hh2019_curated.pickle` (Player IDs 1–55 except 4/9/29, plus named participants 56–63; SP partners dropped).

| Column | What it records |
|---|---|
| `trial_id` | Integer episode index after conversion (one id per JSON game). |
| `layout_name` | Web / JS layout name (`coordination_ring`, `asymmetric_advantages`, `random0`, …). |
| `layout_py` | Python layout name used in this repo (`random1`, `unident_s`, `random0`, …). |
| `cur_gameloop` | Timestep index inside the episode, starting at 0. |
| `player_0_id` | Integer id of the agent in slot 0. Human: 1–63 as below. AI: negative hash of the checkpoint. |
| `player_1_id` | Integer id of the agent in slot 1 (same encoding as `player_0_id`). |
| `player_0_is_human` | `True` if slot 0 is the human player. |
| `player_1_is_human` | `True` if slot 1 is the human player. |
| `state` | JSON string of the Overcooked state **before** this step’s actions (both chefs, held objects, pots / items). |
| `joint_action` | JSON string of the two simultaneous actions, e.g. `[[0, -1], "INTERACT"]` (N/S/E/W/`[0,0]`/INTERACT). |
| `reward` | Sparse team reward for this step: **5** if a soup is delivered, else 0. |
| `score` | Cumulative web score up to this step (20 points per soup on the UI). |
| `score_total` | Episode total web score (same 20-per-soup scale). |
| `time_elapsed` | Step counter (equal to `cur_gameloop` in our export). |
| `button_press` | 1 if the human’s action this step is not STAY, else 0. |
| `button_press_total` | Cumulative `button_press` from the start of the episode through this step. |
| `timesteps_since_interact` | Steps since the human last took INTERACT. |
| `traj_id` | Original Flask trajectory id (filename / timestamp, includes `human=0` or `human=1`). |
| `player_name` | Original Player ID from the before-game form (e.g. `54`, `shufanw1`). |
| `partner_algo` | AI teammate method (`FCP`, `MEP`, `MHD`, …). |
| `partner_policy_name` | Checkpoint / policy name of the AI teammate. |
| `partner_model_path` | Path to the AI actor `.pt` file. |

Named humans in the curated set: `BojunWu1=56`, `BojunWu2=57`, `GaolingShi1=58`, `shufanw1=59`, `shufanw2=60`, `QihangCai1=61`, `JingyuDuan=62`, `JingyuDuan1=63`. Group one episode by `(trial_id, layout_name, player_0_id, player_1_id)` and sort by `cur_gameloop`. 
