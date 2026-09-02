"""
Function to compute how w_curr changes with current pot progress.

This module provides a standalone function to compute the dynamic weight vector w_curr
based on pot cooking progress, extracted from Overcooked_Env.py logic.

The function is designed to work with the exact same data structures as Overcooked_Env.py:
- w0 and w_curr: numpy arrays with shape (len(SHAPED_INFOS) + 1,) = (18,) for old overcooked
- pots_progress: dictionary with structure from get_pot_progress() method
  Format: {f"pot_{i}": defaultdict(list)} where each pot has keys like:
    - "position": list with pot position tuple
    - "empty": list with ["0"] if empty
    - "onion": list with progress string like ["1/3"], ["2/3"], ["3/3"]

The function updates specific weight indices based on pot states:
- Index 10: PLACEMENT_IN_POT (SHAPED_INFOS[10])
- Index 3: pickup_onion_from_X (SHAPED_INFOS[3])
- Index 4: pickup_onion_from_O (SHAPED_INFOS[4])
- Index 9: SOUP_PICKUP (SHAPED_INFOS[9])
- Index 5: pickup_dish_from_X (SHAPED_INFOS[5])
- Index 6: pickup_dish_from_D (SHAPED_INFOS[6], note: code comment says "pickup_dish_from_O" but index 6 is actually "pickup_dish_from_D")
"""

import numpy as np
from typing import Dict, List, Union, Tuple
from collections import defaultdict


def compute_w_curr_from_pot_progress(
    w0: np.ndarray,
    lam0: float,
    gamma_env: float,
    pots_progress: Dict[str, Union[Dict, defaultdict]],
    w0_min: np.ndarray = None,
    w0_max: np.ndarray = None,
    initial_w_curr: np.ndarray = None,
) -> np.ndarray:
    """
    Compute the current dynamic weight vector w_curr based on pot progress.
    
    This function updates w_curr based on the cooking progress of each pot.
    The weights are adjusted to encourage different behaviors at different
    stages of soup preparation.
    
    This function matches the exact logic from Overcooked_Env.py step() method
    (lines 866-913), ensuring full compatibility with environment outputs.
    
    Args:
        w0: Base weight vector (initial weights), shape [len(SHAPED_INFOS) + 1]
            Typically shape (18,) for old overcooked environments.
            This should match self.w0 from Overcooked_Env.py
        lam0: Lambda parameter controlling the strength of dynamic adjustments.
            This should match self.lam0 from Overcooked_Env.py
        gamma_env: Gamma environment parameter for discounting future rewards.
            This should match self.gamma_env from Overcooked_Env.py
        pots_progress: Dictionary containing pot progress information from environment.
            This should match info["pots_progress"] from env.step() output.
            Format: {
                "pot_0": defaultdict(list) with keys:
                    - "position": list with pot position tuple [(x, y)]
                    - "empty": list with ["0"] if pot is empty
                    - "onion": list with progress string ["1/3"], ["2/3"], or ["3/3"]
                "pot_1": {...},
                ...
            }
            This structure comes from mdp.get_pot_progress(state) method.
        w0_min: Minimum bounds for weight clipping, shape [len(SHAPED_INFOS) + 1].
                This should match self.w0_min from Overcooked_Env.py.
                If None, no clipping is performed.
        w0_max: Maximum bounds for weight clipping, shape [len(SHAPED_INFOS) + 1].
                This should match self.w0_max from Overcooked_Env.py.
                If None, no clipping is performed.
        initial_w_curr: Initial value for w_curr. If None, uses w0 as starting point.
            This should match self.curr_w0 from Overcooked_Env.py before the update.
    
    Returns:
        w_curr: Updated weight vector based on pot progress, shape [len(SHAPED_INFOS) + 1]
            This matches self.curr_w0 from Overcooked_Env.py after the update.
    
    Note:
        The weight indices correspond to SHAPED_INFOS:
        - Index 3: pickup_onion_from_X (SHAPED_INFOS[3])
        - Index 4: pickup_onion_from_O (SHAPED_INFOS[4])
        - Index 5: pickup_dish_from_X (SHAPED_INFOS[5])
        - Index 6: pickup_dish_from_D (SHAPED_INFOS[6])
        - Index 9: SOUP_PICKUP (SHAPED_INFOS[9])
        - Index 10: PLACEMENT_IN_POT (SHAPED_INFOS[10])
        
        The last element (index 17) is for environment reward.
    """
    # Initialize w_curr (matching Overcooked_Env.py line 567: self.curr_w0 = np.array(sampled_w0, copy=True))
    if initial_w_curr is None:
        w_curr = np.array(w0, copy=True)
    else:
        w_curr = np.array(initial_w_curr, copy=True)
    
    # Get number of pots (matching Overcooked_Env.py line 868: n_pots = len(pots_progress))
    n_pots = len(pots_progress)
    
    if n_pots == 0:
        return w_curr
    
    # Process each pot (matching Overcooked_Env.py lines 869-906)
    for i in range(n_pots):
        pot_key = f"pot_{i}"
        if pot_key not in pots_progress:
            continue
        
        pot_info = pots_progress[pot_key]
        
        # Extract ingredient type and progress (matching Overcooked_Env.py lines 871-876)
        # The original code iterates through pot_info.items() and skips "position"/"poisition"
        ingre_type = None
        progress = None
        
        for ty, pro in pot_info.items():
            if ty == "position" or ty == "poisition":  # Handle typo in original code (line 873)
                continue
            ingre_type = ty
            # Original code uses pro[0] (line 876), assuming pro is a list
            if isinstance(pro, (list, tuple)) and len(pro) > 0:
                progress = pro[0]
            elif isinstance(pro, (list, tuple)) and len(pro) == 0:
                continue  # Skip empty lists
            else:
                progress = pro
        
        # Update weights based on pot state (matching Overcooked_Env.py lines 877-906 exactly)
        if ingre_type == "empty":  # Line 877: empty: all tasks return to initial weights
            w_curr[10] += w0[10]  # PLACEMENT_IN_POT (line 878)
            w_curr[3] += w0[3]     # pickup_onion_from_X (line 879)
            w_curr[4] += w0[4]     # pickup_onion_from_O (line 880)
            w_curr[9] += w0[9] - (2 * 0 / 3 - 2) * lam0  # SOUP_PICKUP (line 881)
            w_curr[5] += w0[5] - gamma_env * (2 * 0 / 3 - 2) * lam0  # pickup_dish_from_X (line 882)
            w_curr[6] += w0[6] - gamma_env * (2 * 0 / 3 - 2) * lam0  # pickup_dish_from_O (line 883)
            
        elif ingre_type == "onion" and progress == "1/3":  # Line 884
            w_curr[10] += w0[10] - lam0  # PLACEMENT_IN_POT (line 885)
            w_curr[3] += w0[3] - gamma_env * lam0  # pickup_onion_from_X (line 886)
            w_curr[4] += w0[4] - gamma_env * lam0  # pickup_onion_from_O (line 887)
            w_curr[9] += w0[9] - (2 * 1 / 3 - 2) * lam0  # SOUP_PICKUP (line 888)
            w_curr[5] += w0[5] - gamma_env * (2 * 1 / 3 - 2) * lam0  # pickup_dish_from_X (line 889)
            w_curr[6] += w0[6] - gamma_env * (2 * 1 / 3 - 2) * lam0  # pickup_dish_from_O (line 890)
            
        elif ingre_type == "onion" and progress == "2/3":  # Line 891
            w_curr[10] += w0[10]  # PLACEMENT_IN_POT (line 892)
            w_curr[3] += w0[3]    # pickup_onion_from_X (line 893)
            w_curr[4] += w0[4]    # pickup_onion_from_O (line 894)
            w_curr[9] += w0[9] - (2 * 2 / 3 - 2) * lam0  # SOUP_PICKUP (line 895)
            w_curr[5] += w0[5] - gamma_env * (2 * 2 / 3 - 2) * lam0  # pickup_dish_from_X (line 896)
            w_curr[6] += w0[6] - gamma_env * (2 * 2 / 3 - 2) * lam0  # pickup_dish_from_O (line 897)
            
        elif ingre_type == "onion" and progress == "3/3":  # Line 898
            w_curr[10] += w0[10] - 2 * lam0  # PLACEMENT_IN_POT (line 899)
            w_curr[3] += w0[3] - gamma_env * 2 * lam0  # pickup_onion_from_X (line 900)
            w_curr[4] += w0[4] - gamma_env * 2 * lam0  # pickup_onion_from_O (line 901)
            w_curr[9] += w0[9] - (2 * 3 / 3 - 2) * lam0  # SOUP_PICKUP (line 902)
            w_curr[5] += w0[5] - gamma_env * (2 * 3 / 3 - 2) * lam0  # pickup_dish_from_X (line 903)
            w_curr[6] += w0[6] - gamma_env * (2 * 3 / 3 - 2) * lam0  # pickup_dish_from_O (line 904)
            
        else:  # Line 905
            # Other cases (e.g., tomato ingredient, not implemented in original)
            # Reset to base weights (line 906)
            w_curr = np.array(w0, copy=True)
    
    # Average over number of pots and clip to bounds (matching Overcooked_Env.py lines 908-913)
    if n_pots > 0:
        # Average the affected weights and clip (matching exact order from original code)
        w_curr[10] = np.clip(w_curr[10] / n_pots, w0_min[10] if w0_min is not None else -np.inf, 
                            w0_max[10] if w0_max is not None else np.inf)  # Line 908
        w_curr[3] = np.clip(w_curr[3] / n_pots, w0_min[3] if w0_min is not None else -np.inf, 
                           w0_max[3] if w0_max is not None else np.inf)  # Line 909
        w_curr[4] = np.clip(w_curr[4] / n_pots, w0_min[4] if w0_min is not None else -np.inf, 
                           w0_max[4] if w0_max is not None else np.inf)  # Line 910
        w_curr[9] = np.clip(w_curr[9] / n_pots, w0_min[9] if w0_min is not None else -np.inf, 
                           w0_max[9] if w0_max is not None else np.inf)  # Line 911
        w_curr[5] = np.clip(w_curr[5] / n_pots, w0_min[5] if w0_min is not None else -np.inf, 
                           w0_max[5] if w0_max is not None else np.inf)  # Line 912
        w_curr[6] = np.clip(w_curr[6] / n_pots, w0_min[6] if w0_min is not None else -np.inf, 
                           w0_max[6] if w0_max is not None else np.inf)  # Line 913
    
    return w_curr


def compute_w_curr_delta(
    w0: np.ndarray,
    lam0: float,
    gamma_env: float,
    pots_progress: Dict[str, Dict],
) -> np.ndarray:
    """
    Compute the delta (change) in w_curr from w0 based on pot progress.
    
    This is a convenience function that returns only the change, not the absolute value.
    
    Args:
        w0: Base weight vector
        lam0: Lambda parameter
        gamma_env: Gamma environment parameter
        pots_progress: Dictionary containing pot progress information
    
    Returns:
        delta: Change in weight vector (w_curr - w0)
    """
    w_curr = compute_w_curr_from_pot_progress(
        w0, lam0, gamma_env, pots_progress, initial_w_curr=w0.copy()
    )
    return w_curr - w0


# Example usage and test function
if __name__ == "__main__":
    # Example: Test with sample pot progress matching environment structure
    # w0 should have shape (len(SHAPED_INFOS) + 1,) = (18,) for old overcooked
    w0 = np.array([0.0] * 18, dtype=np.float32)
    w0[3] = 1.0   # pickup_onion_from_X (SHAPED_INFOS[3])
    w0[4] = 1.0   # pickup_onion_from_O (SHAPED_INFOS[4])
    w0[5] = 1.0   # pickup_dish_from_X (SHAPED_INFOS[5])
    w0[6] = 1.0   # pickup_dish_from_D (SHAPED_INFOS[6])
    w0[9] = 1.0   # SOUP_PICKUP (SHAPED_INFOS[9])
    w0[10] = 1.0  # PLACEMENT_IN_POT (SHAPED_INFOS[10])
    
    lam0 = 0.5
    gamma_env = 0.99
    
    w0_min = np.array([-20.0] * 18, dtype=np.float32)
    w0_max = np.array([10.0] * 18, dtype=np.float32)
    
    # Example pot progress matching get_pot_progress() structure
    # Using defaultdict(list) to match the actual environment output
    pots_progress = defaultdict(lambda: defaultdict(list))
    pots_progress["pot_0"]["position"].append((2, 2))
    pots_progress["pot_0"]["onion"].append("1/3")
    
    w_curr = compute_w_curr_from_pot_progress(
        w0, lam0, gamma_env, pots_progress, w0_min, w0_max
    )
    
    print("w0:", w0)
    print("w_curr:", w_curr)
    print("Delta:", w_curr - w0)
    
    # Test with empty pot (matching environment structure)
    pots_progress_empty = defaultdict(lambda: defaultdict(list))
    pots_progress_empty["pot_0"]["position"].append((2, 2))
    pots_progress_empty["pot_0"]["empty"].append("0")
    
    w_curr_empty = compute_w_curr_from_pot_progress(
        w0, lam0, gamma_env, pots_progress_empty, w0_min, w0_max
    )
    
    print("\nWith empty pot:")
    print("w_curr:", w_curr_empty)
    print("Delta:", w_curr_empty - w0)
    
    # Test with multiple pots
    pots_progress_multi = defaultdict(lambda: defaultdict(list))
    pots_progress_multi["pot_0"]["position"].append((2, 2))
    pots_progress_multi["pot_0"]["onion"].append("1/3")
    pots_progress_multi["pot_1"]["position"].append((5, 5))
    pots_progress_multi["pot_1"]["onion"].append("2/3")
    
    w_curr_multi = compute_w_curr_from_pot_progress(
        w0, lam0, gamma_env, pots_progress_multi, w0_min, w0_max
    )
    
    print("\nWith multiple pots (1/3 and 2/3):")
    print("w_curr:", w_curr_multi)
    print("Delta:", w_curr_multi - w0)

