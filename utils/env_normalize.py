'''
@Author: WANG Maonan
@Date: 2023-02-15 14:33:49
@Description: Callbacks to save VecNormalize environment statistics
@LastEditTime: 2023-02-24 23:20:10
'''
import os
from stable_baselines3.common.callbacks import BaseCallback

class VecNormalizeCallback(BaseCallback):
    """Callback that periodically saves normalized environment statistics."""

    def __init__(self, save_freq: int, save_path: str, name_prefix: str = "vec_normalize", verbose: int = 0):
        """Configure periodic saving of VecNormalize statistics.

        Requires: save_freq is a positive int; save_path is a directory path or None.
        Effects: initializes BaseCallback and stores save settings.
        Returns: None.
        Raises: nothing.
        """
        super(VecNormalizeCallback, self).__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path
        self.name_prefix = name_prefix

    def _init_callback(self) -> None:
        # Create folder if needed
        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            path = os.path.join(self.save_path, f"{self.name_prefix}_{self.num_timesteps}_steps.pkl")
            self.model.get_vec_normalize_env().save(path)
            if self.verbose > 1:
                print(f"Saving VecNormalize to {path}")
        return True


class VecBestNormalizeCallback(BaseCallback):
    """Callback that saves VecNormalize statistics for the best model checkpoint."""

    def __init__(self, save_freq: int, save_path: str, name_prefix: str = "vec_normalize", verbose: int = 0):
        """Configure saving of the best model's VecNormalize statistics.

        Requires: save_freq is a positive int; save_path is a directory path or None.
        Effects: initializes BaseCallback and stores save settings.
        Returns: None.
        Raises: nothing.
        """
        super(VecBestNormalizeCallback, self).__init__(verbose)
        self.save_freq = save_freq
        self.save_path = save_path
        self.name_prefix = name_prefix

    def _init_callback(self) -> None:
        # Create folder if needed
        if self.save_path is not None:
            os.makedirs(self.save_path, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.save_freq == 0:
            path = os.path.join(self.save_path, f"best_{self.name_prefix}.pkl")
            self.model.get_vec_normalize_env().save(path)
            if self.verbose > 1:
                print(f"Saving VecNormalize to {path}")
        return True
