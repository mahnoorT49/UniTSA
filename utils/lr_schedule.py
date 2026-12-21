'''
@Author: WANG Maonan
@Date: 2023-02-15 14:33:49
@Description: Dynamically adjust the learning rate
@LastEditTime: 2023-02-24 23:20:10
'''
from typing import Callable

def linear_schedule(initial_value: float) -> Callable[[float], float]:
    """
    Create a linear learning rate decay schedule.

    Requires: initial_value is a finite float (typically > 0).
    Effects: none.
    Returns: callable func(progress_remaining) returning progress_remaining * initial_value.
    Raises: nothing.
    """
    def func(progress_remaining: float) -> float:
        """
        Compute the learning rate for the remaining training progress.

        Requires: progress_remaining is a float in [0.0, 1.0] (1 at start, 0 at end).
        Effects: none.
        Returns: progress_remaining * initial_value.
        Raises: nothing.
        """
        return progress_remaining * initial_value

    return func
