import random


class LiveImageScheduler:
    def __init__(self, start_step, end_step, final_prob=0.8):
        """
        Args:
            start_step (int): Step where A' starts being considered (before this, always A).
            end_step (int): Step where A' probability reaches its maximum (final_prob).
            final_prob (float): Maximum probability of choosing A' (between 0 and 1).
        """
        assert 0 <= final_prob <= 1, "final_prob must be between 0 and 1"
        assert end_step >= start_step, "end_step must be >= start_step"

        self.start_step = start_step
        self.end_step = end_step
        self.final_prob = final_prob

    def __call__(self, global_step):
        """
        Args:
            global_step (int): Current training step.

        Returns:
            bool: True if A' is chosen, False if A is chosen.
        """
        if global_step < self.start_step:
            return False  # Always choose A before start_step

        if global_step >= self.end_step:
            prob_A_prime = self.final_prob
        else:
            # Linear interpolation between 0 and final_prob
            progress = (global_step - self.start_step) / (self.end_step - self.start_step)
            prob_A_prime = progress * self.final_prob

        use_a_prime = random.random() < prob_A_prime
        return use_a_prime
