from dataclasses import dataclass

@dataclass
class VisualReward:
    """Complete reward with all signal components."""
    test_pass_rate: float
    screenshot_similarity: float
    
    @property
    def total(self) -> float:
        """
        Weighted composite reward.
        Test-based: 50%
        Visual: 50%
        """
        return 0.5 * self.test_pass_rate + 0.5 * self.screenshot_similarity
