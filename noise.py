
import numpy as np


class GaussianNoise:

    def __init__(self, sigma=0.1, seed=None):

        self.sigma = sigma

        self.rng = np.random.default_rng(seed)

    def sample(self, true_distance, count=1):

        noise = self.rng.normal(
            0,
            self.sigma,
            count
        )

        return true_distance + noise


def bayes_obstacle(prior, detection, false_alarm):

    evidence = (
        detection * prior
        + false_alarm * (1 - prior)
    )

    if evidence == 0:
        return None

    return detection * prior / evidence

