import numpy as np

class KalmanFilter:
    def __init__(self, dt=1.0, process_sigma=0.1, measurement_sigma=0.5):
        self.x = np.array([0., 1.])
        self.P = np.eye(2)
        self.F = np.array([[1., dt], [0., 1.]])
        self.H = np.array([[1., 0.]])
        G = np.array([[dt**2 / 2], [dt]])
        self.Q = process_sigma**2 * (G @ G.T)
        self.R = np.array([[measurement_sigma**2]])

    def predict(self):
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x.copy()

    def update(self, z):
        y = np.array([z]) - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = np.linalg.solve(S, self.H @ self.P).T
        self.x = self.x + K @ y
        A = np.eye(2) - K @ self.H
        self.P = A @ self.P @ A.T + K @ self.R @ K.T
        return self.x.copy()

def simulate(count=60, process_sigma=0.1, measurement_sigma=0.5, seed=42):
    rng = np.random.default_rng(seed)
    kf = KalmanFilter(process_sigma=process_sigma, measurement_sigma=measurement_sigma)
    truth = np.arange(1, count+1, dtype=float)
    measured = truth + rng.normal(0, measurement_sigma, count)
    estimates, speeds, uncertainty = [], [], []
    for z in measured:
        kf.predict()
        x = kf.update(z)
        estimates.append(x[0]); speeds.append(x[1]); uncertainty.append(np.sqrt(kf.P[0,0]))
    return truth, measured, np.array(estimates), np.array(speeds), np.array(uncertainty)

