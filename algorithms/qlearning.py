import random
import numpy as np


class QLearning:
    def __init__(self, environment, alpha=0.1, gamma=0.95, seed=42):
        self.env = environment
        self.alpha = alpha
        self.gamma = gamma
        self.actions = list(environment.actions)
        self.q = np.zeros((environment.rows, environment.cols, len(self.actions)))
        self.rng = random.Random(seed)
        self.history = []

    def choose_action(self, state, epsilon):
        if self.rng.random() < epsilon:
            return self.rng.randrange(len(self.actions))
        values = self.q[state]
        best = np.flatnonzero(values == values.max())
        return int(self.rng.choice(best.tolist()))

    def train(self, episodes=1000, max_steps=200):
        # Eğitim arayüzdeki robotun konumunu değiştirmesin.
        original = self.env.position
        try:
            for episode in range(episodes):
                self.env.reset()
                epsilon = max(0.05, 1.0 * 0.995 ** episode)
                total_reward = 0
                collisions = 0
                for step in range(1, max_steps + 1):
                    state = self.env.position
                    a = self.choose_action(state, epsilon)
                    moved = self.env.move(self.actions[a])
                    next_state = self.env.position
                    done = self.env.is_goal()
                    reward = 100 if done else (-1 if moved else -10)
                    collisions += int(not moved)
                    old = self.q[state][a]
                    future = 0 if done else float(self.q[next_state].max())
                    self.q[state][a] = old + self.alpha * (reward + self.gamma * future - old)
                    total_reward += reward
                    if done:
                        break
                self.history.append(dict(episode=len(self.history)+1, reward=total_reward,
                                         steps=step, collisions=collisions, success=int(done), epsilon=epsilon))
        finally:
            self.env.position = original
        return self.history

    def find_path(self, start, goal):
        # Öğrenilen politikayı çalıştır; Dijkstra/A* kullanılmaz.
        if not self.history or goal != self.env.goal:
            return []
        original = self.env.position
        path = [start]
        seen = {start}
        try:
            self.env.position = start
            while self.env.position != goal:
                a = int(np.argmax(self.q[self.env.position]))
                if not self.env.move(self.actions[a]):
                    return []
                state = self.env.position
                if state in seen:
                    return []
                seen.add(state)
                path.append(state)
            return path
        finally:
            self.env.position = original

