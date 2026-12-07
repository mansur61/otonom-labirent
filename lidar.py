
class VirtualLidar:

    def __init__(self, environment, cell_size=1.0):
        self.env = environment
        self.cell_size = cell_size

    def measure(self, action):

        row, col = self.env.position
        dr, dc = self.env.actions[action]

        steps = 1

        while True:

            target = (
                row + dr * steps,
                col + dc * steps
            )

            if not self.env.is_valid(target):
                return (steps - 0.5) * self.cell_size

            steps += 1

    def read(self):

        readings = {}

        for action in self.env.actions:
            readings[action] = self.measure(action)

        return readings

