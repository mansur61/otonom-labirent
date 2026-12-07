class VirtualSensor:

    def __init__(self, environment):
        self.env = environment

    def read(self):
        row, col = self.env.position

        readings = {}

        for action, (dr, dc) in self.env.actions.items():

            target = (row + dr, col + dc)

            is_valid = self.env.is_valid(target)

            readings[action] = 0 if is_valid else 1

        return readings
