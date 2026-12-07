
class MazeAgent:

    def __init__(self, environment):
        self.env = environment

    def get_action(self, target):

        row, col = self.env.position
        target_row, target_col = target

        # İki konum arasındaki fark
        dr = target_row - row
        dc = target_col - col

        for action, delta in self.env.actions.items():

            if delta == (dr, dc):
                return action

        return None

    def move_to(self, target):

        action = self.get_action(target)

        if action is None:
            return False

        return self.env.move(action)

