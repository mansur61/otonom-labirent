
class MazeEnvironment:

    def __init__(self):
        # Çevrenin matematiksel modeli (matris)
        self.maze = [
            [2, 0, 1, 0, 0],
            [1, 0, 1, 0, 1],
            [0, 0, 0, 0, 0],
            [0, 1, 1, 1, 0],
            [0, 0, 0, 0, 3]
        ]

        self.rows = len(self.maze)
        self.cols = len(self.maze[0])

        # Konum vektörleri
        self.start = (0, 0)
        self.goal = (4, 4)
        self.position = self.start

        # Hareket vektörleri
        self.actions = {
            "up": (-1, 0),
            "down": (1, 0),
            "left": (0, -1),
            "right": (0, 1)
        }

    def is_valid(self, position):
        row, col = position

        # Labirentin sınırlarını kontrol et
        if not (0 <= row < self.rows):
            return False

        if not (0 <= col < self.cols):
            return False

        # Duvar kontrolü
        return self.maze[row][col] != 1

    def move(self, action):
        row, col = self.position
        dr, dc = self.actions[action]

        # Öteleme: yeni konum = eski konum + hareket
        new_position = (row + dr, col + dc)

        if self.is_valid(new_position):
            self.position = new_position
            return True

        return False

    def is_goal(self):
        return self.position == self.goal

    def reset(self):
        self.position = self.start

    def render(self):
        for row in range(self.rows):
            for col in range(self.cols):

                if (row, col) == self.position:
                    print("R", end=" ")

                elif self.maze[row][col] == 1:
                    print("#", end=" ")

                elif (row, col) == self.goal:
                    print("G", end=" ")

                else:
                    print(".", end=" ")

            print()

