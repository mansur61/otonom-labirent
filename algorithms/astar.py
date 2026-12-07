
import heapq


class AStar:

    def __init__(self, environment):
        self.env = environment
        self.visited_count = 0

    def heuristic(self, current, goal):

        # Manhattan mesafesi
        return (
            abs(current[0] - goal[0])
            + abs(current[1] - goal[1])
        )

    def find_path(self, start, goal):

        self.visited_count = 0

        if not self.env.is_valid(start):
            return []

        if not self.env.is_valid(goal):
            return []

        # Başlangıç maliyetleri
        g = 0
        h = self.heuristic(start, goal)
        f = g + h

        # Öncelik kuyruğu: (f, h, g, konum)
        queue = [(f, h, g, start)]

        distances = {start: 0}
        parents = {start: None}

        while queue:

            current_f, current_h, current_g, current = (
                heapq.heappop(queue)
            )

            # Güncelliğini kaybetmiş kayıtları atla
            if current_g > distances[current]:
                continue

            self.visited_count += 1

            # Hedef kontrolü
            if current == goal:

                return self.reconstruct_path(
                    parents, goal
                )

            row, col = current

            # Komşuları incele
            for dr, dc in self.env.actions.values():

                neighbor = (
                    row + dr,
                    col + dc
                )

                # Duvar ve sınır kontrolü
                if not self.env.is_valid(neighbor):
                    continue

                # Gerçek hareket maliyeti
                new_g = current_g + 1

                old_g = distances.get(
                    neighbor,
                    float("inf")
                )

                if new_g < old_g:

                    distances[neighbor] = new_g
                    parents[neighbor] = current

                    # Hedefe tahmini mesafe
                    new_h = self.heuristic(
                        neighbor, goal
                    )

                    # Tahmini toplam maliyet
                    new_f = new_g + new_h

                    heapq.heappush(
                        queue,
                        (
                            new_f,
                            new_h,
                            new_g,
                            neighbor
                        )
                    )

        return []

    def reconstruct_path(self, parents, goal):

        path = []
        current = goal

        while current is not None:

            path.append(current)
            current = parents[current]

        path.reverse()

        return path

