
import heapq


class Dijkstra:

    def __init__(self, environment):
        self.env = environment
        self.visited_count = 0

    def find_path(self, start, goal):
        self.visited_count = 0
        # Öncelik kuyruğu
        queue = [(0, start)]

        # Düğümlerin bilinen maliyetleri
        distances = {start: 0}

        # Önceki düğümler
        parents = {start: None}

        while queue:

            current_cost, current = heapq.heappop(queue)

            # Eski maliyetli kayıtları atla
            if current_cost > distances[current]:
                continue
            
            self.visited_count += 1
            # Hedefe ulaşıldı mı?
            if current == goal:
                return self.reconstruct_path(
                    parents, goal
                )

            row, col = current

            # Komşu düğümleri incele
            for dr, dc in self.env.actions.values():

                neighbor = (
                    row + dr,
                    col + dc
                )

                # Duvar ve sınır kontrolü
                if not self.env.is_valid(neighbor):
                    continue

                # Her hareketin maliyeti 1
                new_cost = current_cost + 1

                old_cost = distances.get(
                    neighbor,
                    float("inf")
                )

                # Relaxation işlemi
                if new_cost < old_cost:

                    distances[neighbor] = new_cost

                    parents[neighbor] = current

                    heapq.heappush(
                        queue,
                        (new_cost, neighbor)
                    )

        # Hedefe ulaşılabilecek yol yok
        return []

    def reconstruct_path(self, parents, goal):

        path = []
        current = goal

        while current is not None:

            path.append(current)
            current = parents[current]

        path.reverse()

        return path

