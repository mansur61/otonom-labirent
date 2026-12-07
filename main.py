
import time

from environment import MazeEnvironment
from algorithms.dijkstra import Dijkstra
from algorithms.astar import AStar


env = MazeEnvironment()

algorithms = {
    "Dijkstra": Dijkstra(env),
    "A*": AStar(env)
}

for name, planner in algorithms.items():

    start_time = time.perf_counter()

    path = planner.find_path(
        env.start,
        env.goal
    )

    end_time = time.perf_counter()

    elapsed_ms = (
        end_time - start_time
    ) * 1000

    print("\n" + "=" * 40)
    print("Algoritma:", name)
    print("=" * 40)

    if path:

        print("Rota:", path)
        print("Rota maliyeti:", len(path) - 1)
        print("İncelenen düğüm:", planner.visited_count)
        print(f"Süre: {elapsed_ms:.4f} ms")

    else:

        print("Hedefe ulaşılabilecek yol yok.")
