

import csv
import heapq
import random
import time
from pathlib import Path


class DeliveryGraph:
    def __init__(self):
        self.adjacency = {}       # Hash map: location -> {neighbor: distance}
        self.location_names = {}  # Hash map: location ID -> readable name

    def add_location(self, location_id, name=None):
        location_id = str(location_id).strip().upper()
        if not location_id:
            raise ValueError("Location ID cannot be empty.")
        if location_id not in self.adjacency:
            self.adjacency[location_id] = {}
        self.location_names[location_id] = name or location_id
        return location_id

    def add_road(self, source, destination, distance):
        source = str(source).strip().upper()
        destination = str(destination).strip().upper()
        if source not in self.adjacency or destination not in self.adjacency:
            raise ValueError("Both locations must exist before adding a road.")
        distance = float(distance)
        if distance <= 0:
            raise ValueError("Road distance must be greater than zero.")
        self.adjacency[source][destination] = distance
        self.adjacency[destination][source] = distance

    def display(self):
        print("\n--- Delivery Network (Adjacency List) ---")
        if not self.adjacency:
            print("No locations available.")
            return
        for node in sorted(self.adjacency):
            neighbors = ", ".join(
                f"{n} ({d:g} km)" for n, d in sorted(self.adjacency[node].items())
            ) or "No connected roads"
            print(f"{node} - {self.location_names.get(node, node)}: {neighbors}")

    def shortest_paths(self, start):
        """Dijkstra: returns distance and predecessor dictionaries."""
        start = str(start).strip().upper()
        if start not in self.adjacency:
            raise ValueError(f"Unknown starting location: {start}")

        distances = {node: float("inf") for node in self.adjacency}
        previous = {node: None for node in self.adjacency}
        distances[start] = 0
        priority_queue = [(0, start)]  # Min heap

        while priority_queue:
            current_distance, current = heapq.heappop(priority_queue)
            if current_distance > distances[current]:
                continue
            for neighbor, road_distance in self.adjacency[current].items():
                candidate = current_distance + road_distance
                if candidate < distances[neighbor]:
                    distances[neighbor] = candidate
                    previous[neighbor] = current
                    heapq.heappush(priority_queue, (candidate, neighbor))
        return distances, previous

    def get_path(self, start, destination):
        start = str(start).strip().upper()
        destination = str(destination).strip().upper()
        if destination not in self.adjacency:
            raise ValueError(f"Unknown destination: {destination}")
        distances, previous = self.shortest_paths(start)
        if distances[destination] == float("inf"):
            return [], float("inf")
        path = []
        current = destination
        while current is not None:
            path.append(current)
            current = previous[current]
        path.reverse()
        return path, distances[destination]

    def greedy_schedule(self, depot, deliveries):
        """
        Nearest-next greedy schedule. At each step, choose the unvisited
        delivery with the smallest shortest-path distance from current.
        Returns to depot after the final delivery when reachable.
        """
        depot = str(depot).strip().upper()
        if depot not in self.adjacency:
            raise ValueError(f"Unknown depot: {depot}")

        pending = []
        for item in deliveries:
            loc = str(item).strip().upper()
            if loc not in self.adjacency:
                raise ValueError(f"Unknown delivery location: {loc}")
            if loc != depot and loc not in pending:
                pending.append(loc)

        current = depot
        route = [depot]
        total_distance = 0.0
        legs = []

        while pending:
            distances, _ = self.shortest_paths(current)
            reachable = [(distances[node], node) for node in pending
                         if distances[node] != float("inf")]
            if not reachable:
                raise ValueError("Some delivery locations are disconnected from the current route.")
            leg_distance, next_stop = min(reachable)
            path, _ = self.get_path(current, next_stop)
            legs.append((current, next_stop, path, leg_distance))
            route.extend(path[1:])
            total_distance += leg_distance
            pending.remove(next_stop)
            current = next_stop

        if current != depot:
            path, return_distance = self.get_path(current, depot)
            if return_distance == float("inf"):
                raise ValueError("Cannot return to depot because it is disconnected.")
            legs.append((current, depot, path, return_distance))
            route.extend(path[1:])
            total_distance += return_distance

        return route, total_distance, legs

    def visualize(self, route=None):
        """Optional graphical visualization; requires matplotlib and networkx."""
        try:
            import matplotlib.pyplot as plt
            import networkx as nx
        except ImportError:
            print("Visualization requires optional packages: pip install matplotlib networkx")
            return

        graph = nx.Graph()
        for node in self.adjacency:
            graph.add_node(node, label=self.location_names.get(node, node))
            for neighbor, distance in self.adjacency[node].items():
                if not graph.has_edge(node, neighbor):
                    graph.add_edge(node, neighbor, weight=distance)

        positions = nx.spring_layout(graph, seed=7)
        nx.draw_networkx_nodes(graph, positions, node_size=900)
        nx.draw_networkx_labels(graph, positions, font_size=9)
        nx.draw_networkx_edges(graph, positions, width=1.5, alpha=0.65)
        edge_labels = {(u, v): f"{d:g} km" for u, v, d in graph.edges(data="weight")}
        nx.draw_networkx_edge_labels(graph, positions, edge_labels=edge_labels, font_size=8)

        if route and len(route) > 1:
            route_edges = list(zip(route, route[1:]))
            nx.draw_networkx_edges(graph, positions, edgelist=route_edges,
                                   width=3.5, edge_color="red")
        plt.title("Smart Delivery Route Network" + (" - Optimized Route" if route else ""))
        plt.axis("off")
        plt.tight_layout()
        plt.show()


def load_graph_from_csv(csv_path):
    graph = DeliveryGraph()
    with open(csv_path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            graph.add_location(row["location_id"], row.get("location_name"))
    with open(csv_path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            neighbors = row.get("neighbors", "").strip()
            if neighbors:
                for pair in neighbors.split(";"):
                    neighbor, distance = pair.split(":")
                    if neighbor.strip().upper() in graph.adjacency:
                        graph.add_road(row["location_id"], neighbor, float(distance))
    return graph


def build_sample_graph():
    graph = DeliveryGraph()
    locations = {
        "A": "Main Warehouse", "B": "City Centre", "C": "North Market",
        "D": "South Colony", "E": "Airport Road", "F": "University"
    }
    for key, name in locations.items():
        graph.add_location(key, name)
    roads = [
        ("A", "B", 4), ("A", "C", 2), ("B", "C", 1),
        ("B", "D", 5), ("C", "D", 8), ("C", "E", 10),
        ("D", "E", 2), ("D", "F", 6), ("E", "F", 3)
    ]
    for road in roads:
        graph.add_road(*road)
    return graph


def benchmark():
    """Generate connected weighted graphs and measure Dijkstra execution time."""
    print("\n--- Dijkstra Performance Benchmark ---")
    print(f"{'Vertices':>10} {'Edges':>10} {'Time (ms)':>14}")
    for size in (20, 50, 100, 200):
        graph = DeliveryGraph()
        for i in range(size):
            graph.add_location(str(i))
        # A chain guarantees connectivity; extra random edges vary graph density.
        for i in range(size - 1):
            graph.add_road(str(i), str(i + 1), random.randint(1, 20))
        extra = size * 2
        for _ in range(extra):
            a, b = random.sample(range(size), 2)
            graph.add_road(str(a), str(b), random.randint(1, 20))
        start = time.perf_counter()
        graph.shortest_paths("0")
        elapsed = (time.perf_counter() - start) * 1000
        edge_count = sum(len(v) for v in graph.adjacency.values()) // 2
        print(f"{size:>10} {edge_count:>10} {elapsed:>14.3f}")


def print_menu():
    print("\n========== SMART DELIVERY ROUTE OPTIMIZATION ==========")
    print("1. Display delivery network")
    print("2. Find shortest path between two locations")
    print("3. Generate greedy delivery schedule")
    print("4. Visualize delivery network / optimized route")
    print("5. Run performance benchmark")
    print("6. Exit")


def main():
    graph = build_sample_graph()
    last_route = None
    print("Welcome! Sample delivery network loaded.")
    while True:
        print_menu()
        choice = input("Enter your choice (1-6): ").strip()
        try:
            if choice == "1":
                graph.display()
            elif choice == "2":
                source = input("Enter source location ID: ")
                destination = input("Enter destination location ID: ")
                path, distance = graph.get_path(source, destination)
                if not path:
                    print("No route exists between these locations.")
                else:
                    print("Shortest path:", " -> ".join(path))
                    print(f"Total distance: {distance:g} km")
            elif choice == "3":
                depot = input("Enter depot ID (default A): ").strip() or "A"
                raw = input("Enter delivery IDs separated by commas (e.g. B,D,F): ")
                deliveries = [x.strip() for x in raw.split(",") if x.strip()]
                route, distance, legs = graph.greedy_schedule(depot, deliveries)
                last_route = route
                print("\nGreedy delivery schedule:")
                for number, (start, end, path, leg_distance) in enumerate(legs, 1):
                    print(f"{number}. {start} to {end}: {' -> '.join(path)} ({leg_distance:g} km)")
                print("Complete route:", " -> ".join(route))
                print(f"Total planned distance (including return to depot): {distance:g} km")
                print(f"Delivery stops: {len(set(deliveries) - { {depot} })}")
            elif choice == "4":
                graph.visualize(last_route)
            elif choice == "5":
                benchmark()
            elif choice == "6":
                print("Thank you for using the Smart Delivery Route Optimization System.")
                break
            else:
                print("Invalid choice. Please enter a number from 1 to 6.")
        except (ValueError, KeyError) as error:
            print("Input / route error:", error)
        except Exception as error:
            print("Unexpected error:", error)


if __name__ == "__main__":
    main()
