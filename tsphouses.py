import random
import matplotlib.pyplot as plt
import numpy as np

try:
    from python_tsp.heuristics import solve_tsp_simulated_annealing as solve_sa
    TSP_AVAILABLE = True
except ImportError:
    TSP_AVAILABLE = False
    print("Advertencia: python-tsp no disponible. Usando algoritmo alternativo.\n")


class TSPSpace():

    def __init__(self, height, width, num_houses):
        """Create a new state space with given dimensions."""
        self.height = height
        self.width = width
        self.num_houses = num_houses
        self.houses = []

    def add_house(self, row, col):
        """Add a house at a particular location in state space."""
        self.houses.append((row, col))

    def calculate_distance_matrix(self):
        """Calculate Manhattan distance between all houses."""
        n = len(self.houses)
        distance_matrix = np.zeros((n, n))

        for i in range(n):
            for j in range(n):
                if i != j:
                    # Manhattan distance
                    distance_matrix[i][j] = abs(self.houses[i][0] - self.houses[j][0]) + \
                                           abs(self.houses[i][1] - self.houses[j][1])

        return distance_matrix

    def solve_tsp(self):
        """Solve TSP using available method."""
        distance_matrix = self.calculate_distance_matrix()

        if TSP_AVAILABLE:
            # Usar simulated annealing
            path, distance = solve_sa(distance_matrix)
        else:
            # Usar nearest neighbor
            path, distance = self.nearest_neighbor_tsp(distance_matrix)

        return path, distance

    def nearest_neighbor_tsp(self, distance_matrix):
        """Simple nearest neighbor algorithm for TSP."""
        n = len(distance_matrix)
        unvisited = set(range(n))
        current = 0
        path = [current]
        unvisited.remove(current)
        total_distance = 0

        while unvisited:
            nearest = min(unvisited, key=lambda x: distance_matrix[current][x])
            total_distance += distance_matrix[current][nearest]
            current = nearest
            path.append(current)
            unvisited.remove(current)

        # Regresar al inicio
        total_distance += distance_matrix[current][path[0]]

        return path, total_distance

    def plot_solution(self, path, distance, filename="tsp_solution.png"):
        """Generate graph with houses and TSP route."""
        plt.figure(figsize=(12, 8))

        # Dibujar grid
        plt.xlim(-0.5, self.width - 0.5)
        plt.ylim(-0.5, self.height - 0.5)
        plt.grid(True, alpha=0.3)

        # Dibujar todas las casas
        for idx, (row, col) in enumerate(self.houses):
            plt.plot(col, row, 'bs', markersize=15, label='Casa' if idx == 0 else '')
            plt.text(col + 0.2, row + 0.2, str(idx), fontsize=10, fontweight='bold')

        # Dibujar la ruta del TSP
        for i in range(len(path)):
            start = path[i]
            end = path[(i + 1) % len(path)]  # Ciclo completo

            start_pos = self.houses[start]
            end_pos = self.houses[end]

            # Dibujar arco/flecha
            plt.annotate('',
                        xy=(end_pos[1], end_pos[0]),  # destino
                        xytext=(start_pos[1], start_pos[0]),  # origen
                        arrowprops=dict(arrowstyle='->',
                                      color='red',
                                      lw=2,
                                      alpha=0.7))

        plt.title(f'Solución del Problema del Agente Viajero (TSP)\nDistancia total: {distance:.2f}',
                 fontsize=14, fontweight='bold')
        plt.xlabel('Columna (X)', fontsize=12)
        plt.ylabel('Fila (Y)', fontsize=12)
        plt.gca().invert_yaxis()  # Para que (0,0) esté arriba-izquierda
        plt.legend()

        # Guardar imagen
        plt.tight_layout()
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"\n✓ Gráfica guardada como: {filename}")
        plt.show()

    def print_solution(self, path, distance):
        """Print the solution details."""
        print("\n" + "="*60)
        print("SOLUCIÓN DEL PROBLEMA DEL AGENTE VIAJERO (TSP)")
        print("="*60)
        print(f"\nNúmero de casas: {len(self.houses)}")
        print(f"\nPosiciones de las casas:")
        for idx, house in enumerate(self.houses):
            print(f"  Casa {idx}: {house}")

        print(f"\nMejor ruta encontrada: {path}")
        print(f"Distancia total: {distance:.2f}")

        print(f"\nSecuencia de visitas:")
        for i, node in enumerate(path):
            house_pos = self.houses[node]
            print(f"  {i+1}. Casa {node} en posición {house_pos}")
        print(f"  {len(path)+1}. Regresar a Casa {path[0]} en posición {self.houses[path[0]]}")
        print("="*60 + "\n")


# ========== EJECUCIÓN PRINCIPAL ==========

# Crear espacio y generar casas aleatoriamente
print("Generando casas de forma aleatoria...")
space = TSPSpace(height=10, width=20, num_houses=10)

random.seed(42)  # Para reproducibilidad (puedes quitarlo para resultados aleatorios)

for i in range(space.num_houses):
    row = random.randrange(space.height)
    col = random.randrange(space.width)
    space.add_house(row, col)
    print(f"Casa {i} generada en posición: ({row}, {col})")

# Resolver el TSP
print("\nResolviendo el problema del agente viajero...")
path, distance = space.solve_tsp()

# Mostrar resultados
space.print_solution(path, distance)

# Generar gráfica con casas y ruta
space.plot_solution(path, distance, filename="tsp_solution.png")