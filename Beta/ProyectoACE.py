import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.animation import FuncAnimation, PillowWriter
import pandas as pd
import os

# Códigos de estado para dibujar:
# 0 = vacío / ambiente
# 1 = hoja susceptible (S)  -> verde
# 2 = hoja infectada   (I)  -> naranja
# 3 = hoja muerta      (D)  -> negro
# 4 = espora libre     (E)  -> morado

COLOR_MAP = ListedColormap([
    "white",   # 0 vacío
    "green",   # 1 S
    "orange",  # 2 I
    "black",   # 3 D
    "purple",  # 4 E
])


class CoffeeRustCA:
    def __init__(
        self,
        # ==== Parámetros geométricos ====
        L=100,          # tamaño de la retícula (L x L)
        B=5,            # número de arbustos
        r_min=5,        # radio mínimo de un arbusto (en celdas)
        r_max=10,       # radio máximo de un arbusto (en celdas)

        # ==== Parámetros de simulación general ====
        N=100,          # número de iteraciones (pasos de tiempo)
        U0=50,          # número de hojas infectadas iniciales
        T=10,           # periodo de manejo (cada T pasos se aplica manejo)

        # ==== Parámetros de transición (modelo) ====
        p1=0.3,         # prob. de contagio local (hoja S con vecino I)
        p2=0.2,         # prob. de que una hoja I libere una espora al ambiente
        p3=0.1,         # prob. de entrada de espora al arbusto (infectando una hoja S)
        p4=0.05,        # parámetro de mortalidad por hongo en hojas infectadas
        p5=0.01,        # prob. de regeneración de hoja muerta -> S
        p6=0.3,         # prob. de eliminación de hojas infectadas en manejo
        p7=0.3,         # prob. de eliminación de esporas libres en manejo
        p_mu=0.001,     # prob. de muerte natural de cualquier hoja (S o I)

        # ==== Aleatoriedad ====
        seed=None,      # semilla para RNG
    ):
        """
        Autómata celular estocástico para roya del café en Coffea arabica.

        Parámetros:
        ----------
        L : int
            Tamaño de la retícula cuadrada (L x L).
        B : int
            Número de arbustos.
        r_min, r_max : int
            Radios mínimos y máximos de los arbustos (en celdas).
        N : int
            Número total de iteraciones (pasos de tiempo).
        U0 : int
            Número de hojas infectadas iniciales.
        T : int
            Periodo de manejo: cada T pasos se aplica manejo (p6, p7).
        p1 : float
            Probabilidad de infección local S -> I si hay vecino I.
        p2 : float
            Probabilidad de que una hoja infectada libere una espora al ambiente.
        p3 : float
            Probabilidad de que una espora en frontera entre al arbusto,
            infectando una hoja susceptible.
        p4 : float
            Parámetro de mortalidad por hongo de hojas infectadas:
            la prob. de supervivencia en el k-ésimo paso es (1 - p4)^k.
        p5 : float
            Probabilidad de regeneración de hoja muerta (D -> S) en cada paso.
        p6 : float
            Probabilidad de eliminar una hoja infectada durante manejo periódico.
        p7 : float
            Probabilidad de eliminar una espora durante manejo periódico.
        p_mu : float
            Probabilidad de muerte natural de una hoja (S o I) en cada paso.
        seed : int or None
            Semilla para el generador de números aleatorios.
        """
        # Guardar parámetros
        self.L = L
        self.B = B
        self.r_min = r_min
        self.r_max = r_max

        self.N = N
        self.U0 = U0
        self.T = T

        self.p1 = p1
        self.p2 = p2
        self.p3 = p3
        self.p4 = p4
        self.p5 = p5
        self.p6 = p6
        self.p7 = p7
        self.p_mu = p_mu

        self.rng = np.random.default_rng(seed)

        # Estados de hojas: 0 = no hoja, 1 = S, 2 = I, 3 = D
        self.leaf_state = np.zeros((L, L), dtype=np.int8)
        self.inf_age = np.zeros((L, L), dtype=np.int32)   # edad infección

        # Esporas en ambiente
        self.spore_present = np.zeros((L, L), dtype=bool)
        self.spore_age = np.zeros((L, L), dtype=np.int32)  # edad espora

        # ID de arbusto por celda (-1 = no arbusto)
        self.bush_id = np.full((L, L), -1, dtype=np.int32)
        # Celdas de frontera (ambiente vecino a cada arbusto)
        self.bush_boundaries = [[] for _ in range(B)]

        # Vecindad de primeros vecinos (von Neumann)
        self.neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        # Inicializar geometría y estados iniciales
        self._init_bushes()
        self._init_leaves_and_infection()

    # ================== INICIALIZACIÓN ==================

    def _init_bushes(self):
        """Genera B arbustos circulares y sus fronteras en la retícula."""
        L = self.L

        for b in range(self.B):
            cy = self.rng.integers(0, L)
            cx = self.rng.integers(0, L)
            r = self.rng.integers(self.r_min, self.r_max + 1)

            y, x = np.ogrid[:L, :L]
            mask_circle = (x - cx) ** 2 + (y - cy) ** 2 <= r**2

            overwrite = (self.bush_id == -1) & mask_circle
            self.bush_id[overwrite] = b

        # Frontera de cada arbusto: celdas de ambiente vecinas al arbusto
        for i in range(L):
            for j in range(L):
                if self.bush_id[i, j] >= 0:
                    b = self.bush_id[i, j]
                    for di, dj in self.neighbors:
                        ni, nj = i + di, j + dj
                        if 0 <= ni < L and 0 <= nj < L:
                            if self.bush_id[ni, nj] == -1:
                                self.bush_boundaries[b].append((ni, nj))

        # Quitar duplicados
        for b in range(self.B):
            self.bush_boundaries[b] = list(set(self.bush_boundaries[b]))

    def _init_leaves_and_infection(self):
        """Inicializa hojas susceptibles en arbustos y U0 hojas infectadas."""
        # Todas las celdas de arbusto empiezan como hojas susceptibles S=1
        self.leaf_state[:, :] = 0
        self.inf_age[:, :] = 0
        self.leaf_state[self.bush_id >= 0] = 1

        # No hay esporas inicialmente, en ningún sitio
        self.spore_present[:, :] = False
        self.spore_age[:, :] = 0

        assert not self.spore_present.any(), "Hay esporas al inicializar (bug)."

        # Elegir U0 hojas susceptibles y volverlas infectadas
        leaf_positions = np.argwhere(self.leaf_state == 1)
        U0_eff = min(self.U0, len(leaf_positions))
        if U0_eff > 0:
            idx = self.rng.choice(len(leaf_positions), size=U0_eff, replace=False)
            infected_cells = leaf_positions[idx]
            for (i, j) in infected_cells:
                self.leaf_state[i, j] = 2  # I
                self.inf_age[i, j] = 0


    # ================== UN PASO DE EVOLUCIÓN ==================

    def step(self):
        """
        Realiza un paso de tiempo del autómata.
        Devuelve:
        - incidence_t: número de nuevas infecciones en este paso.
        """
        L = self.L
        new_leaf_state = self.leaf_state.copy()
        new_inf_age = self.inf_age.copy()
        new_spore_present = self.spore_present.copy()
        new_spore_age = self.spore_age.copy()

        incidence_t = 0  # nuevas infecciones S->I en este paso

        # 1) Difusión local de infección (S con vecinos I)
        for i in range(L):
            for j in range(L):
                if self.leaf_state[i, j] == 1:  # S
                    has_infected_neighbor = False
                    for di, dj in self.neighbors:
                        ni, nj = i + di, j + dj
                        if 0 <= ni < L and 0 <= nj < L:
                            if self.leaf_state[ni, nj] == 2:
                                has_infected_neighbor = True
                                break
                    if has_infected_neighbor and self.rng.random() < self.p1:
                        new_leaf_state[i, j] = 2  # I
                        new_inf_age[i, j] = 0
                        incidence_t += 1

        # 2) Producción de esporas (hojas infectadas con edad >= 1)
        for i in range(L):
            for j in range(L):
                if self.leaf_state[i, j] == 2 and self.inf_age[i, j] >= 1:
                    if self.rng.random() < self.p2:
                        b = self.bush_id[i, j]
                        if b >= 0 and self.bush_boundaries[b]:
                            candidates = [
                                (bi, bj)
                                for (bi, bj) in self.bush_boundaries[b]
                                if not new_spore_present[bi, bj]
                            ]
                            if candidates:
                                bi, bj = candidates[self.rng.integers(0, len(candidates))]
                                new_spore_present[bi, bj] = True
                                new_spore_age[bi, bj] = 0

        # 3) Dispersión de esporas en el ambiente (sin entrar a arbustos)
        spore_positions = np.argwhere(self.spore_present)
        for (i, j) in spore_positions:
            if not new_spore_present[i, j]:
                continue

            # Celdas vecinas de arbusto (para posible entrada)
            neighbor_bush_cells = []
            for di, dj in self.neighbors:
                ni, nj = i + di, j + dj
                if 0 <= ni < L and 0 <= nj < L:
                    if self.bush_id[ni, nj] >= 0:
                        neighbor_bush_cells.append((ni, nj))

            entered = False
            if neighbor_bush_cells:
                susceptible_neighbors = [
                    (ni, nj)
                    for (ni, nj) in neighbor_bush_cells
                    if self.leaf_state[ni, nj] == 1
                ]
                if susceptible_neighbors and self.rng.random() < self.p3:
                    ni, nj = susceptible_neighbors[
                        self.rng.integers(0, len(susceptible_neighbors))
                    ]
                    if new_leaf_state[ni, nj] == 1:
                        new_leaf_state[ni, nj] = 2
                        new_inf_age[ni, nj] = 0
                        incidence_t += 1
                    new_spore_present[i, j] = False
                    new_spore_age[i, j] = 0
                    entered = True

            if entered:
                continue

            # Desplazamiento en el ambiente (no puede entrar al arbusto)
            candidates = [(i, j)]
            for di, dj in self.neighbors:
                ni, nj = i + di, j + dj
                if 0 <= ni < L and 0 <= nj < L:
                    if (self.bush_id[ni, nj] == -1) and (not new_spore_present[ni, nj]):
                        candidates.append((ni, nj))

            dest_i, dest_j = candidates[self.rng.integers(0, len(candidates))]
            if (dest_i, dest_j) != (i, j):
                new_spore_present[i, j] = False
                new_spore_age[i, j] = 0
                new_spore_present[dest_i, dest_j] = True
                # la edad se incrementa luego

        # 4) Supervivencia de esporas y mortalidad natural de hojas
        for i in range(L):
            for j in range(L):
                # esporas
                if new_spore_present[i, j]:
                    new_spore_age[i, j] += 1
                    k = new_spore_age[i, j]
                    survive_prob = (1.0 - self.p3) ** k
                    if self.rng.random() > survive_prob:
                        new_spore_present[i, j] = False
                        new_spore_age[i, j] = 0

                # muerte natural de hojas (S o I)
                if new_leaf_state[i, j] in (1, 2):
                    if self.rng.random() < self.p_mu:
                        new_leaf_state[i, j] = 3  # D
                        new_inf_age[i, j] = 0

        # 5) Vida de hojas infectadas (por hongo)
        for i in range(L):
            for j in range(L):
                if new_leaf_state[i, j] == 2:
                    new_inf_age[i, j] += 1
                    k = new_inf_age[i, j]
                    survive_prob = (1.0 - self.p4) ** k
                    if self.rng.random() > survive_prob:
                        new_leaf_state[i, j] = 3  # D
                        new_inf_age[i, j] = 0

        # 6) Regeneración de hojas muertas
        for i in range(L):
            for j in range(L):
                if new_leaf_state[i, j] == 3:
                    if self.rng.random() < self.p5:
                        new_leaf_state[i, j] = 1  # S
                        new_inf_age[i, j] = 0

        # Actualizar estados
        self.leaf_state = new_leaf_state
        self.inf_age = new_inf_age
        self.spore_present = new_spore_present
        self.spore_age = new_spore_age

        # Invariante: no esporas dentro de arbustos
        self.spore_present[self.bush_id >= 0] = False
        self.spore_age[self.bush_id >= 0] = 0

        return incidence_t

    # ================== EJECUCIÓN COMPLETA ==================

    def reset(self):
        """Reinicia toda la configuración a t=0."""
        self.leaf_state[:, :] = 0
        self.inf_age[:, :] = 0
        self.spore_present[:, :] = False
        self.spore_age[:, :] = 0
        self._init_leaves_and_infection()

    def run(self):
        """Ejecuta la simulación de t=0 a t=N."""
        self.reset()

        L, N = self.L, self.N

        C_S = np.zeros(N + 1, dtype=int)
        C_I = np.zeros(N + 1, dtype=int)
        C_D = np.zeros(N + 1, dtype=int)
        C_E = np.zeros(N + 1, dtype=int)
        incidence = np.zeros(N, dtype=int)

        configs = []

        # t = 0
        configs.append(self._build_display_grid())
        C_S[0], C_I[0], C_D[0], C_E[0] = self._count_compartments()

        for t in range(N):
            inc_t = self.step()
            incidence[t] = inc_t

            # Manejo periódico: cada T pasos
            if self.T > 0 and (t + 1) % self.T == 0:
                for i in range(L):
                    for j in range(L):
                        # p6 sobre hojas infectadas
                        if self.leaf_state[i, j] == 2 and self.rng.random() < self.p6:
                            self.leaf_state[i, j] = 3
                            self.inf_age[i, j] = 0
                        # p7 sobre esporas
                        if self.spore_present[i, j] and self.rng.random() < self.p7:
                            self.spore_present[i, j] = False
                            self.spore_age[i, j] = 0

                # reforzar invariante tras manejo
                self.spore_present[self.bush_id >= 0] = False
                self.spore_age[self.bush_id >= 0] = 0

            configs.append(self._build_display_grid())
            C_S[t + 1], C_I[t + 1], C_D[t + 1], C_E[t + 1] = self._count_compartments()

        # Crear carpeta para resultados si no existe
        os.makedirs("resultados_simulacion", exist_ok=True)
        
        # Guardar curvas solución como CSV
        df_curves = pd.DataFrame({
            't': np.arange(N + 1),
            'S': C_S,
            'I': C_I,
            'D': C_D,
            'E': C_E,
            'incidencia': np.concatenate(([0], incidence))  # t=0 tiene incidencia 0
        })
        df_curves.to_csv("resultados_simulacion/curvas_solucion.csv", index=False)

        # Guardar figura de compartimentos
        self.plot_time_series_and_save({
            "C_S": C_S,
            "C_I": C_I,
            "C_D": C_D,
            "C_E": C_E,
            "incidence": incidence
        })

        # Guardar figura de incidencia
        self.plot_incidence_and_save({
            "incidence": incidence
        })

        return {
            "configs": configs,
            "C_S": C_S,
            "C_I": C_I,
            "C_D": C_D,
            "C_E": C_E,
            "incidence": incidence,
        }

    # ================== UTILIDADES ==================

    def _build_display_grid(self):
        """Construye una retícula de LxL con códigos 0..4 para dibujar."""
        grid = np.zeros((self.L, self.L), dtype=np.int8)
        grid[self.leaf_state == 1] = 1  # S
        grid[self.leaf_state == 2] = 2  # I
        grid[self.leaf_state == 3] = 3  # D

        # Sólo pintamos esporas en ambiente (no en arbustos)
        mask_env_spores = (self.bush_id == -1) & self.spore_present
        grid[mask_env_spores] = 4

        return grid

    def _count_compartments(self):
        """Cuenta S, I, D y esporas E en el sistema."""
        C_S = int(np.sum(self.leaf_state == 1))
        C_I = int(np.sum(self.leaf_state == 2))
        C_D = int(np.sum(self.leaf_state == 3))
        C_E = int(np.sum(self.spore_present))
        return C_S, C_I, C_D, C_E

    # ====== VISUALIZACIÓN Y GUARDADO ======

    def plot_config(self, config, title="Configuración", filename=None):
        plt.figure(figsize=(5, 5))
        plt.imshow(config, cmap=COLOR_MAP, origin="lower")
        plt.title(title)
        plt.axis("off")
        plt.tight_layout()
        if filename:
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            print(f"Figura guardada como {filename}")
        plt.show()

    def plot_time_series_and_save(self, result):
        N = len(result["C_S"]) - 1
        t = np.arange(N + 1)
        plt.figure(figsize=(8, 5))
        plt.plot(t, result["C_S"], label="S (susceptibles)")
        plt.plot(t, result["C_I"], label="I (infectadas)")
        plt.plot(t, result["C_D"], label="D (muertas)")
        plt.plot(t, result["C_E"], label="E (esporas)")
        plt.xlabel("Tiempo (iteraciones)")
        plt.ylabel("Cantidad")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig("resultados_simulacion/compartimentos.png", dpi=150, bbox_inches='tight')
        print("Figura de compartimentos guardada como resultados_simulacion/compartimentos.png")
        plt.show()

    def plot_incidence_and_save(self, result):
        N = len(result["incidence"])
        t = np.arange(1, N + 1)
        plt.figure(figsize=(8, 4))
        plt.plot(t, result["incidence"], label="Incidencia (S→I por paso)")
        plt.xlabel("Tiempo (iteraciones)")
        plt.ylabel("Nuevas infecciones")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig("resultados_simulacion/incidencia.png", dpi=150, bbox_inches='tight')
        print("Figura de incidencia guardada como resultados_simulacion/incidencia.png")
        plt.show()

    @staticmethod
    def save_gif(configs, filename="evolucion.gif", interval=200):
        fig, ax = plt.subplots(figsize=(5, 5))

        def update(frame):
            ax.clear()
            ax.imshow(configs[frame], cmap=COLOR_MAP, origin="lower")
            ax.set_title(f"t = {frame}")
            ax.axis("off")

        anim = FuncAnimation(
            fig, update, frames=len(configs),
            interval=interval, blit=False, repeat=True
        )
        writer = PillowWriter(fps=1000 // max(1, interval))
        anim.save(filename, writer=writer)
        plt.close(fig)
        print(f"GIF guardado como {filename}")

if __name__ == "__main__":
    ca = CoffeeRustCA(
        L=300,
        B=55,
        U0=100,
        N=730,
        T=90,        # manejo cada 10 iteraciones
        p1=0.6,
        p2=0.6,
        p3=0.5,
        p4=0.3,
        p5=0.3,
        p6=0.6,
        p7=0.2,
        p_mu=0.001,
        r_min=10,
        r_max=35,
        seed=1008,
    )

    result = ca.run()

    ca.plot_config(result["configs"][0], 
                  title="Configuración inicial", 
                  filename="resultados_simulacion/configuracion_inicial.png")
    
    ca.plot_config(result["configs"][-1], 
                  title="Configuración final", 
                  filename="resultados_simulacion/configuracion_final.png")
    
    ca.save_gif(result["configs"], "resultados_simulacion/evolucion_royacafe.gif", interval=150)