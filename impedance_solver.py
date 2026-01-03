import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

class solv:
    def __init__(self, length, width, nx, ny):
        self.length = length
        self.width = width
        self.nx = nx
        self.ny = ny
        self.x = np.linspace(0, length, nx + 1)
        self.y = np.linspace(0, width, ny + 1)
        self.dx = length / nx
        self.dy = width / ny
        self.n_nodes = (nx + 1) * (ny + 1)
        self.n_elements = nx * ny
        self.nodes = np.zeros((self.n_nodes, 2))
        for j in range(ny + 1):
            for i in range(nx + 1):
                node_id = j * (nx + 1) + i
                self.nodes[node_id] = [self.x[i], self.y[j]]
        self.elements = []
        for j in range(ny):
            for i in range(nx):
                n1 = j * (nx + 1) + i
                n2 = n1 + 1
                n3 = n1 + (nx + 1) + 1
                n4 = n1 + (nx + 1)
                self.elements.append([n1, n2, n3, n4])
        self.elements = np.array(self.elements)

    def shape_functions(self, xi, eta):
        N = np.array([
            0.25 * (1 - xi) * (1 - eta),
            0.25 * (1 + xi) * (1 - eta),
            0.25 * (1 + xi) * (1 + eta),
            0.25 * (1 - xi) * (1 + eta)
        ])

        dN_dxi = np.array([
            [-0.25 * (1 - eta), -0.25 * (1 - xi)],
            [ 0.25 * (1 - eta), -0.25 * (1 + xi)],
            [ 0.25 * (1 + eta),  0.25 * (1 + xi)],
            [-0.25 * (1 + eta),  0.25 * (1 - xi)]
        ])

        return N, dN_dxi

    def element_matrix(self, element_nodes, sigma, epsilon, omega):
        sigma_complex = sigma + 1j * omega * epsilon
        gauss_points = np.array([[-1/np.sqrt(3), -1/np.sqrt(3)],
                                  [ 1/np.sqrt(3), -1/np.sqrt(3)],
                                  [ 1/np.sqrt(3),  1/np.sqrt(3)],
                                  [-1/np.sqrt(3),  1/np.sqrt(3)]])
        weights = np.array([1.0, 1.0, 1.0, 1.0])
        K_e = np.zeros((4, 4), dtype=complex)
        for gp, w in zip(gauss_points, weights):
            xi, eta = gp
            N, dN_dxi = self.shape_functions(xi, eta)
            J = dN_dxi.T @ element_nodes
            det_J = np.linalg.det(J)
            J_inv = np.linalg.inv(J)
            dN_dx = dN_dxi @ J_inv.T
            K_e += w * det_J * sigma_complex * (dN_dx @ dN_dx.T)

        return K_e

    def assemble_system(self, sigma, epsilon, frequency):
        omega = 2 * np.pi * frequency
        K_global = lil_matrix((self.n_nodes, self.n_nodes), dtype=complex)

        for e_id, element in enumerate(self.elements):
            element_nodes = self.nodes[element]
            sigma_e = sigma[e_id] if isinstance(sigma, np.ndarray) else sigma
            epsilon_e = epsilon[e_id] if isinstance(epsilon, np.ndarray) else epsilon
            K_e = self.element_matrix(element_nodes, sigma_e, epsilon_e, omega)
            for i in range(4):
                for j in range(4):
                    K_global[element[i], element[j]] += K_e[i, j]

        return csr_matrix(K_global)

    def apply_boundary_conditions(self, K, voltage_top=1.0, voltage_bottom=0.0):
        F = np.zeros(self.n_nodes, dtype=complex)
        top_nodes = np.where(self.nodes[:, 1] == self.width)[0]
        bottom_nodes = np.where(self.nodes[:, 1] == 0)[0]
        penalty = 1e20

        for node in top_nodes:
            K[node, node] += penalty
            F[node] = penalty * voltage_top

        for node in bottom_nodes:
            K[node, node] += penalty
            F[node] = penalty * voltage_bottom

        return K, F

    def solve(self, sigma, epsilon, frequency, voltage=1.0):
        K = self.assemble_system(sigma, epsilon, frequency)
        K, F = self.apply_boundary_conditions(K, voltage_top=voltage, voltage_bottom=0.0)
        V = spsolve(K, F)
        current = self.calculate_current(V, sigma, epsilon, frequency)
        impedance = voltage / current if abs(current) > 1e-12 else 0

        return V, impedance, current

    def calculate_current(self, V, sigma, epsilon, frequency):
        omega = 2 * np.pi * frequency
        top_elements = []
        for e_id, element in enumerate(self.elements):
            element_nodes = self.nodes[element]
            if np.any(element_nodes[:, 1] == self.width):
                top_elements.append(e_id)

        total_current = 0.0j

        for e_id in top_elements:
            element = self.elements[e_id]
            element_nodes = self.nodes[element]
            V_element = V[element]

            sigma_e = sigma[e_id] if isinstance(sigma, np.ndarray) else sigma
            epsilon_e = epsilon[e_id] if isinstance(epsilon, np.ndarray) else epsilon
            sigma_complex = sigma_e + 1j * omega * epsilon_e
            dV_dy = (V_element[2] - V_element[0]) / self.dy
            current_density = -sigma_complex * dV_dy
            total_current += current_density * self.dx

        return total_current


