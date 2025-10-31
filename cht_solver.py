"""
Simplified 2D conjugate heat transfer solver.

This module implements a finite-difference solver for a rectangular domain
containing a solid layer beneath a fluid channel. The solver marches the
incompressible Navier–Stokes equations in the fluid and the heat equation in
both regions until a steady state is reached. The implementation follows the
design notes in *Conjugate Heat Transfer Solver and Surrogate Model Analysis*,
emphasising clarity over raw performance so the code is easy to study,
instrument, and visualise inside a notebook.

Key features
------------
* Single structured mesh shared by fluid and solid regions.
* Projection method (Chorin) for incompressible laminar flow.
* Explicit advection / diffusion updates with simple upwinding for stability.
* Variable material properties with harmonic averaging at the fluid–solid
  interface to preserve flux continuity.
* Configurable thermal boundary conditions (inlet temperature, heated plate).

Example
-------
>>> from cht_solver import SimulationConfig, ConjugateHeatTransferSolver
>>> config = SimulationConfig(total_time=0.05)
>>> solver = ConjugateHeatTransferSolver(config)
>>> history = solver.run_until_steady(max_steps=5000)
>>> x, y = solver.grid
>>> T = solver.temperature.copy()
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np


@dataclass
class SimulationConfig:
    """Container for all simulation parameters."""

    length: float = 0.1  # domain length in metres
    height_fluid: float = 0.05  # height of the fluid channel (m)
    height_solid: float = 0.02  # thickness of the solid plate (m)
    nx: int = 64  # number of grid nodes in x-direction
    ny_fluid: int = 51  # nodes assigned to fluid region (including interface)
    ny_solid: int = 21  # nodes assigned to solid region
    dt: float = 5.0e-5  # time step (s)
    total_time: float = 0.2  # default target run time (s)

    # Fluid properties
    fluid_density: float = 1.2  # kg/m^3
    fluid_viscosity: float = 1.8e-5  # Pa·s
    fluid_conductivity: float = 0.026  # W/(m·K)
    fluid_cp: float = 1005.0  # J/(kg·K)

    # Solid properties
    solid_density: float = 2700.0  # kg/m^3
    solid_conductivity: float = 205.0  # W/(m·K)
    solid_cp: float = 900.0  # J/(kg·K)

    # Flow / thermal boundary conditions
    inlet_velocity: float = 2.0  # m/s (uniform profile)
    inlet_temperature: float = 300.0  # K
    solid_bottom_temperature: Optional[float] = 360.0  # K
    solid_bottom_heat_flux: Optional[float] = None  # W/m^2; overrides temp if set

    # Numerical controls
    steady_state_tol: float = 1e-6  # L2 change per step to declare convergence
    max_pressure_iterations: int = 200  # iterations for pressure Poisson solve
    pressure_tolerance: float = 1e-4  # stopping criterion for pressure Poisson

    def __post_init__(self) -> None:
        if self.nx < 4:
            raise ValueError("nx must be >= 4 for finite-difference stencils.")
        if self.ny_fluid < 4 or self.ny_solid < 4:
            raise ValueError("Need at least 4 nodes per region to form stencils.")
        if (
            self.solid_bottom_temperature is None
            and self.solid_bottom_heat_flux is None
        ):
            raise ValueError(
                "Specify either solid_bottom_temperature or solid_bottom_heat_flux."
            )
        if self.dt <= 0.0:
            raise ValueError("dt must be positive.")
        dy_fluid = self.height_fluid / (self.ny_fluid - 1)
        dy_solid = self.height_solid / (self.ny_solid - 1)
        if not np.isclose(dy_fluid, dy_solid, rtol=1e-6, atol=1e-9):
            raise ValueError(
                "Uniform grid requires matching dy in fluid and solid. "
                "Adjust ny_fluid / ny_solid so height/(ny-1) is identical."
            )

    @property
    def total_height(self) -> float:
        return self.height_fluid + self.height_solid

    @property
    def ny_total(self) -> int:
        # Interface node is shared by both regions, avoid double counting.
        return self.ny_fluid + self.ny_solid - 1


class ConjugateHeatTransferSolver:
    """
    Conjugate heat transfer solver on a structured grid.

    Parameters
    ----------
    config:
        SimulationConfig with geometric, material, and numerical settings.
    """

    def __init__(self, config: SimulationConfig) -> None:
        self.cfg = config
        self.nx = config.nx
        self.ny = config.ny_total
        self.dx = config.length / (config.nx - 1)
        self.dy = config.total_height / (self.ny - 1)
        self.x = np.linspace(0.0, config.length, config.nx)
        self.y = np.linspace(0.0, config.total_height, self.ny)

        self.interface_index = config.ny_solid - 1  # last solid row

        self.u = np.zeros((self.ny, self.nx), dtype=np.float64)
        self.v = np.zeros_like(self.u)
        self.p = np.zeros_like(self.u)
        self.temperature = np.full_like(self.u, config.inlet_temperature)

        # Region masks
        self.solid_mask = np.zeros_like(self.u, dtype=bool)
        self.solid_mask[: config.ny_solid, :] = True
        self.fluid_mask = ~self.solid_mask

        # Material fields
        self.k_field = np.where(
            self.fluid_mask, config.fluid_conductivity, config.solid_conductivity
        )
        rho_cp_fluid = config.fluid_density * config.fluid_cp
        rho_cp_solid = config.solid_density * config.solid_cp
        self.rho_cp_field = np.where(self.fluid_mask, rho_cp_fluid, rho_cp_solid)
        self.rho_field = np.where(
            self.fluid_mask, config.fluid_density, config.solid_density
        )
        self.nu = config.fluid_viscosity / config.fluid_density

        self.time = 0.0
        self.step_id = 0

        # Initialise a uniform flow to reduce start-up transients.
        self.u[self.fluid_mask] = config.inlet_velocity
        self._apply_velocity_bcs()
        self._apply_temperature_bcs()

    # ------------------------------------------------------------------
    # User-facing API
    # ------------------------------------------------------------------

    @property
    def grid(self) -> tuple[np.ndarray, np.ndarray]:
        """Return meshgrid arrays for convenience in visualisation."""
        return np.meshgrid(self.x, self.y)

    def snapshot(self) -> Dict[str, np.ndarray]:
        """Return a copy of the current fields for external use."""
        return {
            "u": self.u.copy(),
            "v": self.v.copy(),
            "p": self.p.copy(),
            "T": self.temperature.copy(),
            "mask_fluid": self.fluid_mask.copy(),
            "mask_solid": self.solid_mask.copy(),
        }

    def run_until_steady(self, max_steps: int | None = None) -> Dict[str, float]:
        """
        March the solution forward until the steady-state tolerance is met.

        Parameters
        ----------
        max_steps:
            Optional hard limit on the number of time steps. Defaults to the
            number implied by cfg.total_time.

        Returns
        -------
        dict
            Diagnostics containing the final time, number of steps, and the last
            residual norms.
        """
        if max_steps is None:
            max_steps = int(np.ceil(self.cfg.total_time / self.cfg.dt))

        residual_u = np.inf
        residual_T = np.inf

        for _ in range(max_steps):
            res = self.step()
            residual_u = res["velocity_residual"]
            residual_T = res["temperature_residual"]
            if max(residual_u, residual_T) < self.cfg.steady_state_tol:
                break

        return {
            "time": self.time,
            "steps": self.step_id,
            "velocity_residual": residual_u,
            "temperature_residual": residual_T,
        }

    # ------------------------------------------------------------------
    # Core numerics
    # ------------------------------------------------------------------

    def step(self) -> Dict[str, float]:
        """Advance all fields by one time step."""
        dt = self.cfg.dt

        u_old = self.u.copy()
        v_old = self.v.copy()
        T_old = self.temperature.copy()

        u_star = self.u.copy()
        v_star = self.v.copy()

        # Momentum equation (explicit advection + diffusion).
        adv_u = self._advect_scalar(self.u, self.v, self.u)
        adv_v = self._advect_scalar(self.u, self.v, self.v)
        lap_u = self._laplacian(self.u)
        lap_v = self._laplacian(self.v)

        u_star[self.fluid_mask] += dt * (-adv_u[self.fluid_mask] + self.nu * lap_u[self.fluid_mask])
        v_star[self.fluid_mask] += dt * (-adv_v[self.fluid_mask] + self.nu * lap_v[self.fluid_mask])

        # Enforce that the solid interior remains at rest.
        u_star[self.solid_mask] = 0.0
        v_star[self.solid_mask] = 0.0

        # Pressure projection.
        rhs = self._build_pressure_rhs(u_star, v_star)
        self._solve_pressure_poisson(rhs)

        grad_p_x = (self.p[:, 2:] - self.p[:, :-2]) / (2.0 * self.dx)
        grad_p_y = (self.p[2:, :] - self.p[:-2, :]) / (2.0 * self.dy)

        # Correct velocities.
        u_corrected = u_star.copy()
        v_corrected = v_star.copy()
        u_corrected[:, 1:-1] -= dt / self.cfg.fluid_density * grad_p_x
        v_corrected[1:-1, :] -= dt / self.cfg.fluid_density * grad_p_y

        self.u = u_corrected
        self.v = v_corrected
        self._apply_velocity_bcs()

        # Temperature equation (advection in fluid + diffusion everywhere).
        adv_T = self._advect_scalar(self.u, self.v, self.temperature)
        adv_T[~self.fluid_mask] = 0.0  # no advection in the solid
        diffusion_T = self._heat_diffusion(self.temperature)

        T_new = self.temperature + dt * (-adv_T + diffusion_T)
        self.temperature = T_new
        self._apply_temperature_bcs()

        # Diagnostics
        velocity_residual = self._rms(self.u - u_old) + self._rms(self.v - v_old)
        temperature_residual = self._rms(self.temperature - T_old)
        divergence = np.linalg.norm(self._compute_divergence(self.u, self.v))

        self.time += dt
        self.step_id += 1

        return {
            "velocity_residual": velocity_residual,
            "temperature_residual": temperature_residual,
            "divergence_norm": divergence,
        }

    # ------------------------------------------------------------------
    # Helper routines
    # ------------------------------------------------------------------

    def _apply_velocity_bcs(self) -> None:
        """Impose velocity boundary conditions on u and v."""
        # Inlet: uniform velocity, zero normal component.
        self.u[:, 0] = np.where(self.fluid_mask[:, 0], self.cfg.inlet_velocity, 0.0)
        self.v[:, 0] = 0.0

        # Outlet: zero-gradient (copy from interior).
        self.u[:, -1] = self.u[:, -2]
        self.v[:, -1] = self.v[:, -2]

        # Top wall (fluid channel roof): no-slip.
        self.u[-1, :] = 0.0
        self.v[-1, :] = 0.0

        # Interface (fluid touching solid) is treated as a no-slip wall.
        self.u[self.interface_index, :] = 0.0
        self.v[self.interface_index, :] = 0.0

        # Solid region remains motionless.
        self.u[self.solid_mask] = 0.0
        self.v[self.solid_mask] = 0.0

    def _apply_temperature_bcs(self) -> None:
        """Impose temperature boundary conditions."""
        # Inlet temperature (Dirichlet) on the fluid portion.
        self.temperature[self.fluid_mask & (np.arange(self.nx) == 0)[None, :]] = self.cfg.inlet_temperature

        # Outlet: zero-gradient (copy).
        self.temperature[:, -1] = self.temperature[:, -2]

        # Top wall: adiabatic (zero-normal gradient).
        self.temperature[-1, :] = self.temperature[-2, :]

        # Bottom boundary (solid face).
        if self.cfg.solid_bottom_heat_flux is not None:
            k_bottom = self.k_field[0, :]
            self.temperature[0, :] = self.temperature[1, :] + (
                self.cfg.solid_bottom_heat_flux * self.dy / k_bottom
            )
        elif self.cfg.solid_bottom_temperature is not None:
            self.temperature[0, :] = self.cfg.solid_bottom_temperature

    def _advect_scalar(self, u: np.ndarray, v: np.ndarray, phi: np.ndarray) -> np.ndarray:
        """Compute first-order upwind advection of scalar field phi."""
        adv = np.zeros_like(phi)

        # x-direction upwind
        phi_x_forward = np.empty_like(phi)
        phi_x_backward = np.empty_like(phi)
        phi_x_forward[:, :-1] = phi[:, 1:]
        phi_x_forward[:, -1] = phi[:, -1]
        phi_x_backward[:, 1:] = phi[:, :-1]
        phi_x_backward[:, 0] = phi[:, 0]

        flux_x_pos = (phi - phi_x_backward) / self.dx
        flux_x_neg = (phi_x_forward - phi) / self.dx

        adv += np.where(u >= 0.0, u * flux_x_pos, u * flux_x_neg)

        # y-direction upwind
        phi_y_forward = np.empty_like(phi)
        phi_y_backward = np.empty_like(phi)
        phi_y_forward[:-1, :] = phi[1:, :]
        phi_y_forward[-1, :] = phi[-1, :]
        phi_y_backward[1:, :] = phi[:-1, :]
        phi_y_backward[0, :] = phi[0, :]

        flux_y_pos = (phi - phi_y_backward) / self.dy
        flux_y_neg = (phi_y_forward - phi) / self.dy

        adv += np.where(v >= 0.0, v * flux_y_pos, v * flux_y_neg)

        return adv

    def _laplacian(self, field: np.ndarray) -> np.ndarray:
        """Second-order central-difference Laplacian."""
        lap = np.zeros_like(field)
        lap[1:-1, 1:-1] = (
            (field[1:-1, 2:] - 2.0 * field[1:-1, 1:-1] + field[1:-1, :-2]) / self.dx**2
            + (field[2:, 1:-1] - 2.0 * field[1:-1, 1:-1] + field[:-2, 1:-1]) / self.dy**2
        )
        return lap

    def _heat_diffusion(self, temperature: np.ndarray) -> np.ndarray:
        """Compute diffusion term with variable conductivity."""
        diffusion = np.zeros_like(temperature)

        Tc = temperature[1:-1, 1:-1]
        rho_cp = self.rho_cp_field[1:-1, 1:-1]

        T_e = temperature[1:-1, 2:]
        T_w = temperature[1:-1, :-2]
        T_n = temperature[2:, 1:-1]
        T_s = temperature[:-2, 1:-1]

        k_c = self.k_field[1:-1, 1:-1]
        k_e = self._harmonic_mean(k_c, self.k_field[1:-1, 2:])
        k_w = self._harmonic_mean(k_c, self.k_field[1:-1, :-2])
        k_n = self._harmonic_mean(k_c, self.k_field[2:, 1:-1])
        k_s = self._harmonic_mean(k_c, self.k_field[:-2, 1:-1])

        diff_core = (
            (k_e * (T_e - Tc) - k_w * (Tc - T_w)) / self.dx**2
            + (k_n * (T_n - Tc) - k_s * (Tc - T_s)) / self.dy**2
        ) / rho_cp

        diffusion[1:-1, 1:-1] = diff_core
        return diffusion

    @staticmethod
    def _harmonic_mean(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Harmonic mean with guard against zero conductivities."""
        eps = 1e-12
        return 2.0 * a * b / (np.maximum(a + b, eps))

    def _build_pressure_rhs(self, u_star: np.ndarray, v_star: np.ndarray) -> np.ndarray:
        """Right-hand side for the pressure Poisson equation."""
        rhs = np.zeros_like(self.p)
        divergence = self._compute_divergence(u_star, v_star)
        rhs[1:-1, 1:-1] = (self.cfg.fluid_density / self.cfg.dt) * divergence[1:-1, 1:-1]
        rhs[~self.fluid_mask] = 0.0
        return rhs

    def _compute_divergence(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Discrete divergence operator."""
        div = np.zeros_like(u)
        div[1:-1, 1:-1] = (
            (u[1:-1, 2:] - u[1:-1, :-2]) / (2.0 * self.dx)
            + (v[2:, 1:-1] - v[:-2, 1:-1]) / (2.0 * self.dy)
        )
        div[self.solid_mask] = 0.0
        return div

    def _solve_pressure_poisson(self, rhs: np.ndarray) -> None:
        """Gauss–Seidel solve for the pressure Poisson equation."""
        p = self.p
        dx2 = self.dx**2
        dy2 = self.dy**2
        denom = 2.0 * (dx2 + dy2)

        for _ in range(self.cfg.max_pressure_iterations):
            p_old = p.copy()
            p[1:-1, 1:-1] = (
                (
                    (p[1:-1, 2:] + p[1:-1, :-2]) * dy2
                    + (p[2:, 1:-1] + p[:-2, 1:-1]) * dx2
                    - rhs[1:-1, 1:-1] * dx2 * dy2
                )
                / denom
            )

            # Boundary conditions
            p[:, 0] = p[:, 1]  # Neumann at inlet
            p[:, -1] = 0.0  # reference pressure at outlet
            p[0, :] = p[1, :]
            p[-1, :] = p[-2, :]
            p[self.solid_mask] = 0.0

            if np.linalg.norm(p - p_old, ord=np.inf) < self.cfg.pressure_tolerance:
                break

        self.p = p

    @staticmethod
    def _rms(field: np.ndarray) -> float:
        """Root-mean-square of an array."""
        return np.linalg.norm(field) / np.sqrt(field.size)


__all__ = ["SimulationConfig", "ConjugateHeatTransferSolver"]
