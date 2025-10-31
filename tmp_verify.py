import numpy as np
from cht_solver import SimulationConfig, ConjugateHeatTransferSolver
cfg = SimulationConfig(nx=81, dt=1.0e-5, total_time=0.03, max_pressure_iterations=600, pressure_tolerance=1e-6)
solver = ConjugateHeatTransferSolver(cfg)
steps = int(cfg.total_time / cfg.dt)
record_temp = []
record_time = []
for step in range(steps):
    solver.step()
    if step % 500 == 0:
        record_temp.append(solver.temperature.copy())
        record_time.append(solver.time)

interface_row = solver.interface_index
fluid_mask = solver.fluid_mask
solid_mask = solver.solid_mask

print('grid shape', solver.temperature.shape)
print('interface row index', interface_row)
print('interface y', solver.y[interface_row])
print('fluid rows count', fluid_mask.sum(axis=1)[interface_row+1])
print('solid rows count above interface', solid_mask.sum(axis=1)[interface_row-1])

T_interface = solver.temperature[interface_row, :]
T_fluid_above = solver.temperature[interface_row+1, :]
T_solid_below = solver.temperature[interface_row-1, :]

print('interface temperature stats', T_interface.min(), T_interface.max())
print('fluid-above minus interface max diff', np.max(np.abs(T_fluid_above - T_interface)))
print('interface minus solid-below max diff', np.max(np.abs(T_interface - T_solid_below)))

q_fluid = solver.k_field[interface_row+1, :] * (T_fluid_above - T_interface) / solver.dy
q_solid = solver.k_field[interface_row, :] * (T_interface - T_solid_below) / solver.dy
print('flux continuity difference RMS', np.linalg.norm(q_fluid + q_solid)/np.sqrt(q_fluid.size))

print('max temperature', solver.temperature.max(), 'min temperature', solver.temperature.min())

