import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, CheckButtons
from matplotlib.collections import EllipseCollection
from matplotlib.patches import Circle

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

# ==========================================
# 1. Blow-Up-Proof Cross-Flow Parameters
# ==========================================
r0 = 0.56               # Equilibrium shell radius
lam = 0.75 * r0         # Screening length
eps = 1.20              # Moderate pressure stiffness
gamma_rad = 1.25        # Radial Rayleigh bulk dissipation (original gamma)
gamma_tan = 0.35        # Transverse Rayleigh shear viscosity (double-cross-product term)
m_part = 1.0            # Particle mass

r_cut = r0 + 3.5 * lam
r_cut_sq = r_cut * r_cut
r_core_min = 0.45 * r0  # Prevents 1/r^3 numerical pole during 3-body pileups

# Unbounded Cross-Flow Domain: x in [-Lx, Lx], y periodic in [-Ly, Ly]
Lx = 7.2
Ly = 2.9
H_domain = 2.0 * Ly
outlet_buffer = 2.5 * r0

lam_w = 0.40 * r0
eps_w = 2.6
gamma_w = 0.85          # No-slip boundary damping on stationary obstacle

pack_scale = 0.90
dx_pack = pack_scale * r0
dy_pack = pack_scale * r0 * np.sqrt(3.0) / 2.0
inlet_rows = int(np.floor(H_domain / dy_pack))
inlet_y_base = -Ly + 0.5 * (H_domain - (inlet_rows - 1) * dy_pack)

dt = 0.0012             # Smaller substep prevents explicit Verlet overshoot
steps_per_frame = 10

# ==========================================
# 2. Precompute Shell & Cylinder Constants
# ==========================================
E0 = np.exp(-2.0 * r0 / lam)
Cr = (4.0 * E0 * (1.0 + E0)) / ((1.0 - E0) ** 3)
Ca = (4.0 * E0 * (1.0 - E0)) / ((1.0 + E0) ** 3)

d0_w = 0.30 * r0
Ew0 = np.exp(-2.0 * d0_w / lam_w)
Cr_w = (4.0 * Ew0 * (1.0 + Ew0)) / ((1.0 - Ew0) ** 3)

x_min_grid = -Lx - r0
x_max_grid = Lx + outlet_buffer + r0
nx_cells = max(1, int(np.ceil((x_max_grid - x_min_grid) / r_cut)))
ny_cells = max(1, int(np.ceil(H_domain / r_cut)))
num_cells = nx_cells * ny_cells

# ==========================================
# 3. Physics Kernel (De-Singularized + Radial/Transverse Dissipation)
# ==========================================
if HAS_NUMBA:
    @njit(fastmath=True)
    def compute_forces_numba(pos, vel, obs_on, obs_x, obs_y, obs_r, v_in, g_rad, g_tan):
        n = pos.shape[0]
        forces = np.zeros((n, 2), dtype=np.float64)
        f_drag = 0.0
        f_lift = 0.0
        if n == 0:
            return forces, f_drag, f_lift

        head = np.full(num_cells, -1, dtype=np.int32)
        nxt = np.full(n, -1, dtype=np.int32)

        for i in range(n):
            cx = int((pos[i, 0] - x_min_grid) / r_cut)
            cy = int((pos[i, 1] + Ly) / r_cut)
            if cx < 0: cx = 0
            elif cx >= nx_cells: cx = nx_cells - 1
            if cy < 0: cy = 0
            elif cy >= ny_cells: cy = ny_cells - 1
            cid = cy * nx_cells + cx
            nxt[i] = head[cid]
            head[cid] = i

        inv_lam = 1.0 / lam
        neg_two_inv_lam = -2.0 * inv_lam
        f_scale = 2.0 * eps * inv_lam

        for i in range(n):
            xi, yi = pos[i, 0], pos[i, 1]
            vxi, vyi = vel[i, 0], vel[i, 1]

            cx0 = int((xi - x_min_grid) / r_cut)
            cy0 = int((yi + Ly) / r_cut)
            if cx0 < 0: cx0 = 0
            elif cx0 >= nx_cells: cx0 = nx_cells - 1
            if cy0 < 0: cy0 = 0
            elif cy0 >= ny_cells: cy0 = ny_cells - 1

            fx_acc = 0.0
            fy_acc = 0.0

            for dy_c in range(-1, 2):
                cy = (cy0 + dy_c) % ny_cells
                for dx_c in range(-1, 2):
                    cx = cx0 + dx_c
                    if cx < 0 or cx >= nx_cells:
                        continue
                    j = head[cy * nx_cells + cx]
                    while j != -1:
                        if j > i:
                            dx = xi - pos[j, 0]
                            dy = yi - pos[j, 1]
                            if dy > Ly:
                                dy -= H_domain
                            elif dy < -Ly:
                                dy += H_domain

                            r2 = dx * dx + dy * dy
                            if 1e-12 < r2 < r_cut_sq:
                                dist = np.sqrt(r2)
                                inv_dist = 1.0 / dist
                                rx = dx * inv_dist
                                ry = dy * inv_dist

                                # Smooth core cap prevents 1/r^3 blow-up during multi-body compression
                                eff_dist = dist if dist > r_core_min else r_core_min
                                E = np.exp(neg_two_inv_lam * eff_dist)
                                omE = 1.0 - E
                                opE = 1.0 + E

                                rep = (4.0 * E * opE) / (omE * omE * omE * Cr)
                                att = (4.0 * E * omE) / (opE * opE * opE * Ca)
                                f_cons = f_scale * (rep - 0.20 * att)
                                if dist < r_core_min:
                                    f_cons += 45.0 * (r_core_min - dist)

                                # Decompose relative velocity into radial and transverse (shear) components
                                dvx = vxi - vel[j, 0]
                                dvy = vyi - vel[j, 1]
                                v_rad = dvx * rx + dvy * ry
                                v_tan_x = dvx - v_rad * rx
                                v_tan_y = dvy - v_rad * ry

                                sech2_w = (4.0 * E) / (opE * opE)
                                f_rad_tot = f_cons - g_rad * sech2_w * v_rad

                                # Total pairwise force = radial (conservative + bulk damping) + transverse (shear damping)
                                fx = f_rad_tot * rx - g_tan * sech2_w * v_tan_x
                                fy = f_rad_tot * ry - g_tan * sech2_w * v_tan_y

                                # Vector magnitude clamp preserves direction
                                f_mag_sq = fx * fx + fy * fy
                                if f_mag_sq > 3600.0:  # 60.0^2
                                    scale_f = 60.0 / np.sqrt(f_mag_sq)
                                    fx *= scale_f
                                    fy *= scale_f

                                fx_acc += fx
                                fy_acc += fy
                                forces[j, 0] -= fx
                                forces[j, 1] -= fy
                        j = nxt[j]

            forces[i, 0] += fx_acc
            forces[i, 1] += fy_acc

        inv_lam_w = 1.0 / lam_w
        neg_two_inv_lam_w = -2.0 * inv_lam_w
        w_prefactor = 2.0 * eps_w * inv_lam_w

        for i in range(n):
            if pos[i, 0] < -Lx + 1.5 * dx_pack:
                forces[i, 0] += 5.0 * (v_in - vel[i, 0])
                forces[i, 1] += 3.0 * (0.0 - vel[i, 1])
            elif pos[i, 0] > Lx - 0.5 * dx_pack:
                forces[i, 0] += 3.0 * (v_in - vel[i, 0])

            if obs_on:
                dx_o = pos[i, 0] - obs_x
                dy_o = pos[i, 1] - obs_y
                if dy_o > Ly:
                    dy_o -= H_domain
                elif dy_o < -Ly:
                    dy_o += H_domain

                dist_o = np.sqrt(dx_o * dx_o + dy_o * dy_o)
                if dist_o > 1e-6:
                    surf_d = dist_o - obs_r
                    if surf_d < 4.0 * lam_w:
                        rx_o = dx_o / dist_o
                        ry_o = dy_o / dist_o
                        tx_o = -ry_o
                        ty_o = rx_o

                        v_norm = vel[i, 0] * rx_o + vel[i, 1] * ry_o
                        v_tang = vel[i, 0] * tx_o + vel[i, 1] * ty_o

                        eff_d = surf_d if surf_d > 0.15 * lam_w else 0.15 * lam_w
                        Eo = np.exp(neg_two_inv_lam_w * eff_d)
                        omEo, opEo = 1.0 - Eo, 1.0 + Eo
                        w_o = (4.0 * Eo) / (opEo * opEo)
                        fo_rep = w_prefactor * ((4.0 * Eo * opEo) / (omEo**3 * Cr_w))
                        if surf_d < 0.15 * lam_w:
                            fo_rep += 85.0 * (0.15 * lam_w - surf_d)

                        fo_norm = fo_rep - gamma_w * w_o * v_norm
                        fo_tang = -gamma_w * w_o * v_tang
                        if fo_norm > 80.0:
                            fo_norm = 80.0

                        fx_on_part = fo_norm * rx_o + fo_tang * tx_o
                        fy_on_part = fo_norm * ry_o + fo_tang * ty_o

                        forces[i, 0] += fx_on_part
                        forces[i, 1] += fy_on_part

                        f_drag -= fx_on_part
                        f_lift -= fy_on_part

        return forces, f_drag, f_lift

    @njit(fastmath=True)
    def step_verlet_numba(pos, vel, acc, steps, dt, obs_on, obs_x, obs_y, obs_r, v_in, g_rad, g_tan):
        n = pos.shape[0]
        inv_m = 1.0 / m_part
        drag_acc = 0.0
        lift_acc = 0.0
        v_max = 3.2 * max(v_in, 1.0)
        v_max_sq = v_max * v_max
        min_dist = obs_r + 0.02 * r0

        for _ in range(steps):
            if n > 0:
                vel_half = vel + 0.5 * acc * dt
                pos += vel_half * dt
                for i in range(n):
                    if pos[i, 1] >= Ly:
                        pos[i, 1] -= H_domain
                    elif pos[i, 1] < -Ly:
                        pos[i, 1] += H_domain

                    if obs_on:
                        dx_o = pos[i, 0] - obs_x
                        dy_o = pos[i, 1] - obs_y
                        if dy_o > Ly:
                            dy_o -= H_domain
                        elif dy_o < -Ly:
                            dy_o += H_domain
                        d_o = np.sqrt(dx_o * dx_o + dy_o * dy_o)
                        if 1e-6 < d_o < min_dist:
                            rx_o = dx_o / d_o
                            ry_o = dy_o / d_o
                            pos[i, 0] += 0.4 * (min_dist - d_o) * rx_o
                            pos[i, 1] += 0.4 * (min_dist - d_o) * ry_o
                            vn = vel_half[i, 0] * rx_o + vel_half[i, 1] * ry_o
                            if vn < 0.0:
                                vel_half[i, 0] -= 0.7 * vn * rx_o
                                vel_half[i, 1] -= 0.7 * vn * ry_o

                vel_pred = vel + acc * dt
                forces, fd, fl = compute_forces_numba(
                    pos, vel_pred, obs_on, obs_x, obs_y, obs_r, v_in, g_rad, g_tan
                )
                acc = forces * inv_m
                vel = vel_half + 0.5 * acc * dt

                for i in range(n):
                    v2 = vel[i, 0] * vel[i, 0] + vel[i, 1] * vel[i, 1]
                    if v2 > v_max_sq:
                        scale = v_max / np.sqrt(v2)
                        vel[i, 0] *= scale
                        vel[i, 1] *= scale

                drag_acc += fd
                lift_acc += fl
        return pos, vel, acc, drag_acc / max(1, steps), lift_acc / max(1, steps)

else:
    def compute_forces_numpy(pos, vel, obs_on, obs_x, obs_y, obs_r, v_in, g_rad, g_tan):
        n = pos.shape[0]
        if n == 0:
            return np.zeros((0, 2)), 0.0, 0.0
        iu, ju = np.triu_indices(n, k=1)
        dx = pos[iu, 0] - pos[ju, 0]
        dy = pos[iu, 1] - pos[ju, 1]
        dy -= H_domain * np.round(dy / H_domain)
        r2 = dx * dx + dy * dy
        m = (r2 > 1e-12) & (r2 < r_cut_sq)

        iu, ju = iu[m], ju[m]
        dx, dy, r2 = dx[m], dy[m], r2[m]
        dist = np.sqrt(r2)
        inv_dist = 1.0 / dist
        rx, ry = dx * inv_dist, dy * inv_dist

        eff_dist = np.maximum(dist, r_core_min)
        E = np.exp((-2.0 / lam) * eff_dist)
        omE, opE = 1.0 - E, 1.0 + E
        f_scale = (2.0 * eps) / lam
        rep = (4.0 * E * opE) / (omE ** 3 * Cr)
        att = (4.0 * E * omE) / (opE ** 3 * Ca)
        f_cons = f_scale * (rep - 0.20 * att)
        f_cons += np.where(dist < r_core_min, 45.0 * (r_core_min - dist), 0.0)

        # Radial and transverse (shear) relative velocity decomposition
        dvx = vel[iu, 0] - vel[ju, 0]
        dvy = vel[iu, 1] - vel[ju, 1]
        v_rad = dvx * rx + dvy * ry
        v_tan_x = dvx - v_rad * rx
        v_tan_y = dvy - v_rad * ry

        sech2_w = (4.0 * E) / (opE ** 2)
        f_rad_tot = f_cons - g_rad * sech2_w * v_rad

        fx = f_rad_tot * rx - g_tan * sech2_w * v_tan_x
        fy = f_rad_tot * ry - g_tan * sech2_w * v_tan_y

        f_mag = np.hypot(fx, fy)
        over = f_mag > 60.0
        if np.any(over):
            scale_f = 60.0 / f_mag[over]
            fx[over] *= scale_f
            fy[over] *= scale_f

        f_vec = np.zeros((n, 2), dtype=np.float64)
        np.add.at(f_vec[:, 0], iu, fx)
        np.add.at(f_vec[:, 1], iu, fy)
        np.add.at(f_vec[:, 0], ju, -fx)
        np.add.at(f_vec[:, 1], ju, -fy)

        inlet_mask = pos[:, 0] < -Lx + 1.5 * dx_pack
        f_vec[inlet_mask, 0] += 5.0 * (v_in - vel[inlet_mask, 0])
        f_vec[inlet_mask, 1] -= 3.0 * vel[inlet_mask, 1]

        outlet_mask = pos[:, 0] > Lx - 0.5 * dx_pack
        f_vec[outlet_mask, 0] += 3.0 * (v_in - vel[outlet_mask, 0])

        f_drag, f_lift = 0.0, 0.0
        if obs_on:
            dx_o = pos[:, 0] - obs_x
            dy_o = pos[:, 1] - obs_y
            dy_o -= H_domain * np.round(dy_o / H_domain)
            dist_o = np.maximum(np.sqrt(dx_o**2 + dy_o**2), 1e-6)
            rx_o, ry_o = dx_o / dist_o, dy_o / dist_o
            tx_o, ty_o = -ry_o, rx_o

            surf_d = dist_o - obs_r
            omask = surf_d < 4.0 * lam_w
            if np.any(omask):
                idx = np.where(omask)[0]
                sd = surf_d[idx]
                eff_d = np.maximum(sd, 0.15 * lam_w)
                Eo = np.exp((-2.0 / lam_w) * eff_d)
                w_o = (4.0 * Eo) / ((1.0 + Eo) ** 2)
                fo_rep = (2.0 * eps_w / lam_w) * ((4.0 * Eo * (1.0 + Eo)) / ((1.0 - Eo) ** 3 * Cr_w))
                fo_rep += np.where(sd < 0.15 * lam_w, 85.0 * (0.15 * lam_w - sd), 0.0)

                v_norm = vel[idx, 0] * rx_o[idx] + vel[idx, 1] * ry_o[idx]
                v_tang = vel[idx, 0] * tx_o[idx] + vel[idx, 1] * ty_o[idx]

                fo_norm = np.minimum(fo_rep - gamma_w * w_o * v_norm, 80.0)
                fo_tang = -gamma_w * w_o * v_tang

                fx_on_part = fo_norm * rx_o[idx] + fo_tang * tx_o[idx]
                fy_on_part = fo_norm * ry_o[idx] + fo_tang * ty_o[idx]

                f_vec[idx, 0] += fx_on_part
                f_vec[idx, 1] += fy_on_part
                f_drag -= float(np.sum(fx_on_part))
                f_lift -= float(np.sum(fy_on_part))

        return f_vec, f_drag, f_lift

    def step_verlet_numpy(pos, vel, acc, steps, dt, obs_on, obs_x, obs_y, obs_r, v_in, g_rad, g_tan):
        drag_acc, lift_acc = 0.0, 0.0
        v_max = 3.2 * max(v_in, 1.0)
        min_dist = obs_r + 0.02 * r0
        for _ in range(steps):
            if len(pos) > 0:
                vel_half = vel + 0.5 * acc * dt
                pos += vel_half * dt
                pos[:, 1] = ((pos[:, 1] + Ly) % H_domain) - Ly

                if obs_on:
                    dx_o = pos[:, 0] - obs_x
                    dy_o = pos[:, 1] - obs_y
                    dy_o -= H_domain * np.round(dy_o / H_domain)
                    d_o = np.sqrt(dx_o**2 + dy_o**2)
                    inside = (d_o > 1e-6) & (d_o < min_dist)
                    if np.any(inside):
                        rx_o = dx_o[inside] / d_o[inside]
                        ry_o = dy_o[inside] / d_o[inside]
                        pos[inside, 0] += 0.4 * (min_dist - d_o[inside]) * rx_o
                        pos[inside, 1] += 0.4 * (min_dist - d_o[inside]) * ry_o
                        vn = vel_half[inside, 0] * rx_o + vel_half[inside, 1] * ry_o
                        inward = vn < 0.0
                        if np.any(inward):
                            idx_in = np.where(inside)[0][inward]
                            vel_half[idx_in, 0] -= 0.7 * vn[inward] * rx_o[inward]
                            vel_half[idx_in, 1] -= 0.7 * vn[inward] * ry_o[inward]

                vel_pred = vel + acc * dt
                forces, fd, fl = compute_forces_numpy(
                    pos, vel_pred, obs_on, obs_x, obs_y, obs_r, v_in, g_rad, g_tan
                )
                acc = forces / m_part
                vel = vel_half + 0.5 * acc * dt

                speeds = np.linalg.norm(vel, axis=1)
                too_fast = speeds > v_max
                if np.any(too_fast):
                    vel[too_fast] *= (v_max / speeds[too_fast])[:, None]

                drag_acc += fd
                lift_acc += fl
        return pos, vel, acc, drag_acc / max(1, steps), lift_acc / max(1, steps)

# ==========================================
# 4. Pre-Filled Cross-Flow, Spawner & Outlet Deleter
# ==========================================
pos = np.zeros((0, 2), dtype=np.float64)
vel = np.zeros((0, 2), dtype=np.float64)
acc = np.zeros((0, 2), dtype=np.float64)

state = {
    "v_in": 1.45,
    "obs_on": True,
    "obs_x": -1.6,
    "obs_y": 0.0,
    "obs_r": 0.72,
    "g_rad": gamma_rad,
    "g_tan": gamma_tan,
    "show_shells": False,
    "dist_since_inject": 0.0,
    "inlet_col_idx": 0,
    "total_in": 0,
    "total_out": 0,
    "drag_ema": 0.0,
    "lift_ema": 0.0
}

def initialize_free_stream():
    global pos, vel, acc
    pts = []
    x = -Lx
    col_idx = 0
    while x <= Lx + outlet_buffer:
        y_stagger = (0.5 * dy_pack) if (col_idx % 2 == 1) else 0.0
        for row in range(inlet_rows):
            y = inlet_y_base + row * dy_pack + y_stagger
            if y >= Ly:
                y -= H_domain
            if state["obs_on"]:
                dist_obs = np.hypot(x - state["obs_x"], y - state["obs_y"])
                if dist_obs < state["obs_r"] + 0.35 * r0:
                    continue
            pts.append([x, y])
        x += dx_pack
        col_idx += 1

    pos = np.array(pts, dtype=np.float64)
    vel = np.zeros_like(pos)
    vel[:, 0] = state["v_in"]
    acc = np.zeros_like(pos)
    state["inlet_col_idx"] = col_idx
    state["dist_since_inject"] = 0.0

def inject_inlet_column():
    global pos, vel, acc
    col_idx = state["inlet_col_idx"]
    y_stagger = (0.5 * dy_pack) if (col_idx % 2 == 1) else 0.0

    new_pts = []
    min_clearance_sq = (0.65 * dx_pack) ** 2
    for row in range(inlet_rows):
        y = inlet_y_base + row * dy_pack + y_stagger
        if y >= Ly:
            y -= H_domain
        if len(pos) > 0:
            dx = pos[:, 0] - (-Lx)
            dy = pos[:, 1] - y
            dy -= H_domain * np.round(dy / H_domain)
            if np.min(dx * dx + dy * dy) < min_clearance_sq:
                continue
        new_pts.append([-Lx, y])

    state["inlet_col_idx"] += 1
    if not new_pts:
        return

    new_pts = np.array(new_pts, dtype=np.float64)
    new_vels = np.zeros_like(new_pts)
    new_vels[:, 0] = state["v_in"]

    pos = np.vstack([pos, new_pts])
    vel = np.vstack([vel, new_vels])
    acc = np.vstack([acc, np.zeros_like(new_pts)])
    state["total_in"] += len(new_pts)

def prune_outlet_particles():
    global pos, vel, acc
    if len(pos) == 0:
        return
    keep = (pos[:, 0] <= Lx + outlet_buffer) & (pos[:, 0] >= -Lx - 1.5 * dx_pack)
    removed = int(np.sum(~keep))
    if removed > 0:
        pos = pos[keep]
        vel = vel[keep]
        acc = acc[keep]
        state["total_out"] += removed

initialize_free_stream()
step_fn = step_verlet_numba if HAS_NUMBA else step_verlet_numpy

pos, vel, acc, _, _ = step_fn(
    pos, vel, acc, 1, dt,
    state["obs_on"], state["obs_x"], state["obs_y"], state["obs_r"],
    state["v_in"], state["g_rad"], state["g_tan"]
)

# ==========================================
# 5. Fast Blitted Visualization & Interactive Controls
# ==========================================
fig, ax = plt.subplots(figsize=(11.0, 6.2))
plt.subplots_adjust(bottom=0.28)

ax.set_xlim(-Lx, Lx)
ax.set_ylim(-Ly, Ly)
ax.set_aspect('equal')
ax.set_facecolor('#0f111a')
backend_tag = "Numba JIT" if HAS_NUMBA else "NumPy Sparse"
ax.set_title(f"Stabilized Cross-Flow Around Obstacle — Bulk & Shear Viscosity ({backend_tag})", fontsize=11.5)

ax.axvline(-Lx + 0.04, color='#22c55e', lw=2.5, alpha=0.8, label='Free-Stream Inlet')
ax.axvline(Lx - 0.04, color='#f43f5e', lw=2.5, ls='--', alpha=0.8, label='Absorbing Outlet')

obs_patch = Circle((state["obs_x"], state["obs_y"]), state["obs_r"],
                   facecolor='#334155', edgecolor='#cbd5e1', lw=1.5, zorder=5)
ax.add_patch(obs_patch)

force_line, = ax.plot([], [], color='#facc15', lw=2.5, zorder=7, animated=True)
force_tip, = ax.plot([], [], marker='o', markersize=6, color='#facc15', zorder=7, animated=True)

init_speeds = np.linalg.norm(vel, axis=1)
core_scatter = ax.scatter(
    pos[:, 0], pos[:, 1], c=init_speeds, s=28, cmap='turbo',
    vmin=0.2, vmax=2.2 * state["v_in"], zorder=4, animated=True
)
cbar = plt.colorbar(core_scatter, ax=ax, pad=0.015, fraction=0.025)
cbar.set_label('Flow Speed |v|', color='black', fontsize=9)

def make_shell_collection(positions, visible=False):
    if not visible or len(positions) == 0:
        return EllipseCollection([], [], [], units='xy', offsets=np.empty((0, 2)), transOffset=ax.transData, animated=True)
    n = len(positions)
    return EllipseCollection(
        np.full(n, r0), np.full(n, r0), np.zeros(n), units='xy',
        offsets=positions, transOffset=ax.transData,
        facecolors='none', edgecolors='#38bdf8', alpha=0.22, linewidths=0.9, zorder=3, animated=True
    )

shell_col = make_shell_collection(pos, state["show_shells"])
ax.add_collection(shell_col)

status_text = ax.text(
    0.015, 0.95, '', transform=ax.transAxes, color='white',
    fontsize=9.2, family='monospace', verticalalignment='top', animated=True,
    bbox=dict(boxstyle='round,pad=0.3', facecolor='#0f111a', edgecolor='#334155', alpha=0.8)
)
ax.legend(loc='upper right', facecolor='#1e293b', edgecolor='none', labelcolor='white', fontsize=9)

ax_vin = plt.axes([0.16, 0.17, 0.41, 0.028])
ax_rad = plt.axes([0.16, 0.115, 0.41, 0.028])
ax_tan = plt.axes([0.16, 0.06, 0.41, 0.028])
s_vin = Slider(ax_vin, 'Flow Speed', 0.5, 2.5, valinit=state["v_in"])
s_rad = Slider(ax_rad, 'Obstacle Radius', 0.35, 1.25, valinit=state["obs_r"])
s_tan = Slider(ax_tan, 'Shear Viscosity', 0.0, 2.0, valinit=state["g_tan"])

def on_vin_changed(val):
    state["v_in"] = val
    core_scatter.set_clim(vmin=0.15 * val, vmax=2.2 * val)
    fig.canvas.draw_idle()

def on_rad_changed(val):
    state["obs_r"] = val
    obs_patch.set_radius(val)
    if len(pos) > 0 and state["obs_on"]:
        dx_o = pos[:, 0] - state["obs_x"]
        dy_o = pos[:, 1] - state["obs_y"]
        d_o = np.sqrt(dx_o**2 + dy_o**2)
        min_d = val + 0.05 * r0
        inside = (d_o > 1e-6) & (d_o < min_d)
        if np.any(inside):
            pos[inside, 0] = state["obs_x"] + min_d * (dx_o[inside] / d_o[inside])
            pos[inside, 1] = state["obs_y"] + min_d * (dy_o[inside] / d_o[inside])
    fig.canvas.draw_idle()

def on_tan_changed(val):
    state["g_tan"] = val

s_vin.on_changed(on_vin_changed)
s_rad.on_changed(on_rad_changed)
s_tan.on_changed(on_tan_changed)

ax_chk = plt.axes([0.63, 0.06, 0.22, 0.135], facecolor='#1e293b')
chk = CheckButtons(ax_chk, ['Obstacle', 'Shell Rings'], [state["obs_on"], state["show_shells"]])
for lbl in chk.labels:
    lbl.set_color('white')
    lbl.set_fontsize(9)

def on_check(label):
    if label == 'Obstacle':
        state["obs_on"] = not state["obs_on"]
        obs_patch.set_visible(state["obs_on"])
        force_line.set_visible(state["obs_on"])
        force_tip.set_visible(state["obs_on"])
        fig.canvas.draw_idle()
    elif label == 'Shell Rings':
        state["show_shells"] = not state["show_shells"]
        shell_col.set_visible(state["show_shells"])

chk.on_clicked(on_check)

# ==========================================
# 6. Animation Loop
# ==========================================
last_count = -1

def update(frame):
    global pos, vel, acc, shell_col, last_count

    dt_frame = dt * steps_per_frame
    dx_step = state["v_in"] * dt_frame
    state["dist_since_inject"] += dx_step
    while state["dist_since_inject"] >= dx_pack:
        inject_inlet_column()
        state["dist_since_inject"] -= dx_pack

    pos, vel, acc, f_drag, f_lift = step_fn(
        pos, vel, acc, steps_per_frame, dt,
        state["obs_on"], state["obs_x"], state["obs_y"], state["obs_r"],
        state["v_in"], state["g_rad"], state["g_tan"]
    )
    prune_outlet_particles()

    alpha_ema = 0.15
    state["drag_ema"] = (1.0 - alpha_ema) * state["drag_ema"] + alpha_ema * f_drag
    state["lift_ema"] = (1.0 - alpha_ema) * state["lift_ema"] + alpha_ema * f_lift

    if state["obs_on"]:
        cx, cy = state["obs_x"], state["obs_y"]
        fx, fy = state["drag_ema"], state["lift_ema"]
        f_mag = np.hypot(fx, fy)
        arrow_scale = 0.08
        max_len = 2.8
        eff_scale = (max_len / f_mag) if (arrow_scale * f_mag > max_len and f_mag > 1e-8) else arrow_scale

        tx = cx + eff_scale * fx
        ty = cy + eff_scale * fy
        force_line.set_data([cx, tx], [cy, ty])
        force_tip.set_data([tx], [ty])

    n = len(pos)
    if n > 0:
        speeds = np.linalg.norm(vel, axis=1)
        core_scatter.set_offsets(pos)
        core_scatter.set_array(speeds)
    else:
        core_scatter.set_offsets(np.empty((0, 2)))
        core_scatter.set_array(np.array([]))

    if state["show_shells"]:
        if n != last_count:
            shell_col.remove()
            shell_col = make_shell_collection(pos, True)
            ax.add_collection(shell_col)
            last_count = n
        elif n > 0:
            shell_col.set_offsets(pos)

    status_text.set_text(
        f"Active: {n:3d} | In: {state['total_in']:4d} | Out: {state['total_out']:4d}\n"
        f"Drag (Fx): {state['drag_ema']:+6.2f} | Lift (Fy): {state['lift_ema']:+6.2f}"
    )
    return [core_scatter, shell_col, force_line, force_tip, status_text]

ani = FuncAnimation(fig, update, frames=4000, interval=16, blit=True)
plt.show()