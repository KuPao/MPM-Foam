import os
import taichi as ti
import numpy as np
write_to_disk = True
write_particle_log = False  # dump every particle to {frame}.txt (slow)
# Try to run on GPU. Use arch=ti.opengl on old GPUs
ti.init(arch=ti.gpu)
dim = 3
quality = 1  # Use a larger value for higher-res simulations
n_grid = 84 * quality
dx, inv_dx = 1 / n_grid, float(n_grid)
dt = 1e-4 / quality
frame_dt = 2e-3
n_frames = 400
particle_spacing = dx / 2  # 8 particles per cell, which resampling relies on

"""foam var"""
# Table I of the paper, converted to SI units (kappa and mu are listed in kPa
# there, yield_stress in Pa).
#   density [kg/m^3], kappa: bulk modulus [Pa], mu: shear modulus [Pa],
#   yield_stress: sigma_Y [Pa], eta: viscosity [Pa s^h],
#   h: Herschel-Bulkley power (< 1 shear thinning, > 1 shear thickening),
#   tear_stress: sigma_T, eta_p: plasticity relaxation coefficient [s]
materials = {
    'shaving_cream': dict(density=77.7, kappa=109.0e3, mu=0.29e3,
                          yield_stress=31.9, eta=27.2, h=0.22,
                          tear_stress=217.5, eta_p=0.35),
    'oobleck': dict(density=1000.0, kappa=109.0e3, mu=11.2e3,
                    yield_stress=0.1, eta=10.0, h=2.8,
                    tear_stress=1.0, eta_p=0.3),
    'viscoplastic': dict(density=1000.0, kappa=109.0e3, mu=11.2e3,
                         yield_stress=0.1, eta=10.0, h=1.0,
                         tear_stress=1.0, eta_p=0.3),
    'smore_interior': dict(density=50.0, kappa=109.0e3, mu=0.08e3,
                           yield_stress=10.0, eta=16.0, h=0.43,
                           tear_stress=15.0, eta_p=0.25),
    'pie': dict(density=275.0, kappa=109.0e3, mu=1.6e3,
                yield_stress=120.0, eta=5.0, h=0.27,
                tear_stress=10.0, eta_p=0.3),
}

# A scene consists of
#   material: a key of materials
#   bodies: pieces of foam, each a dict with
#     shape: 'box' (with corner, its lowest corner, and size, a 3-tuple),
#            'sphere' (with center and radius) or
#            'disc' (with center, radius and thickness, facing the x axis)
#     and optionally velocity
#   obstacles: optional solids, thicker than about 2 dx, each a dict with
#     shape: 'sphere' (with radius) or 'box' (with half_size, a 3-tuple)
#     center, and optionally velocity
#     sticky: True (default) to adhere, False to slide with a friction
#             coefficient
#   view: optional settings for render_gif.py, see there
scenes = {
    'drop': dict(
        material='shaving_cream',
        bodies=[dict(shape='box', corner=(0.5, 0.6, 0.5), size=(0.119,) * 3)],
        view=dict(start=120, end=280)),
    'sphere': dict(
        material='shaving_cream',
        bodies=[dict(shape='box', corner=(0.5, 0.3, 0.5), size=(0.119,) * 3)],
        obstacles=[dict(shape='sphere', center=(0.56, 0.12, 0.56),
                        radius=0.05)],
        view=dict(start=40, end=160)),
    'pins': dict(
        material='smore_interior',
        bodies=[dict(shape='box', corner=(0.43, 0.34, 0.43),
                     size=(0.14, 0.14, 0.14))],
        obstacles=[dict(shape='box', center=(px, py, 0.5),
                        half_size=(0.016, 0.016, 0.13), sticky=False,
                        friction=0.1)
                   for px, py in ((0.5, 0.27), (0.44, 0.18), (0.56, 0.18),
                                  (0.38, 0.09), (0.5, 0.09), (0.62, 0.09))],
        view=dict(center=(0.5, 0.5), width=0.7, azimuth=20, start=20,
                  end=320, step=3)),
    'pie': dict(
        material='pie',
        bodies=[dict(shape='disc', center=(0.64, 0.24, 0.5), radius=0.08,
                     thickness=0.07, velocity=(-8.0, 0.3, 0.0))],
        obstacles=[dict(shape='box', center=(0.36, 0.2, 0.5),
                        half_size=(0.02, 0.17, 0.17)),
                   dict(shape='sphere', center=(0.42, 0.24, 0.5),
                        radius=0.055)],
        view=dict(center=(0.48, 0.5), width=0.64, azimuth=35, start=0,
                  end=100, step=1)),
    'collide': dict(
        material='shaving_cream',
        bodies=[dict(shape='sphere', center=(0.32, 0.22, 0.49), radius=0.06,
                     velocity=(2.5, 0.8, 0.0)),
                dict(shape='sphere', center=(0.68, 0.22, 0.52), radius=0.06,
                     velocity=(-2.5, 0.8, 0.0))],
        view=dict(center=(0.5, 0.5), width=0.66, azimuth=15, start=0,
                  end=220)),
    'plow': dict(
        material='shaving_cream',
        bodies=[dict(shape='box', corner=(0.4, 0.026, 0.4),
                     size=(0.2, 0.08, 0.2))],
        obstacles=[dict(shape='box', center=(0.34, 0.1, 0.5),
                        half_size=(0.02, 0.07, 0.05), velocity=(0.6, 0, 0),
                        sticky=False, friction=0.1)],
        view=dict(center=(0.52, 0.5), width=0.6, azimuth=30, elevation=35,
                  start=0, end=280)),
    'oobleck': dict(
        material='oobleck',
        bodies=[dict(shape='sphere', center=(0.5, 0.32, 0.5), radius=0.07)],
        view=dict(center=(0.5, 0.5), start=60, end=300)),
}
# The environment variable is how render_gif.py --scene selects one
scene = scenes[os.environ.get('FOAM_SCENE', 'drop')]


def sample_body(body):
    """ Particle positions on a regular grid filling a piece of foam """
    if body['shape'] == 'box':
        low, size = np.array(body['corner']), np.array(body['size'])
        inside = None
    else:
        center, radius = np.array(body['center']), body['radius']
        half = np.full(dim, radius)
        if body['shape'] == 'disc':
            half[0] = body['thickness'] / 2
        low, size = center - half + particle_spacing / 2, 2 * half

        def inside(points):
            d = points - center
            if body['shape'] == 'disc':
                d = d[:, 1:]
            return np.linalg.norm(d, axis=1) <= radius
    counts = np.round(size / particle_spacing).astype(int)
    grid = np.stack(np.meshgrid(*map(np.arange, counts), indexing='ij'), -1)
    points = low + particle_spacing * grid.reshape(-1, dim)
    return points if inside is None else points[inside(points)]


body_points = [sample_body(body) for body in scene['bodies']]
initial_x = np.concatenate(body_points).astype(np.float32)
initial_v = np.concatenate(
    [np.tile(body.get('velocity', (0, 0, 0)), (len(points), 1))
     for body, points in zip(scene['bodies'], body_points)]).astype(np.float32)
n_particles = len(initial_x)  # at the start
max_particles = 2 * n_particles  # resampling adds particles up to this limit

material = materials[scene['material']]
density = material['density']
kappa = material['kappa']
mu = material['mu']
yield_stress = material['yield_stress']
eta = material['eta']
h = material['h']
tear_stress = material['tear_stress']
eta_p = material['eta_p']
gravity = -10.0
flip_ratio = 0.95
enable_tearing = True
sticky_walls = True  # foam adheres to the walls; False lets it slide freely
enable_subgrid_removal = True  # drop torn particles too thin to be resolved
enable_resampling = True  # fill numerical voids, merge crowded particles
resample_interval = 50  # substeps
"""foam var"""

obstacles = [dict(dict(velocity=(0, 0, 0), sticky=True, friction=0.0), **o)
             for o in scene.get('obstacles', [])]

"""resampling var, section 6 of the paper"""
r_p = dx / 2  # radius of a particle, and the cell size of the distance grid
alpha_r = (3**0.5 / 2 + 0.01) * r_p  # no insertion this close to a particle
insert_depth = 2.2 * r_p  # only insert this deep below the surface
merge_distance = 0.03 * r_p
dart_levels = 4  # dart cells shrink from dx to dx / 2**(dart_levels - 1)
max_dart_cells = 2**19 * quality**2
subgrid_epsilon = 1e-5
"""resampling var"""

# Nodes with index <= wall_lo or >= wall_hi are inside the domain walls
wall_lo, wall_hi = 2, n_grid - 3

"""particle attribute"""
x = ti.Vector.field(dim, dtype=ti.f32, shape=max_particles)  # position
v = ti.Vector.field(dim, dtype=ti.f32, shape=max_particles)  # velocity
# total deformation gradient (elastic and plastic)
F = ti.Matrix.field(dim, dim, dtype=ti.f32, shape=max_particles)
# volume preserving elastic left Cauchy-Green tensor, det(b) = 1. Between
# Update_Limit_Deformation_Gradient and Plastic_Flow it holds the prediction.
b_e = ti.Matrix.field(dim, dim, dtype=ti.f32, shape=max_particles)
p_m = ti.field(dtype=ti.f32, shape=max_particles)
rho = ti.field(dtype=ti.f32, shape=max_particles)  # initial density
vol = ti.field(dtype=ti.f32, shape=max_particles)  # initial volume
weak = ti.field(dtype=ti.i32, shape=max_particles)
step_count = ti.field(dtype=ti.i32, shape=())
n_alive = ti.field(dtype=ti.i32, shape=())  # particles in use: 0 .. n_alive-1
removed = ti.field(dtype=ti.i32, shape=max_particles)
particle_fields = (x, v, F, b_e, p_m, rho, vol, weak)
# copies used to close the gaps left by removed particles
spare_fields = (
    ti.Vector.field(dim, dtype=ti.f32, shape=max_particles),
    ti.Vector.field(dim, dtype=ti.f32, shape=max_particles),
    ti.Matrix.field(dim, dim, dtype=ti.f32, shape=max_particles),
    ti.Matrix.field(dim, dim, dtype=ti.f32, shape=max_particles),
    ti.field(dtype=ti.f32, shape=max_particles),
    ti.field(dtype=ti.f32, shape=max_particles),
    ti.field(dtype=ti.f32, shape=max_particles),
    ti.field(dtype=ti.i32, shape=max_particles))
"""particle attribute"""

"""grid attribute"""
grid_v = ti.Vector.field(dim, dtype=ti.f32, shape=(n_grid, n_grid, n_grid))
new_grid_v = ti.Vector.field(dim, dtype=ti.f32, shape=(n_grid, n_grid, n_grid))
grid_f = ti.Vector.field(dim, dtype=ti.f32, shape=(n_grid, n_grid, n_grid))
grid_m = ti.field(dtype=ti.f32, shape=(n_grid, n_grid, n_grid))
"""grid attribute"""

"""neighbor search: particles sorted by background grid cell"""
cell_count = ti.field(dtype=ti.i32, shape=(n_grid, n_grid, n_grid))
cell_head = ti.field(dtype=ti.i32, shape=(n_grid, n_grid, n_grid))
cell_fill = ti.field(dtype=ti.i32, shape=(n_grid, n_grid, n_grid))
column_head = ti.field(dtype=ti.i32, shape=(n_grid, n_grid))
cell_particles = ti.field(dtype=ti.i32, shape=max_particles)
nearest = ti.field(dtype=ti.i32, shape=max_particles)
"""neighbor search"""

"""signed distance grid and dart throwing"""
n_sdf = 2 * n_grid + 1
sphere_d = ti.field(dtype=ti.f32, shape=(n_sdf, n_sdf, n_sdf))
sdf = ti.field(dtype=ti.f32, shape=(n_sdf, n_sdf, n_sdf))
dart_cells = ti.Vector.field(dim, dtype=ti.f32, shape=max_dart_cells)
next_dart_cells = ti.Vector.field(dim, dtype=ti.f32, shape=max_dart_cells)
"""signed distance grid and dart throwing"""

obstacle_center = ti.Vector.field(dim, dtype=ti.f32,
                                  shape=max(len(obstacles), 1))

""" particle palette """
ti_palette = ti.field(dtype=ti.i64, shape=256)
ti_palette_index = ti.field(dtype=ti.i64, shape=max_particles)
""" particle palette """


@ti.func
def N(x: float):
    abs_x = ti.abs(x)
    result = 0.0
    if abs_x < 1:
        result = 0.5 * abs_x**3 - abs_x**2 + 2 / 3
    elif abs_x < 2:
        result = -1 / 6 * abs_x**3 + abs_x**2 - 2 * abs_x + 4 / 3
    return result


@ti.func
def N_grad(x: float):
    abs_x = ti.abs(x)
    result = 0.0
    if abs_x < 1:
        result = 1.5 * abs_x**2 - 2 * abs_x
    elif abs_x < 2:
        result = -0.5 * abs_x**2 + 2 * abs_x - 2
    return result * ti.math.sign(x)


@ti.func
def stencil(p):
    """
    First node of the 4x4x4 stencil that a cubic B-spline covers, and N / N'
    for each (node, axis)
    """
    xg = p * inv_dx
    base = ti.floor(xg).cast(int) - 1
    w = ti.Matrix.zero(ti.f32, 4, 3)
    dw = ti.Matrix.zero(ti.f32, 4, 3)
    for n in ti.static(range(4)):
        for d in ti.static(range(3)):
            diff = xg[d] - (base[d] + n)
            w[n, d] = N(diff)
            dw[n, d] = N_grad(diff)
    return base, w, dw


@ti.func
def wip(w, i, j, k):
    return w[i, 0] * w[j, 1] * w[k, 2]


@ti.func
def wip_grad(w, dw, i, j, k):
    return inv_dx * ti.Vector([
        dw[i, 0] * w[j, 1] * w[k, 2],
        w[i, 0] * dw[j, 1] * w[k, 2],
        w[i, 0] * w[j, 1] * dw[k, 2]
    ])


@ti.func
def dev(A):
    return A - (A.trace() / 3) * ti.Matrix.identity(ti.f32, 3)


@ti.func
def diag_matrix(v):
    return ti.Matrix([
        [v[0], 0.0, 0.0],
        [0.0, v[1], 0.0],
        [0.0, 0.0, v[2]]
    ])


# Rotated pair (p, q), and where the upper triangle holds the entries that
# couple p and q to the remaining axis
EIG_PAIRS = ((0, 1, 0, 2, 1, 2), (0, 2, 0, 1, 1, 2), (1, 2, 0, 1, 0, 2))


@ti.func
def eig3x3(A):
    """
    Eigenvalues and eigenvectors (columns) of a symmetric matrix by cyclic
    Jacobi rotations. Unlike closed form solutions it stays accurate for
    (nearly) repeated eigenvalues, which is the common case here.
    """
    D = A
    V = ti.Matrix.identity(ti.f32, 3)
    for _ in range(6):
        for p, q, a, b, k, l in ti.static(EIG_PAIRS):
            if D[p, q] != 0:
                theta = 0.5 * (D[q, q] - D[p, p]) / D[p, q]
                t = 1 / (ti.abs(theta) + ti.sqrt(theta**2 + 1))
                if theta < 0:
                    t = -t
                c = 1 / ti.sqrt(t**2 + 1)
                s = t * c
                # Only the entries that change: full matrix products would
                # take minutes to compile
                D[p, p] -= t * D[p, q]
                D[q, q] += t * D[p, q]
                D[p, q] = 0
                rp, rq = D[a, b], D[k, l]
                D[a, b] = c * rp - s * rq
                D[k, l] = s * rp + c * rq
                for i in ti.static(range(3)):
                    vp, vq = V[i, p], V[i, q]
                    V[i, p] = c * vp - s * vq
                    V[i, q] = s * vp + c * vq
    return ti.Vector([D[0, 0], D[1, 1], D[2, 2]]), V


@ti.func
def plastic_cauchy_green(p):
    """ C^p = F^T (b^e)^-1 F, with the volume change removed """
    return F[p].determinant()**(-2 / 3) * \
        F[p].transpose() @ b_e[p].inverse() @ F[p]


@ti.kernel
def P2G():
    for I in ti.grouped(grid_m):
        grid_v[I] = ti.Vector.zero(ti.f32, dim)
        grid_m[I] = 0

    for p in range(n_alive[None]):
        base, w, dw = stencil(x[p])
        for i, j, k in ti.ndrange(4, 4, 4):
            index = base + ti.Vector([i, j, k])
            weight = wip(w, i, j, k)
            grid_v[index] += weight * p_m[p] * v[p]
            grid_m[index] += weight * p_m[p]

    for I in ti.grouped(grid_m):
        if grid_m[I] > 0:
            grid_v[I] /= grid_m[I]


@ti.kernel
def Compute_Particle_Volumes_and_Densities():
    for p in range(n_alive[None]):
        base, w, dw = stencil(x[p])
        mass = 0.0
        for i, j, k in ti.ndrange(4, 4, 4):
            mass += wip(w, i, j, k) * grid_m[base + ti.Vector([i, j, k])]
        rho[p] = mass / dx**3
        vol[p] = p_m[p] / rho[p]


@ti.kernel
def Detect_Tearing_Part() -> ti.i32:
    n_weak = 0
    for p in range(n_alive[None]):
        weak[p] = int(dev(plastic_cauchy_green(p)).norm() > tear_stress)
        n_weak += weak[p]
    return n_weak


@ti.kernel
def Grid_Force():
    for I in ti.grouped(grid_f):
        grid_f[I] = ti.Vector.zero(ti.f32, dim)

    for p in range(n_alive[None]):
        J = F[p].determinant()
        stress = (1 / J) * (kappa / 2 * (J**2 - 1) *
                            ti.Matrix.identity(ti.f32, 3) + mu * dev(b_e[p]))
        if weak[p] == 1:
            # Torn foam resists compression only
            eigvals, eigvecs = eig3x3(stress)
            stress = eigvecs @ diag_matrix(ti.min(eigvals, 0.0)) @ \
                eigvecs.transpose()

        base, w, dw = stencil(x[p])
        for i, j, k in ti.ndrange(4, 4, 4):
            index = base + ti.Vector([i, j, k])
            grid_f[index] -= vol[p] * J * stress @ wip_grad(w, dw, i, j, k)


@ti.func
def collide(vel, d, in_lo, in_hi):
    """ Velocity after contact with the walls perpendicular to axis d """
    result = vel
    if in_lo or in_hi:
        if ti.static(sticky_walls):
            result = ti.Vector.zero(ti.f32, dim)
        elif in_lo:
            result[d] = ti.max(vel[d], 0.0)
        else:
            result[d] = ti.min(vel[d], 0.0)
    return result


@ti.func
def obstacle_sdf(o: ti.template(), center, pos):
    """ Signed distance to an obstacle, and its outward normal """
    d = pos - center
    dist = 0.0
    normal = ti.Vector([0.0, 1.0, 0.0])
    if ti.static(obstacles[o]['shape'] == 'sphere'):
        length = d.norm()
        dist = length - obstacles[o]['radius']
        if length > 0:
            normal = d / length
    else:
        q = ti.abs(d) - ti.Vector(obstacles[o]['half_size'])
        outside = ti.max(q, 0.0)
        dist = outside.norm() + ti.min(q.max(), 0.0)
        if q.max() > 0:
            normal = outside.normalized() * ti.math.sign(d)
        else:  # leave through the closest face
            axis = 0
            for i in ti.static(range(1, dim)):
                if q[i] > q[axis]:
                    axis = i
            for i in ti.static(range(dim)):
                normal[i] = 0.0
                if i == axis:
                    normal[i] = 1.0 if d[i] >= 0 else -1.0
    return dist, normal


@ti.func
def collide_obstacles(vel, pos):
    result = vel
    for o in ti.static(range(len(obstacles))):
        dist, normal = obstacle_sdf(o, obstacle_center[o], pos)
        if dist <= 0:
            v_obstacle = ti.Vector(
                [float(c) for c in obstacles[o]['velocity']])
            if ti.static(obstacles[o]['sticky']):
                result = v_obstacle
            else:
                v_rel = result - v_obstacle
                v_n = v_rel.dot(normal)
                if v_n < 0:  # approaching: Coulomb friction
                    friction = obstacles[o]['friction']
                    v_t = v_rel - v_n * normal
                    speed = v_t.norm()
                    v_rel = ti.Vector.zero(ti.f32, dim)
                    if speed > -friction * v_n:
                        v_rel = v_t * (1 + friction * v_n / speed)
                    result = v_rel + v_obstacle
    return result


@ti.kernel
def Move_Obstacles():
    for o in ti.static(range(len(obstacles))):
        obstacle_center[o] += dt * ti.Vector(
            [float(c) for c in obstacles[o]['velocity']])


@ti.kernel
def Update_Grid_V():
    for I in ti.grouped(grid_m):
        new_grid_v[I] = ti.Vector.zero(ti.f32, dim)
        if grid_m[I] > 0:
            new_v = grid_v[I] + dt * grid_f[I] / grid_m[I]
            new_v[1] += dt * gravity
            new_v = collide_obstacles(new_v, I * dx)
            for d in ti.static(range(dim)):  # Boundary conditions
                new_v = collide(new_v, d, I[d] <= wall_lo, I[d] >= wall_hi)
            new_grid_v[I] = new_v


@ti.kernel
def Update_Limit_Deformation_Gradient():
    for p in range(n_alive[None]):
        base, w, dw = stencil(x[p])
        v_g = ti.Matrix.zero(ti.f32, 3, 3)
        for i, j, k in ti.ndrange(4, 4, 4):
            index = base + ti.Vector([i, j, k])
            v_g += new_grid_v[index].outer_product(wip_grad(w, dw, i, j, k))

        f = ti.Matrix.identity(ti.f32, 3) + dt * v_g
        J_f = f.determinant()
        f_normal = J_f**(-1 / 3) * f
        b_pre = f_normal @ b_e[p] @ f_normal.transpose()

        if weak[p] == 1:
            eigvals, eigvecs = eig3x3(b_e[p])
            eigvals_pre, eigvecs_pre = eig3x3(b_pre)
            if eigvals_pre.max() > eigvals.max():
                # Shear is accumulating, only retain the rotation
                U, sig, V = ti.svd(f_normal)
                f_normal = U @ V.transpose()
                b_pre = f_normal @ b_e[p] @ f_normal.transpose()
                f = J_f**(1 / 3) * f_normal
            if F[p].determinant() > 1 and J_f > 1:
                f = f_normal  # Discard further expansion

        F[p] = f @ F[p]
        b_e[p] = b_pre


@ti.kernel
def Update_Particle_V():
    for p in range(n_alive[None]):
        base, w, dw = stencil(x[p])
        v_PIC = ti.Vector.zero(ti.f32, dim)
        v_FLIP = v[p]
        for i, j, k in ti.ndrange(4, 4, 4):
            index = base + ti.Vector([i, j, k])
            weight = wip(w, i, j, k)
            v_PIC += weight * new_grid_v[index]
            v_FLIP += weight * (new_grid_v[index] - grid_v[index])
        v[p] = (1 - flip_ratio) * v_PIC + flip_ratio * v_FLIP


@ti.func
def return_mapping(norm_s_pre, y_s, mu_prime):
    """ Solve the Herschel-Bulkley flow for |s| in [y_s, norm_s_pre] """
    norm_s = 0.0
    if ti.static(eta == 0 or h == 1):
        norm_s = norm_s_pre - \
            (norm_s_pre - y_s) / (1 + eta / (2 * mu_prime * dt))
    else:
        s_min, s_max = y_s, norm_s_pre
        for _ in range(30):  # enough to exhaust f32 precision
            norm_s = (s_min + s_max) / 2
            g = eta**(1 / h) * (norm_s - norm_s_pre) + \
                2 * mu_prime * dt * (norm_s - y_s)**(1 / h)
            if g < 0:
                s_min = norm_s
            else:
                s_max = norm_s
    return norm_s


@ti.kernel
def Plastic_Flow():
    for p in range(n_alive[None]):
        tr = b_e[p].trace()
        s_pre = mu * dev(b_e[p])
        norm_s_pre = s_pre.norm()
        y_s = ti.sqrt(2 / 3) * yield_stress
        if norm_s_pre > y_s:
            norm_s = return_mapping(norm_s_pre, y_s, tr / 3 * mu)
            b = (norm_s / norm_s_pre / mu) * s_pre + \
                (tr / 3) * ti.Matrix.identity(ti.f32, 3)
            b_e[p] = b.determinant()**(-1 / 3) * b


@ti.kernel
def Plastic_Recovery():
    for p in range(n_alive[None]):
        eigvals, eigvecs = eig3x3(plastic_cauchy_green(p))
        R = diag_matrix(eigvals**((ti.exp(-dt / eta_p) - 1) / 2))
        F[p] = F[p] @ eigvecs @ R @ eigvecs.transpose()


@ti.kernel
def Particle_Collision():
    for p in range(n_alive[None]):
        v[p] = collide_obstacles(v[p], x[p])
        for d in ti.static(range(dim)):
            v[p] = collide(v[p], d, x[p][d] <= wall_lo * dx,
                           x[p][d] >= wall_hi * dx)


@ti.kernel
def Particle_Position():
    for p in range(n_alive[None]):
        x[p] = x[p] + dt*v[p]


@ti.kernel
def Build_Cell_List(n: ti.i32):
    """ Sort particles 0 .. n-1 by the background grid cell they are in """
    for I in ti.grouped(cell_count):
        cell_count[I] = 0
    for p in range(n):
        cell_count[cell_of(x[p])] += 1
    for i, j in column_head:
        total = 0
        for k in range(n_grid):
            total += cell_count[i, j, k]
        column_head[i, j] = total
    start = 0
    ti.loop_config(serialize=True)
    for c in range(n_grid * n_grid):
        i, j = c // n_grid, c % n_grid
        size = column_head[i, j]
        column_head[i, j] = start
        start += size
    for i, j in column_head:
        head = column_head[i, j]
        for k in range(n_grid):
            cell_head[i, j, k] = head
            cell_fill[i, j, k] = head
            head += cell_count[i, j, k]
    for p in range(n):
        slot = ti.atomic_add(cell_fill[cell_of(x[p])], 1)
        cell_particles[slot] = p


@ti.func
def cell_of(pos):
    return ti.math.clamp(ti.floor(pos * inv_dx).cast(int), 0, n_grid - 1)


@ti.func
def in_grid(c):
    return c.min() >= 0 and c.max() < n_grid


@ti.func
def close_particles(pos, radius, first, last):
    """ Number of particles first .. last-1 closer than radius (<= dx) """
    found = 0
    cell = cell_of(pos)
    for off in ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2))):
        c = cell + off
        if in_grid(c):
            for s in range(cell_head[c], cell_head[c] + cell_count[c]):
                q = cell_particles[s]
                if first <= q < last and (x[q] - pos).norm() < radius:
                    found += 1
    return found


@ti.kernel
def Copy_Alive() -> ti.i32:
    n = 0
    for p in range(n_alive[None]):
        if removed[p] == 0:
            slot = ti.atomic_add(n, 1)
            for src, dst in ti.static(zip(particle_fields, spare_fields)):
                dst[slot] = src[p]
    return n


@ti.kernel
def Copy_Back(n: ti.i32):
    for p in range(n):
        for dst, src in ti.static(zip(particle_fields, spare_fields)):
            dst[p] = src[p]
    n_alive[None] = n


@ti.kernel
def Mark_Subgrid_Geometry() -> ti.i32:
    """ Torn particles whose neighbors form a sheet, a thread or nothing """
    n_removed = 0
    for p in range(n_alive[None]):
        removed[p] = 0
        if weak[p] == 1:
            cell = cell_of(x[p])
            # Relative to x[p] and in units of dx
            mean = ti.Vector.zero(ti.f32, dim)
            cov = ti.Matrix.zero(ti.f32, dim, dim)
            for sweep in range(2):
                w_sum = 0.0
                acc = ti.Vector.zero(ti.f32, dim)
                for off in ti.grouped(ti.ndrange((-2, 3), (-2, 3), (-2, 3))):
                    c = cell + off
                    if in_grid(c):
                        for s in range(cell_head[c],
                                       cell_head[c] + cell_count[c]):
                            q = cell_particles[s]
                            d = (x[q] - x[p]) * inv_dx
                            w = N(d[0]) * N(d[1]) * N(d[2]) * p_m[q] / p_m[p]
                            if sweep == 0:
                                w_sum += w
                                acc += w * d
                            else:
                                w_sum += w**2
                                cov += w**2 * (d - mean).outer_product(d - mean)
                if sweep == 0:
                    mean = acc / w_sum
                else:
                    cov /= w_sum
            eigvals, eigvecs = eig3x3(cov)
            if eigvals.max() < subgrid_epsilon or \
                    eigvals.min() < subgrid_epsilon * eigvals.max():
                removed[p] = 1
                n_removed += 1
    return n_removed


def Remove_Subgrid_Geometry():
    Build_Cell_List(n_alive[None])
    if Mark_Subgrid_Geometry() > 0:
        Copy_Back(Copy_Alive())


@ti.func
def in_sdf_grid(i):
    return i.min() >= 0 and i.max() < n_sdf


@ti.kernel
def Compute_Signed_Distance():
    """ Distance to the surface of the union of spheres of radius r_p """
    for I in ti.grouped(sdf):
        sphere_d[I] = r_p  # any positive value: outside
        sdf[I] = 4 * r_p
    for p in range(n_alive[None]):
        base = ti.floor(x[p] / r_p).cast(int)
        for off in ti.grouped(ti.ndrange((-1, 3), (-1, 3), (-1, 3))):
            i = base + off
            if in_sdf_grid(i):
                ti.atomic_min(sphere_d[i], (i * r_p - x[p]).norm() - r_p)

    # Spread the distance to the zero crossings on the grid edges
    for I in ti.grouped(sphere_d):
        for d in ti.static(range(dim)):
            J = I + ti.Vector.unit(dim, d, ti.i32)
            if J[d] < n_sdf:
                a, b = sphere_d[I], sphere_d[J]
                if (a < 0) != (b < 0):
                    crossing = I.cast(float)
                    crossing[d] += a / (a - b)
                    base = ti.floor(crossing).cast(int)
                    for off in ti.grouped(
                            ti.ndrange((-3, 5), (-3, 5), (-3, 5))):
                        i = base + off
                        if in_sdf_grid(i):
                            ti.atomic_min(sdf[i], (i - crossing).norm() * r_p)
    for I in ti.grouped(sdf):
        if sphere_d[I] < 0:
            sdf[I] = -sdf[I]


@ti.func
def sample_sdf(pos):
    g = pos / r_p
    base = ti.math.clamp(ti.floor(g).cast(int), 0, n_sdf - 2)
    f = g - base
    result = 0.0
    for off in ti.grouped(ti.ndrange(2, 2, 2)):
        w = 1.0
        for d in ti.static(range(dim)):
            w *= f[d] if off[d] == 1 else 1 - f[d]
        result += w * sdf[base + off]
    return result


@ti.func
def may_hold_darts(center, size):
    """ Whether part of a cubic cell is deep enough below the surface """
    return sample_sdf(center) - size * ti.sqrt(3.0) / 2 < -insert_depth


@ti.kernel
def First_Dart_Cells() -> ti.i32:
    n = 0
    for I in ti.grouped(cell_count):
        center = (I + 0.5) * dx
        if may_hold_darts(center, dx):
            slot = ti.atomic_add(n, 1)
            if slot < max_dart_cells:
                dart_cells[slot] = center
    return ti.min(n, max_dart_cells)


@ti.kernel
def Throw_Darts(n_cells: ti.i32, size: ti.f32, n_old: ti.i32,
                n: ti.i32) -> ti.i32:
    """ One random sample per cell, stored behind the n particles so far """
    n_darts = 0
    for c in range(n_cells):
        pos = dart_cells[c] + size * ti.Vector(
            [ti.random() - 0.5, ti.random() - 0.5, ti.random() - 0.5])
        # Mass and volume come from existing particles within r_p, so there
        # has to be at least one
        if sample_sdf(pos) < -insert_depth and \
                close_particles(pos, alpha_r, 0, n) == 0 and \
                close_particles(pos, r_p, 0, n_old) > 0:
            slot = n + ti.atomic_add(n_darts, 1)
            if slot < max_particles:
                x[slot] = pos
    return ti.min(n_darts, max_particles - n)


@ti.kernel
def Accept_Darts(n: ti.i32, n_darts: ti.i32) -> ti.i32:
    """ Drop darts that are too close to an earlier one """
    for p in range(n, n + n_darts):
        removed[p] = int(close_particles(x[p], alpha_r, n, p) > 0)
    accepted = 0
    ti.loop_config(serialize=True)
    for p in range(n, n + n_darts):
        if removed[p] == 0:
            x[n + accepted] = x[p]
            accepted += 1
    return accepted


@ti.kernel
def Refine_Dart_Cells(n_cells: ti.i32, size: ti.f32, n: ti.i32) -> ti.i32:
    """ Split the cells that are not inside a single particle's sphere """
    n_next = 0
    half_diagonal = size / 2 * ti.sqrt(3.0) / 2
    for c in range(n_cells):
        for off in ti.grouped(ti.ndrange(2, 2, 2)):
            center = dart_cells[c] + (off - 0.5) * size / 2
            if may_hold_darts(center, size / 2) and \
                    close_particles(center, alpha_r - half_diagonal, 0, n) == 0:
                slot = ti.atomic_add(n_next, 1)
                if slot < max_dart_cells:
                    next_dart_cells[slot] = center
    n_next = ti.min(n_next, max_dart_cells)
    for c in range(n_next):
        dart_cells[c] = next_dart_cells[c]
    return n_next


@ti.func
def with_determinant(A, det):
    return (det / A.determinant())**(1 / 3) * A


@ti.kernel
def New_Field_Values(n_old: ti.i32, n: ti.i32):
    """
    Interpolate v, F and b_e through the background grid. The few nodes needed
    are evaluated on the fly instead of rasterizing all particles.
    """
    for p in range(n_old, n):
        new_v = ti.Vector.zero(ti.f32, dim)
        new_F = ti.Matrix.zero(ti.f32, dim, dim)
        new_b = ti.Matrix.zero(ti.f32, dim, dim)
        new_J = 0.0
        closest = -1
        closest_d = 1e10
        base, w, dw = stencil(x[p])
        for i, j, k in ti.ndrange(4, 4, 4):
            node = base + ti.Vector([i, j, k])
            node_w = 0.0
            node_v = ti.Vector.zero(ti.f32, dim)
            node_F = ti.Matrix.zero(ti.f32, dim, dim)
            node_b = ti.Matrix.zero(ti.f32, dim, dim)
            node_J = 0.0
            for off in ti.grouped(ti.ndrange((-2, 2), (-2, 2), (-2, 2))):
                c = node + off
                if in_grid(c):
                    for s in range(cell_head[c], cell_head[c] + cell_count[c]):
                        q = cell_particles[s]
                        if q < n_old:
                            d = x[q] * inv_dx - node
                            m = N(d[0]) * N(d[1]) * N(d[2]) * p_m[q]
                            node_w += m
                            node_v += m * v[q]
                            node_F += m * F[q]
                            node_b += m * b_e[q]
                            node_J += m * F[q].determinant()
                            dist = (x[q] - x[p]).norm()
                            if dist < closest_d:
                                closest_d = dist
                                closest = q
            if node_w > 0:
                weight = wip(w, i, j, k) / node_w
                new_v += weight * node_v
                new_F += weight * node_F
                new_b += weight * node_b
                new_J += weight * node_J
        # Averaging very different deformations can turn F inside out
        if new_F.determinant() < 0.01 * new_J:
            new_F = F[closest]
        v[p] = new_v
        F[p] = with_determinant(new_F, new_J)
        b_e[p] = with_determinant(new_b, 1.0)
        weak[p] = 0  # detected again in the next step


@ti.kernel
def New_Conserved_Values(n_old: ti.i32, n: ti.i32):
    """ Take mass and volume for the new particles from their neighbors """
    ti.loop_config(serialize=True)  # new particles can share neighbors
    for p in range(n_old, n):
        count = close_particles(x[p], r_p, 0, n_old)
        mass = 0.0
        volume = 0.0
        cell = cell_of(x[p])
        for off in ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2))):
            c = cell + off
            if in_grid(c):
                for s in range(cell_head[c], cell_head[c] + cell_count[c]):
                    q = cell_particles[s]
                    if q < n_old and (x[q] - x[p]).norm() < r_p:
                        mass += p_m[q]
                        volume += vol[q]
                        p_m[q] *= count / (count + 1)
                        vol[q] *= count / (count + 1)
        p_m[p] = mass / (count + 1)
        vol[p] = volume / (count + 1)
        rho[p] = p_m[p] / vol[p]


@ti.kernel
def Merge_Particles() -> ti.i32:
    """ Merge pairs that are each other's nearest neighbor and too close """
    for p in range(n_alive[None]):
        removed[p] = 0
        nearest[p] = -1
        closest_d = merge_distance
        cell = cell_of(x[p])
        for off in ti.grouped(ti.ndrange((-1, 2), (-1, 2), (-1, 2))):
            c = cell + off
            if in_grid(c):
                for s in range(cell_head[c], cell_head[c] + cell_count[c]):
                    q = cell_particles[s]
                    dist = (x[q] - x[p]).norm()
                    if q != p and dist < closest_d:
                        closest_d = dist
                        nearest[p] = q

    n_merged = 0
    for p in range(n_alive[None]):
        q = nearest[p]
        if q > p and nearest[q] == p:
            m = p_m[p] + p_m[q]
            a, b = p_m[p] / m, p_m[q] / m
            J = a * F[p].determinant() + b * F[q].determinant()
            new_F = a * F[p] + b * F[q]
            if new_F.determinant() < 0.01 * J:
                new_F = F[p]
            x[p] = a * x[p] + b * x[q]
            v[p] = a * v[p] + b * v[q]
            F[p] = with_determinant(new_F, J)
            b_e[p] = with_determinant(a * b_e[p] + b * b_e[q], 1.0)
            p_m[p] = m
            vol[p] += vol[q]
            rho[p] = m / vol[p]
            removed[q] = 1
            n_merged += 1
    return n_merged


def Avoid_a_Void():
    """
    Particle resampling, section 6 of the paper. The octree starts at cells of
    size dx, and all darts of a level are thrown in parallel.
    """
    n_old = n = n_alive[None]
    Build_Cell_List(n)
    Compute_Signed_Distance()
    n_cells = First_Dart_Cells()
    size = dx
    for level in range(dart_levels):
        n_darts = Throw_Darts(n_cells, size, n_old, n)
        if n_darts > 0:
            Build_Cell_List(n + n_darts)
            n += Accept_Darts(n, n_darts)
            Build_Cell_List(n)
        if level < dart_levels - 1:
            n_cells = Refine_Dart_Cells(n_cells, size, n)
            size /= 2
    if n > n_old:
        New_Field_Values(n_old, n)
        New_Conserved_Values(n_old, n)
        n_alive[None] = n

    if Merge_Particles() > 0:
        Copy_Back(Copy_Alive())


def substep():
    n_weak = 0
    P2G()
    if enable_tearing:
        n_weak = Detect_Tearing_Part()
    Grid_Force()
    Update_Grid_V()
    Update_Limit_Deformation_Gradient()
    Update_Particle_V()
    Plastic_Flow()
    Plastic_Recovery()
    if enable_subgrid_removal and n_weak > 0:
        Remove_Subgrid_Geometry()
    Particle_Collision()
    Particle_Position()
    if obstacles:
        Move_Obstacles()
    step_count[None] += 1
    if enable_resampling and step_count[None] % resample_interval == 0:
        Avoid_a_Void()


def particle_log(path, np_x, v, F, color):
    with open(path, 'w') as f:
        for p in range(len(np_x)):
            f.write('particle '+str(p)+'\n')
            f.write('x:\n')
            f.write(str(np_x[p][0])+" "+str(np_x[p][1])+" "+str(np_x[p][2])+"\n")
            f.write('color:\n')
            f.write(f'{color[p]:06x}\n')
            f.write('v:\n')
            f.write(str(v[p][0])+" "+str(v[p][1])+" "+str(v[p][2])+"\n")
            if (abs(v[p][1]) < 0.001):
                f.write('small v\n')
            f.write('F:\n')
            for i in range(3):
                f.write(str(F[p][i, 0])+" "+str(F[p][i, 1]) +
                        " "+str(F[p][i, 2])+"\n")


def initialize():
    initialize_particles(initial_x, initial_v)


@ti.kernel
def initialize_particles(start_x: ti.types.ndarray(),
                         start_v: ti.types.ndarray()):
    n_alive[None] = n_particles
    step_count[None] = 0
    for o in ti.static(range(len(obstacles))):
        obstacle_center[o] = ti.Vector(
            [float(c) for c in obstacles[o]['center']])
    for index in range(n_particles):
        for d in ti.static(range(dim)):
            x[index][d] = start_x[index, d]
            v[index][d] = start_v[index, d]
        F[index] = ti.Matrix.identity(ti.f32, dim)
        b_e[index] = ti.Matrix.identity(ti.f32, dim)
        p_m[index] = density * particle_spacing**3
        weak[index] = 0
    for i in range(84):
        progress = i / 83
        r = int(256 * (1 - progress) * 0.8)
        g = int(206 * (1 - progress) + 50)
        b = int(206 * (1 - progress) + 50)
        ti_palette[i] = ((r << 16) | (g << 8) | b)


@ti.kernel
def compute_palette_indices():
    for p in range(n_alive[None]):
        depth = x[p][2]  # 取 Z 值
        depth_min = 0.0  # 可以预先计算
        depth_max = 1.0  # 可以预先计算
        depth_normalized = (depth - depth_min) / (depth_max - depth_min)
        ti_palette_index[p] = ti_palette[ti.cast(
            depth_normalized * 84, ti.i32)]


def setup():
    initialize()
    P2G()
    Compute_Particle_Volumes_and_Densities()


def positions():
    return x.to_numpy()[:n_alive[None]]


def main():
    setup()
    gui = ti.GUI("MPM-Foam", res=int(1024 * 0.8), background_color=0x000000)

    for frame in range(n_frames):
        np_x = positions()
        if not np.isfinite(np_x).all() or not np.isfinite(F.to_numpy()[:len(np_x)]).all():
            raise RuntimeError(f"simulation diverged before frame {frame}")

        angle_x = 0.5
        angle_y = 0.3

        # project to 2D screen space, scaled to keep the whole domain visible
        scale = 1 / (1 + max(angle_x, angle_y))
        screen_x = scale * (np_x[:, 0] + (1 - np_x[:, 2]) * angle_x)
        screen_y = scale * (np_x[:, 1] + (1 - np_x[:, 2]) * angle_y)

        # Adjust radius based on depth
        depth = np_x[:, 2].copy()
        depth_min, depth_max = depth.min(), depth.max()
        depth_range = max(depth_max - depth_min, 1e-6)  # 避免除以零
        depth_normalized = (depth - depth_min) / depth_range

        size_min, size_max = 1.0, 2.5
        radii = size_min + depth_normalized * (size_max - size_min)

        compute_palette_indices()
        colors = ti_palette_index.to_numpy()[:len(np_x)]
        # Draw Particles
        screen_pos = np.stack([screen_x, screen_y], axis=-1)
        gui.circles(screen_pos, radius=radii, color=colors)
        if write_particle_log:
            particle_log(f'{frame:06d}.txt', np_x, v.to_numpy(),
                         F.to_numpy(), colors)
        # Change to gui.show() to stop writing images to disk
        gui.show(f'{frame:06d}.png' if write_to_disk else None)

        for s in range(round(frame_dt / dt)):
            substep()


if __name__ == '__main__':
    main()
