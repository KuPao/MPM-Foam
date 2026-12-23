# A Taichi implementation of [Continuum Foam: A Material Point Method for Shear-Dependent Flows](http://www.cg.it.aoyama.ac.jp/yonghao/tog15/absttog15.html)
![Shaving cream dropped on the floor](results/shaving_cream/shaving_cream.gif)

A cube of shaving cream dropped on a sticky floor, and on a sticky sphere:

![Shaving cream dropped on a sphere](results/shaving_cream/obstacle.gif)

Both are shown in 10x slow motion. `foam.py` itself draws the particles as points; the GIFs were made with `render_gif.py`.

## Usage

Tested with Python 3.10, Taichi 1.7.4 and NumPy 2.2.6 on an NVIDIA GPU (CUDA).

```
pip install taichi numpy pillow
python src/foam.py
```

Each frame is saved as a PNG in the current directory. To render a GIF like the first one above instead:

```
python src/render_gif.py foam.gif
```

The first start takes longer, because Taichi compiles the kernels and caches them.

## Settings

Edit these at the top of [src/foam.py](src/foam.py):

| Setting | Default | Meaning |
| --- | --- | --- |
| `material` | `materials['shaving_cream']` | Material from Table I of the paper; `'oobleck'` is also available |
| `quality` | `1` | Resolution multiplier for the particles, grid and time step |
| `n_frames` | `400` | Number of frames, 2 ms of simulated time each |
| `cube_corner` | `(0.5, 0.6, 0.5)` | Where the cube starts |
| `obstacles` | `[]` | Spheres and boxes, see below |
| `enable_tearing` | `True` | Tearing model (section 7 of the paper) |
| `enable_subgrid_removal` | `True` | Remove torn particles that are too thin to be resolved (section 7.4) |
| `enable_resampling` | `True` | Fill numerical voids and merge crowded particles (section 6) |
| `sticky_walls` | `True` | Foam adheres to the walls; `False` lets it slide freely |
| `write_to_disk` | `True` | Save PNGs instead of showing a window |

## Obstacles

Obstacles can move at a constant velocity, and either adhere to the foam or let it slide with friction. The second GIF uses `cube_corner = (0.5, 0.3, 0.5)` and

```python
obstacles = [dict(shape='sphere', center=(0.56, 0.12, 0.56), radius=0.05)]
```

A box that moves and is not sticky:

```python
obstacles = [dict(shape='box', center=(0.56, 0.1, 0.56), half_size=(0.2, 0.03, 0.03),
                  velocity=(0.1, 0, 0), sticky=False, friction=0.3)]
```

## Differences from the paper

- Darts are thrown in parallel on the GPU, starting from grid cells instead of one cell for the whole domain, and refined a fixed number of times. Gaps that are missed are filled in later passes.
- The paper does not state the unit of the eigenvalue threshold for subgrid removal. It is applied in units of the squared grid spacing.
