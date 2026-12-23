# A Taichi implementation of [Continuum Foam: A Material Point Method for Shear-Dependent Flows](http://www.cg.it.aoyama.ac.jp/yonghao/tog15/absttog15.html)
![Shaving cream dropped on the floor](results/shaving_cream/shaving_cream.gif)

A cube of shaving cream dropped on a sticky floor, and on a sticky sphere:

![Shaving cream dropped on a sphere](results/shaving_cream/obstacle.gif)

## Scenes

| `pins`: s'more interior caught on slippery bars | `pie`: a pie thrown at a sticky wall and sphere |
| --- | --- |
| ![pins](results/scenes/pins.gif) | ![pie](results/scenes/pie.gif) |
| **`collide`: two balls of shaving cream** | **`plow`: a moving plate pushed through shaving cream** |
| ![collide](results/scenes/collide.gif) | ![plow](results/scenes/plow.gif) |
| **`oobleck`: a ball of oobleck, for comparison** | |
| ![oobleck](results/scenes/oobleck.gif) | |

The two GIFs at the top are the scenes `drop` (the default) and `sphere`. All are in slow motion: 20x for `pie`, about 7x for `pins` and 10x for the others. `foam.py` itself draws the particles as points; the GIFs were made with `render_gif.py`.

## Usage

Tested with Python 3.10, Taichi 1.7.4 and NumPy 2.2.6 on an NVIDIA GPU (CUDA).

```
pip install taichi numpy pillow
python src/foam.py
```

Each frame is saved as a PNG in the current directory. To render a GIF of a scene instead:

```
python src/render_gif.py --scene pins pins.gif
```

The first start takes longer, because Taichi compiles the kernels and caches them.

## Settings

Edit these at the top of [src/foam.py](src/foam.py):

| Setting | Default | Meaning |
| --- | --- | --- |
| `scene` | `'drop'` | A key of `scenes`; the environment variable `FOAM_SCENE` overrides it |
| `quality` | `1` | Resolution multiplier for the particles, grid and time step |
| `n_frames` | `400` | Number of frames, 2 ms of simulated time each |
| `enable_tearing` | `True` | Tearing model (section 7 of the paper) |
| `enable_subgrid_removal` | `True` | Remove torn particles that are too thin to be resolved (section 7.4) |
| `enable_resampling` | `True` | Fill numerical voids and merge crowded particles (section 6) |
| `sticky_walls` | `True` | Foam adheres to the walls; `False` lets it slide freely |
| `write_to_disk` | `True` | Save PNGs instead of showing a window |

## Adding a scene

Add an entry to `scenes` in `foam.py`. It names a material from Table I of the paper, and lists the pieces of foam (`box`, `sphere` or `disc`) and any obstacles (`sphere` or `box`). Obstacles can move at a constant velocity, and either adhere to the foam or let it slide with friction:

```python
'example': dict(
    material='shaving_cream',
    bodies=[dict(shape='sphere', center=(0.5, 0.4, 0.5), radius=0.06,
                 velocity=(0.0, -1.0, 0.0))],
    obstacles=[dict(shape='box', center=(0.5, 0.1, 0.5), half_size=(0.2, 0.03, 0.03),
                    velocity=(0.1, 0, 0), sticky=False, friction=0.3)],
    view=dict(center=(0.5, 0.5), start=0, end=200)),
```

## Differences from the paper

- Darts are thrown in parallel on the GPU, starting from grid cells instead of one cell for the whole domain, and refined a fixed number of times. Gaps that are missed are filled in later passes.
- The paper does not state the unit of the eigenvalue threshold for subgrid removal. It is applied in units of the squared grid spacing.
