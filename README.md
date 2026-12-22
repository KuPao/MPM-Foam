# A Taichi implementation of [Continuum Foam: A Material Point Method for Shear-Dependent Flows](http://www.cg.it.aoyama.ac.jp/yonghao/tog15/absttog15.html)
![Shaving cream dropped on the floor](results/shaving_cream/shaving_cream.gif)

A cube of shaving cream dropped on a sticky floor, simulated with `quality = 2` and shown in about 10x slow motion. `foam.py` itself draws the particles as points; the GIF was made with `render_gif.py`.

## Usage

Tested with Python 3.10, Taichi 1.7.4 and NumPy 2.2.6 on an NVIDIA GPU (CUDA).

```
pip install taichi numpy pillow
python src/foam.py
```

Each frame is saved as a PNG in the current directory. To render a GIF like the one above instead (set `quality = 2` in `foam.py` for the same resolution):

```
python src/render_gif.py foam.gif
```

## Settings

Edit these at the top of [src/foam.py](src/foam.py):

| Setting | Default | Meaning |
| --- | --- | --- |
| `material` | `materials['shaving_cream']` | Material from Table I of the paper; `'oobleck'` is also available |
| `quality` | `1` | Resolution multiplier for the particles, grid and time step |
| `n_frames` | `400` | Number of frames, 2 ms of simulated time each |
| `enable_tearing` | `True` | Tearing model (section 7 of the paper) |
| `sticky_walls` | `True` | Foam adheres to the walls; `False` lets it slide freely |
| `write_to_disk` | `True` | Save PNGs instead of showing a window |

## Not implemented

- Particle resampling (`Avoid a Void`)
- Subgrid geometry removal (section 7.4)
- Collisions with obstacles other than the domain walls
