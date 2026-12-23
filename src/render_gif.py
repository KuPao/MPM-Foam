"""
Run the simulation in foam.py and render the particles as shaded balls:

    python src/render_gif.py foam.gif

Material, resolution and so on are taken from the settings in foam.py.
"""
import argparse

import numpy as np
from PIL import Image, ImageDraw

import foam

WIDTH, HEIGHT = 640, 480
SUPERSAMPLE = 2  # draw larger, then shrink to smooth the edges
VIEW_WIDTH = 0.62  # width of the visible region, in simulation units
AZIMUTH, ELEVATION = np.radians(30), np.radians(22)
FLOOR = foam.wall_lo * foam.dx
CENTER = np.array([0.555, FLOOR, 0.555])  # below the middle of the cube
RADIUS = 0.85 * foam.particle_spacing  # of a ball, in simulation units
SCALE = WIDTH * SUPERSAMPLE / VIEW_WIDTH  # pixels per simulation unit

BACKGROUND = (38, 44, 56)
GRID_LINE = (66, 74, 90)
SHADOW = (24, 28, 36)
BALL = (250, 248, 242)
OBSTACLE = (92, 138, 196)
TEXT = (210, 215, 225)
# Circles making up a ball: relative radius, brightness, shift to upper left
SHADING = ((1.0, 0.86, 0.0), (0.72, 0.95, 0.18), (0.4, 1.0, 0.32))


def project(points):
    """ Orthographic projection to pixels, and depth (larger is nearer) """
    d = points - CENTER
    right = d[:, 0] * np.cos(AZIMUTH) - d[:, 2] * np.sin(AZIMUTH)
    front = d[:, 0] * np.sin(AZIMUTH) + d[:, 2] * np.cos(AZIMUTH)
    up = d[:, 1] * np.cos(ELEVATION) - front * np.sin(ELEVATION)
    depth = d[:, 1] * np.sin(ELEVATION) + front * np.cos(ELEVATION)
    return (WIDTH * SUPERSAMPLE / 2 + right * SCALE,
            HEIGHT * SUPERSAMPLE * 0.8 - up * SCALE, depth)


def draw_floor():
    image = Image.new('RGB', (WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE),
                      BACKGROUND)
    draw = ImageDraw.Draw(image)
    size = 0.4
    for t in np.linspace(-size, size, 17):  # lines are 0.05 apart
        for ends in (((t, -size), (t, size)), ((-size, t), (size, t))):
            line = CENTER + np.array([[a, 0, b] for a, b in ends])
            px, py, _ = project(line)
            draw.line([px[0], py[0], px[1], py[1]], fill=GRID_LINE, width=2)
    return image


def obstacle_surface(obstacle):
    """ Points covering the surface of an obstacle, relative to its center """
    if obstacle['shape'] == 'sphere':
        radius = obstacle['radius'] - RADIUS
        n = int(4 * np.pi * (radius / foam.particle_spacing)**2)
        height = 1 - (2 * np.arange(n) + 1) / n
        angle = np.pi * (1 + 5**0.5) * np.arange(n)
        ring = np.sqrt(1 - height**2)
        return radius * np.stack(
            [ring * np.cos(angle), height, ring * np.sin(angle)], axis=-1)
    half = np.maximum(np.array(obstacle['half_size']) - RADIUS, 0)
    axes = [np.linspace(-a, a, int(2 * a / foam.particle_spacing) + 2)
            for a in half]
    points = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    return points[(np.abs(points) >= half - 1e-9).any(axis=1)]


def draw_frame(floor_image, foam_points, obstacle_points, time):
    image = floor_image.copy()
    draw = ImageDraw.Draw(image)
    r = RADIUS * SCALE
    points = np.concatenate([foam_points, obstacle_points])

    on_floor = points.copy()
    on_floor[:, 1] = FLOOR
    px, py, _ = project(on_floor)
    for a, b in zip(px, py):
        draw.ellipse([a - r, b - r / 2, a + r, b + r / 2], fill=SHADOW)

    # Higher particles are brighter
    y, low = points[:, 1], foam_points[:, 1].min()
    height = max(np.ptp(foam_points[:, 1]), 0.03)
    brightness = 0.8 + 0.2 * np.clip((y - low) / height, 0, 1)
    px, py, depth = project(points)
    for i in np.argsort(depth):  # far to near
        base_color = BALL if i < len(foam_points) else OBSTACLE
        for size, light, shift in SHADING:
            a, b, s = px[i] - shift * r, py[i] - shift * r, size * r
            color = tuple(int(c * brightness[i] * light) for c in base_color)
            draw.ellipse([a - s, b - s, a + s, b + s], fill=color)

    image = image.resize((WIDTH, HEIGHT), Image.LANCZOS)
    ImageDraw.Draw(image).text((10, 8), f't = {time:.3f} s', fill=TEXT)
    return image


def simulate(start, end, step):
    """ Yield (frame, foam points, obstacle points) for the rendered frames """
    foam.setup()
    surfaces = [obstacle_surface(o) for o in foam.obstacles]
    for frame in range(end + 1):
        if frame >= start and (frame - start) % step == 0:
            points = foam.positions()
            if not np.isfinite(points).all():
                raise RuntimeError(f'simulation diverged before frame {frame}')
            centers = foam.obstacle_center.to_numpy()
            yield frame, points, np.concatenate(
                [np.zeros((0, 3))] + [c + s for c, s in zip(centers, surfaces)])
        for _ in range(round(foam.frame_dt / foam.dt)):
            foam.substep()


def save_gif(path, images, frame_ms):
    # One palette for all frames avoids flickering
    palette = images[len(images) // 2].quantize(128)
    images = [image.quantize(128, palette=palette, dither=0)
              for image in images]
    images[0].save(path, save_all=True, append_images=images[1:], loop=0,
                   duration=[frame_ms] * (len(images) - 1) + [1200],
                   optimize=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().split('\n')[0])
    parser.add_argument('output', nargs='?', default='foam.gif')
    parser.add_argument('--start', type=int, default=120,
                        help='first simulated frame to show (default: 120)')
    parser.add_argument('--end', type=int, default=280,
                        help='last simulated frame to show (default: 280)')
    parser.add_argument('--step', type=int, default=2,
                        help='show every n-th simulated frame (default: 2)')
    args = parser.parse_args()
    if not 0 <= args.start <= args.end or args.step < 1:
        parser.error('need 0 <= start <= end and step >= 1')

    floor_image = draw_floor()
    images = [draw_frame(floor_image, points, solids, frame * foam.frame_dt)
              for frame, points, solids
              in simulate(args.start, args.end, args.step)]
    save_gif(args.output, images, frame_ms=40)
    print(f'saved {len(images)} frames to {args.output}')


if __name__ == '__main__':
    main()
