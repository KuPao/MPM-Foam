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
RADIUS = 0.0085 / foam.quality**0.9  # of a ball, in simulation units
SCALE = WIDTH * SUPERSAMPLE / VIEW_WIDTH  # pixels per simulation unit

BACKGROUND = (38, 44, 56)
GRID_LINE = (66, 74, 90)
SHADOW = (24, 28, 36)
BALL = (250, 248, 242)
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


def draw_frame(floor_image, points, time):
    image = floor_image.copy()
    draw = ImageDraw.Draw(image)
    r = RADIUS * SCALE

    on_floor = points.copy()
    on_floor[:, 1] = FLOOR
    px, py, _ = project(on_floor)
    for a, b in zip(px, py):
        draw.ellipse([a - r, b - r / 2, a + r, b + r / 2], fill=SHADOW)

    # Higher particles are brighter
    y = points[:, 1]
    brightness = 0.8 + 0.2 * (y - y.min()) / max(np.ptp(y), 0.03)
    px, py, depth = project(points)
    for i in np.argsort(depth):  # far to near
        for size, light, shift in SHADING:
            a, b, s = px[i] - shift * r, py[i] - shift * r, size * r
            color = tuple(int(c * brightness[i] * light) for c in BALL)
            draw.ellipse([a - s, b - s, a + s, b + s], fill=color)

    image = image.resize((WIDTH, HEIGHT), Image.LANCZOS)
    ImageDraw.Draw(image).text((10, 8), f't = {time:.3f} s', fill=TEXT)
    return image


def simulate(start, end, step):
    """ Yield (frame, particle positions) for the frames to be rendered """
    foam.setup()
    for frame in range(end + 1):
        if frame >= start and (frame - start) % step == 0:
            points = foam.x.to_numpy()
            if not np.isfinite(points).all():
                raise RuntimeError(f'simulation diverged before frame {frame}')
            yield frame, points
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
    images = [draw_frame(floor_image, points, frame * foam.frame_dt)
              for frame, points in simulate(args.start, args.end, args.step)]
    save_gif(args.output, images, frame_ms=40)
    print(f'saved {len(images)} frames to {args.output}')


if __name__ == '__main__':
    main()
