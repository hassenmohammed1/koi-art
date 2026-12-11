import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np


def smoothstep(edge0, edge1, x):
    x_arr = np.asarray(x, dtype=np.float32)
    denom = edge1 - edge0
    if np.isscalar(denom):
        if denom == 0:
            return np.where(x_arr >= edge1, 1.0, 0.0).astype(np.float32)
        t = np.clip((x_arr - edge0) / denom, 0.0, 1.0)
    else:
        safe_denom = np.where(denom == 0, 1.0, denom)
        t = np.where(
            denom == 0,
            np.where(x_arr >= edge1, 1.0, 0.0),
            np.clip((x_arr - edge0) / safe_denom, 0.0, 1.0),
        )
    return t * t * (3.0 - 2.0 * t)


def blend_over(dst, src_rgb, alpha):
    a = np.clip(alpha, 0.0, 1.0)[..., None]
    return dst * (1.0 - a) + src_rgb * a


def make_koi_scene(t=0.0, width=720, height=560):
    aspect = width / height
    y_lin = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    x_lin = np.linspace(-aspect, aspect, width, dtype=np.float32)
    X, Y = np.meshgrid(x_lin, y_lin)

    # 1. Dark water background + outward-moving ripples
    R = np.sqrt(X**2 + Y**2)
    bg_color = np.array([0.03, 0.08, 0.11], dtype=np.float32)
    deep_color = np.array([0.01, 0.02, 0.04], dtype=np.float32)
    img = deep_color + (bg_color - deep_color) * (
        1.0 - smoothstep(0.1, 1.4, R)
    )[..., None]

    ripples = (0.5 + 0.5 * np.sin(R * 38.0 - t * 7.0)) * (
        smoothstep(0.15, 0.45, R) * (1.0 - smoothstep(0.85, 1.35, R))
    )
    img += np.array([0.04, 0.14, 0.18], dtype=np.float32) * (ripples**3)[
        ..., None
    ]

    # Subtle glowing specks
    rng = np.random.default_rng(42)
    specks = np.zeros((height, width), dtype=np.float32)
    sy = rng.integers(0, height, size=180)
    sx = rng.integers(0, width, size=180)
    twinkle = 0.65 + 0.35 * np.sin(t * 3.0 + np.arange(180))
    specks[sy, sx] = rng.uniform(0.3, 1.0, size=180) * twinkle
    img += specks[..., None] * np.array([0.5, 0.85, 0.9], dtype=np.float32)

    def draw_koi(
        base_img, center, radius, base_angle, speed, direction, body_col, spot_col
    ):
        cx, cy = center
        dx = X - cx
        dy = Y - cy
        current_angle = base_angle + t * speed * direction
        ang = np.arctan2(dy, dx) - current_angle
        ang = (ang + np.pi) % (2.0 * np.pi) - np.pi
        along = ang * direction

        # Subtle body swim undulation
        swim_curve = 0.025 * np.sin(along * 5.0 - t * 8.0) * smoothstep(-0.75, 0.5, along)
        radial_dist = np.sqrt(dx**2 + dy**2) - radius - swim_curve

        body_t = np.clip((along + 0.75) / 1.3, 0.0, 1.0)
        half_width = (
            0.16 * np.sin(np.pi * (body_t**0.75)) * (0.4 + 0.6 * body_t)
        )

        body_mask = 1.0 - smoothstep(
            half_width * 0.85, half_width * 1.05, np.abs(radial_dist)
        )
        body_mask *= smoothstep(-0.8, -0.65, along) * (
            1.0 - smoothstep(0.52, 0.62, along)
        )

        tail_len = np.clip((-0.55 - along) / 0.55, 0.0, 1.0)
        tail_wave = 0.08 * np.sin(tail_len * 7.0 - t * 8.0) * tail_len
        tail_spread = 0.04 + 0.22 * tail_len
        tail_mask = (
            (
                1.0
                - smoothstep(
                    tail_spread * 0.7,
                    tail_spread,
                    np.abs(radial_dist - tail_wave),
                )
            )
            * smoothstep(-1.15, -0.95, along)
            * (1.0 - smoothstep(-0.62, -0.52, along))
        )

        scale_u = along * 42.0
        scale_v = (radial_dist / np.maximum(half_width, 1e-3)) * 10.0
        stagger = 0.5 * (np.floor(scale_u) % 2.0)
        cell_y = ((scale_v + stagger) % 1.0) - 0.5
        cell_x = (scale_u % 1.0) - 0.5
        scale_shade = 0.75 + 0.25 * (
            1.0 - np.clip(cell_x**2 + cell_y**2, 0.0, 1.0)
        )

        spot_wave = np.sin(along * 7.5 + radial_dist * 12.0)
        spot_mask = smoothstep(0.15, 0.55, spot_wave) * body_mask

        cyl = np.sqrt(
            np.clip(
                1.0 - (radial_dist / np.maximum(half_width, 1e-3)) ** 2, 0.0, 1.0
            )
        )
        light = 0.55 + 0.55 * cyl

        koi_rgb = (
            body_col * (1.0 - spot_mask)[..., None]
            + spot_col * spot_mask[..., None]
        )
        koi_rgb = koi_rgb * scale_shade[..., None] * light[..., None]

        out = blend_over(base_img, koi_rgb * 0.85, tail_mask * 0.65)
        out = blend_over(out, koi_rgb, body_mask)
        return out

    img = draw_koi(
        img,
        center=(0.0, 0.0),
        radius=0.42,
        base_angle=2.3,
        speed=0.45,
        direction=1.0,
        body_col=np.array([0.95, 0.93, 0.89], dtype=np.float32),
        spot_col=np.array([0.88, 0.28, 0.08], dtype=np.float32),
    )
    img = draw_koi(
        img,
        center=(0.0, 0.0),
        radius=0.42,
        base_angle=-0.8,
        speed=0.45,
        direction=1.0,
        body_col=np.array([0.12, 0.14, 0.18], dtype=np.float32),
        spot_col=np.array([0.95, 0.55, 0.15], dtype=np.float32),
    )

    return np.clip(img, 0.0, 1.0)


if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.axis("off")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)

    artist = ax.imshow(make_koi_scene(t=0.0))

    def update(frame):
        artist.set_data(make_koi_scene(t=frame * 0.05))
        return (artist,)

    anim = FuncAnimation(fig, update, frames=200, interval=70, blit=True)
    plt.show()






