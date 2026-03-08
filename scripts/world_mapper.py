#!/usr/bin/env python3
from __future__ import annotations

IMG_SIZE = 1024

# Official-ish Mirage radar world bounds for 1024x1024 overview
WORLD_MIN_X = -3230
WORLD_MAX_X = 1960
WORLD_MIN_Y = -3230
WORLD_MAX_Y = 1710

MAP_EXTENTS = {
    "de_mirage": [WORLD_MIN_X, WORLD_MAX_X, WORLD_MIN_Y, WORLD_MAX_Y],
}


def world_to_pixel(x: float, y: float, img_w: int = IMG_SIZE, img_h: int = IMG_SIZE):
    px = (x - WORLD_MIN_X) / (WORLD_MAX_X - WORLD_MIN_X) * img_w
    py = img_h - ((y - WORLD_MIN_Y) / (WORLD_MAX_Y - WORLD_MIN_Y) * img_h)
    return px, py
