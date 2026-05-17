#!/usr/bin/env python3
"""
Sync arena_calibration.json → real_test_params.yaml

Run this after any change to arena_calibration.json
(e.g. after running debug_rigid_body.py corner corrections).

Usage:
    python3 scripts/sync_arena_params.py
"""
import json
import math
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JSON_PATH  = os.path.join(ROOT, 'src', 'config', 'arena_calibration.json')
YAML_PATH  = os.path.join(ROOT, 'src', 'config', 'real_test_params.yaml')


def _fmt(v):
    return f'{v:.7g}'


def sync():
    with open(JSON_PATH) as f:
        cal = json.load(f)

    o2  = cal['origin_2d']
    o3  = cal['origin_3d']
    W   = cal['width_m']
    H   = cal['height_m']
    yaw = cal['yaw_rad']
    xa  = cal['x_axis']
    ya  = cal['y_axis']

    with open(YAML_PATH) as f:
        text = f.read()

    def sub(key, new_val):
        """Replace value for a YAML key (single-line)."""
        return re.sub(
            rf'^(\s+{re.escape(key)}:\s*).*$',
            lambda m: m.group(1) + new_val,
            text,
            flags=re.MULTILINE,
        )

    fields = {
        'arena_origin_2d': f'[{_fmt(o2[0])}, {_fmt(o2[1])}]',
        'arena_origin_3d': f'[{_fmt(o3[0])}, {_fmt(o3[1])}, {_fmt(o3[2])}]',
        'arena_width_m':   _fmt(W),
        'arena_height_m':  _fmt(H),
        'arena_yaw_rad':   _fmt(yaw),
        'arena_x_axis':    f'[{_fmt(xa[0])}, {_fmt(xa[1])}]',
        'arena_y_axis':    f'[{_fmt(ya[0])}, {_fmt(ya[1])}]',
    }

    for key, val in fields.items():
        new_text = sub(key, val)
        if new_text == text:
            print(f'  ⚠  Key not found or unchanged: {key}')
        else:
            print(f'  ✓  {key}: {val}')
        text = new_text

    with open(YAML_PATH, 'w') as f:
        f.write(text)

    print(f'\nSynced {JSON_PATH}\n  →  {YAML_PATH}')
    print('Re-launch real_test.launch.py to apply.')


if __name__ == '__main__':
    sync()
