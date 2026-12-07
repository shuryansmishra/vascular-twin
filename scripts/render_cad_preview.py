#!/usr/bin/env python3
"""Render headless orthographic/isometric wireframe/mesh previews of exported STL files."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import trimesh


def render_stl_preview(stl_paths: list[Path], out_png: Path, title: str) -> None:
    fig = plt.figure(figsize=(12, 4))
    for idx, p in enumerate(stl_paths, start=1):
        mesh = trimesh.load_mesh(str(p))
        ax = fig.add_subplot(1, len(stl_paths), idx, projection="3d")
        verts = mesh.vertices
        faces = mesh.faces
        # Subsample faces if huge for fast clean matplotlib 3D rendering
        if len(faces) > 2500:
            step = max(1, len(faces) // 2500)
            faces = faces[::step]
        ax.plot_trisurf(
            verts[:, 0],
            verts[:, 1],
            verts[:, 2],
            triangles=faces,
            alpha=0.65,
            linewidth=0.15,
            edgecolor="k",
        )
        ax.set_title(p.stem, fontsize=9)
        ax.set_xlabel("X (mm)", fontsize=7)
        ax.set_ylabel("Y (mm)", fontsize=7)
        ax.set_zlabel("Z (mm)", fontsize=7)
        # Keep equal aspect ratio approximately
        ext = np.ptp(verts, axis=0).max()
        mid = verts.mean(axis=0)
        ax.set_xlim(mid[0] - ext / 2, mid[0] + ext / 2)
        ax.set_ylim(mid[1] - ext / 2, mid[1] + ext / 2)
        ax.set_zlim(mid[2] - ext / 2, mid[2] + ext / 2)

    fig.suptitle(title)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main() -> None:
    cad_dir = Path("reports/cad")
    for prefix in ("peripheral_vata_stage1", "neck_ijv_carotid_stage2"):
        candidates = [
            cad_dir / f"{prefix}_tissue_block.stl",
            cad_dir / f"{prefix}_cores.stl",
            cad_dir / f"{prefix}_mould_lower.stl",
            cad_dir / f"{prefix}_mould_upper.stl",
            cad_dir / f"{prefix}_landmarks.stl",
        ]
        paths = [p for p in candidates if p.exists()]
        if paths:
            out = cad_dir / f"{prefix}_preview.png"
            render_stl_preview(paths, out, f"CAD Preview: {prefix}")
            print(f"Saved {out}")


if __name__ == "__main__":
    main()
