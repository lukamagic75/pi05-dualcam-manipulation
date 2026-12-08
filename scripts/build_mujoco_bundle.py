"""Package a self-contained relative-path MuJoCo workcell bundle and verify physics loading."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import shutil
import tarfile
import tempfile

import mujoco

FILE_ATTR_RE = re.compile(r'file="([^"]+)"')


def _safe_group_name(path: Path) -> str:
    parts = path.parts
    if "unity_line_mujoco" in parts:
        idx = parts.index("unity_line_mujoco")
        return "_".join(parts[idx + 1:-1]) or "unity_line"
    return path.parent.name


def build_bundle(src_scene: Path, out_tarball: Path) -> tuple[int, str, float]:
    """Rewrite all mesh/asset paths in scene.xml to relative paths, verify MjModel load, and tar.gz."""
    if not src_scene.is_file():
        raise FileNotFoundError(f"Source scene.xml not found: {src_scene}")
    xml_text = src_scene.read_text(encoding="utf-8")
    raw_refs = sorted(set(FILE_ATTR_RE.findall(xml_text)))
    if not raw_refs:
        raise ValueError(f"No file=... references found in {src_scene}")

    out_tarball.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mj_bundle_") as tmp:
        stage_dir = Path(tmp) / "mujoco_workcell_131"
        assets_dir = stage_dir / "assets"
        assets_dir.mkdir(parents=True)

        remap: dict[str, str] = {}
        used_rel: set[str] = set()
        for ref in raw_refs:
            src_file = Path(ref) if Path(ref).is_absolute() else (src_scene.parent / ref).resolve()
            if not src_file.is_file():
                raise FileNotFoundError(f"Referenced mesh/asset missing: {ref}")
            group = _safe_group_name(src_file)
            rel_path = f"assets/{group}/{src_file.name}"
            if rel_path in used_rel:
                digest = hashlib.sha256(str(src_file).encode()).hexdigest()[:8]
                rel_path = f"assets/{group}/{digest}_{src_file.name}"
            used_rel.add(rel_path)
            dst_file = stage_dir / rel_path
            dst_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_file, dst_file)
            remap[ref] = rel_path

        rewritten = FILE_ATTR_RE.sub(lambda m: f'file="{remap[m.group(1)]}"', xml_text)
        if "/Users/" in rewritten or "/home/" in rewritten:
            raise RuntimeError("Rewritten scene.xml still contains personal absolute paths")
        dst_scene = stage_dir / "scene.xml"
        dst_scene.write_text(rewritten, encoding="utf-8")

        # Verify MuJoCo loads the relative-path scene cleanly without any missing mesh errors.
        model = mujoco.MjModel.from_xml_path(str(dst_scene))
        if model.nbody <= 0 or model.ngeom <= 0:
            raise RuntimeError("Loaded MuJoCo model is empty")

        pending = out_tarball.with_suffix(".tmp.gz")
        pending.unlink(missing_ok=True)
        with tarfile.open(pending, "w:gz") as tar:
            tar.add(stage_dir, arcname="mujoco_workcell_131")
        pending.replace(out_tarball)

    h = hashlib.sha256()
    with out_tarball.open("rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    return len(raw_refs), h.hexdigest(), out_tarball.stat().st_size / 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True, help="Source MuJoCo scene.xml")
    parser.add_argument("--output", type=Path, required=True, help="Destination .tar.gz path")
    args = parser.parse_args()
    count, digest, mb = build_bundle(args.scene, args.output)
    print(f"OK: assets={count}, size_mb={mb:.2f}, sha256={digest}, output={args.output}")


if __name__ == "__main__":
    main()
