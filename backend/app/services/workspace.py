"""Project-scoped filesystem and Docker volume paths."""
from pathlib import Path
from uuid import UUID


def artifact_path(root: str, relative: str) -> Path:
    base = Path(root).resolve(strict=True)
    path = (base / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(base) or path == base:
        raise ValueError("Artifact path must be inside the project workspace")
    return path


def workspace_mount(root: str, project_id: str):
    from docker.types import Mount
    from app.config import get_settings

    folder = str(UUID(project_id))
    mount = Mount(target=f"{root}/{folder}", source=get_settings().sandbox_workspace_volume, type="volume")
    mount["VolumeOptions"] = {"Subpath": folder, "NoCopy": True}
    return mount
