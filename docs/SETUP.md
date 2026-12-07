# Local Environment Setup Log

**OS:** macOS 26.2 (`arm64` Apple Silicon)  
**Python:** 3.11.15 (managed via `uv 0.11.14`)  
**Setup Date:** 2026-12-07  
**Admin/Sudo Used:** None (strictly local project `.venv`)

## Exact Commands Run
```zsh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python numpy scipy pandas matplotlib pyyaml pytest ruff jupyter nbformat nbconvert trimesh pyvista nibabel SimpleITK opencv-python-headless tifffile cadquery k-wave-python gymnasium stable-baselines3 torch torchvision segmentation-models-pytorch monai huggingface_hub streamlit scikit-image scikit-learn
uv pip freeze --python .venv/bin/python > requirements.txt
uv pip install --python .venv/bin/python -e . --no-build-isolation --no-deps
```

## Notes
- `k-wave-python` (GPL-3.0) is installed strictly as a runtime dependency inside `.venv`, never copied into `src/`.
- Heavy GPU training (Experiment E1) is intended for Google Colab T4 via `google-colab-cli` (`docs/COLAB.md`), keeping local Mac CPU/8 GB RAM usage light.
