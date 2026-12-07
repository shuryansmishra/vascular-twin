import json
from pathlib import Path

import nibabel as nib
import numpy as np

from experiments.colab_e1_runner import _unpack_chunks
from experiments.e1_finetune import load_real_dataset
from phantom.data_prep import decode_rle, load_segthy_2d_slices, pair_image_mask_files, subject_wise_split
from phantom.needle import (
    NeedleEnv,
    heuristic_controller,
    simulate_force_trace,
    vein_compressed_area_ratio,
)
from scripts.compute_neck_params import measure_mask_volume


def test_needle_env_and_heuristic():
    env = NeedleEnv(noise=0.5, seed=42)
    obs, _ = env.reset(seed=42)
    assert obs.shape == (7,)
    done = trunc = False
    steps = 0
    while not (done or trunc):
        obs, _, done, trunc, _ = env.step(heuristic_controller(obs))
        steps += 1
        assert steps <= 90


def test_force_trace_and_vein_collapse():
    tr = simulate_force_trace(np.random.default_rng(1))
    assert len(tr["depth_mm"]) == len(tr["force_N"])
    assert float(tr["force_N"].max()) > 0.2
    assert vein_compressed_area_ratio(0.0) == 1.0
    assert vein_compressed_area_ratio(25.0, wall_stiffness_kpa=25.0) == 0.5


def test_subject_wise_split_has_no_overlap():
    groups = ["S1", "S1", "S2", "S2", "S3", "S3", "S4", "S4", "S5", "S5"]
    tr, te = subject_wise_split(groups, test_fraction=0.2, seed=0)
    assert set(np.array(groups)[tr]).isdisjoint(set(np.array(groups)[te]))


def test_decode_rle_column_major():
    # Pixel (row=1, col=0) in 4x5 array has 1-based Fortran index 2
    m = decode_rle("2 2", shape=(4, 5))
    assert m[1, 0] == 1 and m[2, 0] == 1 and m.sum() == 2


def test_compute_neck_params_handles_segthy_labels_and_affine(tmp_path: Path):
    # Create synthetic 3D US volume (64 x 64 x 8, 0.5 mm isotropic, RAS affine)
    vol = np.zeros((64, 64, 8), dtype=np.uint8)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing="ij")
    # Label 1 thyroid (should NOT be counted as vessel), label 2 carotid_L (r=6 px => D=6mm), label 3 jugular_L (r=8 px => D=8mm)
    vol[(yy - 32) ** 2 + (xx - 15) ** 2 <= 4**2] = 1
    vol[(yy - 30) ** 2 + (xx - 30) ** 2 <= 6**2] = 2
    vol[(yy - 25) ** 2 + (xx - 45) ** 2 <= 8**2] = 3
    affine = np.diag([0.5, 0.5, 0.5, 1.0])  # axes: R, A, S -> transverse slice axis is 2 (S)
    nii = nib.Nifti1Image(vol, affine)
    p = tmp_path / "001_P1_1_left.nii.gz"
    nib.save(nii, str(p))

    recs = measure_mask_volume(p)
    assert len(recs) == 8
    assert abs(recs[0]["carotid_diameter_mm"] - 6.0) < 0.6
    assert abs(recs[0]["jugular_diameter_mm"] - 8.0) < 0.6
    assert recs[0]["vein_artery_centroid_dist_mm"] > 5.0


def test_load_segthy_2d_slices_synthetic_nifti(tmp_path: Path):
    us_img_dir = tmp_path / "us" / "train" / "images"
    us_msk_dir = tmp_path / "us" / "train" / "masks"
    us_img_dir.mkdir(parents=True)
    us_msk_dir.mkdir(parents=True)

    vol = np.random.default_rng(0).random((32, 32, 6), dtype=np.float32)
    msk = np.zeros((32, 32, 6), dtype=np.uint8)
    msk[10:18, 10:18, :] = 4  # right carotid
    msk[10:18, 20:26, :] = 5  # right jugular
    affine = np.diag([0.5, 0.5, 0.5, 1.0])
    nib.save(nib.Nifti1Image(vol, affine), str(us_img_dir / "002_P1_1_right.nii.gz"))
    nib.save(nib.Nifti1Image(msk, affine), str(us_msk_dir / "002_P1_1_right.nii.gz"))

    (tmp_path / "us_train.jsonl").write_text(
        json.dumps(
            {
                "subject_id": "002",
                "image": "us/train/images/002_P1_1_right.nii.gz",
                "mask": "us/train/masks/002_P1_1_right.nii.gz",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    x, y, g = load_segthy_2d_slices(tmp_path, size_wh=(64, 48))
    assert x.shape == (6, 48, 64)
    assert y.sum() > 0
    assert set(g.tolist()) == {"002"}


def test_pair_image_mask_files_subfolder_mode(tmp_path: Path):
    us_dir = tmp_path / "US images"
    mk_dir = tmp_path / "Expert mask images"
    us_dir.mkdir()
    mk_dir.mkdir()
    (us_dir / "sample_001.png").write_bytes(b"img")
    (mk_dir / "sample_001.png").write_bytes(b"msk")
    pairs = pair_image_mask_files(tmp_path)
    assert len(pairs) == 1
    assert pairs[0][1].parent.name == "US images"
    assert pairs[0][2].parent.name == "Expert mask images"


def test_load_real_dataset_npz_mode(tmp_path: Path):
    rng = np.random.default_rng(7)
    x_in = rng.random((4, 192, 256), dtype=np.float32)
    y_in = (rng.random((4, 192, 256)) > 0.7).astype(np.uint8)
    g_in = np.array(["S1", "S1", "S2", "S2"])
    npz_path = tmp_path / "mini_bundle.npz"
    np.savez_compressed(npz_path, X=x_in, Y=y_in, groups=g_in)

    x_out, y_out, g_out = load_real_dataset("npz", npz_path, max_images=0, seed=42)
    assert x_out.shape == (4, 192, 256)
    assert y_out.shape == (4, 192, 256)
    assert x_out.dtype == np.float32
    assert set(g_out.tolist()) == {"S1", "S2"}

    x_sub, y_sub, g_sub = load_real_dataset("npz", npz_path, max_images=2, seed=42)
    assert len(x_sub) == 2 and len(y_sub) == 2 and len(g_sub) == 2

    npz_u8 = tmp_path / "mini_u8.npz"
    np.savez_compressed(npz_u8, X=(x_in * 255).astype(np.uint8), Y=y_in, groups=g_in)
    x_u8_out, y_u8_out, _ = load_real_dataset("npz", npz_u8, max_images=0, seed=42)
    assert x_u8_out.dtype == np.float32 and float(x_u8_out.max()) <= 1.0 and float(x_u8_out.max()) > 0.5
    assert y_u8_out.dtype == np.uint8


def test_unpack_chunks(tmp_path: Path):
    import tarfile

    src_file = tmp_path / "src_hello.txt"
    src_file.write_text("ok", encoding="utf-8")
    tar_path = tmp_path / "bundle.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(src_file, arcname="nested/hello.txt")
    data = tar_path.read_bytes()
    mid = len(data) // 2
    (tmp_path / "colab_pkg.tar.gz.part_aa").write_bytes(data[:mid])
    (tmp_path / "colab_pkg.tar.gz.part_ab").write_bytes(data[mid:])

    _unpack_chunks(tmp_path)
    assert (tmp_path / "nested" / "hello.txt").read_text(encoding="utf-8") == "ok"


