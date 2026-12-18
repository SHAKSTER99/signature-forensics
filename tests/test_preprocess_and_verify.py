import numpy as np
import pytest
from PIL import Image

from sigforensics.data.fixtures import render_signature
from sigforensics.signet.features import CLASSICAL_DIM, classical_embed, get_backend
from sigforensics.signet.preprocess import preprocess_signature, to_gray_u8
from sigforensics.signet.verify import euclidean, verify_images


def _embed(writer, variant):
    backend = get_backend("classical")
    return backend.embed_gray(to_gray_u8(render_signature(writer, variant)))


def test_preprocess_canvas_is_white_ink_on_black():
    canvas = preprocess_signature(to_gray_u8(render_signature(1, 1)))
    assert canvas.shape == (150, 220)
    assert canvas.dtype == np.uint8
    assert canvas.mean() < 40  # mostly black ground
    assert canvas.max() > 200  # stroke survived


def test_classical_vector_is_unit_length():
    vector = classical_embed(preprocess_signature(to_gray_u8(render_signature(3, 2))))
    assert vector.shape == (CLASSICAL_DIM,)
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-6)


def test_same_writer_is_closer_than_another_writer():
    same = euclidean(_embed(1, 1), _embed(1, 2))
    other = euclidean(_embed(1, 1), _embed(2, 1))
    assert same < other


def test_verify_labels_and_arabic_notice():
    references = [("a.png", render_signature(1, 1)), ("b.png", render_signature(1, 2))]
    questioned = [("q.png", render_signature(1, 3))]
    near = verify_images(references, questioned, script="arabic", backend=get_backend("classical"))
    assert near["arabic_uncalibrated"] is True
    assert any("Arabic" in note for note in near["notices"])
    assert near["questioned"][0]["screening"]["label"] == "within_reference_spread"
    far = verify_images(references, [("z.png", render_signature(4, 1))], script="latin", backend=get_backend("classical"))
    assert far["questioned"][0]["screening"]["label"] == "beyond_reference_spread"
    assert far["arabic_uncalibrated"] is False


def test_one_reference_does_not_invent_a_spread():
    report = verify_images(
        [("only.png", render_signature(1, 1))],
        [("q.png", render_signature(1, 2))],
        script="unknown",
        backend=get_backend("classical"),
    )
    assert report["questioned"][0]["screening"]["label"] == "insufficient_references"


def test_signet_forward_shape_when_torch_is_installed():
    torch = pytest.importorskip("torch")
    from sigforensics.signet.model import SigNet
    model = SigNet().eval()
    sample = torch.zeros(2, 1, 150, 220)
    with torch.no_grad():
        features = model(sample)
    assert tuple(features.shape) == (2, 2048)


def test_blank_crop_is_reported_rather_than_crashing():
    blank = Image.new("RGB", (80, 200), (255, 255, 255))
    report = verify_images(
        [("ref.png", render_signature(1, 1)), ("ref2.png", render_signature(1, 2))],
        [("blank.png", blank)],
        backend=get_backend("classical"),
    )
    assert report["questioned"][0]["empty"] is True
