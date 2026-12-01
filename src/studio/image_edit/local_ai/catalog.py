"""Pinned downloads for the on-demand local image AI runtime and models.

Nothing here is bundled with the add-on: the editor downloads the runtime
wheel and model files the first time a local tool runs, verifying each one
against the size and SHA-256 recorded below.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ModelKind = Literal["matte", "upscale"]
ExecutionProvider = Literal["dml", "cpu"]


@dataclass(frozen=True)
class Artifact:
    """One immutable downloadable file and its mirrors, tried in order."""

    id: str
    filename: str
    urls: tuple[str, ...]
    size: int
    sha256: str


@dataclass(frozen=True)
class RuntimeSpec:
    """An onnxruntime wheel installed ``--no-deps`` next to Blender's numpy."""

    artifact: Artifact
    version: str
    provider: ExecutionProvider


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    kind: ModelKind
    artifact: Artifact
    input_name: str
    output_name: str
    # Square network input edge for mattes; native scale factor for upscalers.
    resolution: int
    license: str


_PYPI_HOSTS = ("https://files.pythonhosted.org/packages/",
               "https://pypi.tuna.tsinghua.edu.cn/packages/",
               "https://mirrors.aliyun.com/pypi/packages/")
_MODEL_HOST = "https://models.omoolab.xyz/"
# Upstream Hugging Face repo and its mainland mirror, for files that are byte-identical there.
_HF_HOSTS = ("https://huggingface.co/", "https://hf-mirror.com/")


def _wheel(path: str, filename: str, size: int, sha256: str) -> Artifact:
    return Artifact(f"runtime-{sha256[:12]}", filename,
                    tuple(f"{host}{path}/{filename}" for host in _PYPI_HOSTS), size, sha256)


def _model_file(model_id: str, path: str, size: int, sha256: str, hf_file: str = "") -> Artifact:
    """``hf_file`` (``repo/resolve/revision/file``) adds Hugging Face fallbacks after our host."""
    upstream = tuple(host + hf_file for host in _HF_HOSTS) if hf_file else ()
    return Artifact(model_id, path.rsplit("/", 1)[-1], (_MODEL_HOST + path, *upstream), size, sha256)


# (python minor, sys.platform, machine) -> wheel. Blender 5.0 ships an older
# CRT on which onnxruntime newer than 1.20 fails to initialise its DLL.
_RUNTIMES: dict[tuple[int, str, str], RuntimeSpec] = {
    (11, "win32", "amd64"): RuntimeSpec(_wheel(
        "df/5f/16337318bd99d2d837cbb2e91e8a12b0915cb80d7c1ae8f80ca2f5d47a09",
        "onnxruntime_directml-1.20.1-cp311-cp311-win_amd64.whl", 22762384,
        "c7861057ad4caa64186c910efb3b54c1f575cd0e64732509c9bd927d2d20187b"), "1.20.1", "dml"),
    (13, "win32", "amd64"): RuntimeSpec(_wheel(
        "60/53/2bd2696fac19cf8ca55496a0bcfe431f3aff9579eabbb0e231dc238acf6f",
        "onnxruntime_directml-1.24.4-cp313-cp313-win_amd64.whl", 25112253,
        "2f1031cb2281e5b27cca9efe0b9399317c7286e4d226f7a79d4ab79bbd94d19e"), "1.24.4", "dml"),
    (11, "darwin", "arm64"): RuntimeSpec(_wheel(
        "60/69/6c40720201012c6af9aa7d4ecdd620e521bd806dc6269d636fdd5c5aeebe",
        "onnxruntime-1.24.4-cp311-cp311-macosx_14_0_arm64.whl", 17332131,
        "0bdfce8e9a6497cec584aab407b71bf697dac5e1b7b7974adc50bf7533bdb3a2"), "1.24.4", "cpu"),
    (13, "darwin", "arm64"): RuntimeSpec(_wheel(
        "e9/f0/8a21ec0a97e40abb7d8da1e8b20fb9e1af509cc6d191f6faa75f73622fb2",
        "onnxruntime-1.24.4-cp313-cp313-macosx_14_0_arm64.whl", 17341922,
        "e99a48078baaefa2b50fe5836c319499f71f13f76ed32d0211f39109147a49e0"), "1.24.4", "cpu"),
}

MODELS: dict[str, ModelSpec] = {spec.id: spec for spec in (
    ModelSpec("birefnet_lite", "BiRefNet Lite", "matte", _model_file(
        "birefnet_lite", "birefnet-lite/model.onnx", 112968598,
        "6e2a9844c57b080e95a402722ddcae5660e6f254a04d3e003347f06f587b71fe"),
        "image", "alpha", 1024, "MIT"),
    ModelSpec("ben2", "BEN2", "matte", _model_file(
        "ben2", "BEN2-ONNX/onnx/model_fp16.onnx", 219121675,
        "dfdc25f421f32a0d1268e0f2ff2153d340e8f1d52d3dd16f5dc33c1ce85cedf1",
        "onnx-community/BEN2-ONNX/resolve/main/onnx/model_fp16.onnx"),
        "pixel_values", "alphas", 1024, "MIT"),
    ModelSpec("wdn_x4v3", "Real-ESRGAN General WDN x4v3", "upscale", _model_file(
        "wdn_x4v3", "realesr-general-wdn-x4v3/realesr-general-wdn-x4v3.onnx", 4867419,
        "b021a837f7a0d3f287f9a39e367f581f1e6c3a759a08dc0c1c79c22442729774"),
        "input", "output", 4, "BSD-3-Clause"),
)}

DEFAULT_MATTE_MODEL = "birefnet_lite"
DEFAULT_UPSCALE_MODEL = "wdn_x4v3"


def select_runtime(python_minor: int, platform: str, machine: str) -> RuntimeSpec | None:
    """The pinned wheel for this interpreter, or None where none is supported yet."""
    if platform.startswith("win"):
        platform = "win32"
    machine = machine.lower()
    machine = {"x86_64": "amd64", "aarch64": "arm64"}.get(machine, machine)
    return _RUNTIMES.get((python_minor, platform, machine))
