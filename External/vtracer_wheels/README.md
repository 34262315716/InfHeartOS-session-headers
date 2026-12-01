# Bundled raster-to-vector tracer

- Distribution: vtracer 0.6.15
- Source: https://pypi.org/project/vtracer/0.6.15/
- Upstream: https://github.com/visioncortex/vtracer
- License: MIT, reproduced unchanged in LICENSE.txt and inside each wheel.
- SHA-256:
  - vtracer-0.6.15-cp311-cp311-win_amd64.whl: ca841409db95409ab810fda8185ae2c3fc8761bb1b96c3125f372a0dbc84eaf0
  - vtracer-0.6.15-cp313-cp313-win_amd64.whl: f9b5c9eb4c3b0fb977705799a0382625587dcf643666b343ff5a4c88a597ec31
  - vtracer-0.6.15-cp311-cp311-macosx_11_0_arm64.whl: b7e67196a4306c52582b61c63a5e76836b305bd2909ab6439547be8e78fd1bcb
  - vtracer-0.6.15-cp313-cp313-macosx_11_0_arm64.whl: b9ebb19183075bfa803107f2f62e4fa789de6ce29e43e77b0d652b158e22eaec

InfHeartOS traces image alpha into vector shapes with this library for the
"Extract Mesh" and "Extract and Split" operators. The wheel matching the running
Blender Python is extracted through the shared vendor loader into a temporary
directory outside the add-on source.
