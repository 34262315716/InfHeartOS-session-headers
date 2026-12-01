# InfHeartOS

[简体中文](READMECN.md) · English

**An AI creation workspace inside Blender.** Start with your scene, models or references; generate images, videos and static models, refine a result, then continue working with it in the same project.

InfHeartOS combines scene-aware references, local image tools, generation history, action cards and the Genesis scene assistant. Its viewport interface uses SlimGUI/Dear ImGui. This is an independent add-on, not an official Blender product.

![InfHeartOS workspace](assets/documentation/InfHeartOS-0.2.1-workspace.png)

Workspace reference, captured in Blender 5.2.2 / Metal with an isolated offline profile.

## Requirements and status

This branch prepares the **1.0.6 release candidate**. It is a test build, not a claim that every feature has passed on every platform. Its accompanying test report identifies the exact commit, ZIP checksum and environments actually tested.

| Item | This distribution |
|---|---|
| Blender | 5.0, 5.1, 5.2 and 5.3; use a current patch release within these versions |
| Windows | x64; verify your GPU/backend against the candidate's test report |
| macOS | macOS 11 or newer, Apple Silicon; the bundled native wheels require this OS version |
| Other platforms | Linux, Intel Mac and Windows ARM are not included |
| GPU | Uses Blender's active graphics backend; verify OpenGL/Vulkan on Windows and Metal on Mac separately |
| Online services | AI generation/assistant features require a configured service and network access; availability, prices and limits depend on that service |

Blender compatibility alone does not establish plug-in compatibility. Installing this distribution on an unsupported runtime gives an early explanation instead of a downstream native-module import error.

## Workflows

- **Scene to image:** use a camera render, depth image or reference, generate visual alternatives, and edit selected regions.
- **Reference to static asset:** generate a model, place it in the scene, compare refinement versions and use supported undoable scene operations.
- **Scene assistance:** Genesis can inspect a scene and perform approved actions using built-in Blender tools. External MCP and computer control are optional advanced capabilities.
- **Keep working:** reuse local references, action cards, generation history, image/video canvases and creative spaces. Local image adjustments and scene tools do not inherently require an AI request.

Supported models, resolutions and reference limits come from the selected model's current catalog. Do not assume all models support the same options.

## Install a local candidate

1. Keep a copy of your current add-on ZIP, preferences and important projects. Test a candidate in a separate Blender configuration and on a copy of a project.
2. Read the candidate's changes, known issues and test instructions. Install the **add-on ZIP itself**, not the outer folder of reports or a repository source archive.
3. In Blender open **Edit → Preferences → Add-ons → Install from Disk**, select `InfHeartOS-<version>-rc<iteration>-<commit>.zip`, then enable InfHeartOS.
4. Restart Blender after replacing native dependencies. Open the InfHeartOS panel or press **Alt+`** in the 3D View.

The installable ZIP contains one `InfHeartOS/` directory. Existing data retains its historical `BlenderAIStudio` locations for upgrade compatibility; renaming or deleting these folders is not required.

## First image: a short route

1. Use a saved copy of a simple scene with a camera and visible object, or choose a local reference image.
2. Open InfHeartOS and its runtime/component center. Configure the required model service/account or a supported provider Key. Optional MCP and computer-control components are not prerequisites for built-in scene tools.
3. Choose a durable, writable output/cache location outside the operating system's temporary directory. The interface uses automatic display scaling; choose a custom scale in settings if needed.
4. Open image generation, select a model available to your account, choose the render/reference and describe one change. Review the input, model settings and displayed cost before explicitly submitting. Service time and cost vary.
5. Inspect the result, open the image editor for a local adjustment or an AI region edit, then save/export the result. Find it again in generation history and save the Blender project separately.

Start with one generation. Unknown submission status should be reconciled with history before retrying a billable request. Cancellation does not itself promise a provider refund.

## Data and support

Generation and assistant requests may send selected references, prompts or tool results to the configured provider. Review permissions and charges; the default Agent permission mode asks before non-observation actions. Workspace binding is not an operating-system sandbox for shell, Python or external tools.

The **error report** entry in add-on preferences lets you choose optional content, inspect a frozen preview, export it locally without logging in, or explicitly upload it to the displayed service. Prompts/history and full logs/console are excluded by default. Known credential and user-path patterns are redacted; inspect optional free-form content yourself. Uploads run in the background. A local stop cannot retract data already received by a server.

When reporting a problem, include the candidate filename, Blender patch version, OS/GPU/backend, reproduction steps and expected/actual behavior. Keep account credentials out of messages. Preserve your tested candidate ZIP; a new candidate may contain different code even when the add-on version is unchanged.

## Known boundaries

- Blender 5.1: leave camera view before capturing a local reference in Material or Rendered shading.
- Model refinement currently requires editable static objects. It does not preserve arbitrary rigs, animations, shape keys or every modifier. Inspect topology, scale and textures before production use.
- Scheduled Agent work depends on Blender running. Interrupted conversations are not a promise of unattended completion after Blender exits.
- Saved project data, generated media and account/cloud history have different lifetimes. Keep independent backups of important outputs.
- Candidate test reports distinguish pure tests, actual Blender tests and live-service tests. Untested providers, operating systems or GPU combinations are not implied to pass.

## Development and credits

See the repository's `PROJECT_CONTEXT.md`, `tests/README.md` and `tools/build_release_candidate.py` for architecture, validation and local candidate packaging. The standard legacy ZIP remains supported; an Extensions manifest is not required for this installation route.

Project code is distributed under [GPL-3.0](LICENSE). Bundled dependencies and assets retain their own terms; see [third-party notices](THIRD_PARTY_NOTICES.md), including any permission evidence still required before public redistribution. Earlier image examples remain in the repository under `docs/image-generation-examples.md`.

Inspired by [nano-banana-render](https://github.com/Kovname/nano-banana-render). Thanks to Blender and the upstream projects listed in the third-party notices.
