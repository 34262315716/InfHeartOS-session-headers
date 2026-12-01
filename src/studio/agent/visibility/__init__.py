"""What an Agent is doing and where, shared by its tools, its runtime and the UI.

Pure Python: no bpy, no ImGui, and no import of ``agent.runtime`` (which imports
the tools), so every layer can depend on it.

  - presence    the live, bounded marks tools publish, and the computer-control gate
  - actions     the action vocabulary: kinds, sentences, step titles
  - safe_text   the allowlist filter for any name shown to the user
"""
