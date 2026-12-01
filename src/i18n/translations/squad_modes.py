"""How a squad task runs, in the four-language catalogs.

The hero plan page offers "Automatic" (the squad finishes on its own) and
"Guided" (it waits for you at each step). Rows: (English, Simplified Chinese,
Japanese, Korean), registered only in ``CONTEXT``: "Automatic" already reads
"自动" in the Studio context, where settings use it for automatic choices.
"""

CONTEXT = "InfHeartOSSquadMode"

MESSAGES = (
    ("Automatic", "自动完成", "自動で進める", "자동 진행"),
    ("Guided", "分步引导", "ステップごとに案内", "단계별 안내"),
)
