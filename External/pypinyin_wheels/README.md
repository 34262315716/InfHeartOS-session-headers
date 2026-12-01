# Bundled Mandarin pronunciation data

- Distribution: pypinyin 0.55.0
- Source: https://pypi.org/project/pypinyin/0.55.0/
- Upstream: https://github.com/mozillazg/python-pinyin
- License: MIT, reproduced unchanged in LICENSE.txt and inside the wheel.
- SHA-256: d53b1e8ad2cdb815fb2cb604ed3123372f5a28c6f447571244aca36fc62a286f

InfHeartOS uses this offline table to obtain phrase-aware Mandarin syllables and
tones for its original synthetic character babble. The generated audio is made
from numeric oscillators, formants, envelopes and noise. No sampled character
voices or external speech service are included. The wheel is extracted through
the shared vendor loader into a temporary directory outside the add-on source.
