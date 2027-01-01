#!/usr/bin/env python3
"""Fix upstream typo in SoulX-Singer ROSVOT apply_rwbd=True path:
`outputs['word_bd_pred']` -> `word_bd` (computed by wbd_predictor on line 170),
and allow note2words slur regulation when RWBD predicted word boundaries cleanly.
"""
from __future__ import annotations

from pathlib import Path
import py_compile

TARGET = Path("/app/SoulX-Singer/preprocess/tools/note_transcription/model.py")
src = TARGET.read_text(encoding="utf-8")

OLD_1 = "        word_bd_np = outputs['word_bd_pred'][0].detach().cpu().numpy()[:real_len]"
NEW_1 = "        word_bd_np = word_bd[0].detach().cpu().numpy()[:real_len]"
assert OLD_1 in src, "Could not locate upstream word_bd_pred typo in model.py"
src = src.replace(OLD_1, NEW_1, 1)

OLD_2 = '    should_regulate = hparams.get("infer_regulate_real_note_itv", True) and (not apply_rwbd_)'
NEW_2 = '    should_regulate = hparams.get("infer_regulate_real_note_itv", True) and (word_durs_for_reg is not None and len(word_durs_for_reg) > 0)'
assert OLD_2 in src, "Could not locate should_regulate line in model.py"
src = src.replace(OLD_2, NEW_2, 1)

TARGET.write_text(src, encoding="utf-8")
py_compile.compile(str(TARGET), doraise=True)
print("PATCH_ROSVOT_OK")
