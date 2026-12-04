from __future__ import annotations

import ast
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"
TESTS = ROOT / "tests" / "test_app.py"
source = APP.read_text(encoding="utf-8")

# Remove the implicit Apophis default.
default_pattern = re.compile(
    r'(?m)^    if "target_designation" not in st\.session_state:\n'
    r'        st\.session_state\["target_designation"\] = "99942"\n'
)
if default_pattern.search(source):
    source = default_pattern.sub("", source, count=1)
elif 'st.session_state["target_designation"] = "99942"' in source:
    raise SystemExit("Found an unexpected target default block. Refusing to edit app.py.")

# Use a new widget key to prevent an old Streamlit session from restoring the
# stale 99942 text-input state after this update.
if source.count('key="target_designation"') != 1:
    raise SystemExit("Expected exactly one Mission Control target widget key. Refusing to patch.")
source = source.replace('key="target_designation"', 'key="mission_control_target_v2"', 1)
if 'placeholder="e.g. 99942 or 2024 YR4"' in source:
    source = source.replace(
        'placeholder="e.g. 99942 or 2024 YR4"',
        'placeholder="Enter an asteroid or comet designation"',
        1,
    )

# Use all available content width for the 3D scene.
scene_start = source.find("# ---------------- 3-D Explorer")
scene_end = source.find("# ---------------- Encounters", scene_start + 1)
if scene_start < 0 or scene_end < 0:
    raise SystemExit("Could not isolate the 3D Explorer page in app.py")
scene_block = source[scene_start:scene_end]
scene_block = scene_block.replace("use_container_width=True", 'width="stretch"')
source = source[:scene_start] + scene_block + source[scene_end:]

if "orbit_scene.trajectory_figure(" not in scene_block:
    raise SystemExit("The 3D Explorer is not wired to orbit_scene. Refusing to continue.")
if "camera_mode=camera_label.lower().replace(' ', '-')" not in scene_block:
    raise SystemExit("Camera selector is not wired to the scene renderer.")

ast.parse(source)
backup_dir = Path.home() / ".cache" / "solar-radar-backups"
backup_dir.mkdir(parents=True, exist_ok=True)
backup = backup_dir / "app.py.pre_v2_scene_redesign.bak"
if not backup.exists():
    shutil.copy2(APP, backup)
APP.write_text(source, encoding="utf-8")

# Keep existing widget tests aligned with the new key and add a regression test
# proving that a fresh session never silently preselects Apophis.
tests_source = TESTS.read_text(encoding="utf-8") if TESTS.exists() else ""
tests_source = tests_source.replace('widget.key == "target_designation"', 'widget.key == "mission_control_target_v2"')
test_name = "def test_new_session_does_not_silently_select_apophis():"
if test_name not in tests_source:
    tests_source += '''\n\n\ndef test_new_session_does_not_silently_select_apophis():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    target = next(widget for widget in at.text_input if widget.key == "mission_control_target_v2")
    assert target.value == ""
'''
TESTS.write_text(tests_source, encoding="utf-8")

print("Applied full-canvas scene wiring, reset stale target state, and removed the implicit Apophis default.")
print(f"Backup: {backup}")
