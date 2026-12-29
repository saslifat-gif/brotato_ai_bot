"""Create a dedicated game-only OBS Studio profile for the Linux bot. No publishing."""

import argparse
import json
import os
import subprocess
import time
import uuid
from pathlib import Path

SINK = "brotato_ai_live"


def ensure_sink():
    def exists():
        ports = subprocess.check_output(["pw-link", "-o"], text=True).splitlines()
        return all(f"{SINK}:monitor_{ch}" in ports for ch in ("FL", "FR"))

    if exists():
        return
    subprocess.run(
        [
            "pw-cli",
            "create-node",
            "adapter",
            (
                "{ factory.name=support.null-audio-sink "
                f"node.name={SINK} node.description=Brotato_AI_Game "
                "media.class=Audio/Sink object.linger=true priority.session=1 "
                "priority.driver=1 audio.position=[ FL FR ] monitor.channel-volumes=true }"
            ),
        ],
        check=True,
    )
    for _ in range(30):
        time.sleep(0.1)
        if exists():
            return
    raise SystemExit("Dedicated game audio channel unavailable.")


def add_audio(data):
    sources = data["sources"]
    if any(s["id"] == "pulse_output_capture" for s in sources):
        return
    scene = next(s for s in sources if s["id"] == "scene")["settings"]
    sound = {
        "name": "Game effects",
        "id": "pulse_output_capture",
        "uuid": str(uuid.uuid4()),
        "settings": {"device_id": SINK + ".monitor"},
    }
    sources.append(sound)
    scene["id_counter"] += 1
    scene["items"].append(
        {
            "name": sound["name"],
            "source_uuid": sound["uuid"],
            "id": scene["id_counter"],
            "visible": True,
            "locked": True,
        }
    )


def prepare(base):
    root = base / "obs-studio"
    saved = root / "basic/scenes/Brotato.json"
    if (root / "global.ini").exists():
        data = json.loads(saved.read_text())
        if sorted(s["id"] for s in data["sources"]) == ["scene", "xcomposite_input"]:
            add_audio(data)
            tmp = saved.with_suffix(".new")
            tmp.write_text(json.dumps(data, indent=2))
            tmp.replace(saved)
        return
    profiles = root / "basic/profiles/Brotato"
    scenes = root / "basic/scenes"
    profiles.mkdir(parents=True, exist_ok=True)
    scenes.mkdir(parents=True, exist_ok=True)
    videos = base / "recordings"
    videos.mkdir(exist_ok=True)
    (profiles / "basic.ini").write_text(f"""[General]
Name=Brotato

[Video]
BaseCX=1920
BaseCY=1080
OutputCX=1920
OutputCY=1080
FPSType=0
FPSCommon=60

[Output]
Mode=Simple

[SimpleOutput]
FilePath={videos}
RecFormat2=mkv
VBitrate=6000
ABitrate=128
StreamEncoder=x264
RecEncoder=x264
RecQuality=Stream
Preset=veryfast
UseAdvanced=true
x264Settings=keyint=120
""")
    (profiles / "service.json").write_text(
        json.dumps({"type": "rtmp_custom", "settings": {}})
    )
    source = str(uuid.uuid4())
    window = {
        "name": "AI game only",
        "id": "xcomposite_input",
        "uuid": source,
        "settings": {
            "capture_window": "0\r\nBrotato AI Training\r\nGodot_Engine",
            "show_cursor": False,
            "exclude_alpha": True,
        },
    }
    item = {
        "name": window["name"],
        "source_uuid": source,
        "id": 1,
        "visible": True,
        "locked": True,
        "pos": {"x": 0.0, "y": 0.0},
        "scale": {"x": 1.0, "y": 1.0},
        "align": 5,
        "bounds_type": 0,
    }
    scene = {
        "name": "Brotato",
        "id": "scene",
        "uuid": str(uuid.uuid4()),
        "settings": {"items": [item], "id_counter": 1},
    }
    data = {
        "name": "Brotato",
        "current_scene": "Brotato",
        "current_program_scene": "Brotato",
        "scene_order": [{"name": "Brotato"}],
        "sources": [window, scene],
    }
    add_audio(data)
    (scenes / "Brotato.json").write_text(json.dumps(data, indent=2))
    (root / "global.ini").write_text("""[General]
FirstRun=true
Pre19Defaults=false
LastVersion=503447555
EnableAutoUpdates=false

[Basic]
Profile=Brotato
ProfileDir=Brotato
SceneCollection=Brotato
SceneCollectionFile=Brotato

[BasicWindow]
PreviewEnabled=false
WarnBeforeStartingStream=true
WarnBeforeStoppingStream=true
""")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path.home() / ".config/brotato-ai")
    args = p.parse_args()
    os.umask(0o077)
    prepare(args.config)
    print(args.config)
