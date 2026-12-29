"""One 100 ms stereo block per 10 fps results frame. Only Arena consumes music."""
from pathlib import Path
import wave

import numpy as np

ALBUM = Path.home() / "Music/Logi-Future/Logi-Future.wav"
STATE = Path.home() / ".local/state/brotato-ai/arena-music-frame"
BLOCK = 4800
SILENCE = bytes(BLOCK * 4)
GAIN = 0.5  # -6 dB relative to the -19 LUFS master


class ArenaMusic:
    def __init__(self, album=ALBUM, state=STATE):
        self.state = state
        self.source = None
        self.level = 0.
        self.dirty = 0
        try:
            source = wave.open(str(album), "rb")
            if source.getparams()[:3] != (2, 2, 48000) or source.getnframes() < BLOCK:
                source.close()
                return
            self.source = source
            source.setpos(int(state.read_text()) % source.getnframes())
        except (OSError, ValueError, EOFError, wave.Error):
            pass

    def save(self):
        if self.source and self.dirty:
            try:
                self.state.parent.mkdir(parents=True, exist_ok=True)
                tmp = self.state.with_suffix(".tmp")
                tmp.write_text(str(self.source.tell()))
                tmp.replace(self.state)
                self.dirty = 0
            except OSError:
                pass

    def close(self):
        self.save()
        if self.source:
            self.source.close()

    def block(self, visible):
        if not self.source or not (visible or self.level):
            return SILENCE
        try:
            data = self.source.readframes(BLOCK)
            if len(data) < len(SILENCE):
                self.source.rewind()
                data += self.source.readframes(BLOCK - len(data)//4)
            if len(data) != len(SILENCE):
                return SILENCE
        except (OSError, wave.Error):
            return SILENCE
        target = min(GAIN, self.level + GAIN/5) if visible else 0.
        samples = np.frombuffer(data, dtype='<i2').reshape(-1, 2)
        gain = np.linspace(self.level, target, BLOCK)[:, None]
        self.level = target
        self.dirty += 1
        if not visible or self.dirty >= 10:
            self.save()
        return (samples * gain).astype('<i2').tobytes()


def audio_input(reader):
    return ["-thread_queue_size","32","-probesize","32","-analyzeduration","1",
            "-f","s16le","-ar","48000","-ac","2","-i",f"pipe:{reader.fileno()}"]
