"""Seek-free, sample-addressed PCM on the conformed clock."""
from fractions import Fraction
import subprocess

import numpy as np

SR = 48000


def speed_filters(rate):
    """Change pitch with speed. Use integer clocks without rounding the ratio
    to whole Hz at 48 kHz (a cumulative timing error on long transfers)."""
    if rate == 1:
        return []
    hz = round(SR * rate)
    if abs(hz / SR - rate) < 1e-12:
        return [f'asetrate={hz}', f'aresample={SR}']
    ratio = Fraction(float(rate)).limit_denominator(192000)
    scale = (SR + ratio.denominator - 1) // ratio.denominator
    return [f'aresample={scale * ratio.denominator}', f'asetrate={scale * ratio.numerator}',
            f'aresample={SR}']


class Reader:
    """Read ahead for fades without advancing the next edit's start.
    Large backwards jumps (reordered scenes) replay from the original origin.
    Ordinary cuts and skipped ranges share one decoder and one filter history.
    """
    def __init__(self, path, index, channels, filters, follow_pts=False):
        self.channels = channels
        # Frame timelines do not have the audio-only builder's separate
        # packet-hole bridge. Restore discontinuities before speed conversion.
        base = (['asetpts=PTS-STARTPTS', 'aresample=48000:async=1:min_hard_comp=0.005']
                if follow_pts else ['aresample=48000'])
        self.cmd = ['ffmpeg', '-v', 'error', '-nostdin', '-i', path, '-map', f'0:a:{index}',
                    '-vn', '-af', ','.join([*base, *filters]), '-f', 'f32le',
                    '-ac', str(channels), '-ar', str(SR), '-']
        self.proc = None
        self.pos = self.padded = 0
        self.tail = np.empty((0, channels), np.float32)
        self.eof = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.kill()
            self.proc.stdout.close()
            self.proc.wait()
            self.proc = None

    def _read(self, n):
        if self.proc is None:
            self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE)
        width = 4 * self.channels
        data = self.proc.stdout.read(n * width)
        if len(data) < n * width:
            self.eof = True
            if self.proc.wait() or len(data) % width:
                raise SystemExit(f'DO NOT DELIVER: audio decode failed at {self.pos / SR:.3f} s')
        x = np.frombuffer(data, np.float32).reshape(-1, self.channels)
        self.pos += len(x)
        self.tail = np.concatenate((self.tail, x[-3 * SR:]))[-3 * SR:].copy()
        return x

    def blocks(self, start, count):
        stop = start + count
        while start < min(0, stop):
            n = min(SR, min(0, stop) - start)
            yield np.zeros((n, self.channels), np.float32)
            start += n
        if start >= stop:
            return
        if start < self.pos - len(self.tail):
            self.close()
            self.pos, self.eof = 0, False
            self.tail = self.tail[:0]
        if start < self.pos:
            n = min(stop, self.pos) - start
            i = len(self.tail) + start - self.pos
            yield self.tail[i:i + n]
            start += n
        while self.pos < start and not self.eof:
            self._read(min(start - self.pos, 5 * SR))
        while start < stop and not self.eof:
            x = self._read(min(stop - start, 5 * SR))
            if len(x):
                yield x
                start += len(x)
        while start < stop:
            n = min(SR, stop - start)
            self.padded += n
            yield np.zeros((n, self.channels), np.float32)
            start += n

    def stretch(self, start, count, tempo):
        """A verified local drift window (up to 30 s) on top of the global speed."""
        n = round(count * tempo) + SR // 5
        pcm = np.concatenate(list(self.blocks(start, n)))
        data = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-f', 'f32le',
                               '-ar', str(SR), '-ac', str(self.channels), '-i', '-',
                               '-af', f'atempo={tempo:.10f}', '-f', 'f32le', '-'],
                              input=pcm.tobytes(), stdout=subprocess.PIPE, check=True).stdout
        x = np.frombuffer(data, np.float32).reshape(-1, self.channels)
        if len(x) < count:
            raise SystemExit('DO NOT DELIVER: local stretch returned too few samples')
        yield x[:count]
