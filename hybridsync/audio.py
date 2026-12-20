"""Stage 7: audio-source tracks on the output timeline.

Default: PASSTHROUGH. The original DTS / AC3 / E-AC3 frames are copied bit-for-bit; the track is only
cut at the few scene cuts, on codec frame boundaries (DTS 512 samples = 10.7 ms, AC3 1536 = 32 ms).
Same codec, same bitrate, no generation loss, no size bloat. Cut positions cancel the running
rounding, so every segment lands within half a codec frame of its exact position.

Everything runs on the FILE CLOCK: a track that starts late (a "delay", common in rips) or ends early
is padded with properly encoded silent frames, never shifted.

Re-encode only when unavoidable (audio source must be speed-conformed, e.g. PAL), and then to the
SAME codec and bitrate (DTS via ffmpeg's dca encoder, AC3/E-AC3/AAC natively).
-> work/audio_<n>.<ext> and work/audio.json
"""
import json, os, subprocess
from fractions import Fraction
import numpy as np
from .util import log, frac, FILM, first_pts, native_rate
from .continuity import audit

SR = 48000
RAW = {'dts': 'dts', 'ac3': 'ac3', 'eac3': 'eac3'}          # codecs we can cut losslessly
ENC = {'dts': ('dca', ['-strict', '-2']), 'ac3': ('ac3', []), 'eac3': ('eac3', []), 'aac': ('aac', []), 'mp2': ('mp2', []),
       'opus': ('libopus', [])}
# Opus goes in Ogg: its pre-skip (encoder delay) is signalled in the header and dropped by every decoder, so no trim
EXT = {'dts': 'dts', 'ac3': 'ac3', 'eac3': 'eac3', 'aac': 'm4a', 'mp2': 'mp2', 'flac': 'flac', 'opus': 'opus'}   # file per encoded codec
MP2_DELAY = 481    # ffmpeg's MP2 encoder delay, samples; a raw .mp2 file does not signal it (measured: click 481 late)
# when the source has no bitrate. Opus: YouTube's ~128 kbps, re-encoded once (a stretch) at 160k so the extra generation
# costs as little as possible (YouTube .webm)
DEFAULT_BR = {'dts': 1509000, 'ac3': 448000, 'eac3': 640000, 'aac': 256000, 'mp2': 320000, 'opus': 160000}
DEFAULT_LAYOUT = {1: 'mono', 2: 'stereo', 6: '5.1(side)', 8: '7.1'}
MIN_BR = {'opus': 160000}   # a re-encode never goes below this: a 125 kbps YouTube Opus re-encoded at 125k lost more


def encode_bitrate(trk):
    """Bitrate for re-encoding this track: the source's own (else the codec default), never below MIN_BR."""
    br = trk.get('bitrate') or DEFAULT_BR.get(trk['codec'], 256000)
    return max(br, MIN_BR.get(trk['codec'], 0))


def pick_tracks(A, keep):
    tr = A['audio']
    return tr if keep == 'all' else [max(tr, key=lambda a: (a['channels'], a['bitrate'] or 0))]


def describe(trk):
    ch = {1: '1.0', 2: '2.0', 6: '5.1', 8: '7.1'}.get(trk['channels'], f'{trk["channels"]}ch')
    name = {'dts': 'DTS', 'ac3': 'DD', 'eac3': 'DD+', 'aac': 'AAC', 'truehd': 'TrueHD', 'flac': 'FLAC', 'mp2': 'MP2', 'opus': 'Opus'}.get(trk['codec'], trk['codec'].upper())
    br = f' {trk["bitrate"] // 1000} kbps' if trk['bitrate'] else ''
    return f'{name} {ch}{br}'


def _packets(path, sel):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', sel, '-show_entries', 'packet=pts_time,size',
                        '-of', 'csv=p=0', path], capture_output=True, text=True)
    return [l.split(',') for l in r.stdout.split() if l.count(',') >= 1]


def _exact_fdur(rows):
    fdur = (float(rows[-1][0]) - float(rows[0][0])) / (len(rows) - 1)     # MKV packet durations are ms-rounded
    for exact in (512 / 48000, 1536 / 48000, 1024 / 48000, 2048 / 48000, 512 / 44100, 1536 / 44100):
        if abs(fdur - exact) < 2e-5: return exact
    return fdur


def silent_frame(trk, fbytes, fdur, tmp):
    """One encoded frame of digital silence in the same codec/layout/bitrate as the source."""
    ch = trk['channels']; layout = trk['layout'] or DEFAULT_LAYOUT.get(ch, f'{ch}c')
    br = int(round(fbytes * 8 / fdur))
    name, extra = ENC[trk['codec']]
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-f', 'lavfi', '-i', f'anullsrc=channel_layout={layout}:sample_rate={SR}',
                    '-t', '1', '-c:a', name, *extra, '-b:a', str(br)]
                   + (ac3_meta_opts(trk.get('bsi')) if trk['codec'] == 'ac3' else []) + ['-f', RAW[trk['codec']], tmp], check=True)
    rows = _packets(tmp, 'a:0'); data = open(tmp, 'rb').read(); os.remove(tmp)
    sz = int(rows[len(rows) // 2][1]); off = sum(int(r[1]) for r in rows[:len(rows) // 2])
    return data[off:off + sz]


XF_FRAMES = 4      # AC3 frames (32 ms each) re-encoded on each side of a cut; everything else stays bit-exact
XF_MS = 80         # equal-power crossfade centred on the cut: no click, no audible jump
AC3_FS = 1536
AC3_DELAY = 256    # ffmpeg's AC3 encoder delay (initial_padding), samples
ENC_DELAY = {'ac3': AC3_DELAY, 'mp2': MP2_DELAY}   # raw-file encoder lead-ins to trim (the file does not signal them)


def ac3_dialnorm(frame):
    """dialnorm (dB, -31..-1) from an AC3 frame's BSI, so re-encoded frames play at the same loudness."""
    bits = int.from_bytes(frame[4:12], 'big'); pos = [64]
    def take(n):
        pos[0] -= n; return (bits >> pos[0]) & ((1 << n) - 1)
    take(8); take(5); take(3)                       # fscod+frmsizecod, bsid, bsmod
    acmod = take(3)
    if acmod & 1 and acmod != 1: take(2)            # cmixlev
    if acmod & 4: take(2)                           # surmixlev
    if acmod == 2: take(2)                          # dsurmod
    take(1)                                         # lfeon
    return -(take(5) or 31)


# ------------------------------------------------------------------ AC3 header metadata of re-encoded frames
# ffmpeg's AC3 encoder writes its own default centre/surround mix levels (-4.5 / -6 dB). A DVD track usually says
# -3 / -3 dB, so every crossfade, bridge, fill and edge fade flipped the stream's downmix metadata twice. Pammal K.
# Sambandam: ffmpeg rebuilt its audio chain at each flip and lost samples (the Telugu DD decoded up to 1 s behind its DTS
# twin by the second half; the user heard it), and a downmixing player changes level there. Re-encoded frames therefore
# carry the source's own header values.
AC3_CMIX = [0.707107, 0.594604, 0.5]                 # cmixlev code -> gain (-3, -4.5, -6 dB); code 3 reserved
AC3_SURMIX = [0.707107, 0.5, 0.0]                    # surmixlev code -> gain (-3, -6 dB, off); code 3 reserved
AC3_DSUR_OPT = {0: 0, 1: 2, 2: 1}                    # dsurmod code -> ffmpeg -dsur_mode (notindicated / off / on)


def ac3_bsi(frame):
    """{bsid, bsmod, acmod, cmixlev, surmixlev, dsurmod, lfeon, dialnorm} of an AC3 frame (fields the acmod has),
    None when it is not plain AC3 (bsid > 10: E-AC-3)."""
    if len(frame) < 8 or frame[:2] != b'\x0b\x77': return None
    bits = int.from_bytes(frame[5:9], 'big'); pos = [32]
    def take(n):
        pos[0] -= n; return (bits >> pos[0]) & ((1 << n) - 1)
    out = {'bsid': take(5), 'bsmod': take(3), 'acmod': take(3)}
    if out['bsid'] > 10: return None
    a = out['acmod']
    if a & 1 and a != 1: out['cmixlev'] = take(2)
    if a & 4: out['surmixlev'] = take(2)
    if a == 2: out['dsurmod'] = take(2)
    out['lfeon'] = take(1); out['dialnorm'] = -(take(5) or 31)
    return out


def ac3_meta_opts(bsi):
    """ffmpeg AC3 encoder options that reproduce the source frame's header metadata (dialnorm is passed separately)."""
    if not bsi: return []
    o = []
    if bsi.get('cmixlev', 3) < 3: o += ['-center_mixlev', str(AC3_CMIX[bsi['cmixlev']])]
    if bsi.get('surmixlev', 3) < 3: o += ['-surround_mixlev', str(AC3_SURMIX[bsi['surmixlev']])]
    if bsi.get('dsurmod', 3) < 3: o += ['-dsur_mode', str(AC3_DSUR_OPT[bsi['dsurmod']])]
    if bsi.get('bsmod'): o += ['-audio_service_type', str(bsi['bsmod'])]
    return o


META_KEYS = ('bsmod', 'acmod', 'cmixlev', 'surmixlev', 'dsurmod', 'lfeon')


def ac3_meta_mismatch(src, out):
    """Header metadata (META_KEYS) found in the built AC3 stream `out` that no frame of the source stream `src` has:
    [(output frame index, {field: value})], at most 20. Empty = every frame says what the source says."""
    def metas(data):
        seen, p = [], 0
        while p + 9 <= len(data):
            if data[p:p + 2] != b'\x0b\x77': break
            b = ac3_bsi(data[p:p + 9]); seen.append(tuple((k, b.get(k)) for k in META_KEYS) if b else None)
            p += AC3_RATES[(data[p + 4] & 63) >> 1] * 4
        return seen
    allowed = set(metas(src)); bad = []
    for i, m in enumerate(metas(out)):
        if m not in allowed:
            bad.append((i, dict(m or ())))
            if len(bad) >= 20: break
    return bad


def _decode_ac3(data, offs, k0, k1, ch):
    """PCM of AC3 frames k0..k1-1 (full range: stream DRC not applied). Two warm-up frames supply the MDCT overlap."""
    w = min(2, k0)
    r = subprocess.run(['ffmpeg', '-v', 'error', '-drc_scale', '0', '-f', 'ac3', '-i', '-', '-f', 'f32le', '-ac', str(ch), '-'],
                       input=data[offs[k0 - w]:offs[k1]], capture_output=True)
    x = np.frombuffer(r.stdout, np.float32).reshape(-1, ch)
    x = x[w * AC3_FS:(w + k1 - k0) * AC3_FS]
    return x if len(x) == (k1 - k0) * AC3_FS else None


def ac3_crossfade(trk, data, offs, hi, lo, br, dialnorm, tmp):
    """2*XF_FRAMES encoded frames replacing source frames hi-K..hi-1 + lo..lo+K-1: the outgoing audio runs on past
    its cut and fades out while the incoming fades in, centred on the cut. None if anything doesn't add up."""
    S = FrameArr(data, offs, 'ac3')                  # same cut as xf_join: onset-aware fade, the source's DRC kept
    return xf_join(trk, S, hi, S, lo, br, dialnorm, tmp)


def eac3_dialnorm(frame):
    """dialnorm (dB) from an E-AC-3 syncframe header (bits 45..49)."""
    bits = int.from_bytes(frame[:8], 'big')
    return -(((bits >> 14) & 31) or 31)


def xf_capable(trk, fdur):
    """AC3 and E-AC-3 (both 1536-sample frames, 256-sample encoder delay) can be crossfaded at a join."""
    return trk['codec'] in ('ac3', 'eac3') and abs(fdur - AC3_FS / SR) < 1e-6


# ------------------------------------------------------------------ AC3 dynamic range (DRC) of re-encoded frames
# ffmpeg's AC3 encoder writes no dynrng word, so every frame it re-encodes plays at full range while the source's own
# frames carry their DRC (DVD tracks: often -15..-20 dB of line-mode compression). In any player that applies DRC
# (ffmpeg's default) each crossfade, bridge, edge fade and fill jumped up by that much (example: the audio QA flagged
# "clicks" that were 8 frames playing 17 dB too loud). Re-encoded frames therefore get the source's DRC: the word goes
# in audio block 0, blocks 1-5 reuse it (A/52 5.4.3.4), 8 bits taken from the frame's padding.
AC3_RATES = [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640]   # kbps by frmsizecod // 2
_CRC_T = []
for _i in range(256):
    _c = _i << 8
    for _ in range(8):
        _c = ((_c << 1) ^ 0x8005) & 0xFFFF if _c & 0x8000 else (_c << 1) & 0xFFFF
    _CRC_T.append(_c)
_CRC1_BASIS = {}


def _crc16(b, c=0):
    """AC3 CRC: x^16 + x^15 + x^2 + 1, MSB first, initial 0."""
    for x in b:
        c = ((c << 8) & 0xFFFF) ^ _CRC_T[(c >> 8) ^ x]
    return c


def _f58(n):
    """Bytes covered by crc1 (the first 5/8 of a frame of n bytes)."""
    return ((n >> 2) + (n >> 4)) << 1


def ac3_crc_ok(fr):
    n = len(fr)
    return _crc16(fr[2:_f58(n)]) == 0 and _crc16(fr[_f58(n):]) == 0


def split_ac3(data):
    """48 kHz AC3 byte stream -> list of frames."""
    out, p = [], 0
    while p + 5 <= len(data):
        if data[p:p + 2] != b'\x0b\x77' or data[p + 4] >> 6 != 0:
            raise ValueError('not a 48 kHz AC3 stream')
        n = AC3_RATES[(data[p + 4] & 63) >> 1] * 4
        out.append(data[p:p + n]); p += n
    return out


def _bits(fr):
    return ''.join(f'{b:08b}' for b in fr)


def _blk0_dynrng(bits):
    """Bit position of audio block 0's dynrnge flag. ValueError for streams this does not handle (dual mono, bsid > 8)."""
    p = [40]
    def take(n):
        v = int(bits[p[0]:p[0] + n], 2); p[0] += n; return v
    bsid = take(5); take(3); acmod = take(3)
    if bsid > 8 or acmod == 0:
        raise ValueError('AC3 DRC: unsupported bsid/acmod')
    if acmod & 1 and acmod != 1: take(2)
    if acmod & 4: take(2)
    if acmod == 2: take(2)
    take(1); take(5)                                     # lfeon, dialnorm
    if take(1): take(8)                                  # compre/compr
    if take(1): take(8)                                  # langcode
    if take(1): take(7)                                  # audprodie: mixlevel, roomtyp
    take(2)                                              # copyrightb, origbs
    if take(1): take(14)                                 # timecod1
    if take(1): take(14)                                 # timecod2
    if take(1): take(8 * (take(6) + 1))                  # addbsi
    take(2 * [2, 1, 2, 3, 3, 4, 4, 5][acmod])            # blksw, dithflag
    return p[0]


def _code_db(v):
    return [0.0, 6.02, 12.04, 18.06, -24.08, -18.06, -12.04, -6.02][v >> 5] + 20 * float(np.log10(((v & 31) + 32) / 32))


def dynrng_code(db):
    """Nearest 8-bit AC3 dynrng code for a gain in dB."""
    return min(range(256), key=lambda v: abs(_code_db(v) - db))


def ac3_dynrng_db(fr):
    """Block-0 DRC gain (dB) of an AC3 frame, None when it carries none (or the stream is not handled)."""
    try:
        bits = _bits(fr[:96]); p = _blk0_dynrng(bits)
    except (ValueError, IndexError):
        return None
    return round(_code_db(int(bits[p + 1:p + 9], 2)), 2) if bits[p] == '1' else None


def _crc1(d):
    """crc1 value that makes the CRC over (crc1 + d) zero (crc1 sits in front of the data it protects)."""
    n = len(d)
    if n not in _CRC1_BASIS:
        z = bytes(n)
        _CRC1_BASIS[n] = [_crc16(bytes([(1 << i) >> 8, (1 << i) & 255]) + z) for i in range(16)]
    cols, target = _CRC1_BASIS[n], _crc16(d)
    rows = [(cols[i], 1 << i) for i in range(16)]          # solve sum(c_i * cols[i]) = target over GF(2)
    basis = []
    for v, m in rows:
        for bv, bm in basis:
            if v ^ bv < v: v ^= bv; m ^= bm
        if v: basis.append((v, m)); basis.sort(reverse=True)
    m = 0
    for bv, bm in basis:
        if target ^ bv < target: target ^= bv; m ^= bm
    if target: raise ValueError('AC3 crc1 has no solution')
    return m


def _seal(bits):
    """Frame bytes from a bit string with crcrsv/crc2 and crc1 recomputed."""
    n = len(bits) // 8
    fr = bytearray(int(bits[i:i + 8], 2) for i in range(0, len(bits), 8))
    fr[n - 3] &= 0xFE                                    # crcrsv
    c2 = _crc16(fr[_f58(n):n - 2])
    if c2 == 0x0B77:                                     # crc2 must not look like a sync word
        fr[n - 3] |= 1; c2 = _crc16(fr[_f58(n):n - 2])
    fr[n - 2:n] = c2.to_bytes(2, 'big')
    fr[2:4] = _crc1(bytes(fr[4:_f58(n)])).to_bytes(2, 'big')
    return bytes(fr)


def ac3_with_drc(fr, db, size=None):
    """The frame with block-0 DRC set to `db` (None: leave it), grown to `size` bytes (padding, frmsizecod updated).
    None when the frame has no 8 spare padding bits for a DRC word it does not carry yet."""
    bits = _bits(fr); n = len(fr); size = size or n
    if size != n:                                        # pad: same audio data, larger frame (aux bits are zeros)
        code = next(i for i, r in enumerate(AC3_RATES) if r * 4 == size) * 2
        bits = bits[:34] + f'{code:06b}' + bits[40:len(bits) - 18] + '0' * (8 * (size - n)) + bits[-18:]
    if db is not None:
        p = _blk0_dynrng(bits); w = f'{dynrng_code(db):08b}'
        if bits[p] == '1':
            bits = bits[:p + 1] + w + bits[p + 9:]
        else:
            L = len(bits)
            if bits[L - 26:L - 18] != '00000000':
                return None
            bits = bits[:p] + '1' + w + bits[p + 1:L - 26] + bits[L - 18:]
    return _seal(bits)


def _encode(buf, trk, br, dialnorm, tmp):
    """PCM (float32 interleaved) -> list of encoded frames in the track's codec."""
    ch = trk['channels']; layout = trk['layout'] or DEFAULT_LAYOUT.get(ch, f'{ch}c')
    cmd = ['ffmpeg', '-y', '-v', 'error', '-nostdin', '-f', 'f32le', '-ar', str(SR), '-ch_layout', layout, '-i', '-',
           '-c:a', trk['codec'], '-b:a', str(br)] + (['-dialnorm', str(dialnorm)] if dialnorm is not None else [])
    if trk['codec'] == 'ac3': cmd += ac3_meta_opts(trk.get('bsi'))     # the source's mix levels, not ffmpeg's defaults
    subprocess.run(cmd + ['-f', RAW[trk['codec']], tmp], input=np.ascontiguousarray(buf, np.float32).tobytes(), check=True)
    rows = _packets(tmp, 'a:0')
    with open(tmp, 'rb') as fh:
        enc = fh.read()
    os.remove(tmp)
    o = np.concatenate([[0], np.cumsum([int(r[1]) for r in rows])]).astype(int)
    return [enc[o[i]:o[i + 1]] for i in range(len(rows))]


def _decode_full(data, ch):
    r = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-drc_scale', '0', '-f', 'ac3', '-i', '-', '-f', 'f32le', '-ac', str(ch), '-'],
                       input=data, capture_output=True)
    return r.stdout


def encode_with_drc(buf, trk, br, dialnorm, tmp, first, count, dbs):
    """Encode `buf`, keep frames first..first+count-1 and give frame i the DRC dbs[i] (None = none). AC3 only (other
    codecs: frames as encoded). A frame without spare bits for the word: the group is encoded one bitrate lower and padded
    back to full size. The audio data must decode bit-identical (drc off) after patching, else SystemExit. None if the
    encoder returned too few frames."""
    frames = _encode(buf, trk, br, dialnorm, tmp)
    if len(frames) < first + count:
        return None
    frames = frames[first:first + count]
    if trk['codec'] != 'ac3' or all(d is None for d in dbs):
        return b''.join(frames)
    size = len(frames[0])
    out = [ac3_with_drc(f, d) for f, d in zip(frames, dbs)]
    if any(x is None for x in out):
        lower = [r for r in AC3_RATES if r * 1000 < br]
        if not lower:
            raise SystemExit('AC3 DRC: no lower bitrate to make room for the DRC word - report this')
        frames = _encode(buf, trk, lower[-1] * 1000, dialnorm, tmp)[first:first + count]
        out = [ac3_with_drc(f, d, size) for f, d in zip(frames, dbs)]
        if any(x is None for x in out) or len(out) < count:
            raise SystemExit('AC3 DRC: could not place the DRC word - report this')
    if _decode_full(b''.join(out), trk['channels']) != _decode_full(b''.join(frames), trk['channels']):
        raise SystemExit('AC3 DRC: patched frames do not decode like the encoder\'s - report this')
    return b''.join(out)


def mix_drc(dx, dy, wx):
    """DRC (dB) of a frame mixing X (energy weight wx) and Y; either may be None (silence/no DRC: use the other)."""
    if dx is None: return dy
    if dy is None: return dx
    return wx * dx + (1 - wx) * dy


# ------------------------------------------------------------------ cuts: what must not leak through a crossfade
ONSET_BLK = 96          # samples (2 ms): resolution of onset search and the shortest crossfade
ONSET_X = 3.0           # a block whose sharpest sample step is this many times the reference audio's (90th percentile) ...
ONSET_FLOOR = 0.003     # ... and at least this big starts a sound of its own


def _block_steps(x):
    if len(x) < 2: return np.zeros(0)
    d = np.abs(np.diff(x, axis=0)).max(axis=1) if x.ndim == 2 else np.abs(np.diff(x))
    nb = len(d) // ONSET_BLK
    return d[:nb * ONSET_BLK].reshape(nb, ONSET_BLK).max(axis=1) if nb else np.zeros(0)


def onset(sig, ref, last=False):
    """Sample position (block start) where `sig` - audio that only plays inside a crossfade: the outgoing side's
    continuation past its cut, or the incoming side's pre-roll before it - starts a sound of its own, judged against `ref`
    (the audio that really plays next to it). First such block, or the end of the last one if `last`. None if none.
    Example 5:40: the cut-out footage's continuation started a loud sound 0.2 ms after the cut and leaked through an
    80 ms crossfade at -3 dB."""
    s = _block_steps(sig); r = _block_steps(ref)
    if not len(s): return None
    thr = max(ONSET_X * (float(np.percentile(r, 90)) if len(r) else 0.0), ONSET_FLOOR)
    hit = np.flatnonzero(s > thr)
    if not len(hit): return None
    return int(hit[-1] + 1) * ONSET_BLK if last else int(hit[0]) * ONSET_BLK


def fade_window(n, start, end, a=None, b=None):
    """Crossfade [start, end) within a span of n samples, ending before the outgoing continuation's onset `a` and
    starting after the incoming pre-roll's last onset `b`; when those leave less than ONSET_BLK, the shortest fade
    between them."""
    if a is not None: end = min(end, a)
    if b is not None: start = max(start, b)
    if end - start < ONSET_BLK:
        c = (start + end) // 2
        start, end = c - ONSET_BLK // 2, c + ONSET_BLK // 2
        if start < 0: start, end = 0, ONSET_BLK
        if end > n: start, end = n - ONSET_BLK, n
    return max(0, start), min(n, end)


def fade_curves(n, start, end):
    """Equal-power (out, in) weights over n samples: 1/0 before start, 0/1 after end."""
    t = np.clip((np.arange(n) + 0.5 - start) / max(end - start, 1), 0, 1) * (np.pi / 2)
    return np.cos(t).astype(np.float32), np.sin(t).astype(np.float32)


class FrameArr:
    """Encoded frames of one codec: raw bytes + frame offsets. Used for the source stream and for gap fills."""
    def __init__(self, data, offs, fmt):
        self.data, self.offs, self.fmt = data, offs, fmt

    @classmethod
    def fixed(cls, data, fb, fmt):
        return cls(data, np.arange(0, len(data) // fb * fb + 1, fb), fmt)

    def pcm(self, k0, k1, ch):
        """PCM of frames k0..k1-1; frames outside the array are zeros; two warm-up frames supply the MDCT overlap."""
        FS = AC3_FS; nfr = len(self.offs) - 1
        out = np.zeros(((k1 - k0) * FS, ch), np.float32)
        a, b = max(k0, 0), min(k1, nfr)
        if b <= a:
            return out
        w = min(2, a)
        r = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-drc_scale', '0', '-f', self.fmt, '-i', '-', '-f', 'f32le', '-ac', str(ch), '-'],
                           input=self.data[self.offs[a - w]:self.offs[b]], capture_output=True)
        x = np.frombuffer(r.stdout, np.float32).reshape(-1, ch)[w * FS:(w + b - a) * FS]
        if len(x) != (b - a) * FS:
            return None
        out[(a - k0) * FS:(b - k0) * FS] = x
        return out

    def drc(self, k):
        """Block-0 DRC (dB) of frame k, None outside the array or when it has none."""
        if self.fmt != 'ac3' or not 0 <= k < len(self.offs) - 1: return None
        return ac3_dynrng_db(self.data[self.offs[k]:self.offs[k + 1]])


def xf_join(trk, X, hi, Y, lo, br, dialnorm, tmp, xf_ms=XF_MS, K=XF_FRAMES):
    """2K encoded frames replacing X frames hi-K..hi-1 and Y frames lo..lo+K-1: X runs on past its cut and fades out
    while Y (starting K frames before its cut) fades in, equal-power, centred on the join. Works for any pair of
    frame arrays (source stream, silence, fill). None if anything doesn't add up."""
    FS, ch = AC3_FS, trk['channels']
    out_sig = X.pcm(hi - K - 1, hi + K, ch)
    in_sig = Y.pcm(lo - K, lo + K + 1, ch)
    if out_sig is None or in_sig is None:
        return None
    n, f, j = 2 * K * FS, int(xf_ms / 1000 * SR), K * FS
    a = onset(out_sig[FS + j:FS + n], out_sig[FS:FS + j])             # X's continuation past the cut starts a sound
    b = onset(in_sig[:j], in_sig[j:n], last=True)                    # Y's pre-roll before the cut has one
    s, e = fade_window(n, j - f // 2, j + f // 2, None if a is None else j + a, b)
    fo, fi = fade_curves(n, s, e)
    mix = out_sig[FS:FS + n] * fo[:, None] + in_sig[:n] * fi[:, None]
    buf = np.concatenate([out_sig[AC3_DELAY:FS], mix, in_sig[n:], np.zeros((FS, ch), np.float32)]).astype(np.float32)
    wx = [float(fo[min(n - 1, i * FS + FS // 2)] ** 2) for i in range(2 * K)]
    dbs = [mix_drc(X.drc(hi - K + i), Y.drc(lo - K + i), wx[i]) for i in range(2 * K)]
    return encode_with_drc(buf, trk, br, dialnorm, tmp, 1, 2 * K, dbs)


def source_dialnorm(path, aindex, codec):
    """Read dialnorm (dB) from the first packet of an AC3/E-AC-3 stream, or None."""
    if codec not in ('ac3', 'eac3'):
        return None
    r = subprocess.run(['ffmpeg', '-v', 'error', '-nostdin', '-i', path, '-map', f'0:a:{aindex}', '-c', 'copy',
                        '-frames:a', '1', '-f', RAW[codec], '-'], capture_output=True)
    if r.returncode != 0 or len(r.stdout) < 12:
        return None
    return ac3_dialnorm(r.stdout) if codec == 'ac3' else eac3_dialnorm(r.stdout)


def xf_bridge(trk, X, hi, Y, lo, n_hole, br, dialnorm, tmp, K=XF_FRAMES):
    """2K + n_hole encoded frames replacing X frames hi-K..hi-1, a short hole of n_hole frames (< 1 s), and Y frames
    lo..lo+K-1: very short fades into a bed made from the surrounding sound.
    Eliminates digital silence and plain splices on short holes while keeping the rest of the stream bit-exact."""
    FS, ch = AC3_FS, trk['channels']
    if n_hole <= 0:
        return xf_join(trk, X, hi, Y, lo, br, dialnorm, tmp, K=K)
    out_sig = X.pcm(hi - K - 1, hi + n_hole, ch)
    in_sig = Y.pcm(lo - n_hole, lo + K + 1, ch)
    if out_sig is None or in_sig is None:
        return None
    hn = n_hole * FS
    xc, yp = out_sig[(K + 1) * FS:(K + 1) * FS + hn], in_sig[:hn]
    a = onset(xc, out_sig[FS:(K + 1) * FS])                          # X's continuation into the hole starts a sound
    b = onset(yp, in_sig[hn:hn + K * FS], last=True)                  # Y's pre-roll across the hole has one
    from .continuity import bridge as safe_bridge
    bridge = safe_bridge(xc, yp, out_sig[FS:(K + 1) * FS], in_sig[hn:hn + K * FS], a, b)
    buf = np.concatenate([
        out_sig[AC3_DELAY:FS],
        out_sig[FS:(K + 1) * FS],
        bridge,
        in_sig[hn:(n_hole + K + 1) * FS],
        np.zeros((FS, ch), np.float32),
    ]).astype(np.float32)
    need = 2 * K + n_hole
    dbs = []
    for i in range(need):                                             # X frames, hole frames (mixed), Y frames
        if i < K: dbs.append(mix_drc(X.drc(hi - K + i), Y.drc(lo - n_hole + i - K), 1.0))
        elif i < K + n_hole:
            dbs.append(mix_drc(X.drc(hi - 1), Y.drc(lo), 1 - (i - K + 0.5) / n_hole))
        else: dbs.append(mix_drc(Y.drc(lo + i - K - n_hole), X.drc(hi + i - K), 1.0))
    return encode_with_drc(buf, trk, br, dialnorm, tmp, 1, need, dbs)


def edge_fade(trk, X, lo, hi, tail, br, dialnorm, tmp, fade_ms=100, K=XF_FRAMES):
    """K re-encoded frames replacing X frames hi-K..hi-1 (tail: fade OUT, finishing exactly at the end) or lo..lo+K-1
    (head: fade IN from sample 0). So the track never starts or stops abruptly."""
    FS, ch = AC3_FS, trk['channels']
    f = min(int(fade_ms / 1000 * SR), K * FS)
    layout = trk['layout'] or DEFAULT_LAYOUT.get(ch, f'{ch}c')
    if tail:
        sig = X.pcm(hi - K - 1, hi, ch)
        if sig is None: return None
        body = sig[FS:].copy(); body[-f:] *= (np.cos(np.linspace(0, np.pi / 2, f)) ** 1)[:, None]
        buf = np.concatenate([sig[AC3_DELAY:FS], body, np.zeros((FS, ch), np.float32)])
    else:
        sig = X.pcm(lo, lo + K + 1, ch)
        if sig is None: return None
        body = sig[:K * FS].copy(); body[:f] *= (np.sin(np.linspace(0, np.pi / 2, f)) ** 1)[:, None]
        buf = np.concatenate([np.zeros((FS - AC3_DELAY, ch), np.float32), body, sig[K * FS:], np.zeros((FS, ch), np.float32)])
    dbs = [X.drc((hi - K if tail else lo) + i) for i in range(K)]
    return encode_with_drc(buf.astype(np.float32), trk, br, dialnorm, tmp, 1, K, dbs)


def source_spans(segs, vstart, fps):
    """Frame-based timeline to source seconds, preserving the output clock."""
    spans = [(vstart + float(Fraction(a) / fps), vstart + float(Fraction(a + hi - lo) / fps),
              float(Fraction(lo) / FILM)) for lo, hi, a in segs]
    audit(spans)
    return spans


def passthrough(A, trk, segs, out, vstart, xfade=True):
    spans = source_spans(segs, vstart, FILM)
    raw = out + '.src'
    subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', A['path'], '-map', f'0:a:{trk["aindex"]}', '-c', 'copy',
                    '-f', RAW[trk['codec']], raw], check=True)
    rows = _packets(A['path'], f'a:{trk["aindex"]}')
    sizes = np.array([int(x[1]) for x in rows]); pts0 = float(rows[0][0]); fdur = _exact_fdur(rows)
    offs = np.concatenate([[0], np.cumsum(sizes)])
    data = open(raw, 'rb').read(); os.remove(raw)
    if len(data) != offs[-1]:
        raise SystemExit(f'raw stream size mismatch for {trk["codec"]}; cannot pass through')
    if trk['codec'] == 'ac3': trk = dict(trk, bsi=ac3_bsi(data[:offs[1]]))   # re-encoded frames keep the source's mix levels
    silence = None; pads = 0
    plan = []; produced, target = 0, 0.0
    for o0, o1, a0 in segs:
        start = vstart + float(Fraction(a0) / FILM)         # file-clock seconds of this segment's first frame
        out_pos = float(Fraction(o0) / FILM)
        target += float(Fraction(o1 - o0) / FILM)
        k0 = round((start - pts0 + produced * fdur - out_pos) / fdur)
        n = round((target - produced * fdur) / fdur)
        lo, hi = max(k0, 0), min(k0 + n, len(sizes))
        n_pre = max(0, min(n, -k0)); n_post = max(0, (k0 + n) - max(len(sizes), k0))
        n_post = min(n_post, n - n_pre)
        if n_pre or n_post:
            if silence is None: silence = silent_frame(trk, int(np.median(sizes)), fdur, out + '.sil')
            pads += n_pre + n_post
        plan.append((n_pre, lo, max(lo, hi), n_post))
        produced += n_pre + max(0, hi - lo) + n_post
    joins, K = {}, XF_FRAMES
    can = xfade and xf_capable(trk, fdur)
    SRC = FrameArr(data, offs, RAW[trk['codec']])
    br = int(round(int(np.median(sizes)) * 8 / fdur))
    dn = (ac3_dialnorm if trk['codec'] == 'ac3' else eac3_dialnorm)(data[:offs[1]]) if can else -31
    if can:
        for i, (a, b) in enumerate(zip(plan, plan[1:])):
            if a[3] or b[0] or a[2] - a[1] < 2 * K or b[2] - b[1] < 2 * K or a[2] + K > len(sizes) or b[1] < K + 3:
                continue                                    # silence padding or a very short segment: plain splice
            x = xf_join(trk, SRC, a[2], SRC, b[1], br, dn, out + '.xf')
            if x is not None: joins[i] = x
        log(f'  {len(joins)} of {len(plan) - 1} cuts crossfaded ({XF_MS} ms; {2 * K} {trk["codec"].upper()} frames re-encoded per cut, dialnorm {dn})')
    head = tail = None
    if can and plan:
        ch = trk['channels']
        def loud(k0, k1):
            x = SRC.pcm(k0, k1, ch); return x is not None and len(x) and float(np.sqrt((x ** 2).mean())) > 1e-3
        p0, pN = plan[0], plan[-1]
        if not p0[0] and p0[2] - p0[1] >= 2 * K + 1 and loud(p0[1], p0[1] + 1):
            head = edge_fade(trk, SRC, p0[1], p0[2], False, br, dn, out + '.ef', fade_ms=20)
        if not pN[3] and pN[2] - pN[1] >= 2 * K + 1 and loud(pN[2] - 1, pN[2]):
            tail = edge_fade(trk, SRC, pN[1], pN[2], True, br, dn, out + '.ef', fade_ms=120)
    seam_times = []
    cur_f = 0
    with open(out, 'wb') as f:
        for i, (n_pre, lo, hi, n_post) in enumerate(plan):
            if i > 0: seam_times.append(round(cur_f * fdur, 3))
            s = lo + (K if (i - 1 in joins or (i == 0 and head)) else 0)
            e = hi - (K if (i in joins or (i == len(plan) - 1 and tail)) else 0)
            if n_pre: f.write(silence * n_pre)
            if i == 0 and head: f.write(head)
            if e > s: f.write(data[offs[s]:offs[e]])
            if i in joins: f.write(joins[i])
            if i == len(plan) - 1 and tail: f.write(tail)
            if n_post: f.write(silence * n_post)
            cur_f += n_pre + max(0, hi - lo) + n_post
    if trk['codec'] == 'ac3':
        bad = ac3_meta_mismatch(data, open(out, 'rb').read())
        if bad:
            raise SystemExit(f'{os.path.basename(out)}: re-encoded AC3 frames carry header metadata the source has not '
                             f'(first at {bad[0][0] * fdur:.3f} s: {bad[0][1]}); players would re-initialise at every join. Report this.')
    with open(out + '.seams.json', 'w', encoding='utf-8') as sf:
        json.dump({'codec': trk['codec'], 'frame_s': fdur, 'seams': seam_times, 'source_spans': spans}, sf)
    return produced * fdur, pads * fdur


def reencode(A, trk, segs, out, codec, bitrate, vstart):
    """Decode, conform speed, trim to exact samples and encode to `codec` at `bitrate`."""
    fa = native_rate(A); speed = fa / FILM; ch = trk['channels']
    spans = source_spans(segs, vstart, fa)
    layout = trk['layout'] or DEFAULT_LAYOUT.get(ch, f'{ch}c')
    pts0 = first_pts(A['path'], f'a:{trk["aindex"]}')
    total_need = sum(round(o1 * SR / FILM) - round(o0 * SR / FILM) for o0, o1, _ in segs)
    dn = source_dialnorm(A['path'], trk['aindex'], trk['codec'])
    # fade first/last frames so the track never starts or stops abruptly; trim AC3's 256-sample encoder lead-in
    edge_af = [f'afade=t=in:d=0.02:curve=qsin', f'afade=t=out:st={max(0.0, total_need / SR - 0.12):.6f}:d=0.12:curve=qsin']
    if codec in ENC_DELAY:
        edge_af += [f'atrim=start_sample={ENC_DELAY[codec]}', 'asetpts=N/SR/TB']
    enc = ['ffmpeg', '-y', '-v', 'error', '-nostdin', '-f', 'f32le', '-ar', str(SR), '-ch_layout', layout, '-i', '-',
           '-af', ','.join(edge_af)]
    if codec == 'flac':
        enc += ['-c:a', 'flac', '-sample_fmt', 's32', '-bits_per_raw_sample', '24']
    else:
        name, extra = ENC[codec]
        enc += ['-c:a', name, *extra, '-b:a', str(bitrate)]
        if codec in ('ac3', 'eac3') and dn is not None:
            enc += ['-dialnorm', str(dn)]
    from .pcm import Reader, speed_filters
    fade = int(0.015 * SR)
    total = 0
    seams = []
    with Reader(A['path'], trk['aindex'], ch, speed_filters(1 / float(speed)), follow_pts=True) as reader, subprocess.Popen(
            enc + [out], stdin=subprocess.PIPE) as e:
        for si, (o0, o1, a0) in enumerate(segs):
            if si > 0:
                seams.append(round(total / SR, 3))
            start_src = vstart + float(Fraction(a0) / fa)
            start = round((start_src - pts0) * float(speed) * SR)
            need = round(o1 * SR / FILM) - round(o0 * SR / FILM)
            got = 0
            for block in reader.blocks(start, need):
                x = block.copy()
                if si > 0 and got < fade:
                    n = min(len(x), fade - got)
                    x[:n] *= np.linspace(0, 1, min(fade, need))[got:got + n, None]
                if si < len(segs) - 1 and got + len(x) > need - fade:
                    n = min(len(x), got + len(x) - need + fade)
                    end = got + len(x) - max(0, need - fade)
                    x[-n:] *= np.linspace(1, 0, min(fade, need))[end - n:end, None]
                e.stdin.write(x.tobytes())
                got += len(x)
            total += need
        if codec in ENC_DELAY:
            e.stdin.write(np.zeros((ENC_DELAY[codec], ch), np.float32).tobytes())
        padded = reader.padded
    if e.returncode: raise SystemExit(f'audio encode failed ({codec})')
    if padded > 10 * SR:       # a wrong speed conform runs the source out early; the tail used to be silently padded with silence
        raise SystemExit(f'the audio source runs out {padded / SR:.0f} s before the picture ends: its audio would be padded '
                         f'with silence (speed conform {float(speed):.4f} wrong?). Not delivering that.')
    with open(out + '.seams.json', 'w', encoding='utf-8') as sf:
        json.dump({'codec': codec, 'seams': seams, 'source_spans': spans}, sf)
    return total / SR


def run(prj):
    prj.need('timeline')
    pr = json.load(open(prj.w('probe.json'))); A = pr['audio']
    segs = json.load(open(prj.w('timeline.json')))['segments']
    cfg = prj.cfg['audio']; lang = prj.cfg['movie']['audio_language']
    speed = native_rate(A) / FILM                 # PAL speed-up: 25/24 -> audio slowed, pitch restored (was 1: never slowed)
    vstart = first_pts(A['path'], 'v:0')          # audio-source frame 0 sits at this file time
    tracks = []
    for n, trk in enumerate(pick_tracks(A, cfg['keep'])):
        c = trk['codec']
        delay = first_pts(A['path'], f'a:{trk["aindex"]}') - vstart
        whole = len(segs) == 1 and segs[0][2] == 0 and abs(delay) < 0.001   # timeline = the audio source's own clock
        if cfg['codec'] == 'copy' and speed == 1 and whole and c not in RAW:
            out = prj.w(f'audio_{n}.mka')                 # any codec (e.g. AAC): the whole track, copied as is
            subprocess.run(['ffmpeg', '-y', '-v', 'error', '-i', A['path'], '-map', f'0:a:{trk["aindex"]}', '-c', 'copy', out], check=True)
            dur = float(subprocess.run(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', out],
                                       capture_output=True, text=True).stdout)
            how = 'whole track copied (bit-exact)'
        elif cfg['codec'] == 'copy' and speed == 1 and c in RAW:
            out = prj.w(f'audio_{n}.{RAW[c]}')
            dur, padded = passthrough(A, trk, segs, out, vstart)
            how = 'passthrough (bit-exact)' + (f', {padded:.2f} s of silent frames padded' if padded else '')
        else:
            codec = 'flac' if cfg['codec'] == 'flac' or c not in ENC else c
            br = trk['bitrate'] or DEFAULT_BR.get(c, 0)
            if codec == 'dts': br = 1509000 if br > 1000000 else 768000
            out = prj.w(f'audio_{n}.' + EXT[codec])
            dur = reencode(A, trk, segs, out, codec, br, vstart)
            how = f're-encoded to {codec} {br // 1000} kbps' + (' (speed conform)' if speed != 1 else '')
        log(f'audio track {n}: {describe(trk)} (starts {delay:+.3f} s after picture) -> {how}, {dur:.2f} s')
        tracks.append({'file': out, 'title': describe(trk), 'language': lang or trk['language'] or 'und', 'channels': trk['channels']})
    json.dump({'tracks': tracks}, open(prj.w('audio.json'), 'w'), indent=1)
    prj.mark('audio', tracks=len(tracks))
