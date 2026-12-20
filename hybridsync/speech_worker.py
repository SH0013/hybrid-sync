"""Optional isolated, offline worker for fixed-duration 8 kHz mono clips."""
import json
import sys


def main(path, language, duration):
    import numpy as np
    from faster_whisper import WhisperModel
    codes = dict(tam='ta', tel='te', hin='hi', mal='ml', kan='kn', ben='bn', mar='mr', eng='en',
                 fra='fr', deu='de', ita='it', spa='es', zho='zh', jpn='ja', kor='ko')
    model = WhisperModel(path, local_files_only=True, device='cpu', compute_type='int8', cpu_threads=4)
    clips = np.frombuffer(sys.stdin.buffer.read(), '<f4').reshape(-1, int(duration)*8000)
    output = []
    for x in clips:
        y = np.interp(np.arange(2*len(x))*.5, np.arange(len(x)), x).astype('f')
        segments, _ = model.transcribe(y, language=codes.get(language), word_timestamps=True,
                                       condition_on_previous_text=False, beam_size=2,
                                       temperature=0., max_new_tokens=16*int(duration))
        output.append([(w.word, round(w.start, 3), round(w.end, 3)) for s in segments for w in s.words or []])
    print(json.dumps(output, ensure_ascii=True))


if __name__ == '__main__':
    main(*sys.argv[1:])
