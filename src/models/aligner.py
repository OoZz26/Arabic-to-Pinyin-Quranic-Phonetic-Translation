import torch
import torchaudio
import os
from dataclasses import dataclass

@dataclass
class Point:
    token_index: int
    time_index: int
    score: float

@dataclass
class Segment:
    label: str
    start: int
    end: int
    score: float

    def __repr__(self):
        return f"{self.label} ({self.score:.2f}): {self.start} - {self.end}"

class ForcedAligner:
    def __init__(self, bundle=torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = bundle.get_model().to(self.device)
        self.labels = bundle.get_labels()
        self.dictionary = {c: i for i, c in enumerate(self.labels)}

    def get_trellis(self, emission, tokens, blank_id=0):
        num_frame = emission.size(0)
        num_tokens = len(tokens)

        trellis = torch.full((num_frame + 1, num_tokens + 1), -float("inf"))
        trellis[:, 0] = 0
        for t in range(num_frame):
            trellis[t + 1, 1:] = torch.maximum(
                trellis[t, 1:] + emission[t, blank_id],
                trellis[t, :-1] + emission[t, tokens],
            )
        return trellis

    def backtrack(self, trellis, emission, tokens, blank_id=0):
        j = trellis.size(1) - 1
        t_start = torch.argmax(trellis[:, j]).item()

        path = []
        for t in range(t_start, 0, -1):
            stayed = trellis[t - 1, j] + emission[t - 1, blank_id]
            changed = trellis[t - 1, j - 1] + emission[t - 1, tokens[j - 1]]

            prob = emission[t - 1, tokens[j - 1] if changed > stayed else blank_id].exp().item()
            path.append(Point(j - 1 if changed > stayed else j, t - 1, prob))

            if changed > stayed:
                j -= 1
                if j == 0:
                    break
        else:
            raise ValueError("Failed to backtrack")
        return path[::-1]

    def merge_repeats(self, path, transcript):
        i1, i2 = 0, 0
        segments = []
        while i1 < len(path):
            while i2 < len(path) and path[i1].token_index == path[i2].token_index:
                i2 += 1
            score = sum(p.score for p in path[i1:i2]) / (i2 - i1)
            segments.append(
                Segment(
                    transcript[path[i1].token_index],
                    path[i1].time_index,
                    path[i2 - 1].time_index + 1,
                    score,
                )
            )
            i1 = i2
        return segments

    def align(self, audio_path, transcript):
        waveform, sample_rate = torchaudio.load(audio_path)
        if sample_rate != 16000:
            waveform = torchaudio.functional.resample(waveform, sample_rate, 16000)
        
        waveform = waveform.to(self.device)
        
        with torch.inference_mode():
            emission, _ = self.model(waveform)
            emission = torch.log_softmax(emission, dim=-1)
        
        emission = emission[0].cpu().detach()
        
        # Simple normalization of transcript for the aligner (English-based aligner for prototype)
        # In a real system, we'd use an Arabic aligner.
        tokens = [self.dictionary[c] for c in transcript.upper() if c in self.dictionary]
        
        trellis = self.get_trellis(emission, tokens)
        path = self.backtrack(trellis, emission, tokens)
        segments = self.merge_repeats(path, transcript.upper())
        
        return segments, sample_rate

if __name__ == "__main__":
    aligner = ForcedAligner()
    # Test with sample
    sample_audio = "sample_data/sample_0.mp3"
    if os.path.exists(sample_audio):
        # Using a simplified English-like transcript for the prototype aligner
        # "Bismi" -> "BISMI"
        segments, sr = aligner.align(sample_audio, "BISMI")
        for seg in segments:
            print(seg)
    else:
        print("Sample audio not found.")
