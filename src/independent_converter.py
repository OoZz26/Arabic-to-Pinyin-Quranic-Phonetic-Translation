import torch
import librosa
import numpy as np
import os
import sys

# Add src to path for imports
sys.path.append(os.path.join(os.getcwd(), "src"))
from models.wavlm_matcher import WavLMMatcher
from models.pitch_analyzer import PitchAnalyzer

class IndependentConverter:
    def __init__(self, device="cpu"):
        self.matcher = WavLMMatcher(device=device)
        base_dir = os.getcwd()
        emb_path = os.path.join(base_dir, "data", "pinyin_embeddings.pt")
        self.matcher.load_prototypes(emb_path)
        
        # Tone marks helper
        self.tone_marks = {
            'a': ['ā', 'á', 'ǎ', 'à'],
            'e': ['ē', 'é', 'ě', 'è'],
            'i': ['ī', 'í', 'ǐ', 'ì'],
            'o': ['ō', 'ó', 'ǒ', 'ò'],
            'u': ['ū', 'ú', 'ǔ', 'ù'],
            'v': ['ǖ', 'ǘ', 'ǚ', 'ǜ']
        }

    def add_tone_marks(self, pinyin, tone):
        if not tone: return pinyin
        try:
            t = int(tone) - 1
            if t < 0 or t > 3: return pinyin
        except: return pinyin
        
        if 'a' in pinyin: return pinyin.replace('a', self.tone_marks['a'][t])
        if 'o' in pinyin: return pinyin.replace('o', self.tone_marks['o'][t])
        if 'e' in pinyin: return pinyin.replace('e', self.tone_marks['e'][t])
        
        vowels = [i for i, char in enumerate(pinyin) if char in 'iuv']
        if vowels:
            idx = vowels[-1]
            char = pinyin[idx]
            return pinyin[:idx] + self.tone_marks[char][t] + pinyin[idx+1:]
        return pinyin

    def analyze_tone(self, speech, sr=16000):
        """Simple pitch slope analysis for tones."""
        if len(speech) < 160: return "1"
        try:
            f0, voiced_flag, voiced_probs = librosa.pyin(speech, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
            f0_voiced = f0[~np.isnan(f0)]
            if len(f0_voiced) < 3: return "1"
            log_f0 = np.log2(f0_voiced)
            x = np.arange(len(log_f0))
            slope, _ = np.polyfit(x, log_f0, 1)
            if slope > 0.01: return "2"
            elif slope < -0.01: return "4"
            else: return "1"
        except: return "1"

    def get_segments(self, speech, sr=16000):
        """
        Segments audio into syllables using onset detection.
        """
        # Detect onsets
        onset_frames = librosa.onset.onset_detect(y=speech, sr=sr, hop_length=512, backtrack=True)
        onset_samples = librosa.frames_to_samples(onset_frames, hop_length=512)
        
        # Add start and end
        boundaries = [0] + list(onset_samples) + [len(speech)]
        
        intervals = []
        for i in range(len(boundaries) - 1):
            start = boundaries[i]
            end = boundaries[i+1]
            # Minimum segment length (0.05s)
            if end - start > 800:
                intervals.append((start, end))
                
        return intervals

    def process_audio(self, audio_path):
        print(f"Processing audio: {audio_path}")
        speech, sr = librosa.load(audio_path, sr=16000)
        
        # 1. Segment audio
        intervals = self.get_segments(speech, sr)
        print(f"Found {len(intervals)} segments.")
        
        results = []
        for start, end in intervals:
            segment = speech[start:end]
            if len(segment) < 1600: # Skip very short segments (<0.1s)
                continue
                
            # 2. Match Pinyin
            pinyin = self.matcher.find_best_match(segment, sr)
            
            # 3. Analyze Tone
            tone = self.analyze_tone(segment, sr)
            
            # 4. Add Tone Marks
            marked = self.add_tone_marks(pinyin, tone)
            results.append(marked)
            
        return " ".join(results)

if __name__ == "__main__":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

    audio_path = "data/sample_data/sample_0.mp3"
    if os.path.exists(audio_path):
        converter = IndependentConverter()
        output = converter.process_audio(audio_path)
        print("\n" + "="*30)
        print("INDEPENDENT MODEL OUTPUT:")
        print(output)
        print("="*30)
    else:
        print(f"Audio file not found: {audio_path}")
