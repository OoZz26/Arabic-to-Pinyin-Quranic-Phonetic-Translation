import librosa
import numpy as np
import os

class PitchAnalyzer:
    def __init__(self):
        pass

    def analyze_tone(self, audio_path, start_sec, end_sec):
        """
        Analyzes the pitch contour of a segment and maps it to a Mandarin tone.
        """
        y, sr = librosa.load(audio_path, sr=16000, offset=start_sec, duration=end_sec-start_sec)
        
        if len(y) == 0:
            return 0 # Neutral
            
        # Extract F0 using pYIN
        f0, voiced_flag, voiced_probs = librosa.pyin(y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
        
        # Filter out unvoiced frames
        f0_voiced = f0[~np.isnan(f0)]
        
        if len(f0_voiced) < 2:
            return 0 # Neutral/Uncertain
            
        # Normalize pitch (log scale)
        log_f0 = np.log2(f0_voiced)
        
        # Calculate slope (simple linear regression)
        x = np.arange(len(log_f0))
        slope, intercept = np.polyfit(x, log_f0, 1)
        
        # Tone Mapping Logic:
        # Tone 1: High Level (Small slope, high average)
        # Tone 2: Rising (Positive slope)
        # Tone 3: Dipping (U-shape - more complex, but we'll simplify to 'Low')
        # Tone 4: Falling (Negative slope)
        
        if slope > 0.005:
            return 2 # Rising
        elif slope < -0.005:
            return 4 # Falling
        else:
            # Check if it's high or low for Tone 1 vs Tone 3
            # (This requires a baseline for the speaker, which we don't have, so we'll guess)
            return 1 # Level
            
if __name__ == "__main__":
    analyzer = PitchAnalyzer()
    sample_audio = "sample_data/sample_0.mp3"
    if os.path.exists(sample_audio):
        # Analyze first 0.5s
        tone = analyzer.analyze_tone(sample_audio, 0.0, 0.5)
        print(f"Segment (0.0-0.5s) -> Predicted Tone: {tone}")
    else:
        print("Sample audio not found.")
