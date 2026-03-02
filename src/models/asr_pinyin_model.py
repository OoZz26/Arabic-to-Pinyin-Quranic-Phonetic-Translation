import torch
import torchaudio
import librosa
import numpy as np
from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
from pypinyin import pinyin, Style
import os
import sys

class ASRPinyinModel:
    def __init__(self, device="cpu"):
        self.device = device
        print(f"Loading Mandarin ASR model on {device}...")
        self.model_name = "jonatasgrosman/wav2vec2-large-xlsr-53-chinese-zh-cn"
        self.processor = Wav2Vec2Processor.from_pretrained(self.model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(self.model_name).to(device)
        self.model.eval()

    def transcribe(self, audio_path_or_speech, sr=16000):
        if isinstance(audio_path_or_speech, str):
            speech, _ = librosa.load(audio_path_or_speech, sr=sr)
        else:
            speech = audio_path_or_speech
            
        if len(speech) == 0:
            return ""
            
        # Add 0.5s of silence padding to improve ASR performance on short segments
        padding = np.zeros(int(0.5 * sr))
        speech = np.concatenate([padding, speech, padding])
            
        inputs = self.processor(speech, sampling_rate=sr, return_tensors="pt", padding=True).to(self.device)
        
        with torch.no_grad():
            logits = self.model(inputs.input_values).logits
            
        predicted_ids = torch.argmax(logits, dim=-1)
        transcription = self.processor.batch_decode(predicted_ids)[0]
        
        # Convert Mandarin characters to Pinyin without tones
        pinyin_list = pinyin(transcription, style=Style.NORMAL)
        # Flatten and join
        pinyin_text = " ".join([item[0] for item in pinyin_list])
        
        return pinyin_text

if __name__ == "__main__":
    # Set UTF-8 encoding for stdout
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

    model = ASRPinyinModel()
    
    # Test on a sample segment if available
    test_path = "data/syllables_surat/الفاتحة/بس.m4a"
    if os.path.exists(test_path):
        print(f"Transcribing {test_path}...")
        result = model.transcribe(test_path)
        print("\n" + "="*30)
        print(f"ASR MODEL OUTPUT ({os.path.basename(test_path)}):")
        print(result)
        print("="*30)
    else:
        print(f"Test file {test_path} not found.")
