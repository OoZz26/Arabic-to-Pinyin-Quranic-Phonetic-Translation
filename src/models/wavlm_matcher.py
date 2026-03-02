import torch
import torchaudio
import librosa
import numpy as np
import os
from transformers import Wav2Vec2FeatureExtractor, WavLMModel
from tqdm import tqdm

class WavLMMatcher:
    def __init__(self, device="cpu"):
        self.device = device
        print(f"Loading WavLM model on {device}...")
        self.model_name = "microsoft/wavlm-base-plus"
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(self.model_name)
        self.model = WavLMModel.from_pretrained(self.model_name).to(device)
        self.model.eval()
        
        self.pinyin_embeddings = {} # {pinyin: embedding_tensor}
        self.pinyin_list = []
        self.embedding_matrix = None # [num_pinyin, embedding_dim]

    def extract_embedding(self, audio_path_or_speech, sr=16000, return_speech=False):
        """Extracts a single phonetic embedding for an audio segment."""
        if isinstance(audio_path_or_speech, str):
            # librosa handles m4a, mp3, etc. if ffmpeg is installed
            speech, original_sr = librosa.load(audio_path_or_speech, sr=sr)
        else:
            speech = audio_path_or_speech
            
        if len(speech) == 0:
            return (None, None) if return_speech else None
            
        inputs = self.feature_extractor(speech, sampling_rate=sr, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            # Use the mean of the last hidden state as the phonetic embedding
            embedding = outputs.last_hidden_state.mean(dim=1).squeeze()
            
        if return_speech:
            return embedding, speech
        return embedding

    def precompute_prototypes(self, prototype_dir, save_path=None):
        """Computes embeddings for all Pinyin prototypes in a directory."""
        print("Pre-computing Pinyin prototype embeddings...")
        files = [f for f in os.listdir(prototype_dir) if f.endswith(".mp3")]
        
        for f in tqdm(files):
            pinyin = f.replace(".mp3", "")
            path = os.path.join(prototype_dir, f)
            emb = self.extract_embedding(path)
            if emb is not None:
                self.pinyin_embeddings[pinyin] = emb
                
        self.pinyin_list = list(self.pinyin_embeddings.keys())
        self.embedding_matrix = torch.stack([self.pinyin_embeddings[p] for p in self.pinyin_list])
        
        if save_path:
            torch.save({
                'pinyin_list': self.pinyin_list,
                'embedding_matrix': self.embedding_matrix
            }, save_path)
            print(f"Embeddings saved to {save_path}")

    def load_prototypes(self, load_path):
        """Loads pre-computed embeddings."""
        data = torch.load(load_path, map_location=self.device)
        self.pinyin_list = data['pinyin_list']
        self.embedding_matrix = data['embedding_matrix'].to(self.device)
        print(f"Loaded {len(self.pinyin_list)} Pinyin prototypes.")

    def find_best_match(self, speech, sr=16000):
        """Finds the closest Pinyin syllable for a given speech segment."""
        res = self.extract_embedding(speech, sr)
        if isinstance(res, tuple):
            query_emb = res[0]
        else:
            query_emb = res
            
        if query_emb is None:
            return None
            
        # Compute cosine similarity
        # query_emb: [dim], embedding_matrix: [N, dim]
        cos_sim = torch.nn.functional.cosine_similarity(query_emb.unsqueeze(0), self.embedding_matrix)
        
        best_idx = torch.argmax(cos_sim).item()
        return self.pinyin_list[best_idx]

if __name__ == "__main__":
    # Test script
    base_dir = r"d:\Academic\Senior Year\speech\final_project"
    prototype_dir = os.path.join(base_dir, "data", "pinyin_prototypes")
    save_path = os.path.join(base_dir, "data", "pinyin_embeddings.pt")
    
    matcher = WavLMMatcher()
    matcher.precompute_prototypes(prototype_dir, save_path)
    
    # Test matching a sample
    test_pinyin = "ma"
    test_audio = os.path.join(prototype_dir, f"{test_pinyin}.mp3")
    match = matcher.find_best_match(test_audio)
    print(f"Test: Original={test_pinyin}, Matched={match}")
