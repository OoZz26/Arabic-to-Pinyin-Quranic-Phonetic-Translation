import os
import sys
import torch
import numpy as np
import librosa
from sklearn.metrics.pairwise import cosine_similarity

# Add project root to path
sys.path.append(os.getcwd())

from src.models.wavlm_matcher import WavLMMatcher

def calculate_global_similarity(audio_path1, audio_path2):
    if not os.path.exists(audio_path1) or not os.path.exists(audio_path2):
        print(f"Error: One or both audio files not found: {audio_path1}, {audio_path2}")
        return 0.0
    
    matcher = WavLMMatcher()
    
    print(f"Extracting embeddings for {os.path.basename(audio_path1)}...")
    sig1 = matcher.extract_embedding(audio_path1)
    
    print(f"Extracting embeddings for {os.path.basename(audio_path2)}...")
    sig2 = matcher.extract_embedding(audio_path2)
    
    if sig1 is None or sig2 is None:
        print("Error: Could not extract embeddings.")
        return 0.0
    
    # Convert to numpy and ensure 2D for cosine_similarity
    sig1 = sig1.cpu().numpy().reshape(1, -1)
    sig2 = sig2.cpu().numpy().reshape(1, -1)
    
    sim = cosine_similarity(sig1, sig2)[0][0]
    return float(sim)

def main():
    if len(sys.argv) < 3:
        print("Usage: python scripts/calculate_global_similarity.py <path_to_tts> <path_to_pro>")
        return
        
    audio_path_tts = sys.argv[1]
    audio_path_pro = sys.argv[2]
    
    similarity = calculate_global_similarity(audio_path_tts, audio_path_pro)
    
    print("\n" + "="*30)
    print("GLOBAL SYILARITY CALCULATION")
    print(f"TTS Audio: {os.path.basename(audio_path_tts)}")
    print(f"Pro Audio: {os.path.basename(audio_path_pro)}")
    print(f"Similarity Score: {similarity:.4f}")
    print("="*30)

if __name__ == "__main__":
    main()
