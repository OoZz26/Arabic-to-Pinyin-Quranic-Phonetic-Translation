import os
import librosa
import numpy as np
import soundfile as sf
import re

def load_valid_pinyins(pinyin_file):
    with open(pinyin_file, 'r', encoding='utf-8') as f:
        content = f.read()
    return set(content.split())

def split_pinyin(text, valid_pinyins):
    words = text.split()
    result = []
    for word in words:
        word = re.sub(r'[^a-zA-Z]', '', word).lower()
        if not word: continue
        i = 0
        while i < len(word):
            found = False
            for length in range(6, 0, -1):
                if i + length <= len(word):
                    part = word[i:i+length]
                    norm_part = re.sub(r'([aeiou])\1+', r'\1', part)
                    if norm_part in valid_pinyins:
                        result.append(norm_part)
                        i += length
                        found = True
                        break
            if not found:
                i += 1
    return result

import asyncio
import edge_tts

async def generate_continuous_audio(pinyin_text, output_path):
    # Clean Pinyin text for edge-tts
    clean_text = re.sub(r'[^a-zA-Z\s]', '', pinyin_text).lower()
    VOICE = "zh-CN-XiaoxiaoNeural"
    
    try:
        communicate = edge_tts.Communicate(clean_text, VOICE)
        await communicate.save(output_path)
        return True
    except Exception as e:
        print(f"Error generating TTS: {e}")
        return False

async def amain():
    base_dir = os.getcwd()
    mixed_pinyin_file = os.path.join(base_dir, "output", "mixed_best_pinyin.txt")
    output_dir = os.path.join(base_dir, "output", "final_audio_premium")
    os.makedirs(output_dir, exist_ok=True)
    
    if not os.path.exists(mixed_pinyin_file):
        print(f"Error: {mixed_pinyin_file} not found.")
        return

    with open(mixed_pinyin_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Split by Surah sections
    surah_sections = re.split(r'### (.*?) ###', content)
    
    for i in range(1, len(surah_sections), 2):
        surah_name = surah_sections[i].strip()
        pinyin_text = surah_sections[i+1].strip()
        
        print(f"Generating premium continuous audio for {surah_name}...")
        
        # Sanitize filename
        safe_name = re.sub(r'[^\w\s-]', '', surah_name).strip().replace(' ', '_')
        output_path = os.path.join(output_dir, f"{safe_name}.mp3")
        
        if await generate_continuous_audio(pinyin_text, output_path):
            print(f"Saved: {output_path}")
        else:
            print(f"Failed to generate audio for {surah_name}")

if __name__ == "__main__":
    asyncio.run(amain())
