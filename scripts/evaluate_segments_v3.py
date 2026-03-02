import os
import sys
import asyncio
import edge_tts
import torch
import numpy as np
import librosa
import re
from tqdm import tqdm

# Add project root to path
sys.path.append(os.getcwd())

from src.core.converter import ArabicToPinyinConverter
from src.models.asr_pinyin_model import ASRPinyinModel
from src.models.wavlm_matcher import WavLMMatcher

def normalize_arabic(text):
    # Remove diacritics
    text = re.sub(r'[\u064e\u064f\u0650\u0652\u0651\u0670\u0640]', '', text)
    text = text.replace('ھ', 'ه')
    text = text.replace('أ', 'ء').replace('إ', 'ء').replace('آ', 'ء')
    return text

def get_surah_data(surah_num, quran_file, sylc_file):
    with open(quran_file, 'r', encoding='utf-8') as f1, open(sylc_file, 'r', encoding='utf-8') as f2:
        lines1 = f1.readlines()
        lines2 = f2.readlines()
    
    if surah_num == 1:
        range_slice = slice(0, 7)
    elif surah_num == 112:
        range_slice = slice(6221, 6225)
    elif surah_num == 113:
        range_slice = slice(6225, 6230)
    elif surah_num == 114:
        range_slice = slice(6230, 6236)
    else:
        return [], []
        
    surah_syl_lines = lines1[range_slice]
    surah_cv_lines = lines2[range_slice]
    
    all_syls = []
    all_cvs = []
    for s_line, c_line in zip(surah_syl_lines, surah_cv_lines):
        syls = s_line.strip().split('-')
        cvs = c_line.strip().split()
        if cvs and cvs[0] == 'START': cvs = cvs[1:]
        if cvs and cvs[-1] == 'END': cvs = cvs[:-1]
        
        min_len = min(len(syls), len(cvs))
        all_syls.extend(syls[:min_len])
        all_cvs.extend(cvs[:min_len])
        
    return all_syls, all_cvs

def match_syl_to_file(syl, files):
    norm_syl = normalize_arabic(syl)
    for f in files:
        norm_f = normalize_arabic(f.replace(".m4a", ""))
        if norm_syl == norm_f:
            return f
    # Secondary check (vague match)
    for f in files:
        if norm_syl in normalize_arabic(f):
            return f
    return None

async def generate_tts_audio(text, output_path):
    # Clean Pinyin text for edge-tts
    clean_text = re.sub(r'[^a-zA-Z\s]', '', text).lower()
    if not clean_text.strip(): return False
    
    VOICE = "zh-CN-XiaoxiaoNeural"
    try:
        communicate = edge_tts.Communicate(clean_text, VOICE)
        await communicate.save(output_path)
        return True
    except Exception:
        return False

def calculate_similarity(matcher, orig_speech, tts_audio_path):
    if orig_speech is None or not os.path.exists(tts_audio_path):
        return 0.0
    
    try:
        tts_speech, _ = librosa.load(tts_audio_path, sr=16000)
        
        sig1 = matcher.extract_embedding(orig_speech)
        sig2 = matcher.extract_embedding(tts_speech)
        
        if sig1 is None or sig2 is None: return 0.0
        
        sig1 = sig1.cpu().numpy()
        sig2 = sig2.cpu().numpy()
        
        sim = np.dot(sig1, sig2) / (np.linalg.norm(sig1) * np.linalg.norm(sig2))
        return float(sim)
    except Exception:
        return 0.0

async def amain():
    base_dir = os.getcwd()
    quran_file = os.path.join(base_dir, "data", "quran_syl.txt")
    sylc_file = os.path.join(base_dir, "data", "quran_sylc.txt")
    input_base_dir = os.path.join(base_dir, "data", "syllables_surat")
    temp_dir = os.path.join(base_dir, "temp_eval")
    os.makedirs(temp_dir, exist_ok=True)
    
    output_report = os.path.join(base_dir, "output", "right_flow_selection_report.txt")
    final_pinyin_file = os.path.join(base_dir, "output", "right_flow_mixed_pinyin.txt")
    
    print("Loading models...")
    converter = ArabicToPinyinConverter()
    asr_model = ASRPinyinModel()
    matcher = WavLMMatcher()
    
    surah_map = {
        "الفاتحة": 1,
        "الإخلاص ٢": 112,
        "الفلق": 113,
        "الناس": 114
    }
    
    final_mixed_transcriptions = []
    
    with open(output_report, 'w', encoding='utf-8') as report:
        report.write("### Right-Flow Segment Evaluation Report ###\n")
        report.write("Methodology: Compare Original Segment vs TTS (Edge-TTS Xiaoxiao)\n\n")
        
        for surah_name, surah_num in surah_map.items():
            print(f"Processing {surah_name}...")
            report.write(f"Surah: {surah_name} ({surah_num})\n")
            
            syls, cvs = get_surah_data(surah_num, quran_file, sylc_file)
            surah_path = os.path.join(input_base_dir, surah_name)
            if not os.path.exists(surah_path):
                print(f"Warning: {surah_path} not found.")
                continue
                
            files = [f for f in os.listdir(surah_path) if f.endswith(".m4a")]
            
            # Context for rule-based
            next_inis = []
            next_onsets_raw = []
            for i in range(len(syls)):
                if i + 1 < len(syls):
                    onset_next, _, _ = converter.decompose_syllable(syls[i+1], cvs[i+1])
                    next_inis.append(converter.map_consonant(onset_next))
                    next_onsets_raw.append(onset_next)
                else:
                    next_inis.append(None)
                    next_onsets_raw.append(None)
            
            best_mix_pinyin = []
            
            for i in tqdm(range(len(syls))):
                s = syls[i]
                cv = cvs[i]
                matched_file = match_syl_to_file(s, files)
                
                # Method A: Rule-based
                p_a_list = converter.convert_syllable(s, cv, next_inis[i], next_onsets_raw[i])
                p_a_text = "".join(p_a_list)
                
                # Method B: ASR
                # For ASR, we need the original audio to transcribe
                p_b_text = ""
                if matched_file:
                    audio_path = os.path.join(surah_path, matched_file)
                    orig_speech, _ = librosa.load(audio_path, sr=16000)
                    p_b_text = asr_model.transcribe(orig_speech).replace(" ", "")
                else:
                    # Fallback to copy rule-based if no audio for ASR
                    p_b_text = p_a_text
                
                if not matched_file:
                    report.write(f"  Segment {i+1} ({s}): NO AUDIO - Using Rule: {p_a_text}\n")
                    best_mix_pinyin.append(p_a_text)
                    continue

                # Generate TTS and Calculate Similarity
                audio_a_path = os.path.join(temp_dir, f"surah{surah_num}_seg{i}_rule.mp3")
                audio_b_path = os.path.join(temp_dir, f"surah{surah_num}_seg{i}_asr.mp3")
                
                await generate_tts_audio(p_a_text, audio_a_path)
                await generate_tts_audio(p_b_text, audio_b_path)
                
                sim_a = calculate_similarity(matcher, orig_speech, audio_a_path)
                sim_b = calculate_similarity(matcher, orig_speech, audio_b_path)
                
                if sim_a >= sim_b:
                    selected = p_a_text
                    method = "Rule"
                else:
                    selected = p_b_text
                    method = "ASR"
                
                best_mix_pinyin.append(selected)
                report.write(f"  Segment {i+1} ({s}): Rule={p_a_text} ({sim_a:.4f}), ASR={p_b_text} ({sim_b:.4f}) -> Selected: {method}\n")
            
            final_mixed_transcriptions.append((surah_name, " ".join(best_mix_pinyin)))
            report.write("\n")
            
    with open(final_pinyin_file, 'w', encoding='utf-8') as f:
        for name, pinyin in final_mixed_transcriptions:
            f.write(f"### {name} ###\n")
            f.write(pinyin + "\n\n")
            
    print(f"Evaluation complete. Report: {output_report}")
    print(f"Best Mix Pinyin: {final_pinyin_file}")

if __name__ == "__main__":
    asyncio.run(amain())
