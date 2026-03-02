import os
import sys
import re

# Add project root to path
sys.path.append(os.getcwd())

from src.core.converter import ArabicToPinyinConverter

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
        
        # Ensure lengths match
        min_len = min(len(syls), len(cvs))
        all_syls.extend(syls[:min_len])
        all_cvs.extend(cvs[:min_len])
        
    return all_syls, all_cvs

def generate_rule_based(surah_num, quran_file, sylc_file):
    converter = ArabicToPinyinConverter()
    syls, cvs = get_surah_data(surah_num, quran_file, sylc_file)
    # convert_aya expects lists of syllables and CVs
    return converter.convert_aya(syls, cvs)

def load_asr_results(surah_name, asr_file):
    with open(asr_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Simple regex to find the surah section
    pattern = rf"### Surah: {surah_name} ###\n(.*?)\n\n"
    match = re.search(pattern, content, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""

def main():
    base_dir = os.getcwd()
    quran_file = os.path.join(base_dir, "data", "quran_syl.txt")
    sylc_file = os.path.join(base_dir, "data", "quran_sylc.txt")
    asr_file = os.path.join(base_dir, "output", "refined_asr_pinyin.txt")
    output_dir = os.path.join(base_dir, "output", "candidates")
    os.makedirs(output_dir, exist_ok=True)
    
    surah_map = {
        "الفاتحة": 1,
        "الإخلاص ٢": 112,
        "الفلق": 113,
        "الناس": 114
    }
    
    for surah_name, surah_num in surah_map.items():
        print(f"Generating candidates for {surah_name}...")
        
        # Method A: Rule-based
        rule_pinyin = generate_rule_based(surah_num, quran_file, sylc_file)
        with open(os.path.join(output_dir, f"{surah_num}_rule.txt"), 'w', encoding='utf-8') as f:
            f.write(rule_pinyin)
            
        # Method B: ASR
        asr_pinyin = load_asr_results(surah_name, asr_file)
        with open(os.path.join(output_dir, f"{surah_num}_asr.txt"), 'w', encoding='utf-8') as f:
            f.write(asr_pinyin)
            
    print(f"Candidates generated in {output_dir}")

if __name__ == "__main__":
    main()
