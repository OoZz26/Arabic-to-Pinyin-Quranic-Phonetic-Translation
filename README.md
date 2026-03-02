# Quran Arabic to Mandarin Pinyin Transcription System

This project implements an automated pipeline to transcribe Quranic Arabic recitation into phonetically accurate Mandarin Pinyin syllables. 

## 1. Project Overview
The system uses a hybrid approach:
- **Linguistic Logic**: Mapping Arabic phonemes to Pinyin while handling Tajweed rules (Ghunna, Shadda, etc.).
- **Neural Verification**: Validating Pinyin candidates against original audio using WavLM and High-Quality Neural TTS (Zhiyu/Edge-TTS).

## 2. Requirements
Install the necessary Python packages:
```bash
pip install torch torchaudio librosa numpy edge-tts transformers tqdm scikit-learn
```

## 3. How to Run for TAs

### Step 1: Generate Candidates
Generates the base Rule-based and ASR Pinyin transcription candidates.
```bash
python scripts/generate_candidates.py
```

### Step 2: Segment-Level Evaluation ("Right Flow")
This is the core evaluation script. It compares each original audio segment in `data/syllables_surat/` against Pinyin candidates using WavLM phonetic similarity. At the end, it selects the best mix of Pinyin.
```bash
python scripts/evaluate_segments_v3.py
```
**Output**: 
- `output/right_flow_selection_report.txt`: Detailed similarity scores for every segment.
- `output/right_flow_mixed_pinyin.txt`: The final consolidated Pinyin transcription.

### Step 3: Global Validation
Compares the final Pinyin audio (Edge-TTS) against a professional recitation (Ground Truth).
```bash
python scripts/calculate_global_similarity.py data/al-fatiha_professional.mp3 output/final_audio_premium/Al-Fatiha_Mixed.mp3
```

## 4. Key Methodology Highlights
- **Mad Removal**: Temporal prolongations (Mad) are disabled to optimize phonetic clarity for TTS engines.
- **WavLM Embeddings**: Phonetic similarity is measured using deep neural embeddings rather than acoustic waveforms.
- **Zhiyu Voice**: The system is optimized for the 'Zhiyu' (Amazon Polly) voice for natural recitation.

## 5. Scientific Report
For a deep dive into the technical implementation and results, please see:
[scientific_report.md](file:///C:/Users/ZC/.gemini/antigravity/brain/97a45f4f-f545-43a2-8b6d-7a3853d5a1cf/scientific_report.md)
