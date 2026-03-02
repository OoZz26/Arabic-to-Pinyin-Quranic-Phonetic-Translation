# Mandarin Pinyin to IPA Mapping
# This mapping is used by PanPhon to calculate phonetic similarity.

PINYIN_IPA_MAP = {
    # Initials
    'b': 'p', 'p': 'pʰ', 'm': 'm', 'f': 'f',
    'd': 't', 't': 'tʰ', 'n': 'n', 'l': 'l',
    'g': 'k', 'k': 'kʰ', 'h': 'x',
    'j': 'tɕ', 'q': 'tɕʰ', 'x': 'ɕ',
    'zh': 'ʈʂ', 'ch': 'ʈʂʰ', 'sh': 'ʂ', 'r': 'ʐ',
    'z': 'ts', 'c': 'tsʰ', 's': 's',
    'y': 'j', 'w': 'w',
    '': '',

    # Finals
    'a': 'a', 'o': 'o', 'e': 'ɤ', 'i': 'i', 'u': 'u', 'ü': 'y', 'v': 'y',
    'ai': 'ai', 'ei': 'ei', 'ui': 'uei', 'ao': 'au', 'ou': 'ou',
    'iu': 'iou', 'ie': 'ie', 'üe': 'ye', 've': 'ye', 'er': 'ɚ',
    'an': 'an', 'en': 'ən', 'in': 'in', 'un': 'un', 'ün': 'yn', 'vn': 'yn',
    'ang': 'aŋ', 'eng': 'əŋ', 'ing': 'iŋ', 'ong': 'ʊŋ',
    
    # Special cases (i after z, c, s, zh, ch, sh, r)
    'zi': 'tsɿ', 'ci': 'tsʰɿ', 'si': 'sɿ',
    'zhi': 'ʈʂʅ', 'chi': 'ʈʂʰʅ', 'shi': 'ʂʅ', 'ri': 'ʐʅ',
}

def get_ipa_segments(pinyin_syl):
    """
    Converts a Pinyin syllable to IPA segments (initial, final).
    """
    if pinyin_syl in ['zi', 'ci', 'si', 'zhi', 'chi', 'shi', 'ri']:
        # These are special atomic units in some phonetic analyses
        ipa = PINYIN_IPA_MAP[pinyin_syl]
        return [ipa] # Return as single segment for simplicity or split if needed

    initials = ['zh', 'ch', 'sh', 'b', 'p', 'm', 'f', 'd', 't', 'n', 'l', 'g', 'k', 'h', 'j', 'q', 'x', 'r', 'z', 'c', 's', 'y', 'w']
    
    ini = ''
    for i in initials:
        if pinyin_syl.startswith(i):
            ini = i
            break
    
    fin = pinyin_syl[len(ini):]
    
    ini_ipa = PINYIN_IPA_MAP.get(ini, '')
    fin_ipa = PINYIN_IPA_MAP.get(fin, fin)
    
    segments = []
    if ini_ipa: segments.append(ini_ipa)
    if fin_ipa: segments.append(fin_ipa)
    
    return segments

def get_ipa(pinyin_syl):
    return "".join(get_ipa_segments(pinyin_syl))
