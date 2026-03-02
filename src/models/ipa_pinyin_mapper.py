import panphon
import panphon.distance
from pinyin_ipa_map import get_ipa

class IPAPinyinMapper:
    def __init__(self, pinyin_file='pinyin_syllables.txt'):
        self.ft = panphon.FeatureTable()
        self.dst = panphon.distance.Distance()
        self.pinyin_syllables = self._load_pinyin(pinyin_file)
        self.pinyin_ipa_cache = {syl: get_ipa(syl) for syl in self.pinyin_syllables}

    def _load_pinyin(self, filename):
        with open(filename, 'r', encoding='utf-8') as f:
            content = f.read()
            return content.split()

    def weighted_distance(self, ipa1, ipa2):
        """
        Calculates a weighted feature distance between two IPA strings.
        Compares all segments and prioritizes manner/place.
        """
        vecs1 = self.ft.word_to_vector_list(ipa1)
        vecs2 = self.ft.word_to_vector_list(ipa2)
        
        if not vecs1 or not vecs2:
            return float('inf')
            
        # Total distance is the sum of distances between corresponding segments
        # (Using a simple alignment: compare first with first, etc.)
        total_dist = 0
        num_segments = min(len(vecs1), len(vecs2))
        
        for i in range(num_segments):
            v1 = vecs1[i]
            v2 = vecs2[i]
            
            # Base distance for this segment
            # (We can't easily use self.dst.feature_edit_distance on single segments 
            # without converting back to strings, so we'll calculate Hamming distance manually)
            seg_dist = sum(1 for a, b in zip(v1, v2) if a != b) / len(v1)
            
            penalty = 0
            if v1[6] != v2[6]: penalty += 0.5 # Nasal
            if v1[3] != v2[3]: penalty += 0.3 # Continuant
            if v1[1] != v2[1]: penalty += 0.2 # Sonorant
            if v1[14] != v2[14]: penalty += 0.4 # Labial
            if v1[12] != v2[12]: penalty += 0.4 # Coronal
            
            total_dist += seg_dist + penalty
            
        # Add penalty for length mismatch
        total_dist += abs(len(vecs1) - len(vecs2)) * 0.5
            
        return total_dist

    def find_best_match(self, arabic_ipa):
        """
        Finds the Mandarin Pinyin syllable with the minimum articulatory feature distance.
        """
        best_syl = None
        min_total_dist = float('inf')

        for pinyin_syl, pinyin_ipa in self.pinyin_ipa_cache.items():
            dist = self.weighted_distance(arabic_ipa, pinyin_ipa)
            
            if dist < min_total_dist:
                min_total_dist = dist
                best_syl = pinyin_syl
            elif dist == min_total_dist:
                if best_syl and len(pinyin_syl) < len(best_syl):
                    best_syl = pinyin_syl
        
        return best_syl, min_total_dist

    def find_best_match_segmented(self, arabic_ipa):
        """
        Experimental: Map onset and nucleus separately.
        """
        # This is a placeholder for a more complex implementation
        # For now, we'll stick to the improved feature_edit_distance
        return self.find_best_match(arabic_ipa)

if __name__ == "__main__":
    mapper = IPAPinyinMapper()
    # Example: Arabic 'sa' (سَ) -> IPA [sa]
    test_ipa = 'sa'
    best, dist = mapper.find_best_match(test_ipa)
    print(f"Arabic IPA [{test_ipa}] -> Best Pinyin: {best} (dist: {dist})")

    # Example: Arabic 'da' (ضَ) -> IPA [dˤa]
    test_ipa = 'dˤa'
    best, dist = mapper.find_best_match(test_ipa)
    print(f"Arabic IPA [{test_ipa}] -> Best Pinyin: {best} (dist: {dist})")
