import jellyfish
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer, util
from typing import List, Dict

class NameMatcher:
    def __init__(self, names: List[str]):
        print("Loading Embedding Model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2') 
        self.names = names
        
        # Pre-compute embeddings
        print("Encoding Name Database...")
        self.name_embeddings = self.model.encode(self.names, convert_to_tensor=True)

    def _get_phonetic_score(self, query: str, candidate: str) -> float:
        """
        Returns 1.0 if names sound identical (Double Metaphone), else 0.0.
        Double Metaphone is better for names than Soundex.
        """
        # jellyfish.metaphone returns the phonetic code
        # Example: jellyfish.metaphone('Geetha') -> 'K0'
        # Example: jellyfish.metaphone('Gita') -> 'KT' (Wait, let's use match_rating_codex for names)
        
        # Strategy: Use Match Rating Approach (specifically designed for names)
        if jellyfish.match_rating_comparison(query, candidate):
            return 1.0
        
        # Fallback: Double Metaphone (Stronger phonetic check)
        # Returns a tuple of primary and secondary codes
        q_codes = jellyfish.metaphone(query)
        c_codes = jellyfish.metaphone(candidate)
        
        return 1.0 if q_codes == c_codes else 0.0

    def find_matches(self, query_name: str, top_k: int = 5) -> Dict:
        query_embedding = self.model.encode(query_name, convert_to_tensor=True)
        results = []

        for idx, name in enumerate(self.names):
            # 1. Vector Score (Structural)
            # util.cos_sim returns a tensor, we extract the float
            vector_score = float(util.cos_sim(query_embedding, self.name_embeddings[idx])[0][0])
            
            # 2. Fuzzy Score (Typo tolerance) - normalized to 0-1
            fuzzy_score = fuzz.ratio(query_name.lower(), name.lower()) / 100.0
            
            # 3. Phonetic Score (The new layer)
            phonetic_boost = self._get_phonetic_score(query_name, name)
            
            # --- SCORING LOGIC ---
            # If phonetically identical, we guarantee a high score (at least 0.9)
            # Otherwise, we use the weighted average of Vector + Fuzzy
            if phonetic_boost == 1.0:
                # Calculate boosted score
                raw_score = (vector_score + fuzzy_score) / 2 + 0.2
                # Ensure it never drops below 0.9 (for phonetic matches) AND never exceeds 1.0
                final_score = min(1.0, max(0.9, raw_score))
            else:
                final_score = (vector_score * 0.6) + (fuzzy_score * 0.4)

            results.append({
                "name": name,
                "score": round(final_score * 100, 2),
                "debug": {
                    "vector": round(vector_score, 2),
                    "fuzzy": round(fuzzy_score, 2),
                    "phonetic": "MATCH" if phonetic_boost == 1.0 else "NO"
                }
            })

        results.sort(key=lambda x: x['score'], reverse=True)
        return {
            "best_match": results[0],
            "candidates": results[1:top_k+1]
        }