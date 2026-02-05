

import os
# Allow multiple copies of the OpenMP runtime to run simultaneously
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from src.matcher import NameMatcher

# Default fallback dataset
DEFAULT_DATASET = [
    "Geetha", "Gita", "Geeta", "Gitu",           
    "Christopher", "Chris", "Kris", "Kristoff",  
    "Jonathan", "John", "Jon", "Jony",           
    "Michael", "Mike", "Mick", "Mikey",
    "Elizabeth", "Liz", "Beth", "Eliza",
    "Robert", "Rob", "Bob", "Bobby",
    "William", "Will", "Bill", "Billy",
    "Katherine", "Kathy", "Katie", "Kate",
    "Arpan", "Arpana", "Arpen",                 
    "Alexander", "Alex", "Xander", "Sasha"
]

def load_names(file_path="data/names.txt"):
    """
    Attempts to load names from a text file (one name per line).
    Falls back to DEFAULT_DATASET if file is missing or empty.
    """
    if os.path.exists(file_path):
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                # Read lines, strip whitespace, and ignore empty lines
                names = [line.strip() for line in f if line.strip()]
            
            if names:
                print(f"Loaded {len(names)} names from '{file_path}'")
                return names
            else:
                print(f" '{file_path}' is empty. Using default dataset.")
        except Exception as e:
            print(f"Error reading '{file_path}': {e}. Using default dataset.")
    else:
        print(f" File '{file_path}' not found. Using default dataset.")
    
    return DEFAULT_DATASET

def main():
    print("--- Initialize Name Matching System ---")
    
    # Load data (File -> Fallback)
    dataset = load_names()
    
    # Initialize our engine
    matcher = NameMatcher(dataset)
    
    print("\nSystem Ready! Type 'exit' to quit.\n")
    
    while True:
        user_input = input("Enter a name to search: ").strip()
        if user_input.lower() == 'exit':
            break
            
        if not user_input:
            continue

        # Get results
        results = matcher.find_matches(user_input, top_k=5)
        
        # Display Output
        best = results['best_match']
        
        # --- FIX: Access nested 'debug' dictionary ---
        print(f"\n Best Match: {best['name']} (Confidence: {best['score']}%)")
        print(f"   [Details: Vector: {best['debug']['vector']:.2f} | Fuzzy: {best['debug']['fuzzy']:.2f} | Phonetic: {best['debug']['phonetic']}]")
        
        print("\nOther Candidates:")
        print(f"{'Name':<15} | {'Score':<10}")
        print("-" * 30)
        for cand in results['candidates']:
            print(f"{cand['name']:<15} | {cand['score']}%")
        print("-" * 30 + "\n")

if __name__ == "__main__":
    main()