
# 🧬 Hybrid Name Matching System

A robust NLP-based name matching engine that combines **Phonetic Encoding** (how it sounds), **Vector Embeddings** (semantic similarity), and **Fuzzy Matching** (spelling tolerance) to find the best human name matches.

This system is designed to handle difficult cases like nicknames ("Bill" -> "William"), phonetic variations ("Geetha" -> "Jeeta"), and typos.

---

## 📂 Project Structure

```text
NAMEMATCHING/
├── data/
│   └── names.txt          # Your database of names (one per line)
├── src/
│   ├── __init__.py
│   └── matcher.py         # Core Logic (Phonetic + Vector + Fuzzy engines)
├── main.py                # Main entry point for user search
├── requirements.txt       # Project dependencies
└── README.md              # Documentation

```

---

## 🚀 Setup & Installation

### 1. Prerequisites

* Python 3.8 or higher
* Windows / Mac / Linux

### 2. Create a Virtual Environment

It is highly recommended to use a virtual environment to keep dependencies isolated.

```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# Mac/Linux
python3 -m venv venv
source venv/bin/activate

```

### 3. Install Dependencies

Run the following command to install the required NLP libraries:

```bash
pip install -r requirements.txt

```

> **Note:** If you don't have a `requirements.txt` yet, these are the core libraries used:
> ```text
> sentence-transformers
> rapidfuzz
> jellyfish
> numpy
> torch
> 
> ```
> 
> 

---

## ⚠️ Common Dependency Issues & Fixes

If you encounter errors during installation or execution, check these solutions:

### 1. "OMP: Error #15: Initializing libiomp5md.dll..."

**Issue:** This is a conflict between multiple OpenMP runtime libraries (common on Windows with PyTorch).
**Fix:** We have handled this in `main.py`, but if you see it elsewhere, ensure this code runs before importing torch:

```python
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

```

### 2. "Microsoft Visual C++ 14.0 is required"

**Issue:** Libraries like `jellyfish` or `rapidfuzz` sometimes need to compile C++ code during installation.
**Fix:**

* **Option A:** Install the [Visual C++ Build Tools](https://www.google.com/search?q=https://visualstudio.microsoft.com/visual-cpp-build-tools/).
* **Option B (Easier):** Try installing the pre-compiled binary wheel explicitly:
```bash
pip install jellyfish --only-binary :all:

```



### 3. PyTorch/Torch Installation is too slow or fails

**Issue:** By default, `pip install torch` downloads the massive GPU version (2GB+).
**Fix:** For this project, you only need the CPU version. Install it manually:

```bash
pip install torch --index-url [https://download.pytorch.org/whl/cpu](https://download.pytorch.org/whl/cpu)

```

---

## 🏃‍♂️ How to Run

1. **Add Names:** (Optional) Open `data/names.txt` and add the names you want to search against. If the file is missing, the system uses a default internal list.
2. **Start the Engine:**
```bash
python main.py

```


3. **Search:** Type a name when prompted (e.g., "Jon", "Geeta", "Bill").

---

## 🧠 How It Works

The system calculates a **Hybrid Score** based on three layers:

1. **Phonetic Layer (`jellyfish`)**: Checks if names *sound* the same (e.g., "Geetha" vs "Jeeta"). If they do, it forces a high match score.
2. **Fuzzy Layer (`rapidfuzz`)**: Checks for character overlap and typos (e.g., "Micheal" vs "Michael").
3. **Vector Layer (`sentence-transformers`)**: Uses AI to capture structural or semantic similarity.

**Scoring Logic:**

* If **Phonetic Match** = YES → Score is boosted to **90-100%**.
* Otherwise → Score is a weighted average of Fuzzy (40%) and Vector (60%).

---


```

```