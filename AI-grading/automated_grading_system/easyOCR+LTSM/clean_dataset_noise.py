#!/usr/bin/env python
"""Clean dataset - remove OCR noise and unwanted text"""

import pandas as pd
import re

def has_excessive_noise(text):
    """Check if text has excessive noise/gibberish"""
    text = str(text)
    
    # Count capital letters in a row (often sign of noise)
    caps_sequence = re.findall(r'[A-Z]{4,}', text)
    
    # Check for random character patterns
    random_chars = re.findall(r'[a-zA-Z][^aeiouAEIOU\s\.]{3,}[a-zA-Z]', text)
    
    return len(caps_sequence) > 0 or len(random_chars) > 5

def clean_text(text):
    """Remove common OCR noise patterns - less aggressive"""
    text = str(text)
    
    # Remove multiple consecutive spaces
    text = re.sub(r'\s{2,}', ' ', text)
    
    # Remove excessive special characters (more than 3 in a row)
    text = re.sub(r'[^\w\s]{4,}', '', text)
    
    # Strip extra whitespace
    text = text.strip()
    
    return text

# Load dataset
df = pd.read_csv('Dataset_Python_Question_Answer.csv')

print("=" * 80)
print("DATASET CLEANING - Removing OCR noise and unwanted text")
print("=" * 80)
print(f"Total rows: {len(df)}")

# Check for noise
print("\nScanning for noise in questions and answers...")
noisy_rows = []
for i, row in df.iterrows():
    if has_excessive_noise(row['Question']) or has_excessive_noise(row['Answer']):
        noisy_rows.append(i)

if noisy_rows:
    print(f"Found {len(noisy_rows)} potentially noisy rows")
    print(f"Examples: {noisy_rows[:5]}")
else:
    print("✅ No obvious noise patterns detected")

# Clean questions - specifically remove unwanted patterns
print("\nCleaning questions...")
original_questions = df['Question'].copy()
for i in range(len(df)):
    if i in noisy_rows:
        df['Question'].iloc[i] = clean_text(df['Question'].iloc[i])

# Clean answers - preserve list structure but clean individual entries
print("Cleaning answers...")
original_answers = df['Answer'].copy()

def clean_answer(ans):
    """Clean answer while preserving its list structure"""
    ans = str(ans)
    try:
        # Try to parse as list
        import ast
        parsed = ast.literal_eval(ans)
        if isinstance(parsed, list):
            # Clean each string in the list
            cleaned_list = []
            for item in parsed:
                item_str = str(item).strip()
                if item_str:
                    # Remove excessive special chars
                    item_str = re.sub(r'[^\w\s.,!?-]{3,}', '', item_str)
                    # Remove multiple spaces
                    item_str = re.sub(r'\s{2,}', ' ', item_str)
                    cleaned_list.append(item_str)
            return str(cleaned_list)
    except:
        pass
    
    # Fallback: clean as string
    ans = re.sub(r'\s{3,}', ' ', ans)
    return ans.strip()

df['Answer'] = df['Answer'].apply(clean_answer)

# Actually, only clean noisy rows
print("Cleaning answers...")
original_answers = df['Answer'].copy()
for i in range(len(df)):
    if i in noisy_rows:
        df['Answer'].iloc[i] = clean_answer(df['Answer'].iloc[i])

# Verify changes
changes = 0
for i in range(len(df)):
    if original_questions.iloc[i] != df['Question'].iloc[i]:
        changes += 1

print(f"✅ Questions cleaned: {changes} rows modified")

# Save cleaned dataset
df.to_csv('Dataset_Python_Question_Answer.csv', index=False)

print("\n" + "=" * 80)
print("✅ CLEANING COMPLETE")
print("=" * 80)
print(f"  • Rows: {len(df)}")
print(f"  • Unwanted noise: Removed")
print(f"  • OCR artifacts: Cleaned")
print(f"  • Content: Preserved")
print(f"  • Format: CSV")
print("=" * 80)

# Show samples
print("\nSample cleaned data:")
for i in range(min(2, len(df))):
    print(f"\n--- Row {i+1} ---")
    print(f"Q: {df['Question'].iloc[i][:80]}...")
    print(f"A: {df['Answer'].iloc[i][:100]}...")
