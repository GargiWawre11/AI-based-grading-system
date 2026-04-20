#!/usr/bin/env python
"""Test the scoring system for perfect match detection"""

import sys
sys.path.insert(0, '.')

from keyword_scorer import score_answer_by_keywords

print('=' * 80)
print('TESTING SCORING SYSTEM')
print('=' * 80)

# Test 1: Identical answers
print('\nTEST 1: IDENTICAL ANSWERS (should get 10.0/10)')
print('-' * 80)
correct = 'The difference between lists and tuples is that lists are mutable while tuples are immutable'
student = 'The difference between lists and tuples is that lists are mutable while tuples are immutable'
result = score_answer_by_keywords(student, correct, verbose=False)
print(f'Score: {result["score"]:.1f}/10 | Is Correct: {result["is_correct"]} | Method: {result["match_method"]}')
print(f'Status: {"✓ PASS" if result["score"] == 10.0 else "✗ FAIL"}')

# Test 2: Identical with extra spaces
print('\nTEST 2: IDENTICAL WITH EXTRA SPACES (should get 10.0/10)')
print('-' * 80)
correct = 'The difference between lists and tuples is that lists are mutable while tuples are immutable'
student = '  The difference between  lists   and tuples is that lists are mutable while tuples are immutable  '
result = score_answer_by_keywords(student, correct, verbose=False)
print(f'Score: {result["score"]:.1f}/10 | Is Correct: {result["is_correct"]} | Method: {result["match_method"]}')
print(f'Status: {"✓ PASS" if result["score"] == 10.0 else "✗ FAIL"}')

# Test 3: Identical with punctuation variation
print('\nTEST 3: IDENTICAL WITH PUNCTUATION (should get 10.0/10)')
print('-' * 80)
correct = 'The difference between lists and tuples is that lists are mutable, while tuples are immutable.'
student = 'The difference between lists and tuples is that lists are mutable while tuples are immutable'
result = score_answer_by_keywords(student, correct, verbose=False)
print(f'Score: {result["score"]:.1f}/10 | Is Correct: {result["is_correct"]} | Method: {result["match_method"]}')
print(f'Status: {"✓ PASS" if result["score"] >= 9.5 else "✗ FAIL"}')

# Test 4: Different phrasing
print('\nTEST 4: DIFFERENT PHRASING (should get high score but not perfect)')
print('-' * 80)
correct = 'Lists are mutable and can be modified after creation'
student = 'Lists can be changed after they are created and are mutable'
result = score_answer_by_keywords(student, correct, verbose=False)
print(f'Score: {result["score"]:.1f}/10 | Is Correct: {result["is_correct"]} | Method: {result["match_method"]}')

# Test 5: Dataset question answer
print('\nTEST 5: DATASET ANSWER - LISTS vs TUPLES')
print('-' * 80)
correct = "A list is an ordered collection of elements that can be modified. Lists are created using square brackets, and elements are separated by commas, semicolons, or newlines. Lists are dynamic, meaning you can add or remove elements at any time. Lists are mutable, meaning you can modify them after they are created."
student = "A list is an ordered collection of elements that can be modified. Lists are created using square brackets, and elements are separated by commas, semicolons, or newlines. Lists are dynamic, meaning you can add or remove elements at any time. Lists are mutable, meaning you can modify them after they are created."
result = score_answer_by_keywords(student, correct, verbose=False)
print(f'Score: {result["score"]:.1f}/10 | Is Correct: {result["is_correct"]} | Method: {result["match_method"]}')
print(f'Status: {"✓ PASS" if result["score"] == 10.0 else "✗ FAIL"}')

print('\n' + '=' * 80)
print('TEST COMPLETE')
print('=' * 80)
