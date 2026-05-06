# Entity Extraction Evaluation

## Overview

This evaluation compares three entity extraction methods for the Catalyst Research project. We analyze both strengths and weaknesses to determine the best approach for extracting scientific entities from user research queries.

## Use Case

The Catalyst Research project is an AI-powered scientific research engine using LangGraph, ChromaDB, and OpenAlex. Entity extraction is the first step - extracting key scientific terms from user queries for database searches.

## Methods Compared

| Method | Description |
|--------|-------------|
| **Rule-Based** | Length filter (>3 chars) + stopword removal |
| **NLTK POS** | NLTK part-of-speech tagger to extract nouns |
| **LLM** | Gemini LLM with prompt-based extraction |

## Test Data (10 Queries)

| ID | Query | Expected Entities |
|----|-------|-------------------|
| Q1 | does creatine improve muscle hypertrophy? | creatine, muscle, hypertrophy |
| Q2 | microplastics effect on embryonic development | microplastics, embryonic, development |
| Q3 | caffeine cognitive performance | caffeine, cognitive, performance |
| Q4 | intermittent fasting autophagy longevity | intermittent, fasting, autophagy, longevity |
| Q5 | sleep memory consolidation hippocampus | sleep, memory, consolidation, hippocampus |
| Q6 | LLM theory of mind | LLM, theory, mind |
| Q7 | COVID vaccine efficacy | COVID, vaccine, efficacy |
| Q8 | coral reef bleaching climate change | coral, reef, bleaching, climate, change |
| Q9 | AI chatbots help students learn faster | AI, chatbots, students, learning |
| Q10 | how does exercise boost brain power? | exercise, brain, cognitive, function |

## Results

### Average F1 Scores

| Method | F1 Score |
|--------|----------|
| **Rule-Based** | 0.887 |
| **LLM** | 0.849 |
| **NLTK POS** | 0.717 |

### Per Query Performance

| Query | Rule-Based | NLTK | LLM | Winner |
|-------|------------|------|-----|--------|
| Q1: creatine | 1.00 | 0.80 | 1.00 | Tie |
| Q2: microplastics | 1.00 | 1.00 | 1.00 | Tie |
| Q3: caffeine | 1.00 | 0.50 | 1.00 | Rule/LLM |
| Q4: fasting | 1.00 | 0.67 | 1.00 | Tie |
| Q5: sleep | 1.00 | 0.86 | 1.00 | Tie |
| Q6: LLM | 0.80 | 0.80 | 0.25 | Rule/NLTK |
| Q7: COVID | 1.00 | 0.80 | 0.67 | Rule |
| Q8: coral reef | 1.00 | 0.75 | 1.00 | Tie |
| Q9: AI chatbots | 0.50 | 0.67 | 1.00 | **LLM** |
| Q10: exercise | 0.57 | 0.33 | 0.57 | Tie |

## Rule-Based Disadvantages

Rule-Based fails on queries requiring context/synonyms:

### Case 1: Q9 - "AI chatbots help students learn faster"
- **Expected**: AI, chatbots, students, learning
- **Rule-Based extracted**: chatbots, students, learn, faster (F1=0.50)
- **Problem**: "AI" not detected (case issue), "learn" instead of "learning" (synonym)
- **LLM extracted**: AI, chatbots, students, learning (F1=1.00)

### Case 2: Q10 - "how does exercise boost brain power?"
- **Expected**: exercise, brain, cognitive, function  
- **Rule-Based extracted**: exercise, brain, power (F1=0.57)
- **Problem**: Missed "cognitive", "function" - needs domain knowledge

## LLM Disadvantages

LLM also has failures:

### Case 1: Q6 - "LLM theory of mind"
- **Expected**: LLM, theory, mind
- **LLM extracted**: Large, language, models, Theory, of (F1=0.25)
- **Problem**: Expanded abbreviation instead of keeping "LLM"

### Case 2: Q7 - "COVID vaccine efficacy"  
- **Expected**: COVID, vaccine, efficacy
- **LLM extracted**: COVID-19, vaccine, efficacy (F1=0.67)
- **Problem**: "COVID-19" vs "COVID" - slight variation

## Analysis

### Why Rule-Based Works Well
- Simple pattern matching is effective for straightforward queries
- No API latency or costs
- Deterministic and reproducible
- Fast execution (<1ms per query)

### Why LLM Can Be Better
- Handles synonyms ("learn" -> "learning")
- Understands context (captures "AI" correctly)
- Adapts to variations in user input

### Recommendation

For the Catalyst Research project:

1. **Primary**: Rule-Based extraction (best average F1=0.887)
2. **Fallback**: LLM for complex/ambiguous queries where rule-based fails
3. **Avoid**: NLTK POS alone (weakest at 0.717)

The hybrid approach combines speed with intelligence.

## How to Run

```bash
cd catalyst-research
python evaluation/test_entity_extraction.py
```

## Files

```
evaluation/
├── ground_truth_entities.json
├── test_entity_extraction.py
├── README.md
└── results/
    └── entity_extraction_comparison.png
```