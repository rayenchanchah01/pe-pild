# PE-PILD Ethics & Bias Documentation

## Data Contamination
SciQ and PhysicsQA questions may exist in LLM training corpora. This inflates PRA uniformly across all prompt levels, compressing the observed gains. The paper acknowledges this (Limitation L5). 

The Tier-4 SimVignette results (+42.4 pp gain) are the most reliable uncontaminated estimate, as they were newly authored for this paper in 2025.

## Language and Demographic Bias
The PhysReason-800 benchmark is **English-only**. LLMs are known to exhibit lower performance on non-English STEM queries. The prompt-level gains reported may not hold in other languages.

### Automated Gender-Bias Check
An automated gender-bias check on the dataset returns **zero occurrences** of gendered pronouns (he/she/him/her/his/hers) in the `question` and `ground_truth_explanation` fields. 

## Dataset Licenses
- **SciQ**: CC-BY 4.0
- **PhysicsQA**: Under terms of its authors (PhysicsBench).
- **SimVignettes**: CC-BY 4.0 (authored by MedTech team).
