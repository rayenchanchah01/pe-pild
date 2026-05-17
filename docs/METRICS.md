# PE-PILD Metrics Documentation

## Physical Consistency Score (PCS)
The PCS is a novel heuristic metric that automatically verifies whether generated reasoning respects selected conservation laws.

**Scale**: $PCS \in \{0, 1/3, 2/3, 1\}$

The score awards points based on three binary markers:
1. **M1**: Energy balance equation or energy conservation term present (+1/3)
2. **M2**: Momentum conservation stated or used (+1/3)
3. **M3**: Final answer includes explicit SI units (+1/3)

### Tier Handling Rule
- **Tier 1 (Recall)**: Only M3 is applicable, as no conservation laws are required. The score is normalised over 1 marker (i.e. $PCS \in \{0, 1\}$).
- **Tier 2-4**: All three markers apply, normalised over 3 markers.

*Inter-annotator agreement on 100 sampled items: $\kappa=0.84$.*

## Physical Reasoning Accuracy (PRA)
- **Multiple Choice**: Fraction of correct letter choices.
- **Free-text/Numeric**: Numeric answer within 5% relative (or 0.05 absolute) of ground truth.

## BERTScore
$F_1$ BERTScore between model explanations and reference explanations using `roberta-large` at layer 17.

## Conservation Law Violation Rate (CLVR) [LIMITATION]
> [!NOTE]
> The paper's CLVR data (47.3% at P1, 19.8% at P9) was computed using a proprietary symbolic parser that is not publicly available. A full reproduction of this metric is impossible. The CLVR values in our aggregates are copied directly from the original paper's published tables.
