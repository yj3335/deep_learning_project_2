# Review 2 - screening record (2026-12-07)

Protocol: `protocol.md`. Searches: `queries.tsv` (40 topic queries) + `queries_known.tsv` (18 known-item and gap queries added
after a sensitivity check), arXiv API, log in `searches.tsv` (raw API responses not included). Web search (supplementary, non-arXiv): 2
queries; added "LoRA Without Regret" (Thinking Machines blog) and moved 2504.20834 up from the title screen.

## Flow
| Stage | Count |
|---|---|
| Records from arXiv (58 queries, deduplicated) | 633 |
| Already read in review 1 | 5 (of the 29; the rest were not returned by these queries) |
| Excluded at title | 389 |
| Abstracts screened | 239 |
| Excluded at abstract | 140 |
| Included, Tier 2 (read if Tier 1 points to them) | 50 |
| Included, Tier 1 (full read) | 49 + 1 web = 50 |

Tier 1 by category: A adapter design 12, B RL objectives 14, C forgetting/narrowing 8, D arithmetic mechanisms 9, E evaluation 4,
F small-data RLVR 3. List: `screening.tsv` (decision = T1).

## Sensitivity check
Before the known-item queries, the topic queries found 21 of 32 papers chosen in advance as expected-relevant; the 18 extra
queries recovered 10 of the 11 misses (the 11th is a blog, found by web search).

## Limitations
- Single reviewer for title and abstract decisions.
- Abstract screen read the first ~250-330 characters of each abstract plus prior knowledge of some papers.
- Exclusion reasons at the abstract stage are keyword-coded; 96 of 140 fall in a broad bucket ("duplicates a Tier-1/2 paper or
  does not apply to our setup") and were not individually justified.
- arXiv only plus two web searches; Semantic Scholar was rate-limited (no key), so no citation chaining yet.
