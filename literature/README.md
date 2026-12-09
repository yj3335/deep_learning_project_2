# Literature review

Two rounds of reading, each tied to our own measurements and turned into candidate experiments.

- **Review 1** (29 papers, read in full): GRPO and its variants, LoRA design and budgets, RL for small models, arithmetic in
  transformers. Synthesis: `synthesis_review1.md`.
- **Review 2** (50 more papers, read in full; 79 in total): a systematic arXiv search to widen the evidence before deciding
  what to run next. Synthesis and decision table: `synthesis_review2.md`.

## Review 2 method
- Protocol written before searching: `search/protocol.md` (questions, inclusion criteria, categories A-F).
- 58 arXiv API queries (`search/queries.tsv`, `search/queries_known.tsv`, run by `search/search_arxiv.py`; log in
  `search/searches.tsv`) plus 2 web searches: 633 records, 239 abstracts screened, 50 read in full.
- Screening record and flow counts: `search/screening.md`, decisions per record: `search/screening.tsv`.
- Every full read produces one note, `notes/<arXiv id>.md`, following `notes/TEMPLATE.md`: what the paper claims and
  measures (numbers with page), its limitations, what could transfer to our setup, and (review 2) a decision input with the
  exact change, parameter count and rule status.

## Main conclusions (details and evidence in the syntheses)
1. The adapter's capacity is not what limits D1; late in training about 97% of GRPO groups have zero reward variance and
   carry no signal.
2. The remaining subtraction errors match a known lookahead limit of left-to-right digit generation.
3. Loss of generality after further training tracks how far the model moves from the base model; on-policy GRPO moves it
   least, supervised fine-tuning on fixed solutions most.
4. With 100 `a * b - c` questions, one seed cannot detect effects below about 4.5 points, so decisions use seed replicates.

## Notes on this copy
- Paper PDFs, their extracted text and the raw search results are not included; papers are identified by arXiv id.
- Closed, API-only models named in papers are referred to by neutral labels (e.g. "API model S/L"), including inside
  quotations. Open-weight models keep their names.
