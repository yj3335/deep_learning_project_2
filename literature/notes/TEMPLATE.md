# <arXiv id> — <title>

Read: full text of arXiv <id> (all N pages, lines 1-M). State any part not read.

## 1. Problem and claim (2-4 sentences)

## 2. Method — precise enough to implement
- Objective / algorithm (equations in words; define every symbol)
- Hyperparameters actually used (values, schedules)
- What is new vs prior work

## 3. Experimental setup
- Models and sizes, data, training budget, hardware, evaluation, number of seeds

## 4. Results (numbers verbatim, each with page: "p.N")
- Main table(s); ablations; effect sizes and whether variance/seeds are reported

## 5. Limitations and failure cases (authors' own words, with page)

## 6. Quotes worth keeping (verbatim, <= 25 words each, with page)

## 7. Relevance to OUR project (keep separate from what the paper says)
Our setup: Qwen2.5-0.5B-Instruct, frozen; LoRA <= 1,000,000 params (ours: MLP r=2 + attention r=1, alpha/r=2, 964,608);
GRPO in TRL 0.18.1 (G=16, 8 prompts/step, 450 steps, lr 8e-5, beta 0, T=1.0, loss "grpo", reward 1/0.1/0);
task: integer arithmetic (a+b, a-b, a*b 2x1 digit, a+b*c, (a-b)*c, a*b-c with 2x2 digits); greedy, <=128 tokens;
few-shot prompt with 8 worked examples. Current: 99.0% validation; remaining errors are single arithmetic slips in
a*b-c (tens multiplication, final subtraction); 97% of GRPO groups have zero reward variance late in training.
Rules: only provided 1,800 training Q&A; no extra generated labelled problems; GRPO required; optional SFT warm start
on provided Q&A only; single greedy completion at inference.
- What could transfer, what would not (model size, task, compute), and how it could be tested here.
- Implementation notes for TRL 0.18.1 / PEFT 0.15.2 if relevant.
- Confidence that it transfers: high / medium / low, with reason.

## 8. Decision input (review 2)
- Candidate run(s) this paper suggests for our project, or "none" with the reason.
- For each: mechanism (why it would help our remaining errors or narrowing), exact change (TRL 0.18.1 GRPOTrainer /
  PEFT 0.15.2 / config), parameter count if an adapter change (cap 1,000,000), extra cost, and rule status:
  allowed / needs TA confirmation / not allowed.
- Evidence strength for transfer to a 0.5B model, short completions (<= 63 tokens), near-saturated training accuracy.
