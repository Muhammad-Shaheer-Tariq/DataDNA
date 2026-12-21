# DataDNA review pilot · planned only

No participants have been contacted. No observations have been collected.

## Session plan

1. After supervisor approval, invite 3–5 consenting adult volunteers. Explain that this is a
   10–15 minute usability exercise, participation is optional, and they may skip or withdraw.
   Use random codes P01–P05. Collect no names, recordings, personal data or free-text row samples.
2. Use a fresh local session per reviewer with the same v1 models and synthetic-only examples.
   Keep responses outside the serving feedback database and model training. Use the blank
   [scoring sheet](pilot_scoring.csv) locally under ignored data/feedback, never in Git.
3. Demonstrate one unrelated practice decision. Explain confidence, evidence and the three choices.
   Ask whether the proposed relationship is correct as presented. For joins, ask if a direct join
   is safe without transformation. Hide labels until all decisions are saved.
4. Show six cards in rotated order, alternating which task starts. Use synthetic retail easy
   customer ID to client number (equivalent), hard city to full address (partial), and customer ID
   to order event ID (proposed equivalent). Use development panel size 40 for an account FK,
   same-range shipment versus ticket IDs, and region versus priority codes. Show a fixed proposed
   join on each card even if the API would suppress it. Identify these as researcher-prepared tasks.
5. Record accept, reject or unsure, elapsed seconds, and confidence from 1 (guess) to 5 (certain).
   Ask which evidence helped. Record only a categorical cue such as header, values, cardinality,
   risk or none. Debrief on errors and delete withdrawn records. Keep restricted local responses
   only until scoring and supervisor review, then retain anonymous aggregates.

## Facilitator key and analysis

M1 accept, M2 accept the partial description, M3 reject. J1 accept, J2 reject, J3 reject.
Use one row per reviewer and card. Leave skipped decisions blank. After the session fill the key
and correctness (1 or 0 for decisive responses, blank otherwise). Report participation count,
completion rate, unsure share of answered items, decisive accuracy by task, unsafe accepts over
answered unsafe joins, median time, and agreement as the fraction of reviewer pairs giving the same
answer on jointly answered cards. Report missing denominators as unavailable. Describe repeated
errors qualitatively. This small purposive pilot cannot estimate production accuracy.
