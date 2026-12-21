# Five-minute demo and viva

1. **Problem, 30 seconds.** Show the three contract sample headers. Ask whether differently named
   identifier columns describe the same entity, and whether sharing a city makes a safe join.
2. **Live inference, 90 seconds.** Start the local release using the README. Open
   [API docs](http://127.0.0.1:8000/docs) and run `backend/.venv/bin/python scripts/demo.py`.
   Show the registry versions and generated dataset IDs through GET /model-info and GET /datasets.
   Use two IDs in POST /profile and POST /match. Point out uncertainty and the city/address rule.
3. **Review, 60 seconds.** Compare join cardinalities, evidence and risks in POST /joins.
   Submit one unsure review in POST /feedback using its suggestion ID and a pseudonym prefixed
   with simulated-. Repeat the same ordered IDs in POST /dna. Show the updated review state and
   clusters. The system never merges records.
4. **Evidence, 60 seconds.** Contrast the synthetic results with the false Sakila film/customer
   link. Show why overlapping integer ranges defeat containment. Explain that a single template
   split cannot establish generalisation.
5. **MLOps, 60 seconds.** Show dvc.lock, the v1 aliases and both gate audits. Explain why the
   clean simulated batches tied and why strict promotion rejected them. Point out the limits of
   a small synthetic holdout and the absence of a human pilot.

Likely viva questions include why downstream models use different families, why MinHash cannot
prove joinability, how abstention differs from the other label, and why a high-scoring N:M join
still needs manual review. Use the model cards and experiment report for the measured answers.
